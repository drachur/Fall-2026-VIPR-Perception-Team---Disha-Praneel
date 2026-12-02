#!/usr/bin/env python3
"""
Measurement harness for checklist step 6.

Fixes the three protocol failures from the first attempt:
  1. model + camera are warmed BEFORE the countdown, so capture starts when
     you expect it to, not a minute later
  2. the reference distance is recorded in the data, so the log is self-documenting
  3. a countdown tells you exactly when to be in position

Appends one row per measurement to a cumulative CSV - that file IS the
measurement table you hand in.

Ground truth, in order of preference (inches are converted exactly, 1 in = 25.4 mm):
  --direct-in N     tape hooked at the front of the LEFT lens, pulled straight and
                    taut to the torso marker: this IS the 3D range, no maths needed
  --horiz-in H --lens-h-in A --torso-h-in B
                    floor distance + two heights; 3D range computed
  --ref M           a 3D range already in metres

  python3 zed_measure.py --direct-in 118.5 --note "bench, indoor"
  python3 zed_measure.py --horiz-in 117 --lens-h-in 35.5 --torso-h-in 41 --note "..."
"""
import argparse, csv, os, sys, time
from datetime import datetime
import numpy as np, cv2, pyzed.sl as sl

PERSON  = {0: "person"}
VEHICLE = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 6: "train", 7: "truck"}
CLASSES = {**PERSON, **VEHICLE}

INTERIOR, MIN_SAMPLES, MAD_K = 0.5, 30, 3.0

FIELDS = ["timestamp","ref_distance_m","ref_method","ref_input","ref_horiz_m","ref_dh_m",
          "target","note","frames_used","frames_total",
          "detect_rate","Z_mean_m","Z_sd_m","Z_error_m","range_mean_m","range_sd_m",
          "range_error_m","range_error_pct","Z_minus_horiz_m","X_mean_m","Y_mean_m","height_check_m","conf_mean","samples_mean",
          "valid_frac_mean","fps","latency_ms","resolution","depth_mode","flip",
          "model","serial","operator","range_raw_mean_m","depth_bias_px","self_calib"]


def robust_xyz(xyz, x1, y1, x2, y2):
    h, w = xyz.shape[:2]
    bw, bh = x2-x1, y2-y1
    mx, my = bw*(1-INTERIOR)/2, bh*(1-INTERIOR)/2
    ix1, iy1 = int(max(0,x1+mx)), int(max(0,y1+my))
    ix2, iy2 = int(min(w,x2-mx)), int(min(h,y2-my))
    if ix2<=ix1 or iy2<=iy1: return None
    patch = xyz[iy1:iy2, ix1:ix2].reshape(-1,3)
    fin = np.isfinite(patch).all(axis=1)
    vfrac = float(fin.mean()) if patch.size else 0.0
    pts = patch[fin]
    if len(pts) < MIN_SAMPLES: return None
    z = pts[:,2]; med = np.median(z); mad = np.median(np.abs(z-med))
    keep = np.ones(len(z),bool) if mad < 1e-6 else np.abs(z-med) <= MAD_K*1.4826*mad
    pts = pts[keep]
    if len(pts) < MIN_SAMPLES: return None
    X,Y,Z = (float(np.median(pts[:,0])), float(np.median(pts[:,1])), float(np.median(pts[:,2])))
    return X, Y, Z, float(np.sqrt(X*X+Y*Y+Z*Z)), len(pts), vfrac


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_argument_group("ground truth (pick one)")
    g.add_argument("--direct-in", type=float, help="tape from front of LEFT lens straight to torso marker, inches")
    g.add_argument("--horiz-in", type=float, help="floor distance below lens to below torso marker, inches")
    g.add_argument("--lens-h-in", type=float, help="lens centre height above floor, inches")
    g.add_argument("--torso-h-in", type=float, help="torso marker height above floor, inches")
    g.add_argument("--ref", type=float, help="3D reference range already in metres")
    ap.add_argument("--target", default="person", choices=["person","vehicle"])
    ap.add_argument("--note", default="")
    ap.add_argument("--operator", default=os.environ.get("USER",""))
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--countdown", type=int, default=10)
    ap.add_argument("--log", default=os.path.expanduser("~/measurements_v2.csv"))
    ap.add_argument("--model", default="yolo11s.engine")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--depth-mode", default="NEURAL")
    ap.add_argument("--flip", default="OFF", choices=["ON","OFF","AUTO"])
    ap.add_argument("--no-self-calib", action="store_true", help="(default now; kept for old commands)")
    ap.add_argument("--self-calib", action="store_true",
                    help="let the SDK self-calibrate at startup. Off by default: factory calibration measured accurate on 5 Nov, and self-calibration is the likely cause of a session-specific bias on 29 Oct")
    ap.add_argument("--depth-bias-px", type=float, default=0.0,
                    help="constant stereo disparity bias to remove, px at full resolution. 1.063 fitted 29 Oct, but the bias changed after a reboot (5 Nov), so off by default.")
    ap.add_argument("--proc-width", type=int, default=960)
    ap.add_argument("--proc-height", type=int, default=600)
    ap.add_argument("--save-clip", action="store_true")
    args = ap.parse_args()

    if datetime.now().year < 2025:
        print(f"\n!! Jetson clock reads {datetime.now():%Y-%m-%d %H:%M} - NTP has not synced.")
        print("!! Every logged row would carry that date. Set the clock first (run on the PC):")
        print("!!   ssh -t zedbox \"sudo date -u -s '$(date -u '+%Y-%m-%d %H:%M:%S')'\"")
        sys.exit(3)

    IN = 0.0254
    ref_horiz = ref_dh = None
    if args.direct_in is not None:
        ref = args.direct_in * IN
        method, raw = "direct_tape", f"{args.direct_in} in"
    elif None not in (args.horiz_in, args.lens_h_in, args.torso_h_in):
        ref_horiz = args.horiz_in * IN
        ref_dh = (args.torso_h_in - args.lens_h_in) * IN
        ref = float(np.hypot(ref_horiz, ref_dh))
        method = "floor+heights"
        raw = f"horiz {args.horiz_in} in, lens {args.lens_h_in} in, torso {args.torso_h_in} in"
    elif args.ref is not None:
        ref, method, raw = args.ref, "metres", f"{args.ref} m"
    else:
        ap.error("give --direct-in, or all of --horiz-in/--lens-h-in/--torso-h-in, or --ref")
    args.ref = ref
    print(f"ground truth: {raw}  ->  3D range {ref:.3f} m  ({method})")

    ids = sorted(PERSON if args.target=="person" else VEHICLE)

    print("warming up model and camera (this is the slow part - stay out of frame)")
    from ultralytics import YOLO
    model = YOLO(args.model, task="detect")

    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD1200
    init.camera_fps = 30
    init.depth_mode = getattr(sl.DEPTH_MODE, args.depth_mode)
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
    init.camera_image_flip = getattr(sl.FLIP_MODE, args.flip)
    init.depth_minimum_distance = 0.3; init.depth_maximum_distance = 40.0
    init.sdk_verbose = 0
    init.camera_disable_self_calib = not args.self_calib
    cam = sl.Camera()
    if cam.open(init) != sl.ERROR_CODE.SUCCESS:
        print("camera open failed"); sys.exit(1)
    rt = sl.RuntimeParameters()
    if hasattr(rt,"measure3D_reference_frame"):
        rt.measure3D_reference_frame = sl.REFERENCE_FRAME.CAMERA
    res = sl.Resolution(args.proc_width, args.proc_height)
    mi, mx_ = sl.Mat(), sl.Mat()

    for _ in range(15): cam.grab(rt)
    blank = np.zeros((args.proc_height,args.proc_width,3),np.uint8)
    for _ in range(3):                      # warm the YOLO graph too
        model.predict(blank, imgsz=640, conf=args.conf, classes=ids, verbose=False, device=0)

    info = cam.get_camera_information()
    _cal = info.camera_configuration.calibration_parameters
    # Disparity bias dd makes measured Z = fB/(d - dd). Undo it by scaling the
    # whole 3D point by 1/(1 + c*Z), c = dd/(f*B), f and B from this camera.
    bias_c = args.depth_bias_px / (_cal.left_cam.fx * _cal.get_camera_baseline())
    print(f"\nready. reference distance = {args.ref:.3f} m, target = {args.target}")
    for s in range(args.countdown, 0, -1):
        print(f"  capture starts in {s:2d} s ...", end="\r", flush=True)
        t0=time.time()
        while time.time()-t0 < 1.0: cam.grab(rt)
    print("  CAPTURING                      ")

    writer = None
    if args.save_clip:
        clip = os.path.expanduser(f"~/measure_{args.ref:.1f}m_{datetime.now():%H%M%S}.mp4")
        writer = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"mp4v"), 15.0,
                                 (args.proc_width,args.proc_height))

    Zs,Rs,Xs,Ys,Cs,Ns,Vs,lat,Rraw = [],[],[],[],[],[],[],[],[]
    total=0; t_start=time.time()
    while time.time()-t_start < args.seconds:
        if cam.grab(rt)!=sl.ERROR_CODE.SUCCESS: continue
        total+=1
        cam.retrieve_image(mi, sl.VIEW.LEFT, sl.MEM.CPU, res)
        cam.retrieve_measure(mx_, sl.MEASURE.XYZRGBA, sl.MEM.CPU, res)
        bgr = cv2.cvtColor(mi.get_data(), cv2.COLOR_BGRA2BGR)
        xyz = mx_.get_data()[:,:,:3]
        lat.append(cam.get_timestamp(sl.TIME_REFERENCE.CURRENT).get_milliseconds()
                   - cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_milliseconds())
        r = model.predict(bgr, imgsz=640, conf=args.conf, iou=0.5,
                          classes=ids, verbose=False, device=0)[0]
        best=None
        for b in r.boxes:                   # highest-confidence target only
            c=float(b.conf[0])
            if best is None or c>best[0]:
                best=(c,[int(v) for v in b.xyxy[0].tolist()])
        if best:
            got = robust_xyz(xyz,*best[1])
            if got:
                X,Y,Z,R,n,vf = got
                Rraw.append(R)
                sc = 1.0 / (1.0 + bias_c * Z)
                X,Y,Z,R = X*sc, Y*sc, Z*sc, R*sc
                Xs.append(X);Ys.append(Y);Zs.append(Z);Rs.append(R)
                Cs.append(best[0]);Ns.append(n);Vs.append(vf)
                if writer:
                    x1,y1,x2,y2=best[1]
                    cv2.rectangle(bgr,(x1,y1),(x2,y2),(0,200,0),2)
                    cv2.putText(bgr,f"ref {args.ref:.2f} m | Z {Z:.2f} | range {R:.2f}",
                                (10,24),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2)
        if writer: writer.write(bgr)
    el=time.time()-t_start
    cam.close()
    if writer: writer.release()

    if not Zs:
        print(f"\nNO {args.target} DETECTED in {total} frames. Nothing logged.")
        print("  target out of frame, too far, or below the confidence threshold.")
        sys.exit(2)

    Z=np.array(Zs); R=np.array(Rs)
    row = dict(timestamp=datetime.now().isoformat(timespec="seconds"),
        ref_distance_m=f"{args.ref:.3f}", ref_method=method, ref_input=raw,
        ref_horiz_m="" if ref_horiz is None else f"{ref_horiz:.3f}",
        ref_dh_m="" if ref_dh is None else f"{ref_dh:.3f}",
        target=args.target, note=args.note,
        frames_used=len(Zs), frames_total=total,
        detect_rate=f"{len(Zs)/max(total,1):.3f}",
        Z_mean_m=f"{Z.mean():.3f}", Z_sd_m=f"{Z.std():.3f}",
        Z_error_m=f"{Z.mean()-args.ref:+.3f}",
        range_mean_m=f"{R.mean():.3f}", range_sd_m=f"{R.std():.3f}",
        range_error_m=f"{R.mean()-args.ref:+.3f}",
        range_error_pct=f"{(R.mean()-args.ref)/args.ref*100:+.2f}",
        Z_minus_horiz_m="" if ref_horiz is None else f"{Z.mean()-ref_horiz:+.3f}",
        X_mean_m=f"{np.mean(Xs):+.3f}", Y_mean_m=f"{np.mean(Ys):+.3f}",
        height_check_m="" if ref_dh is None else f"{(-np.mean(Ys))-ref_dh:+.3f}",
        conf_mean=f"{np.mean(Cs):.3f}", samples_mean=f"{np.mean(Ns):.0f}",
        valid_frac_mean=f"{np.mean(Vs):.3f}",
        fps=f"{total/el:.2f}", latency_ms=f"{np.mean(lat):.1f}",
        resolution=f"{args.proc_width}x{args.proc_height}",
        depth_mode=args.depth_mode, flip=args.flip,
        model=args.model, serial=info.serial_number, operator=args.operator,
        range_raw_mean_m=f"{np.mean(Rraw):.3f}", depth_bias_px=f"{args.depth_bias_px:.3f}", self_calib="on" if args.self_calib else "off")

    new = not os.path.exists(args.log)
    with open(args.log,"a",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS)
        if new: w.writeheader()
        w.writerow(row)

    err = R.mean() - args.ref
    print(f"\n  ground truth  {args.ref:8.3f} m   3D range, {method} ({raw})")
    print(f"  measured      {R.mean():8.3f} m   sd {R.std():.3f}   (corrected for {args.depth_bias_px:.3f} px bias)")
    print(f"  uncorrected   {np.mean(Rraw):8.3f} m   error {np.mean(Rraw)-args.ref:+.3f} m")
    print(f"  ERROR         {err:+8.3f} m   ({err/args.ref*100:+.1f}%)")
    print(f"  (Z {Z.mean():.3f} m, X {np.mean(Xs):+.3f}, Y {np.mean(Ys):+.3f} - logged, not the comparison)")
    if ref_dh is not None:
        hc = (-np.mean(Ys)) - ref_dh
        print(f"  height check  sampled point sits {hc:+.3f} m vs your marker"
              + ("   <-- move marker to where the box centre is" if abs(hc) > 0.15 else "   ok"))
    print(f"  detected in   {len(Zs)}/{total} frames ({len(Zs)/max(total,1)*100:.0f}%)")
    print(f"  conf {np.mean(Cs):.2f}   depth samples {np.mean(Ns):.0f}   valid {np.mean(Vs)*100:.0f}%")
    print(f"  {total/el:.1f} FPS   latency {np.mean(lat):.0f} ms")
    print(f"\n  appended to {args.log}")


if __name__ == "__main__":
    main()
