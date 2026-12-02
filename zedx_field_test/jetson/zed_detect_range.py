#!/usr/bin/env python3
"""
Vehicle / pedestrian detection with camera-relative range, on ZED X.

Checklist steps 2-5:
  - rectified LEFT image and XYZ point cloud from the SAME grab()
  - metres, CAMERA reference frame
  - YOLO on the left image, vehicle/person classes selected explicitly
  - pixel correspondence preserved across the detector resize
  - robust depth sampling over a tested interior region, outliers rejected
  - range = sqrt(X^2+Y^2+Z^2), reported distinctly from optical-axis Z
  - N/A when depth is missing or insufficient; never 0, never invented

  python3 zed_detect_range.py --preview out.mp4 --seconds 20
  python3 zed_detect_range.py --headless --frames 200 --csv run.csv
"""
import argparse, csv, os, sys, time
from datetime import datetime

import numpy as np
import cv2
import pyzed.sl as sl

# COCO ids. Chosen explicitly rather than "everything the model knows".
PERSON  = {0: "person"}
VEHICLE = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 6: "train", 7: "truck"}
CLASSES = {**PERSON, **VEHICLE}

# --- depth sampling ---------------------------------------------------------
# A bbox centre pixel lands on background through car windows and between legs.
# Sample an interior patch instead, then reject outliers.
INTERIOR = 0.5      # keep central 50% of the box (by each dimension)
MIN_SAMPLES = 30    # below this, report N/A rather than guess
MAD_K = 3.0         # reject samples beyond this many MADs from the median


def robust_xyz(xyz, x1, y1, x2, y2):
    """
    Representative camera-frame XYZ for one detection.
    Returns (X, Y, Z, range_m, n_used, valid_fraction) or None.
    """
    h, w = xyz.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    # shrink to the interior
    mx, my = bw * (1 - INTERIOR) / 2, bh * (1 - INTERIOR) / 2
    ix1, iy1 = int(max(0, x1 + mx)), int(max(0, y1 + my))
    ix2, iy2 = int(min(w, x2 - mx)), int(min(h, y2 - my))
    if ix2 <= ix1 or iy2 <= iy1:
        return None

    patch = xyz[iy1:iy2, ix1:ix2].reshape(-1, 3)
    finite = np.isfinite(patch).all(axis=1)
    valid_frac = float(finite.mean()) if patch.size else 0.0
    pts = patch[finite]
    if len(pts) < MIN_SAMPLES:
        return None

    # Robust gate on Z: median absolute deviation. Kills background bleed-through
    # and foreground occluders without assuming a distribution.
    z = pts[:, 2]
    med = np.median(z)
    mad = np.median(np.abs(z - med))
    if mad < 1e-6:                      # degenerate (flat patch) - keep as is
        keep = np.ones(len(z), bool)
    else:
        keep = np.abs(z - med) <= MAD_K * 1.4826 * mad
    pts = pts[keep]
    if len(pts) < MIN_SAMPLES:
        return None

    # Representative point: median of each axis independently is robust and
    # stays inside the object for convex-ish targets.
    X, Y, Z = (float(np.median(pts[:, 0])),
               float(np.median(pts[:, 1])),
               float(np.median(pts[:, 2])))
    rng = float(np.sqrt(X * X + Y * Y + Z * Z))
    return X, Y, Z, rng, int(len(pts)), valid_frac


def draw(img, det):
    x1, y1, x2, y2 = det["box"]
    ok = det["range_m"] is not None
    col = (0, 200, 0) if ok else (0, 140, 255)
    cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)

    dist = f"{det['range_m']:.2f} m" if ok else "N/A"
    label = f"{det['label']} {det['conf']:.2f}  {dist}"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (x1, y1 - th - 9), (x1 + tw + 8, y1), col, -1)
    cv2.putText(img, label, (x1 + 4, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 0, 0), 2, cv2.LINE_AA)
    if ok:
        sub = f"Z={det['Z']:.2f}  n={det['n']}  v={det['valid_frac']*100:.0f}%"
        cv2.putText(img, sub, (x1 + 4, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, col, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo11s.engine")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--depth-mode", default="NEURAL")
    ap.add_argument("--no-self-calib", action="store_true", help="(default now; kept for old commands)")
    ap.add_argument("--self-calib", action="store_true",
                    help="let the SDK self-calibrate at startup. Off by default: factory calibration measured accurate on 5 Nov, and self-calibration is the likely cause of a session-specific bias on 29 Oct")
    ap.add_argument("--depth-bias-px", type=float, default=0.0,
                    help="constant stereo disparity bias to remove, px at full resolution. 1.063 fitted 29 Oct, but the bias changed after a reboot (5 Nov), so off by default.")
    ap.add_argument("--flip", default="OFF", choices=["ON", "OFF", "AUTO"],
                    help="ON only once the camera is physically inverted")
    ap.add_argument("--proc-width", type=int, default=960,
                    help="retrieve width; image and XYZ share this grid")
    ap.add_argument("--proc-height", type=int, default=600)
    ap.add_argument("--frames", type=int, default=0, help="0 = until --seconds")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--preview", default=None, help="write annotated mp4 here")
    ap.add_argument("--csv", default=None, help="per-detection log")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--max-depth", type=float, default=25.0,
                    help="metres; depth beyond this is reported as N/A. Raise (e.g. 60) for max-range tests")
    ap.add_argument("--countdown", type=int, default=0,
                    help="seconds to count down after warm-up, so you can walk into position")
    args = ap.parse_args()

    from ultralytics import YOLO
    print(f"loading {args.model} ...")
    model = YOLO(args.model, task="detect")

    init = sl.InitParameters()
    init.camera_resolution = sl.RESOLUTION.HD1200
    init.camera_fps = 30
    init.depth_mode = getattr(sl.DEPTH_MODE, args.depth_mode)
    init.coordinate_units = sl.UNIT.METER              # metres
    init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
    init.camera_image_flip = getattr(sl.FLIP_MODE, args.flip)
    init.depth_minimum_distance = 0.3
    init.depth_maximum_distance = args.max_depth
    init.sdk_verbose = 0
    init.camera_disable_self_calib = not args.self_calib

    cam = sl.Camera()
    st = cam.open(init)
    if st != sl.ERROR_CODE.SUCCESS:
        print("open failed:", st); sys.exit(1)

    info = cam.get_camera_information()
    _cal = info.camera_configuration.calibration_parameters
    bias_c = args.depth_bias_px / (_cal.left_cam.fx * _cal.get_camera_baseline())
    cfg = info.camera_configuration
    print(f"{info.camera_model} s/n {info.serial_number}  "
          f"{cfg.resolution.width}x{cfg.resolution.height}@{cfg.fps}  "
          f"depth={args.depth_mode} flip={args.flip}")
    print(f"processing grid: {args.proc_width}x{args.proc_height} "
          f"(image and XYZ share it, so no scale bug is possible)")

    rt = sl.RuntimeParameters()
    if hasattr(rt, "measure3D_reference_frame"):
        rt.measure3D_reference_frame = sl.REFERENCE_FRAME.CAMERA   # camera-relative

    res = sl.Resolution(args.proc_width, args.proc_height)
    mat_img, mat_xyz = sl.Mat(), sl.Mat()

    writer = None
    if args.preview:
        writer = cv2.VideoWriter(args.preview, cv2.VideoWriter_fourcc(*"mp4v"),
                                 20.0, (args.proc_width, args.proc_height))
    csv_f = csv_w = None
    if args.csv:
        csv_f = open(args.csv, "w", newline="")
        csv_w = csv.writer(csv_f)
        csv_w.writerow(["frame", "t_s", "label", "conf", "x1", "y1", "x2", "y2",
                        "X_m", "Y_m", "Z_m", "range_m", "n_samples",
                        "valid_frac", "infer_ms", "total_ms", "range_raw_m"])

    for _ in range(10):
        cam.grab(rt)
    # warm the detector too, so the first recorded frames are not slow
    blank = np.zeros((args.proc_height, args.proc_width, 3), np.uint8)
    for _ in range(3):
        model.predict(blank, imgsz=args.imgsz, conf=args.conf, verbose=False, device=0)
    if args.countdown:
        for s_left in range(args.countdown, 0, -1):
            print(f"  recording starts in {s_left:2d} s ...", end="\r", flush=True)
            t_cd = time.time()
            while time.time() - t_cd < 1.0:
                cam.grab(rt)
        print("  RECORDING                        ")

    t_start = time.time()
    frame = 0
    n_det = n_na = 0
    infer_times, loop_times = [], []
    class_ids = sorted(CLASSES)

    try:
        while True:
            if args.frames and frame >= args.frames: break
            if not args.frames and time.time() - t_start > args.seconds: break
            t0 = time.time()
            if cam.grab(rt) != sl.ERROR_CODE.SUCCESS:
                continue

            # SAME grab -> rectified LEFT and XYZ, on the SAME grid.
            cam.retrieve_image(mat_img, sl.VIEW.LEFT, sl.MEM.CPU, res)
            cam.retrieve_measure(mat_xyz, sl.MEASURE.XYZRGBA, sl.MEM.CPU, res)

            bgr = cv2.cvtColor(mat_img.get_data(), cv2.COLOR_BGRA2BGR)
            xyz = mat_xyz.get_data()[:, :, :3]

            ti = time.time()
            # Ultralytics letterboxes internally and maps boxes back to the
            # input image's own pixel coords, so boxes already index `xyz`.
            r = model.predict(bgr, imgsz=args.imgsz, conf=args.conf,
                              iou=args.iou, classes=class_ids,
                              verbose=False, device=0)[0]
            infer_ms = (time.time() - ti) * 1e3

            dets = []
            for b in r.boxes:
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
                cid = int(b.cls[0]); conf = float(b.conf[0])
                got = robust_xyz(xyz, x1, y1, x2, y2)
                d = dict(box=(x1, y1, x2, y2), label=CLASSES.get(cid, str(cid)),
                         conf=conf, X=None, Y=None, Z=None, range_m=None,
                         n=0, valid_frac=0.0)
                if got:
                    d["X"], d["Y"], d["Z"], d["range_m"], d["n"], d["valid_frac"] = got
                    d["range_raw"] = d["range_m"]
                    sc = 1.0 / (1.0 + bias_c * d["Z"])
                    for key in ("X", "Y", "Z", "range_m"):
                        d[key] *= sc
                    n_det += 1
                else:
                    n_na += 1          # insufficient depth -> N/A, not zero
                dets.append(d)

            total_ms = (time.time() - t0) * 1e3
            infer_times.append(infer_ms); loop_times.append(total_ms)

            if csv_w:
                t_rel = time.time() - t_start
                for d in dets:
                    csv_w.writerow([frame, f"{t_rel:.3f}", d["label"], f"{d['conf']:.3f}",
                                    *d["box"],
                                    "" if d["X"] is None else f"{d['X']:.3f}",
                                    "" if d["Y"] is None else f"{d['Y']:.3f}",
                                    "" if d["Z"] is None else f"{d['Z']:.3f}",
                                    "" if d["range_m"] is None else f"{d['range_m']:.3f}",
                                    d["n"], f"{d['valid_frac']:.3f}",
                                    f"{infer_ms:.1f}", f"{total_ms:.1f}",
                                    "" if d.get("range_raw") is None else f"{d['range_raw']:.3f}"])
                if not dets:
                    # one empty row per frame with no detection, so detection rate per
                    # time window can be computed (needed for max-range analysis)
                    csv_w.writerow([frame, f"{t_rel:.3f}", "", "", "", "", "", "", "", "", "",
                                    "", "", "", f"{infer_ms:.1f}", f"{total_ms:.1f}", ""])

            if writer or not args.headless:
                for d in dets: draw(bgr, d)
                hud = (f"{1000/max(total_ms,1e-6):.1f} FPS  infer {infer_ms:.0f}ms  "
                       f"{args.depth_mode}  camera-relative range")
                cv2.putText(bgr, hud, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2, cv2.LINE_AA)
                if writer: writer.write(bgr)

            frame += 1
            if frame % 30 == 0:
                print(f"  frame {frame:4d}  {1000/np.mean(loop_times[-30:]):5.1f} FPS  "
                      f"infer {np.mean(infer_times[-30:]):5.1f} ms  "
                      f"ranged={n_det} na={n_na}")
    finally:
        cam.close()
        if writer: writer.release()
        if csv_f: csv_f.close()

    if frame:
        print(f"\nframes          : {frame}")
        print(f"pipeline        : {1000/np.mean(loop_times):.2f} FPS "
              f"({np.mean(loop_times):.1f} ms/frame, p95 {np.percentile(loop_times,95):.1f})")
        print(f"YOLO inference  : {np.mean(infer_times):.1f} ms "
              f"(p95 {np.percentile(infer_times,95):.1f})")
        print(f"detections      : {n_det} ranged, {n_na} N/A "
              f"({n_na/max(n_det+n_na,1)*100:.1f}% without usable depth)")
    if args.preview: print(f"video           : {args.preview}")
    if args.csv:     print(f"csv             : {args.csv}")


if __name__ == "__main__":
    main()
