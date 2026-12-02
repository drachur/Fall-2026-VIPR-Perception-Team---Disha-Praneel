#!/usr/bin/env python3
"""
Headless ZED X capture verification.

Checklist step 1 ("verify stable stereo images and depth") and step 2
(resolution / FPS / depth mode, rectified LEFT + XYZ from the SAME grab),
without needing ZED Explorer or any GUI.

Writes PNGs you can scp back and eyeball.

  python3 zed_verify.py                 # default: flip ON (camera is inverted)
  python3 zed_verify.py --compare       # capture with flip ON and OFF, for comparison
  python3 zed_verify.py --depth-mode NEURAL_LIGHT --frames 60
"""
import argparse, os, sys, time, json
from datetime import datetime

import numpy as np
import cv2
import pyzed.sl as sl


def build_init(args, flip_name):
    init = sl.InitParameters()
    init.camera_resolution = getattr(sl.RESOLUTION, args.resolution)
    init.camera_fps = args.fps
    init.depth_mode = getattr(sl.DEPTH_MODE, args.depth_mode)
    # Checklist step 2: metres, camera-relative.
    init.coordinate_units = sl.UNIT.METER
    init.coordinate_system = sl.COORDINATE_SYSTEM.IMAGE
    # Camera is mounted upside down.
    init.camera_image_flip = getattr(sl.FLIP_MODE, flip_name)
    init.depth_minimum_distance = args.min_depth
    init.depth_maximum_distance = args.max_depth
    init.sdk_verbose = 0
    return init


def probe_points(w, h, cx, cy):
    """Pixels to sample XYZ at. Principal point first - that one should read X~0, Y~0."""
    pts = [("principal_point", int(round(cx)), int(round(cy))),
           ("image_center",    w // 2,          h // 2)]
    for fy in (0.25, 0.5, 0.75):
        for fx in (0.25, 0.5, 0.75):
            if (fx, fy) == (0.5, 0.5):
                continue
            pts.append((f"grid_{int(fx*100)}_{int(fy*100)}", int(w * fx), int(h * fy)))
    return pts


def colorize_depth(z, lo=None, hi=None):
    """Turbo colormap over finite depths; invalid pixels black."""
    valid = np.isfinite(z)
    out = np.zeros((*z.shape, 3), np.uint8)
    if not valid.any():
        return out, (0.0, 0.0)
    v = z[valid]
    lo = float(np.percentile(v, 2)) if lo is None else lo
    hi = float(np.percentile(v, 98)) if hi is None else hi
    if hi <= lo:
        hi = lo + 1e-3
    norm = np.zeros_like(z, np.float32)
    norm[valid] = np.clip((z[valid] - lo) / (hi - lo), 0, 1)
    cm = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    out[valid] = cm[valid]
    return out, (lo, hi)


def capture(args, flip_name, outdir):
    print(f"\n{'='*62}\n  CAPTURE  flip={flip_name}  depth={args.depth_mode}\n{'='*62}")
    cam = sl.Camera()
    st = cam.open(build_init(args, flip_name))
    if st != sl.ERROR_CODE.SUCCESS:
        print(f"  !! open() failed: {st}")
        print("     If this says CAMERA_NOT_DETECTED, check nothing else holds the camera:")
        print("       ps aux | grep -i ZED")
        return None

    info = cam.get_camera_information()
    cfg = info.camera_configuration
    calib = cfg.calibration_parameters
    w, h = cfg.resolution.width, cfg.resolution.height
    lc = calib.left_cam
    print(f"  model={info.camera_model} serial={info.serial_number} fw={cfg.firmware_version}")
    print(f"  {w}x{h} @ {cfg.fps} fps   baseline={calib.get_camera_baseline():.6f} m")
    print(f"  left fx={lc.fx:.3f} fy={lc.fy:.3f} cx={lc.cx:.3f} cy={lc.cy:.3f}")

    runtime = sl.RuntimeParameters()
    # Make sure 3D measures are camera-relative (checklist step 2/4).
    if hasattr(runtime, "measure3D_reference_frame"):
        runtime.measure3D_reference_frame = sl.REFERENCE_FRAME.CAMERA

    left, pc = sl.Mat(), sl.Mat()

    # Warm up: first frames after open are not representative.
    for _ in range(args.warmup):
        cam.grab(runtime)

    # ---- timing over N frames ----
    grab_ms, retr_ms, lat_ms, valid_fracs = [], [], [], []
    t_start = time.time()
    captured = 0
    last_good = None

    for i in range(args.frames):
        t0 = time.time()
        if cam.grab(runtime) != sl.ERROR_CODE.SUCCESS:
            continue
        t1 = time.time()
        # LEFT image and XYZ point cloud from the SAME successful grab().
        cam.retrieve_image(left, sl.VIEW.LEFT)
        cam.retrieve_measure(pc, sl.MEASURE.XYZRGBA)
        t2 = time.time()

        # capture-to-now latency from SDK timestamps
        ts_img = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_milliseconds()
        ts_now = cam.get_timestamp(sl.TIME_REFERENCE.CURRENT).get_milliseconds()
        lat_ms.append(ts_now - ts_img)

        grab_ms.append((t1 - t0) * 1e3)
        retr_ms.append((t2 - t1) * 1e3)

        xyz = pc.get_data()[:, :, :3].copy()
        z = xyz[:, :, 2]
        valid_fracs.append(float(np.isfinite(z).mean()))
        last_good = (left.get_data().copy(), xyz)
        captured += 1

    elapsed = time.time() - t_start
    if last_good is None:
        print("  !! no successful grabs")
        cam.close()
        return None

    img_bgra, xyz = last_good
    z = xyz[:, :, 2]
    rng = np.sqrt((xyz ** 2).sum(axis=2))     # Euclidean range, not optical-axis Z
    valid = np.isfinite(z)

    fps = captured / elapsed if elapsed > 0 else 0.0
    print(f"\n  frames ok       : {captured}/{args.frames}")
    print(f"  throughput      : {fps:.2f} FPS over {elapsed:.2f}s")
    print(f"  grab()          : {np.mean(grab_ms):.1f} ms  (p95 {np.percentile(grab_ms,95):.1f})")
    print(f"  retrieve x2     : {np.mean(retr_ms):.1f} ms  (p95 {np.percentile(retr_ms,95):.1f})")
    print(f"  capture latency : {np.mean(lat_ms):.1f} ms  (p95 {np.percentile(lat_ms,95):.1f})")
    print(f"  valid depth     : {np.mean(valid_fracs)*100:.1f}% of pixels (mean over run)")

    if valid.any():
        fv = z[valid]
        print(f"  depth range     : min {fv.min():.2f} m   median {np.median(fv):.2f} m   max {fv.max():.2f} m")
    else:
        print("  !! NO valid depth anywhere - lens capped? pointed at a blank wall?")

    # ---- XYZ probes ----
    print(f"\n  {'probe':<18}{'px':<14}{'X':>9}{'Y':>9}{'Z':>9}{'range':>9}")
    print(f"  {'-'*68}")
    probes = []
    for name, px, py in probe_points(w, h, lc.cx, lc.cy):
        X, Y, Z = xyz[py, px]
        R = rng[py, px]
        if np.isfinite(Z):
            print(f"  {name:<18}{f'({px},{py})':<14}{X:>9.3f}{Y:>9.3f}{Z:>9.3f}{R:>9.3f}")
        else:
            print(f"  {name:<18}{f'({px},{py})':<14}{'N/A':>9}{'N/A':>9}{'N/A':>9}{'N/A':>9}")
        probes.append(dict(name=name, px=px, py=py,
                           X=None if not np.isfinite(X) else float(X),
                           Y=None if not np.isfinite(Y) else float(Y),
                           Z=None if not np.isfinite(Z) else float(Z),
                           range=None if not np.isfinite(R) else float(R)))

    # Range vs Z: they differ off-axis. On a 106 deg lens, a lot.
    if valid.any():
        d = (rng - z)[valid]
        print(f"\n  range - Z       : mean {d.mean():.3f} m, max {d.max():.3f} m")
        print("                    (0 only on the optical axis; grows toward frame edges)")

    # ---- write images ----
    tag = f"flip{flip_name}"
    bgr = cv2.cvtColor(img_bgra, cv2.COLOR_BGRA2BGR)
    p_left = os.path.join(outdir, f"left_{tag}.png")
    cv2.imwrite(p_left, bgr)

    dcol, (lo, hi) = colorize_depth(z)
    p_depth = os.path.join(outdir, f"depth_{tag}.png")
    cv2.imwrite(p_depth, dcol)

    # side-by-side, plus a validity mask
    sbs = np.hstack([bgr, dcol])
    cv2.putText(sbs, f"LEFT rectified  flip={flip_name}", (20, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(sbs, f"DEPTH {lo:.1f}-{hi:.1f} m  valid={valid.mean()*100:.0f}%", (w + 20, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    p_sbs = os.path.join(outdir, f"sidebyside_{tag}.png")
    cv2.imwrite(p_sbs, sbs)

    p_mask = os.path.join(outdir, f"validmask_{tag}.png")
    cv2.imwrite(p_mask, (valid * 255).astype(np.uint8))

    print(f"\n  wrote {p_left}")
    print(f"        {p_depth}")
    print(f"        {p_sbs}    <-- look at this one")
    print(f"        {p_mask}")

    result = dict(
        flip=flip_name, depth_mode=args.depth_mode,
        model=str(info.camera_model), serial=int(info.serial_number),
        firmware=str(cfg.firmware_version),
        width=int(w), height=int(h), fps_setting=float(cfg.fps),
        baseline_m=float(calib.get_camera_baseline()),
        fx=float(lc.fx), fy=float(lc.fy), cx=float(lc.cx), cy=float(lc.cy),
        frames_ok=captured, frames_requested=args.frames,
        measured_fps=round(fps, 3),
        grab_ms_mean=round(float(np.mean(grab_ms)), 2),
        retrieve_ms_mean=round(float(np.mean(retr_ms)), 2),
        capture_latency_ms_mean=round(float(np.mean(lat_ms)), 2),
        capture_latency_ms_p95=round(float(np.percentile(lat_ms, 95)), 2),
        valid_depth_fraction_mean=round(float(np.mean(valid_fracs)), 4),
        probes=probes,
    )
    if args.save_npz:
        p_npz = os.path.join(outdir, f"xyz_{tag}.npz")
        np.savez_compressed(p_npz, xyz=xyz.astype(np.float32))
        print(f"        {p_npz}")

    cam.close()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flip", default="ON", choices=["ON", "OFF", "AUTO"],
                    help="camera is mounted upside down; default ON")
    ap.add_argument("--compare", action="store_true",
                    help="capture with flip ON and OFF so you can confirm orientation")
    ap.add_argument("--depth-mode", default="NEURAL",
                    choices=["NEURAL", "NEURAL_LIGHT", "NEURAL_PLUS",
                             "PERFORMANCE", "QUALITY", "ULTRA"])
    ap.add_argument("--resolution", default="HD1200",
                    choices=["HD1200", "HD1080", "SVGA", "HD2K", "HD720"])
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--frames", type=int, default=30, help="frames to time over")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--min-depth", type=float, default=0.3)
    ap.add_argument("--max-depth", type=float, default=25.0)
    ap.add_argument("--save-npz", action="store_true", help="also dump raw XYZ (~27 MB)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = args.out or os.path.expanduser(f"~/zed_verify_{stamp}")
    os.makedirs(outdir, exist_ok=True)
    print(f"output dir: {outdir}")

    flips = ["ON", "OFF"] if args.compare else [args.flip]
    results = []
    for f in flips:
        r = capture(args, f, outdir)
        if r:
            results.append(r)
        if len(flips) > 1:
            time.sleep(1.0)

    if not results:
        print("\nNo captures succeeded.")
        sys.exit(1)

    with open(os.path.join(outdir, "verify.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    print(f"\n{'='*62}")
    print("  NEXT: copy these back to the PC and look at sidebyside_*.png")
    print(f"    scp -r zedbox:{outdir} ~/")
    print(f"{'='*62}")
    print("\n  What to check:")
    print("   1. Are people/objects RIGHT WAY UP in left_flipON.png? If not, use --flip OFF.")
    print("   2. Is the depth image smooth, or full of black holes? Black = no depth.")
    print("   3. Does valid-depth fraction stay high across frames?")
    print("   4. Does principal_point read X~0 and Y~0? It should, by construction.")


if __name__ == "__main__":
    main()
