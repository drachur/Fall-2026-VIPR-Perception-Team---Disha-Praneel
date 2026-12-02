#!/usr/bin/env python3
"""
Cut the Mustang's frames out of the Oct 19 roadside video, one camera square at a time.

Run from ~/calib_work/vehicle_target (in ~/calib_env):
    python3 extract_car_frames.py

Reads   ../roadside_videos/VMD_Any_20261019T145207.mkv   (2x2 grid, 3840x2160, 15 fps)
        ../roadside_videos/pts_1019.txt                   (every frame's timestamp, from ffprobe)
        grid_map.json                                     (which square is which camera)
Writes  car_frames/<cam>/<cam>_<video seconds>.jpg        (1920x1080 crop of that camera)
        car_frames/index.csv                              (file, camera, pass, exact video time, Eastern time)

Read-only for the video. Each saved frame is labeled with its exact timestamp from pts_1019.txt,
so frame times are exact (not rounded to the sampling step).
"""
import csv, json, subprocess, sys, tempfile
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
VIDEO = HERE.parent / "roadside_videos" / "VMD_Any_20261019T145207.mkv"
PTS = HERE.parent / "roadside_videos" / "pts_1019.txt"
OUT = HERE / "car_frames"

# When the Mustang is visible, in seconds from the start of the video (from the 1-fps check,
# padded by about 1 s). step = seconds between saved frames.
WINDOWS = [
    # pass 1 (car heading north-northwest)
    ("cam02", 1, 497, 515, 1.0),
    ("cam03", 1, 511, 515, 0.5),
    ("cam04", 1, 513, 522, 0.5),
    # pass 2 (car heading east; waits a long time in cam03)
    ("cam04", 2, 609, 619, 0.5),
    ("cam03", 2, 614, 656, 2.0),
    ("cam03", 2, 663, 675, 1.0),
    ("cam02", 2, 673, 679, 0.5),
    ("cam01", 2, 677, 681, 0.5),
    # pass 3 (car heading west)
    ("cam01", 3, 754, 783, 1.0),
    ("cam02", 3, 754, 786, 1.0),
    ("cam03", 3, 783, 789, 0.5),
]

def main():
    gm = json.load(open(HERE / "grid_map.json"))
    W, H = gm["square_px"]
    start_wall = datetime.strptime(gm["video_start_eastern"], "%Y-%m-%d %H:%M:%S")
    pts = np.loadtxt(PTS, usecols=0, delimiter=",", ndmin=1)
    pts.sort()
    if not VIDEO.exists():
        sys.exit(f"Video not found: {VIDEO}")

    OUT.mkdir(exist_ok=True)
    rows, total = [], 0
    for cam, pas, t0, t1, step in WINDOWS:
        ox, oy = gm["cameras"][cam]
        (OUT / cam).mkdir(exist_ok=True)
        # frames ffmpeg will output: the first one with pts >= t0, then every following frame until t1
        i0 = int(np.searchsorted(pts, t0 - 1e-6))
        i1 = int(np.searchsorted(pts, t1 - 1e-6))
        targets = np.arange(t0, t1 + 1e-9, step)
        wanted = {int(np.argmin(np.abs(pts[i0:i1] - x))) for x in targets}   # offsets from i0

        cmd = ["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-i", str(VIDEO), "-t", f"{t1 - t0:.3f}",
               "-vf", f"crop={W}:{H}:{ox}:{oy}", "-vsync", "0",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        errlog = tempfile.TemporaryFile()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errlog)
        nbytes, k, saved = W * H * 3, 0, 0
        while True:
            buf = p.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            if k in wanted and i0 + k < len(pts):
                t = float(pts[i0 + k])
                img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
                name = f"{cam}_{t:08.3f}.jpg"
                cv2.imwrite(str(OUT / cam / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                wall = start_wall + timedelta(seconds=t)
                rows.append([f"{cam}/{name}", cam, pas, f"{t:.3f}", wall.strftime("%H:%M:%S.%f")[:-3]])
                saved += 1
            k += 1
        p.wait()
        errlog.seek(0)   # show ffmpeg errors, minus a harmless timestamp-rounding warning
        for line in errlog.read().decode(errors="replace").splitlines():
            if "non monotonically increasing dts" not in line:
                print("  ffmpeg:", line)
        expected = i1 - i0
        flag = "" if abs(k - expected) <= 1 else f"   WARNING: read {k} frames, expected {expected}; tell Claude"
        print(f"{cam} pass {pas}  {t0}-{t1} s: saved {saved} frames{flag}")
        total += saved

    rows.sort(key=lambda r: (int(r[2]), r[1], float(r[3])))
    with open(OUT / "index.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "camera", "pass", "video_t", "eastern_time"])
        w.writerows(rows)
    print(f"\n{total} frames saved in {OUT}, listed in index.csv")

if __name__ == "__main__":
    main()
