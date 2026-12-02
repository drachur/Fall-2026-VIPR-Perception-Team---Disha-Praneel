#!/usr/bin/env python3
"""
cam02 ground-point check (Baodian).

Why: the joint fit says the picker ground points disagree with the car by 3-8 m.
Suspect: the 4K still (frames/cam02.jpg) is framed differently from cam02's square
in the video grid, so "divide by 2" puts the points in the wrong place.

What it makes (in ~/calib_work/cam02_vehicle/):
  cam02_ground_check.jpg : LEFT = 4K still with points as picked,
                           RIGHT = video frame with the same points at x0.5
  If RIGHT circles sit on the same features as LEFT, the conversion is fine.
  If they are shifted/stretched, the conversion needs fixing (next script).

Reads only; never modifies files in vehicle_target/.
Run:  python3 cam02_ground_check.py
"""
import csv, glob, os, sys
import cv2, numpy as np

CAM = "cam02"
HOME = os.path.expanduser("~/calib_work")
VT = os.path.join(HOME, "vehicle_target")
OUT = os.path.join(HOME, "cam02_vehicle")
os.makedirs(OUT, exist_ok=True)

pts = [r for r in csv.DictReader(open(os.path.join(VT, "ground_points.csv")))
       if r.get("kind") == "img" and r.get("cam") == CAM and not r["id"].endswith("T")]
if not pts:
    sys.exit("No cam02 image points in ground_points.csv")
still = cv2.imread(os.path.join(HOME, "frames", f"{CAM}.jpg"))
frames = sorted(glob.glob(os.path.join(VT, "car_frames", CAM, "*.jpg")))
if still is None or not frames:
    sys.exit("Missing frames/cam02.jpg or car_frames/cam02/*.jpg")
vid = cv2.imread(frames[0])

print(f"still {still.shape[1]}x{still.shape[0]}, video square {vid.shape[1]}x{vid.shape[0]}, "
      f"{len(pts)} points")

def draw(img, scale, thick):
    img = img.copy()
    for r in pts:
        p = (int(float(r["u"]) * scale), int(float(r["v"]) * scale))
        cv2.circle(img, p, 10 * thick, (0, 0, 255), 2 * thick)
        cv2.putText(img, r["id"], (p[0] + 12 * thick, p[1]), 0, 0.8 * thick, (0, 0, 255), 2 * thick)
    return img

left = draw(still, 1.0, 2)
left = cv2.resize(left, (vid.shape[1], vid.shape[0]))
right = draw(vid, vid.shape[1] / still.shape[1], 1)   # = 0.5 for 3840 -> 1920
for img, txt in ((left, "4K still (as picked)"), (right, "video frame, points x0.5")):
    cv2.putText(img, txt, (20, 45), 0, 1.3, (0, 255, 255), 3)
out = os.path.join(OUT, "cam02_ground_check.jpg")
cv2.imwrite(out, np.hstack([left, right]))
print("wrote", out)
