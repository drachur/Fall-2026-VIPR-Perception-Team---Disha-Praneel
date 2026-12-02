#!/usr/bin/env python3
"""Draw the Sep 1 GPS track and the calibration map points on one local-meter grid."""
import csv, math, os
import numpy as np, cv2

W = os.path.expanduser("~/calib_work")
LAT0, LON0 = 33.94754, -83.37636
E0, E1, N0, N1, S = -90, 60, -60, 70, 8          # meters shown, pixels per meter

def px(e, n):
    return int((e - E0) * S), int((N1 - n) * S)

img = np.full(((N1 - N0) * S, (E1 - E0) * S, 3), 255, np.uint8)
for e in range(E0, E1 + 1, 10):
    cv2.line(img, px(e, N0), px(e, N1), (225, 225, 225), 1)
    cv2.putText(img, str(e), (px(e, N0)[0] + 2, img.shape[0] - 5), 0, 0.4, (120, 120, 120), 1)
for n in range(N0, N1 + 1, 10):
    cv2.line(img, px(E0, n), px(E1, n), (225, 225, 225), 1)
    cv2.putText(img, str(n), (3, px(E0, n)[1] - 3), 0, 0.4, (120, 120, 120), 1)

rows = list(csv.DictReader(open(W + "/gps/manual_20260901_150809.csv")))
t0 = float(rows[0]["time_s"])
pts = [px(float(r["east_m"]), float(r["north_m"])) for r in rows[::10]]
cv2.polylines(img, [np.array(pts, np.int32)], False, (200, 80, 0), 2)
nxt = 0
for r in rows:
    t = float(r["time_s"]) - t0
    if t >= nxt:
        p = px(float(r["east_m"]), float(r["north_m"]))
        cv2.circle(img, p, 4, (200, 80, 0), -1)
        cv2.putText(img, f"{int(nxt)}s", (p[0] + 6, p[1] + 14), 0, 0.45, (200, 80, 0), 1)
        nxt += 10

for r in csv.DictReader(open(W + "/calib_points.csv")):
    if r["kind"] != "map":
        continue
    e = (float(r["lon"]) - LON0) * 111320 * math.cos(math.radians(LAT0))
    n = (float(r["lat"]) - LAT0) * 110574
    p = px(e, n)
    cv2.circle(img, p, 4, (0, 0, 220), -1)
    cv2.putText(img, r["id"], (p[0] + 5, p[1] - 5), 0, 0.45, (0, 0, 160), 1)

out = W + "/gps/track_vs_points.png"
cv2.imwrite(out, img)
print("saved", out)
