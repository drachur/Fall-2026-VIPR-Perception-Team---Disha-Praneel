#!/usr/bin/env python3
"""
cam02 ground points vs car calibration (Baodian).

Checks the re-picked cam02 ground points (cam02_points_oct19.csv) against the
cam02 camera solved from the car (vehicle_target/calib_1019.json), and compares
with the OLD pixel positions (4K stills x0.5) that gave ~3.3 m error.

For each point:
  px error : where the car-calibrated camera says the map point should appear vs. your click
  m error  : where your click lands on the road vs. the point's map position
Road height comes from a plane fitted to the GPS track (alt - 1.8 m), same frame as the fit.

Outputs (in ~/calib_work/cam02_vehicle/):
  cam02_vs_car.jpg   green = your click, red = predicted from car calibration
  cam02_vs_car.csv   per-point errors (new and old)
Read-only for vehicle_target/.
"""
import csv, glob, json, math, os, sys
import cv2, numpy as np

HOME = os.path.expanduser("~/calib_work")
VT = os.path.join(HOME, "vehicle_target")
OUT_DIR = os.path.join(HOME, "cam02_vehicle")
LAT0, LON0 = 33.94754, -83.37636
ANT_H = 1.8

def enu(lat, lon):
    return ((lon - LON0) * 111320 * math.cos(math.radians(LAT0)), (lat - LAT0) * 110574)

def main():
    d = json.load(open(os.path.join(VT, "calib_1019.json")))
    c = (d.get("cameras") or d)["cam02"]
    K = np.array(c["K_grid"], float)
    D = np.array(c["dist_k1_k2_p1_p2_k3"], float)
    rv = np.array(c["rvec_world_to_cam"], float); tv = np.array(c["tvec_world_to_cam"], float)
    R = cv2.Rodrigues(rv)[0]; C = -R.T @ tv

    z = np.load(os.path.join(VT, "track_1019_full.npz"))
    E, N, alt = z["E"], z["N"], z["alt"] - ANT_H
    m = np.hypot(E, N) < 60
    A = np.c_[E[m], N[m], np.ones(m.sum())]
    a, b, c0 = np.linalg.lstsq(A, alt[m], rcond=None)[0]
    road = lambda e, n: a * e + b * n            # height relative to road at origin
    print(f"road plane: slope E {a*100:.1f}%  N {b*100:.1f}%  (from {m.sum()} GPS points)")

    newf = os.path.join(OUT_DIR, "cam02_points_oct19.csv")
    if not os.path.exists(newf):
        sys.exit("Run cam02_repick.py first")
    new = {r["id"]: r for r in csv.DictReader(open(newf))}
    old = {r["id"]: r for r in csv.DictReader(open(os.path.join(VT, "ground_points.csv")))
           if r.get("kind") == "img" and r.get("cam") == "cam02"}

    def ground_hit(u, v):
        x = cv2.undistortPoints(np.array([[[u, v]]], float), K, D).ravel()
        ray = R.T @ np.r_[x, 1.0]
        n = np.array([a, b, -1.0])
        s = -(n @ C) / (n @ ray)
        P = C + s * ray
        return P[:2] if s > 0 else np.array([np.nan, np.nan])

    rows = []
    for pid, r in new.items():
        e, n_ = enu(float(r["lat"]), float(r["lon"]))
        P = np.array([[e, n_, road(e, n_)]])
        pred = cv2.projectPoints(P, rv, tv, K, D)[0].ravel()
        u, v = float(r["u_grid"]), float(r["v_grid"])
        px = float(np.hypot(*(pred - [u, v])))
        mm = float(np.hypot(*(ground_hit(u, v) - [e, n_])))
        if pid in old:
            uo, vo = float(old[pid]["u"]) * 0.5, float(old[pid]["v"]) * 0.5
            mo = float(np.hypot(*(ground_hit(uo, vo) - [e, n_])))
        else:
            mo = float("nan")
        rows.append((pid, u, v, pred[0], pred[1], px, mm, mo))

    print(f"\n{'pt':5s} {'px err':>7s} {'m err (new)':>12s} {'m err (old)':>12s}")
    for pid, u, v, pu, pv, px, mm, mo in rows:
        print(f"{pid:5s} {px:7.1f} {mm:11.2f}m {mo:11.2f}m")
    pxs = np.array([r[5] for r in rows]); ms = np.array([r[6] for r in rows]); mo = np.array([r[7] for r in rows])
    print(f"\nmedian: {np.nanmedian(pxs):.1f} px, NEW {np.nanmedian(ms):.2f} m   vs   OLD {np.nanmedian(mo):.2f} m"
          f"   ({len(rows)} points)")
    print("Target from Tianle: under 0.5 m.")

    with open(os.path.join(OUT_DIR, "cam02_vs_car.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "u_click", "v_click", "u_pred", "v_pred", "err_px", "err_m_new", "err_m_old"])
        for r in rows:
            w.writerow([r[0]] + [f"{x:.2f}" for x in r[1:]])

    img = cv2.imread(sorted(glob.glob(os.path.join(VT, "car_frames", "cam02", "*.jpg")))[0])
    for pid, u, v, pu, pv, px, mm, _ in rows:
        cv2.line(img, (int(u), int(v)), (int(pu), int(pv)), (255, 255, 255), 1)
        cv2.drawMarker(img, (int(u), int(v)), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
        cv2.circle(img, (int(pu), int(pv)), 9, (0, 0, 255), 2)
        cv2.putText(img, f"{pid} {mm:.2f}m", (int(u) + 10, int(v) - 10), 0, 0.7, (0, 255, 255), 2)
    cv2.rectangle(img, (0, 0), (1920, 50), (0, 0, 0), -1)
    cv2.putText(img, f"cam02: green = my click, red = predicted from car calibration | median {np.nanmedian(ms):.2f} m "
                f"(old pixels {np.nanmedian(mo):.2f} m)", (12, 35), 0, 0.8, (0, 255, 255), 2)
    out = os.path.join(OUT_DIR, "cam02_vs_car.jpg")
    cv2.imwrite(out, img); print("wrote", out)

if __name__ == "__main__":
    main()
