#!/usr/bin/env python3
"""
Pick cam02 ground points on the LiDAR map (Baodian).

The LiDAR map is rebuilt from the bag cache using the GPS antenna offset found by
lever_arm.py, so it is in the same frame as the car. For each cam02 point you click
the same feature you clicked in the video; its position then comes from the car's
own sensors instead of satellite imagery.

Windows:
  "LiDAR map"  : zoomed around the current point; yellow + = satellite estimate. Click the feature.
  "cam02 video": your earlier click for this point (yellow circle), so you know which feature it is.
Keys (in LiDAR map window): click = place point, s = skip, b = back, + / - = zoom, q = save and quit
Output: ~/calib_work/cam02_vehicle/cam02_points_lidarmap.csv  (id,u_grid,v_grid,lat,lon)
Then:   python3 cam02_refit.py cam02_points_lidarmap.csv
"""
import os, sys, csv, json, glob, math
import numpy as np, cv2

HOME = os.path.expanduser("~/calib_work")
LA = os.path.join(HOME, "lever_arm"); CV = os.path.join(HOME, "cam02_vehicle")
VT = os.path.join(HOME, "vehicle_target")
LAT0, LON0 = 33.94754, -83.37636
KE = 111320 * math.cos(math.radians(LAT0)); KN = 110574
HALF, CELL = 40.0, 0.04

def build_map():
    sys.path.insert(0, LA)
    import lever_arm as L
    cache = sorted(glob.glob(os.path.join(LA, "cache_*.npz")))[-1]
    res = json.load(open(os.path.join(LA, "lever_arm_result.json")))
    ax = res["antenna_rel_base_footprint_m"]["forward"]; ay = res["antenna_rel_base_footprint_m"]["left"]
    dt = res["gps_time_minus_lidar_time_s"]
    z = np.load(cache, allow_pickle=True)
    W0, S1, S2, V, spd = L.prepare(z["gps"], z["qx"].astype(np.float64), z["qy"].astype(np.float64), z["t"])
    k = spd > 1.0
    xy = W0[k] - ax * S1[k] - ay * S2[k] + dt * V[k]
    n = int(2 * HALF / CELL); ij = np.floor((xy + HALF) / CELL).astype(np.int64)
    ok = (ij >= 0).all(1) & (ij < n).all(1)
    H = np.bincount(ij[ok, 0] * n + ij[ok, 1], minlength=n * n).reshape(n, n).astype(np.float32)
    img = np.clip(np.sqrt(H / max(1.0, np.percentile(H[H > 0], 98))) * 255, 0, 255).astype(np.uint8)
    print(f"LiDAR map from {os.path.basename(cache)} with antenna {ax:+.2f} fwd {ay:+.2f} left")
    return np.ascontiguousarray(np.flipud(img.T)), n

def en_to_px(e, nn, n):   return (e + HALF) / CELL - 0.5, n - 1 - ((nn + HALF) / CELL - 0.5)
def px_to_en(c, r, n):    return (c + 0.5) * CELL - HALF, (n - 1 - r + 0.5) * CELL - HALF

def main():
    big, n = build_map()
    pts = list(csv.DictReader(open(os.path.join(CV, "cam02_points_oct19.csv"))))
    vid = cv2.imread(sorted(glob.glob(os.path.join(VT, "car_frames", "cam02", "*.jpg")))[0])
    out = os.path.join(CV, "cam02_points_lidarmap.csv")
    done = {}
    if os.path.exists(out):
        for r in csv.DictReader(open(out)): done[r["id"]] = (float(r["lat"]), float(r["lon"]))
    st = {"i": 0, "zoom": 3.0, "view": None}
    while st["i"] < len(pts) and pts[st["i"]]["id"] in done: st["i"] += 1

    def save():
        with open(out, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["id", "u_grid", "v_grid", "lat", "lon"])
            for p in pts:
                if p["id"] in done:
                    la, lo = done[p["id"]]
                    w.writerow([p["id"], p["u_grid"], p["v_grid"], f"{la:.8f}", f"{lo:.8f}"])
        print(f"saved {len(done)} points to {out}")

    def on_mouse(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and st["i"] < len(pts) and st["view"]:
            c0, r0, z = st["view"]
            e, nn = px_to_en(c0 + x / z, r0 + y / z, n)
            p = pts[st["i"]]
            sE = (float(p["lon"]) - LON0) * KE; sN = (float(p["lat"]) - LAT0) * KN
            print(f"{p['id']}: LiDAR is {e - sE:+.2f} m East, {nn - sN:+.2f} m North of satellite")
            done[p["id"]] = (LAT0 + nn / KN, LON0 + e / KE); save(); st["i"] += 1

    cv2.namedWindow("LiDAR map", cv2.WINDOW_AUTOSIZE); cv2.setMouseCallback("LiDAR map", on_mouse)
    cv2.namedWindow("cam02 video", cv2.WINDOW_NORMAL); cv2.resizeWindow("cam02 video", 960, 540)
    while True:
        if st["i"] < len(pts):
            p = pts[st["i"]]
            e = (float(p["lon"]) - LON0) * KE; nn = (float(p["lat"]) - LAT0) * KN
            cx, cy = en_to_px(e, nn, n); title = f"Click {p['id']}  [{st['i']+1}/{len(pts)}]  s=skip b=back +/-=zoom q=quit"
        else:
            cx, cy = n / 2, n / 2; title = "DONE - press q"
        z = st["zoom"]; win = int(900 / z)
        c0 = int(np.clip(cx - win / 2, 0, n - win)); r0 = int(np.clip(cy - win / 2, 0, n - win))
        crop = cv2.cvtColor(big[r0:r0 + win, c0:c0 + win], cv2.COLOR_GRAY2BGR)
        crop = cv2.resize(crop, (win * int(z) if z >= 1 else 900, win * int(z) if z >= 1 else 900), interpolation=cv2.INTER_NEAREST)
        st["view"] = (c0, r0, crop.shape[1] / win)
        zz = st["view"][2]
        for pid, (la, lo) in done.items():                         # already picked (green)
            px, py = en_to_px((lo - LON0) * KE, (la - LAT0) * KN, n)
            cv2.drawMarker(crop, (int((px - c0) * zz), int((py - r0) * zz)), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(crop, pid, (int((px - c0) * zz) + 8, int((py - r0) * zz) - 8), 0, 0.6, (0, 255, 0), 2)
        if st["i"] < len(pts):                                     # satellite estimate (yellow)
            cv2.drawMarker(crop, (int((cx - c0) * zz), int((cy - r0) * zz)), (0, 255, 255), cv2.MARKER_TILTED_CROSS, 22, 2)
        bar = int(1.0 / CELL * zz)                                 # 1 m scale bar
        cv2.line(crop, (20, crop.shape[0] - 20), (20 + bar, crop.shape[0] - 20), (0, 200, 255), 3)
        cv2.putText(crop, "1 m", (20, crop.shape[0] - 30), 0, 0.6, (0, 200, 255), 2)
        cv2.rectangle(crop, (0, 0), (crop.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(crop, title, (8, 24), 0, 0.6, (0, 255, 255), 2)
        v = vid.copy()
        for k2, q in enumerate(pts):
            col = (0, 255, 255) if k2 == st["i"] else (0, 0, 255)
            cv2.circle(v, (int(float(q["u_grid"])), int(float(q["v_grid"]))), 14 if k2 == st["i"] else 8, col, 3)
            cv2.putText(v, q["id"], (int(float(q["u_grid"])) + 16, int(float(q["v_grid"]))), 0, 0.9, col, 2)
        cv2.imshow("LiDAR map", crop); cv2.imshow("cam02 video", v)
        k = cv2.waitKey(50) & 0xFF
        if k == ord("q"): break
        elif k == ord("s") and st["i"] < len(pts): st["i"] += 1
        elif k == ord("b") and st["i"] > 0:
            st["i"] -= 1; done.pop(pts[st["i"]]["id"], None); save()
        elif k in (ord("+"), ord("=")): st["zoom"] = min(8.0, st["zoom"] + 1)
        elif k == ord("-"): st["zoom"] = max(1.0, st["zoom"] - 1)
    save(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
