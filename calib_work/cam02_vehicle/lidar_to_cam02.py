#!/usr/bin/env python3
"""
Project the car's LiDAR scans into cam02 (Baodian).

Chain:  LiDAR point -> base_footprint (tf_static) -> world (RTK GPS pose + measured antenna
offset from lever_arm.py) -> cam02 (my cam02 calibration).
If cam02 is aligned with the vehicle LiDAR frame, the points land on curbs, poles,
crosswalk paint and other cars, and the green box lands on our Mach-E.

Outputs in ~/calib_work/cam02_vehicle/lidar_proj/:
  lidar_on_cam02_<video_t>.jpg   one overlay per frame
  lidar_on_cam02_montage.jpg     all of them together
  cam02_from_lidar.json          4x4 transform cam02 <- LiDAR at each frame time
                                 (the camera is fixed and the car moves, so it changes per frame)

Usage (calib_env active, SSD mounted read-only):
  python3 lidar_to_cam02.py ["/media/ugrad/Extreme SSD/all_20261019_145927"] [--calib FILE] [--n 6]
"""
import os, sys, csv, json, glob, math
from datetime import datetime, timezone, timedelta
import numpy as np, cv2

HOME = os.path.expanduser("~/calib_work")
VT = os.path.join(HOME, "vehicle_target"); CV = os.path.join(HOME, "cam02_vehicle")
LA = os.path.join(HOME, "lever_arm"); OUT = os.path.join(CV, "lidar_proj")
LAT0, LON0, ANT_H = 33.94754, -83.37636, 1.8
# 2024 Mach-E: length 4.742 m, width 1.882 m, height 1.61 m; rear bumper ~0.84 m behind rear axle (rear radar tf)
CAR_BOX = dict(x0=-0.86, x1=-0.86 + 4.742, y=1.882 / 2, h=1.61)
T_BL_DEFAULT = np.array([[1, 0, 0, 1.74], [0, 1, 0, 0.0], [0, 0, 1, 1.762], [0, 0, 0, 1.0]])

def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

# ---------------- car pose ----------------
class Track:
    def __init__(self):
        z = np.load(os.path.join(VT, "track_1019_full.npz"))
        self.T, self.E, self.N = z["t"], z["E"], z["N"]
        ALT = z["alt"] - ANT_H
        m = np.hypot(self.E, self.N) < 60          # same road plane as cam02_refit.py
        A_ = np.r_[np.c_[self.E[m], self.N[m], np.ones(m.sum())], [[30, 0, 0], [0, 30, 0]]]
        self.pa, self.pb, _ = np.linalg.lstsq(A_, np.r_[ALT[m], 0, 0], rcond=None)[0]
        dt = np.gradient(self.T); k = max(1, int(round(0.5 / np.median(dt)))); ker = np.ones(k) / k
        sm = lambda x: np.convolve(np.pad(x, k, mode="edge"), ker, "same")[k:-k]
        vE, vN = sm(np.gradient(self.E) / dt), sm(np.gradient(self.N) / dt)
        spd = np.hypot(vE, vN); hd = np.unwrap(np.arctan2(vN, vE)); ok = spd > 0.5
        self.H = np.interp(self.T, self.T[ok], hd[ok])

    def road(self, e, n):
        return self.pa * e + self.pb * n

    def base(self, tg, ant):
        """base_footprint position (E,N) and heading at GPS time(s) tg."""
        e = np.interp(tg, self.T, self.E); n = np.interp(tg, self.T, self.N); h = np.interp(tg, self.T, self.H)
        c, s = np.cos(h), np.sin(h)
        return e - (ant[0] * c - ant[1] * s), n - (ant[0] * s + ant[1] * c), h

def tilt(trk):
    """Rotation taking the vehicle's up-axis onto the road-plane normal (car sits on the sloped road)."""
    n = np.array([-trk.pa, -trk.pb, 1.0]); n /= np.linalg.norm(n)
    ax = np.cross([0, 0, 1.0], n); sa = np.linalg.norm(ax)
    if sa < 1e-12:
        return np.eye(3)
    return cv2.Rodrigues(ax / sa * math.asin(sa))[0]

def base_to_world(Q, be, bn, h, trk):
    """Q: points in base_footprint frame (x fwd, y left, z up); be, bn, h scalars or per-point arrays."""
    Rt = tilt(trk); c, s = np.cos(h), np.sin(h)
    rot = np.c_[c * Q[:, 0] - s * Q[:, 1], s * Q[:, 0] + c * Q[:, 1], Q[:, 2]]
    return rot @ Rt.T + np.c_[be + 0 * Q[:, 0], bn + 0 * Q[:, 0], trk.road(be, bn) + 0 * Q[:, 0]]

def T_world_base(be, bn, h, trk):
    T = np.eye(4); c, s = math.cos(h), math.sin(h)
    T[:3, :3] = tilt(trk) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]); T[:3, 3] = [be, bn, trk.road(be, bn)]
    return T

# ---------------- bag ----------------
PC_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
def cloud_array(m):
    dt = np.dtype({"names": [f.name for f in m.fields], "formats": [PC_TYPES[f.datatype] for f in m.fields],
                   "offsets": [f.offset for f in m.fields], "itemsize": m.point_step})
    data = np.asarray(m.data, dtype=np.uint8)
    if m.row_step != m.width * m.point_step:
        data = data.reshape(m.height, m.row_step)[:, :m.width * m.point_step].ravel()
    return np.frombuffer(data.tobytes(), dtype=dt)

def load_scans(bag, want_lidar_times):
    """Return {wanted_time: (stamp, points Nx3 lidar frame, per-point time offsets s, intensity)}"""
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.ROS2_HUMBLE)
    with Reader(bag) as r:
        conns = [c for c in r.connections if c.topic == "/lidar/points"]
        if not conns:
            sys.exit("No /lidar/points in bag")
        recs = [(t * 1e-9, i) for i, (_, t, _) in enumerate(r.messages(connections=conns))]
        rt = np.array([x[0] for x in recs])
        need = {}
        for w in want_lidar_times:
            j = int(np.argmin(np.abs(rt - w)))
            need.setdefault(j, []).append(w)
        out = {}
        for i, (conn, t, raw) in enumerate(r.messages(connections=conns)):
            if i not in need:
                continue
            m = ts.deserialize_cdr(raw, conn.msgtype); a = cloud_array(m)
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            P = np.c_[a["x"], a["y"], a["z"]].astype(np.float64)
            tp = a["t"].astype(np.float64) if "t" in a.dtype.names else np.zeros(len(a))
            tp = tp * (1e-9 if tp.max() > 1e3 else 1.0)
            for w in need[i]:
                out[w] = (stamp, P, tp, a["intensity"].astype(np.float32))
    return out

# ---------------- main ----------------
def main():
    bag = next((a for a in sys.argv[1:] if not a.startswith("--") and a not in (arg("--calib"), arg("--n"))),
               "/media/ugrad/Extreme SSD/all_20261019_145927")
    calib_path = arg("--calib") or next(p for p in [os.path.join(CV, f"cam02_calib_baodian{s}.json")
                                                     for s in ("_lidarmap", "_shifted", "")] if os.path.exists(p))
    cal = json.load(open(calib_path))
    K = np.array(cal["K_grid"], float); D = np.array(cal["dist_k1_k2_p1_p2_k3"], float)
    rv = np.array(cal["rvec_world_to_cam"], float); tv = np.array(cal["tvec_world_to_cam"], float)
    ant = tuple(cal.get("antenna_offset_fwd_left_m") or (0.0, 0.0))
    clock = float(cal["clock_offset_s"])                       # GPS = video + clock
    la = json.load(open(os.path.join(LA, "lever_arm_result.json"))) if os.path.exists(os.path.join(LA, "lever_arm_result.json")) else {}
    ant = (la["antenna_rel_base_footprint_m"]["forward"], la["antenna_rel_base_footprint_m"]["left"]) if la else ant
    dt_gl = float(la.get("gps_time_minus_lidar_time_s", 0.0))  # GPS = LiDAR + dt_gl
    gm = json.load(open(os.path.join(VT, "grid_map.json")))
    vstart = datetime.strptime(gm["video_start_eastern"], "%Y-%m-%d %H:%M:%S").replace(
        tzinfo=timezone(timedelta(hours=-4))).timestamp()
    print(f"calibration: {os.path.basename(calib_path)} | antenna {ant[0]:+.2f} fwd {ant[1]:+.2f} left | "
          f"video->GPS {clock:+.3f} s | GPS-LiDAR {dt_gl:+.2f} s")

    trk = Track()
    T_bl = T_BL_DEFAULT
    # frames: cam02 frames that have wheel clicks (car is in view), spread over the drive
    rows = [r for r in csv.DictReader(open(os.path.join(VT, "clicks_1019.csv"))) if r["camera"] == "cam02"]
    frames = sorted({(float(r["video_t"]), os.path.basename(r["file"])) for r in rows})
    n_want = int(arg("--n", 6))
    pick = [frames[int(i)] for i in np.linspace(0, len(frames) - 1, min(n_want, len(frames)))]
    tg = {vt: vstart + vt + clock for vt, _ in pick}          # GPS time of each frame
    scans = load_scans(bag, [tg[vt] - dt_gl for vt, _ in pick])

    os.makedirs(OUT, exist_ok=True)
    R_cw = cv2.Rodrigues(rv)[0]; T_cw = np.eye(4); T_cw[:3, :3] = R_cw; T_cw[:3, 3] = tv
    clicks = {}
    for r in rows:
        clicks.setdefault(round(float(r["video_t"]), 3), []).append((float(r["u"]), float(r["v"]), r["label"]))
    results, tiles = [], []
    for vt, fname in pick:
        img_path = next(iter(glob.glob(os.path.join(VT, "car_frames", "cam02", fname))), None) or \
                   next(iter(glob.glob(os.path.join(VT, "car_frames", "**", fname), recursive=True)), None)
        img = cv2.imread(img_path) if img_path else np.zeros((1080, 1920, 3), np.uint8)
        stamp, P, tp, inten = scans[tg[vt] - dt_gl]
        rng = np.linalg.norm(P, axis=1); ok = np.isfinite(P).all(1) & (rng > 2) & (rng < 70)
        P, tp, inten = P[ok], tp[ok], inten[ok]
        Q = P @ T_bl[:3, :3].T + T_bl[:3, 3]
        inside = (Q[:, 0] > CAR_BOX["x0"] - 0.3) & (Q[:, 0] < CAR_BOX["x1"] + 0.3) & (np.abs(Q[:, 1]) < CAR_BOX["y"] + 0.3)
        Q, tp, inten = Q[~inside], tp[~inside], inten[~inside]
        be, bn, h = trk.base(stamp + tp + dt_gl, ant)          # per-point pose (motion compensated)
        Wp = base_to_world(Q, be, bn, h, trk)
        Pc = Wp @ R_cw.T + tv; front = Pc[:, 2] > 0.5
        uv = cv2.projectPoints(Wp[front].reshape(-1, 1, 3), rv, tv, K, D)[0].reshape(-1, 2)
        inimg = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
        uv, depth, it = uv[inimg], Pc[front][inimg, 2], inten[front][inimg]
        order = np.argsort(-depth)                               # far first, near on top
        col = cv2.applyColorMap(np.clip(255 - depth / 40 * 255, 0, 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
        bright = it > np.percentile(it, 90) if len(it) else it
        for k in order:
            c = (255, 255, 255) if bright[k] else tuple(int(x) for x in col[k])
            cv2.circle(img, (int(uv[k, 0]), int(uv[k, 1])), 2, c, -1)
        # our car as a 3D box at the frame time
        be0, bn0, h0 = trk.base(np.array([tg[vt]]), ant)
        bx = np.array([[x, y, z] for x in (CAR_BOX["x0"], CAR_BOX["x1"]) for y in (-CAR_BOX["y"], CAR_BOX["y"]) for z in (0, CAR_BOX["h"])])
        Wb = base_to_world(bx, be0[0], bn0[0], h0[0], trk)
        ub = cv2.projectPoints(Wb.reshape(-1, 1, 3), rv, tv, K, D)[0].reshape(-1, 2).astype(int)
        for a, b in [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]:
            cv2.line(img, tuple(ub[a]), tuple(ub[b]), (0, 255, 0), 2)
        for (u, v, lab) in clicks.get(round(vt, 3), []):
            cv2.drawMarker(img, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.rectangle(img, (0, 0), (img.shape[1], 44), (0, 0, 0), -1)
        cv2.putText(img, f"cam02 video t={vt:.2f}s | car LiDAR projected ({len(uv)} pts, white = bright paint) | green = our Mach-E | red + = wheel clicks",
                    (10, 30), 0, 0.75, (0, 255, 255), 2)
        out_img = os.path.join(OUT, f"lidar_on_cam02_{vt:08.2f}.jpg"); cv2.imwrite(out_img, img)
        tiles.append(cv2.resize(img, (960, 540)))
        T = T_cw @ T_world_base(be0[0], bn0[0], h0[0], trk) @ T_bl
        results.append({"video_t": vt, "gps_time": tg[vt], "lidar_scan_stamp": stamp,
                        "T_cam02_from_lidar": np.round(T, 5).tolist(),
                        "lidar_position_in_cam02_m": np.round(T[:3, 3], 3).tolist(), "points_in_image": int(len(uv))})
        print(f"t={vt:8.2f}s  {len(uv):6d} LiDAR points in view  ->  {os.path.basename(out_img)}")
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(os.path.join(OUT, "lidar_on_cam02_montage.jpg"),
                np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)]))
    json.dump({"camera": "cam02", "by": "Baodian", "reference_frame": "vehicle LiDAR frame ('lidar'), LiDAR at origin",
               "calibration_file": os.path.basename(calib_path), "antenna_rel_base_footprint_m": list(ant),
               "T_base_footprint_from_lidar": T_bl.tolist(),
               "note": "cam02 is fixed and the car moves, so cam02<-LiDAR changes per frame; "
                       "each entry maps LiDAR-frame points into cam02 camera coordinates at that time",
               "frames": results}, open(os.path.join(OUT, "cam02_from_lidar.json"), "w"), indent=1)
    print(f"\nwrote {OUT}/lidar_on_cam02_montage.jpg and cam02_from_lidar.json")

if __name__ == "__main__":
    main()
