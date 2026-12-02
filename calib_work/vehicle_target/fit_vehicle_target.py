#!/usr/bin/env python3
"""
Fit each roadside camera's lens (intrinsics) and pose (extrinsics), using the Mustang as a moving target.

Run from ~/calib_work/vehicle_target (in ~/calib_env):
    python3 fit_vehicle_target.py

Inputs (all in this folder):
    clicks_1019.csv      wheel clicks from click_wheels.py (pixels in the 1920x1080 camera square)
    ground_points.csv    picker export with ground reference points (pixels in the 3840x2160 stills)
    grid_map.json        video start time and grid layout
    track_1019_full.npz  GPS track cache; made from the Oct 19 bag on the first run (SSD must be mounted then)

Model (same as Baodian's vehicle_target_sim.py, extended for real data):
    per camera: f, cx, cy, k1, k2 (lens) + rotation, translation (pose)
    shared:     dt = clock offset (GPS time = video time + dt), and the GPS antenna offset on the car
All 4 cameras are fitted together because they share one video clock and one car.

World frame: east (m), north (m), up (m) from the project origin (lat 33.94754, lon -83.37636);
up = 0 at road level at the origin. Road height comes from the GPS altitude, not a flat-ground guess.

Outputs:
    calib_1019.json             intrinsics + extrinsics per camera (also scaled to the 3840x2160 native size)
    calib_1019_residuals.csv    every click and ground point with its error, for checking
    printed report              errors per camera in pixels and meters, plus clicks that look wrong
"""
import csv, json, math, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
import cv2
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
BAG = Path("/media/ugrad/Extreme SSD/all_20261019_145927")
TRACK_CACHE = HERE / "track_1019_full.npz"
CLICKS = HERE / "clicks_1019.csv"
GROUND = HERE / "ground_points.csv"
GRID = HERE / "grid_map.json"
OUT_JSON = HERE / "calib_1019.json"
OUT_RES = HERE / "calib_1019_residuals.csv"

LAT0, LON0 = 33.94754, -83.37636
KX, KY = 111320 * math.cos(math.radians(LAT0)), 110574.0
UTC_OFFSET_H = -4          # Eastern Daylight Time on Oct 19
W, H = 1920, 1080          # one camera square in the video grid
CAMS = ["cam01", "cam02", "cam03", "cam04"]

# Wheel contact points relative to base_footprint (rear axle center on the ground); x forward, y left.
# Ford Mustang Mach-E published specs; replace with tape-measured values when available.
WHEELBASE, TRACK_F, TRACK_R = 2.984, 1.613, 1.610
WHEELS = {"FL": (WHEELBASE, TRACK_F / 2), "FR": (WHEELBASE, -TRACK_F / 2),
          "RL": (0.0, TRACK_R / 2), "RR": (0.0, -TRACK_R / 2)}
ANTENNA_HEIGHT = 1.8       # assumed GPS antenna height above the road (m); only shifts the up=0 level
WAYBACK_SHIFT_EN = (0.23, -0.65)   # added to points ending in W (Wayback sits 0.65 m N, 0.23 m W of current)
MIN_SPEED = 1.0            # m/s; below this, heading is held from the last moving moment
OUTLIER_PX = 8.0           # clicks with larger error are listed for checking

# ---------------------------------------------------------------- data loading
def to_en(lat, lon):
    return (np.asarray(lon) - LON0) * KX, (np.asarray(lat) - LAT0) * KY

def load_track():
    if TRACK_CACHE.exists():
        d = np.load(TRACK_CACHE)
        return d["t"], d["E"], d["N"], d["alt"]
    if not BAG.exists():
        sys.exit(f"No track cache and bag not found at {BAG}. Plug in the SSD (read-only) and rerun.")
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.ROS2_HUMBLE)
    rows = []
    with Reader(BAG) as r:
        conns = [c for c in r.connections if c.topic == "/oxts/fix_raw"]
        if not conns:   # an empty list would make messages() read the whole bag
            sys.exit("No /oxts/fix_raw in bag")
        for conn, _, raw in r.messages(connections=conns):
            m = ts.deserialize_cdr(raw, conn.msgtype)
            if m.status.status < 0:
                continue
            rows.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.latitude, m.longitude, m.altitude))
    a = np.array(rows)
    a = a[np.argsort(a[:, 0])]
    E, N = to_en(a[:, 1], a[:, 2])
    np.savez(TRACK_CACHE, t=a[:, 0], E=E, N=N, alt=a[:, 3])
    print(f"Read {len(a)} GPS fixes from the bag; cached in {TRACK_CACHE.name}")
    return a[:, 0], E, N, a[:, 3]

class Track:
    """Car pose vs. time: position, heading, road height."""
    def __init__(self, t, E, N, alt):
        self.t, self.E, self.N = t, E, N
        k = max(1, int(round(0.5 / np.median(np.diff(t)))))
        ker = np.ones(k) / k
        pad = lambda x: np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
        sE, sN = np.convolve(pad(E), ker, "valid"), np.convolve(pad(N), ker, "valid")
        vE, vN = np.gradient(sE, t), np.gradient(sN, t)
        self.speed = np.hypot(vE, vN)
        moving = self.speed > MIN_SPEED
        if not moving.any():
            sys.exit("Car never moves faster than MIN_SPEED in this track")
        idx = np.where(moving, np.arange(len(t)), -1)
        np.maximum.accumulate(idx, out=idx)
        idx[idx < 0] = np.argmax(moving)
        self.heading = np.unwrap(np.arctan2(vN, vE)[idx])
        # road surface: plane fitted to (antenna altitude - antenna height) near the intersection
        z = alt - ANTENNA_HEIGHT
        near = np.hypot(E, N) < 80
        A = np.c_[E[near], N[near], np.ones(near.sum())]
        self.plane, *_ = np.linalg.lstsq(A, z[near], rcond=None)
        self.z0 = self.plane[2]
        self.plane_rms = float(np.sqrt(np.mean((A @ self.plane - z[near]) ** 2)))
        self.z = z - self.z0          # road height under the antenna, 0 at the origin

    def ground_z(self, E, N):
        return self.plane[0] * np.asarray(E) + self.plane[1] * np.asarray(N)

    def wheels(self, t_gps, labels, ant):
        """World points of the given wheels at GPS times t_gps. ant = antenna offset (forward, left) from base_footprint."""
        x = np.interp(t_gps, self.t, self.E); y = np.interp(t_gps, self.t, self.N)
        h = np.interp(t_gps, self.t, self.heading); z = np.interp(t_gps, self.t, self.z)
        c, s = np.cos(h), np.sin(h)
        bx = x - (c * ant[0] - s * ant[1]); by = y - (s * ant[0] + c * ant[1])
        wx = np.array([WHEELS[l][0] for l in labels]); wy = np.array([WHEELS[l][1] for l in labels])
        X = bx + c * wx - s * wy; Y = by + s * wx + c * wy
        Z = z + self.plane[0] * (X - x) + self.plane[1] * (Y - y)   # follow the road slope from the antenna
        return np.c_[X, Y, Z]

def load_clicks():
    rows = [r for r in csv.DictReader(open(CLICKS)) if r["label"] in WHEELS]
    if not rows:
        sys.exit("No wheel clicks in clicks_1019.csv yet")
    return dict(file=np.array([r["file"] for r in rows]), cam=np.array([r["camera"] for r in rows]),
                label=np.array([r["label"] for r in rows]),
                t_video=np.array([float(r["video_t"]) for r in rows]),   # seconds from video start
                uv=np.array([[float(r["u"]), float(r["v"])] for r in rows]))

def load_ground(track, scale):
    """Picker export: last img row per (id, cam) and last map row per id. Skips test points (ending in T)."""
    img, mp = {}, {}
    for r in csv.DictReader(open(GROUND)):
        pid = r["id"].strip()
        if pid.endswith("T"):
            continue
        if r["kind"] == "img" and r["cam"]:
            img[(pid, r["cam"])] = (float(r["u"]) * scale, float(r["v"]) * scale)
        elif r["kind"] == "map" and r["lat"]:
            mp[pid] = (float(r["lat"]), float(r["lon"]))
    out = []
    for (pid, cam), uv in img.items():
        if pid not in mp:
            continue
        e, n = to_en(*mp[pid])
        if pid.endswith("W"):
            e, n = e + WAYBACK_SHIFT_EN[0], n + WAYBACK_SHIFT_EN[1]
        out.append((pid, cam, uv[0], uv[1], float(e), float(n), float(track.ground_z(e, n))))
    return out

# ---------------------------------------------------------------- camera model
NCAM = 11    # f, cx, cy, k1, k2, rvec(3), tvec(3)
CAM_LO = np.r_[300, 0.25 * W, 0.25 * H, -1.0, -1.0, [-np.inf] * 6]
CAM_HI = np.r_[5000, 0.75 * W, 0.75 * H, 1.0, 1.0, [np.inf] * 6]

def clip_cam(x):
    return np.clip(x, CAM_LO + 1e-6 * (CAM_LO > -np.inf), CAM_HI - 1e-6 * (CAM_HI < np.inf))

def K_of(f, cx, cy):
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])

def project(P, p):
    uv, _ = cv2.projectPoints(np.ascontiguousarray(P, float).reshape(-1, 1, 3), p[5:8], p[8:11],
                              K_of(*p[:3]), np.array([p[3], p[4], 0, 0, 0.0]))
    return uv.reshape(-1, 2)

def backproject_to_z(uv, p, z):
    """Pixel -> ray -> intersect the horizontal plane at height z. Returns world XY."""
    und = cv2.undistortPoints(np.ascontiguousarray(uv, float).reshape(-1, 1, 2), K_of(*p[:3]),
                              np.array([p[3], p[4], 0, 0, 0.0])).reshape(-1, 2)
    R = cv2.Rodrigues(p[5:8])[0]; C = -R.T @ p[8:11]
    rays = (R.T @ np.c_[und, np.ones(len(und))].T).T
    s = (np.asarray(z) - C[2]) / rays[:, 2]
    return C[:2] + s[:, None] * rays[:, :2]

# ---------------------------------------------------------------- fitting
def fit_one_camera(P, uv, iters=300):
    """Robust lens + pose fit for one camera from 3D points P and pixels uv (no clock offset)."""
    best = None
    for f0 in (700, 1000, 1400):
        ok, rv, tv, inl = cv2.solvePnPRansac(P, uv, K_of(f0, W / 2, H / 2), None, reprojectionError=40,
                                             iterationsCount=200, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            continue
        x0 = np.r_[f0, W / 2, H / 2, 0, 0, rv.ravel(), tv.ravel()]
        r = lambda x: np.r_[(project(P, x) - uv).ravel(),
                            (x[1] - W / 2) / 150, (x[2] - H / 2) / 150, x[3], x[4] / 0.5]
        try:
            sol = least_squares(r, clip_cam(x0), loss="soft_l1", f_scale=5.0, x_scale="jac", max_nfev=iters,
                                bounds=(CAM_LO, CAM_HI))
        except Exception:
            continue
        R = cv2.Rodrigues(sol.x[5:8])[0]; C = -R.T @ sol.x[8:11]
        if C[2] < 1 or np.median(((R @ P.T).T + sol.x[8:11])[:, 2]) < 0:
            continue   # camera below the road, or the points behind it: not a real solution
        err = np.median(np.linalg.norm(project(P, sol.x) - uv, axis=1))
        if np.isfinite(err) and (best is None or err < best[0]):
            best = (err, sol.x)
    return best

def initial_guess(track, clicks, ground, sel, dts=None, max_clicks=80):
    """Scan the clock offset: at each candidate, fit every camera on its own and add up the errors.
    The antenna offset is taken as 0 here; the joint fit solves it afterwards."""
    rng = np.random.default_rng(0)
    data = {}
    for cam in CAMS:
        ii = np.flatnonzero(sel & (clicks["cam"] == cam))
        if len(ii) > max_clicks:
            ii = np.sort(rng.choice(ii, max_clicks, replace=False))
        g = [x for x in ground if x[1] == cam]
        data[cam] = (ii, np.array([[x[4], x[5], x[6]] for x in g]).reshape(-1, 3),
                     np.array([[x[2], x[3]] for x in g]).reshape(-1, 2))
    scores = []
    def score_at(dt):
        total, cams = 0.0, {}
        for cam in CAMS:
            ii, gP, guv = data[cam]
            P = np.r_[track.wheels(clicks["t_video"][ii] + dt, clicks["label"][ii], (0, 0)), gP]
            uv = np.r_[clicks["uv"][ii], guv]
            res = fit_one_camera(P, uv, iters=150) if len(P) >= 6 else None
            cams[cam] = res
            total += res[0] if res else 50.0
        scores.append((total, float(dt), cams))
    for dt in (np.arange(-6, 6.01, 0.5) if dts is None else dts):        # coarse
        score_at(dt)
    if dts is None:
        c = min(scores, key=lambda s: s[0])[1]
        for dt in (c - 0.25, c + 0.25):                                   # fine, around the best
            score_at(dt)
    scores.sort(key=lambda s: s[1])
    best = min(scores, key=lambda s: s[0])
    return best, scores

def pack(cams, dt, ant):
    return np.r_[np.concatenate([cams[c] for c in CAMS]), dt, ant]

def unpack(x):
    k = len(CAMS) * NCAM
    return {c: x[i * NCAM:(i + 1) * NCAM] for i, c in enumerate(CAMS)}, x[k], x[k + 1:k + 3]

def fit(track, clicks, ground, sel, init_cams, init_dt, init_ant=(0.0, 0.0), max_nfev=2000):
    k2_free = {c: (sel & (clicks["cam"] == c)).sum() >= 20 for c in CAMS}
    g_by_cam = {c: [x for x in ground if x[1] == c] for c in CAMS}

    def resid(x):
        cams, dt, ant = unpack(x)
        r = []
        for c in CAMS:
            p = cams[c].copy()
            if not k2_free[c]:
                p[4] = 0.0
            m = sel & (clicks["cam"] == c)
            if m.any():
                P = track.wheels(clicks["t_video"][m] + dt, clicks["label"][m], ant)
                r.append((project(P, p) - clicks["uv"][m]).ravel())
            g = g_by_cam[c]
            if g:
                r.append((project(np.array([[q[4], q[5], q[6]] for q in g]), p)
                          - np.array([[q[2], q[3]] for q in g])).ravel())
            # weak priors so a camera with little data cannot drift to nonsense
            r.append([(p[1] - W / 2) / 150, (p[2] - H / 2) / 150, p[3] / 1.0, p[4] / 0.5])
        r.append(ant / 2.0)
        return np.concatenate(r)

    x0 = pack({c: clip_cam(init_cams[c]) for c in CAMS}, init_dt, np.clip(np.asarray(init_ant, float), -4.9, 4.9))
    lo = np.r_[np.tile(CAM_LO, len(CAMS)), -15.0, -5.0, -5.0]
    hi = np.r_[np.tile(CAM_HI, len(CAMS)), 15.0, 5.0, 5.0]
    sol = least_squares(resid, x0, loss="huber", f_scale=3.0, x_scale="jac", max_nfev=max_nfev, bounds=(lo, hi))
    cams, dt, ant = unpack(sol.x)
    for c in CAMS:
        if not k2_free[c]:
            cams[c][4] = 0.0
    return cams, dt, ant, k2_free, sol.cost

def click_errors(track, clicks, cams, dt, ant, m):
    """Pixel error and ground (meters) error for the selected clicks."""
    px = np.full(m.sum(), np.nan); meters = np.full(m.sum(), np.nan); pred = np.zeros((m.sum(), 2))
    idx = np.flatnonzero(m)
    for c in CAMS:
        mc = clicks["cam"][idx] == c
        if not mc.any():
            continue
        ii = idx[mc]
        P = track.wheels(clicks["t_video"][ii] + dt, clicks["label"][ii], ant)
        uvp = project(P, cams[c]); pred[mc] = uvp
        px[mc] = np.linalg.norm(uvp - clicks["uv"][ii], axis=1)
        meters[mc] = np.linalg.norm(backproject_to_z(clicks["uv"][ii], cams[c], P[:, 2]) - P[:, :2], axis=1)
    return px, meters, pred

def camera_summary(p):
    R = cv2.Rodrigues(p[5:8])[0]; C = -R.T @ p[8:11]
    fwd = R.T @ np.array([0, 0, 1.0])
    yaw = math.degrees(math.atan2(fwd[1], fwd[0]))        # 0 = east, 90 = north
    tilt = math.degrees(math.asin(-fwd[2]))               # degrees below horizontal
    hfov = math.degrees(2 * math.atan(W / 2 / p[0]))
    return C, yaw, tilt, hfov

# ---------------------------------------------------------------- main
def main():
    gm = json.load(open(GRID))
    start_local = datetime.strptime(gm["video_start_eastern"], "%Y-%m-%d %H:%M:%S")
    video_start_unix = (start_local - timedelta(hours=UTC_OFFSET_H)).replace(tzinfo=timezone.utc).timestamp()
    if not GROUND.exists():
        sys.exit(f"{GROUND.name} not found. Copy the picker export there (see instructions).")

    t_gps, E, N, alt = load_track()
    # all times are seconds from the video start; GPS time = video time + clock offset
    track = Track(t_gps - video_start_unix, E, N, alt)
    clicks = load_clicks()
    ground = load_ground(track, gm["still_to_grid_scale"])
    n = len(clicks["uv"])

    print(f"Road surface plane fit RMS {track.plane_rms:.2f} m, slope {math.hypot(*track.plane[:2]) * 100:.1f}% "
          f"(antenna height assumed {ANTENNA_HEIGHT} m)")
    for c in CAMS:
        print(f"  {c}: {(clicks['cam'] == c).sum():4d} wheel clicks on "
              f"{len(set(clicks['file'][clicks['cam'] == c]))} frames, {sum(g[1] == c for g in ground)} ground points")
    if track.plane_rms > 0.3:
        print("  NOTE: the road is not well described by one plane; ground-point heights are approximate.")

    # 1) starting point: scan the clock offset with each camera fitted on its own
    all_sel = np.ones(n, bool)
    print("\nScanning clock offset (about 1-2 min)...")
    (score, dt0, _), scores = initial_guess(track, clicks, ground, all_sel)
    print("  offset s : summed median px   " + "  ".join(f"{d:+.2f}:{v:.0f}" for v, d, _ in scores))
    missing = [c for c in CAMS if all(sc[2][c] is None for sc in scores)]
    if missing:
        print(f"Not enough points to fit {missing} yet; those cameras are skipped.")
    for c in missing:
        CAMS.remove(c)
    sel = np.isin(clicks["cam"], CAMS)

    def cams_near(dt):
        # per-camera starting values from the scan step closest to dt that has a solution for that camera
        out = {}
        for c in CAMS:
            cand = [sc for sc in scores if sc[2][c] is not None]
            out[c] = min(cand, key=lambda sc: abs(sc[1] - dt))[2][c][1]
        return out

    # 2) joint fit from several starts (clock offset and antenna offset trade off; keep the best)
    print(f"Best scan offset {dt0:+.2f} s. Joint fit from 9 starting points...")
    runs = []
    for ddt in (-0.5, 0.0, 0.5):
        for a_fwd in (-1.0, 0.0, 1.0):
            r = fit(track, clicks, ground, sel, cams_near(dt0 + ddt), dt0 + ddt, (a_fwd, 0.0), max_nfev=600)
            runs.append(r)
            print(f"  start {dt0 + ddt:+.2f} s, antenna {a_fwd:+.0f} m -> offset {r[1]:+.3f} s, "
                  f"antenna {r[2][0]:+.2f}/{r[2][1]:+.2f} m, cost {r[4]:.0f}")
    best = min(runs, key=lambda r: r[4])
    cams, dt, ant, k2_free, _ = fit(track, clicks, ground, sel, *best[:3])

    # 3) held-out check: refit without 20% of frames, measure error on them
    rng = np.random.default_rng(0)
    files = np.unique(clicks["file"][sel])
    test_files = set(rng.choice(files, max(1, len(files) // 5), replace=False))
    test = sel & np.array([f in test_files for f in clicks["file"]])
    cams_h, dt_h, ant_h, _, _ = fit(track, clicks, ground, sel & ~test, cams, dt, ant)
    px_h, m_h, _ = click_errors(track, clicks, cams_h, dt_h, ant_h, test)

    px, meters, pred = click_errors(track, clicks, cams, dt, ant, sel)
    idx = np.flatnonzero(sel)

    # ---- report
    print(f"\nClock offset: GPS time = video time {dt:+.3f} s")
    print(f"GPS antenna offset from rear axle center: {ant[0]:+.2f} m forward, {ant[1]:+.2f} m left")
    print(f"\n{'camera':7s} {'f(px)':>7s} {'cx':>6s} {'cy':>6s} {'k1':>6s} {'k2':>6s} {'HFOV':>5s} "
          f"{'height':>6s} {'yaw':>5s} {'tilt':>5s} | {'wheel px':>8s} {'wheel m':>7s} {'95% m':>6s} "
          f"{'held-out m':>10s} {'ground m':>8s}")
    report = {}
    for c in CAMS:
        p = cams[c]; C, yaw, tilt, hfov = camera_summary(p)
        mc = clicks["cam"][idx] == c
        mh = clicks["cam"][np.flatnonzero(test)] == c
        g = [q for q in ground if q[1] == c]
        g_err = np.linalg.norm(backproject_to_z(np.array([[q[2], q[3]] for q in g]), p,
                                                np.array([q[6] for q in g])) - np.array([[q[4], q[5]] for q in g]),
                               axis=1) if g else np.array([np.nan])
        held = np.nanmean(m_h[mh]) if mh.any() else np.nan
        print(f"{c:7s} {p[0]:7.1f} {p[1]:6.1f} {p[2]:6.1f} {p[3]:6.3f} {p[4]:6.3f} {hfov:4.0f}° "
              f"{C[2]:5.2f}m {yaw:4.0f}° {tilt:4.0f}° | {np.nanmedian(px[mc]):8.1f} {np.nanmedian(meters[mc]):6.2f}m "
              f"{np.nanpercentile(meters[mc], 95):5.2f}m {held:9.2f}m {np.nanmedian(g_err):7.2f}m")
        report[c] = dict(
            image_size_grid=[W, H], image_size_native=[2 * W, 2 * H],
            K_grid=K_of(*p[:3]).tolist(), K_native=(K_of(*p[:3]) * np.array([[2], [2], [1]])).tolist(),
            dist_k1_k2_p1_p2_k3=[float(p[3]), float(p[4]), 0.0, 0.0, 0.0], k2_fitted=bool(k2_free[c]),
            rvec_world_to_cam=p[5:8].tolist(), tvec_world_to_cam=p[8:11].tolist(),
            R_world_to_cam=cv2.Rodrigues(p[5:8])[0].tolist(),
            camera_position_ENU_m=C.tolist(), yaw_deg_from_east=yaw, tilt_deg_down=tilt, hfov_deg=hfov,
            n_wheel_clicks=int(mc.sum()), n_ground_points=len(g),
            wheel_err_median_px=float(np.nanmedian(px[mc])), wheel_err_median_m=float(np.nanmedian(meters[mc])),
            wheel_err_95_m=float(np.nanpercentile(meters[mc], 95)), heldout_err_mean_m=float(held),
            ground_err_median_m=float(np.nanmedian(g_err)))
    print("Columns: wheel px/m = median error of all wheel clicks; held-out = clicks left out of one fit; "
          "ground = picker points.\nTarget from Tianle: under 0.5 m.")

    # clicks that look wrong, with a label swap suggestion if one fits much better
    bad = np.flatnonzero(px > OUTLIER_PX)
    if len(bad):
        print(f"\n{len(bad)} clicks with error over {OUTLIER_PX:.0f} px (check these; worst first):")
        for j in bad[np.argsort(-px[bad])][:25]:
            i = idx[j]; c = clicks["cam"][i]
            alt = {}
            for lab in WHEELS:
                if lab != clicks["label"][i]:
                    P = track.wheels(clicks["t_video"][i:i + 1] + dt, [lab], ant)
                    alt[lab] = float(np.linalg.norm(project(P, cams[c])[0] - clicks["uv"][i]))
            best_lab = min(alt, key=alt.get)
            hint = f"  -> fits as {best_lab} ({alt[best_lab]:.1f} px)" if alt[best_lab] < px[j] / 3 else ""
            print(f"  {clicks['file'][i]}  {clicks['label'][i]}  {px[j]:.1f} px{hint}")

    with open(OUT_RES, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "camera", "label", "u_click", "v_click", "u_pred", "v_pred", "err_px", "err_m"])
        for j, i in enumerate(idx):
            w.writerow([clicks["file"][i], clicks["cam"][i],
                        clicks["label"][i], *np.round(clicks["uv"][i], 1), *np.round(pred[j], 1),
                        round(float(px[j]), 2), round(float(meters[j]), 3)])
    out = dict(
        created=datetime.now().isoformat(timespec="seconds"),
        world_frame=f"ENU meters from lat {LAT0}, lon {LON0}; up=0 at road level at origin "
                    f"(GPS altitude minus assumed {ANTENNA_HEIGHT} m antenna height, minus {track.z0:.2f} m)",
        pixel_convention="K_grid for the 1920x1080 square in the 2x2 video; K_native for the 3840x2160 camera image",
        distortion_model="OpenCV radial k1, k2",
        clock_offset_s=float(dt), clock_note="GPS time = video time + clock_offset_s",
        antenna_offset_m={"forward": float(ant[0]), "left": float(ant[1])},
        car_model="Ford Mustang Mach-E (published wheelbase/track)",
        cameras=report)
    json.dump(out, open(OUT_JSON, "w"), indent=1)
    print(f"\nSaved {OUT_JSON.name} and {OUT_RES.name}")

if __name__ == "__main__":
    main()
