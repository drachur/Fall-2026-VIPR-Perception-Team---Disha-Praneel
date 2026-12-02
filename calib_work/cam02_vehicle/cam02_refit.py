#!/usr/bin/env python3
"""
cam02 refit (Baodian): one camera, car wheels + re-picked ground points together.

Part A  Rebuild the joint fit's cam02 wheel errors from its saved camera (sanity check that
        the car geometry here matches; should give ~3 px median like the joint fit).
Part B  Error pattern of my re-picked ground points under the car-only camera:
        is it one constant shift (map vs GPS frame) or does it grow away from the car path?
Part C  Refit cam02 (focal, center, k1, k2, pose) using wheels AND ground points.
        Clock offset and GPS antenna offset stay fixed from the joint fit.
        Checks: wheels on held-out frames (20%), ground points leave-one-out.
Outputs in ~/calib_work/cam02_vehicle/: cam02_calib_baodian.json, cam02_refit.jpg
Read-only for vehicle_target/.
"""
import csv, glob, json, math, os, sys, itertools
from datetime import datetime, timezone, timedelta
import cv2, numpy as np
from scipy.optimize import least_squares

HOME = os.path.expanduser("~/calib_work")
VT = os.path.join(HOME, "vehicle_target"); OUT = os.path.join(HOME, "cam02_vehicle")
LAT0, LON0, ANT_H = 33.94754, -83.37636, 1.8
WHEELS = {"FL": (2.984, 0.807), "FR": (2.984, -0.807), "RL": (0.0, 0.805), "RR": (0.0, -0.805)}
rng = np.random.default_rng(1)
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
PTS = ARGS[0] if ARGS else "cam02_points_oct19.csv"   # optional: other ground-point file
TAG = "" if not ARGS else "_" + os.path.splitext(os.path.basename(PTS))[0].replace("cam02_points_", "")

def enu(lat, lon):
    return ((lon - LON0) * 111320 * math.cos(math.radians(LAT0)), (lat - LAT0) * 110574)

# ---------- load ----------
d = json.load(open(os.path.join(VT, "calib_1019.json")))
cam = (d.get("cameras") or d)["cam02"]
K0 = np.array(cam["K_grid"], float); D0 = np.array(cam["dist_k1_k2_p1_p2_k3"], float)
rv0 = np.array(cam["rvec_world_to_cam"], float); tv0 = np.array(cam["tvec_world_to_cam"], float)
clock = float(d["clock_offset_s"])                      # GPS time = video time + clock
ant = d.get("antenna_offset_m")
if isinstance(ant, dict):
    vals = [float(v) for v in ant.values() if isinstance(v, (int, float))][:2]
else:
    vals = [float(v) for v in ant][:2]
gm = json.load(open(os.path.join(VT, "grid_map.json")))
vstart = datetime.strptime(gm["video_start_eastern"], "%Y-%m-%d %H:%M:%S").replace(
    tzinfo=timezone(timedelta(hours=-4))).timestamp()

z = np.load(os.path.join(VT, "track_1019_full.npz"))
T, E, N, ALT = z["t"], z["E"], z["N"], z["alt"] - ANT_H
m = np.hypot(E, N) < 60
A_ = np.r_[np.c_[E[m], N[m], np.ones(m.sum())], [[30, 0, 0], [0, 30, 0]]]   # small ridge keeps slope sane
pa, pb, _ = np.linalg.lstsq(A_, np.r_[ALT[m], 0, 0], rcond=None)[0]
road = lambda e, n: pa * e + pb * n
# heading from track, held through slow parts
dt = np.gradient(T); k = max(1, int(round(0.5 / np.median(dt))))
ker = np.ones(k) / k
vE = np.convolve(np.pad(np.gradient(E) / dt, k, mode="edge"), ker, "same")[k:-k]
vN = np.convolve(np.pad(np.gradient(N) / dt, k, mode="edge"), ker, "same")[k:-k]
spd = np.hypot(vE, vN); hd = np.unwrap(np.arctan2(vN, vE)); ok = spd > 0.5
HD = np.interp(T, T[ok], hd[ok])

clicks = [r for r in csv.DictReader(open(os.path.join(VT, "clicks_1019.csv"))) if r["camera"] == "cam02"]
uv_w = np.array([[float(r["u"]), float(r["v"])] for r in clicks])
tq = np.array([vstart + float(r["video_t"]) + clock for r in clicks])
lab = [r["label"] for r in clicks]; files = [r["file"] for r in clicks]

def wheel_world(off):
    e = np.interp(tq, T, E); n = np.interp(tq, T, N); h = np.interp(tq, T, HD)
    c, s = np.cos(h), np.sin(h)
    be = e - (off[0] * c - off[1] * s); bn = n - (off[0] * s + off[1] * c)      # antenna -> base
    wx = np.array([WHEELS[l][0] for l in lab]); wy = np.array([WHEELS[l][1] for l in lab])
    we = be + wx * c - wy * s; wn = bn + wx * s + wy * c
    return np.c_[we, wn, road(we, wn)]

def proj(P, x):
    K = np.array([[x[0], 0, x[1]], [0, x[0], x[2]], [0, 0, 1]])
    return cv2.projectPoints(P.reshape(-1, 1, 3), x[5:8], x[8:11], K, np.r_[x[3], x[4], 0, 0, 0])[0].reshape(-1, 2)

def ground_hit(uv, x):
    K = np.array([[x[0], 0, x[1]], [0, x[0], x[2]], [0, 0, 1]])
    und = cv2.undistortPoints(uv.reshape(-1, 1, 2), K, np.r_[x[3], x[4], 0, 0, 0]).reshape(-1, 2)
    R = cv2.Rodrigues(x[5:8])[0]; C = -R.T @ x[8:11]
    rays = (R.T @ np.c_[und, np.ones(len(und))].T).T
    nrm = np.array([pa, pb, -1.0]); s = -(C @ nrm) / (rays @ nrm)
    return (C + s[:, None] * rays)[:, :2]

x0 = np.r_[K0[0, 0], K0[0, 2], K0[1, 2], D0[0], D0[1], rv0, tv0]

# ---------- Part A ----------
best = None
for a, b in [(vals[0], vals[1]), (vals[1], vals[0])]:
    for sa, sb in itertools.product([1, -1], [1, -1]):
        off = (sa * a, sb * b)
        e = np.median(np.linalg.norm(proj(wheel_world(off), x0) - uv_w, axis=1))
        if best is None or e < best[0]:
            best = (e, off)
OFF = best[1]; Pw = wheel_world(OFF)
print(f"A) rebuilt joint-fit cam02 wheel error: median {best[0]:.1f} px (joint fit said ~3 px)")
print(f"   antenna offset used: forward {OFF[0]:+.2f} m, left {OFF[1]:+.2f} m;  clock {clock:+.3f} s")
LA_RES = os.path.join(HOME, "lever_arm", "lever_arm_result.json")
if os.path.exists(LA_RES) and "--joint-antenna" not in sys.argv:
    la = json.load(open(LA_RES))["antenna_rel_base_footprint_m"]
    OFF_M = (float(la["forward"]), float(la["left"]))
    e_m = np.median(np.linalg.norm(proj(wheel_world(OFF_M), x0) - uv_w, axis=1))
    print(f"   measured antenna (lever_arm.py): forward {OFF_M[0]:+.2f} m, left {OFF_M[1]:+.2f} m -> {e_m:.1f} px; using this")
    OFF = OFF_M; Pw = wheel_world(OFF)
if best[0] > 8:
    print("   WARNING: does not match the joint fit; results below are not trustworthy. Send a photo.")

# ---------- ground points ----------
g = list(csv.DictReader(open(os.path.join(OUT, PTS))))
print(f"ground points file: {PTS}")
gid = [r["id"] for r in g]
uv_g = np.array([[float(r["u_grid"]), float(r["v_grid"])] for r in g])
en = np.array([enu(float(r["lat"]), float(r["lon"])) for r in g])
Pg = np.c_[en, road(en[:, 0], en[:, 1])]

# ---------- Part B ----------
hit = ground_hit(uv_g, x0); vec = en - hit                   # map position minus where my click lands
mean = vec.mean(0); resid = np.linalg.norm(vec - mean, axis=1)
print(f"\nB) car-only camera vs my ground points ({len(g)} pts): median {np.median(np.linalg.norm(vec, axis=1)):.2f} m")
print(f"   average shift map-minus-click: East {mean[0]:+.2f} m, North {mean[1]:+.2f} m ({np.linalg.norm(mean):.2f} m)")
print(f"   after removing that one shift: median {np.median(resid):.2f} m")
wheel_path = Pw[:, :2]
for i, p in enumerate(gid):
    dpath = np.min(np.linalg.norm(wheel_path - en[i], axis=1))
    print(f"   {p:4s} err {np.linalg.norm(vec[i]):5.2f} m   distance from car path {dpath:5.1f} m")

# ---------- Part C ----------
def fit(wmask, gmask, w_g=3.0):
    def res(x):
        r1 = (proj(Pw[wmask], x) - uv_w[wmask]).ravel()
        r2 = (proj(Pg[gmask], x) - uv_g[gmask]).ravel() * w_g
        return np.r_[r1, r2]
    lb = [300, 600, 300, -1.5, -1.5] + [-np.inf] * 6; ub = [4000, 1320, 780, 1.5, 1.5] + [np.inf] * 6
    return least_squares(res, x0, loss="huber", f_scale=3.0, x_scale="jac", bounds=(lb, ub)).x

ufiles = sorted(set(files)); held = set(rng.choice(ufiles, max(1, len(ufiles) // 5), replace=False))
wtest = np.array([f in held for f in files]); allg = np.ones(len(g), bool)
xc = fit(~wtest, allg)
werr_te = np.linalg.norm(ground_hit(uv_w[wtest], xc) - Pw[wtest, :2], axis=1)
werr0_te = np.linalg.norm(ground_hit(uv_w[wtest], x0) - Pw[wtest, :2], axis=1)
loo = []
for i in range(len(g)):
    gm_ = allg.copy(); gm_[i] = False
    xi = fit(np.ones(len(Pw), bool), gm_)
    loo.append(np.linalg.norm(ground_hit(uv_g[i:i + 1], xi)[0] - en[i]))
loo = np.array(loo)
xf = fit(np.ones(len(Pw), bool), allg)
gerr_f = np.linalg.norm(ground_hit(uv_g, xf) - en, axis=1)
werr_f = np.linalg.norm(ground_hit(uv_w, xf) - Pw[:, :2], axis=1)
R = cv2.Rodrigues(xf[5:8])[0]; Cf = -R.T @ xf[8:11]
print(f"\nC) cam02 refit with wheels + ground points")
print(f"   wheels, held-out frames : car-only {np.median(werr0_te):.2f} m  ->  refit {np.median(werr_te):.2f} m")
print(f"   ground, leave-one-out   : car-only {np.median(np.linalg.norm(vec, axis=1)):.2f} m  ->  refit {np.median(loo):.2f} m")
print(f"   final fit: wheels median {np.median(werr_f):.2f} m, ground median {np.median(gerr_f):.2f} m")
print(f"   focal {xf[0]:.0f} px (car-only {x0[0]:.0f}), k1 {xf[3]:.3f}, k2 {xf[4]:.3f}, "
      f"camera at E {Cf[0]:.2f} N {Cf[1]:.2f}, {Cf[2]:.2f} m above road")
for i, p in enumerate(gid):
    print(f"   {p:4s} leave-one-out {loo[i]:5.2f} m")

os.makedirs(OUT, exist_ok=True)
Kf = [[xf[0], 0, xf[1]], [0, xf[0], xf[2]], [0, 0, 1]]
json.dump({"camera": "cam02", "by": "Baodian", "method": "joint-fit wheels (Oct 19) + re-picked ground points on Oct 19 video",
           "K_grid": Kf, "K_native": (np.array(Kf) * [[2], [2], [1]]).tolist(),
           "dist_k1_k2_p1_p2_k3": [xf[3], xf[4], 0, 0, 0], "rvec_world_to_cam": xf[5:8].tolist(),
           "tvec_world_to_cam": xf[8:11].tolist(), "camera_position_ENU_m": Cf.tolist(),
           "world_frame": d.get("world_frame"), "clock_offset_s": clock, "antenna_offset_fwd_left_m": list(OFF),
           "errors_m": {"wheels_heldout_median": float(np.median(werr_te)), "ground_loo_median": float(np.median(loo)),
                        "wheels_fit_median": float(np.median(werr_f)), "ground_fit_median": float(np.median(gerr_f))},
           "n_wheel_clicks": int(len(Pw)), "n_ground_points": int(len(g))},
          open(os.path.join(OUT, f"cam02_calib_baodian{TAG}.json"), "w"), indent=1)

img = cv2.imread(sorted(glob.glob(os.path.join(VT, "car_frames", "cam02", "*.jpg")))[0])
pg = proj(Pg, xf)
for i, p in enumerate(gid):
    u, v = uv_g[i]; pu, pv = pg[i]
    cv2.line(img, (int(u), int(v)), (int(pu), int(pv)), (255, 255, 255), 1)
    cv2.drawMarker(img, (int(u), int(v)), (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
    cv2.circle(img, (int(pu), int(pv)), 9, (0, 0, 255), 2)
    cv2.putText(img, f"{p} {loo[i]:.2f}m", (int(u) + 10, int(v) - 10), 0, 0.7, (0, 255, 255), 2)
pw = proj(Pw, xf)
for (u, v), (pu, pv) in zip(uv_w, pw):
    cv2.circle(img, (int(u), int(v)), 3, (0, 255, 0), -1); cv2.circle(img, (int(pu), int(pv)), 6, (255, 0, 255), 1)
cv2.rectangle(img, (0, 0), (1920, 50), (0, 0, 0), -1)
cv2.putText(img, f"cam02 refit: ground LOO {np.median(loo):.2f} m, wheels held-out {np.median(werr_te):.2f} m "
            f"(green = clicks, red/pink = predicted)", (12, 35), 0, 0.8, (0, 255, 255), 2)
cv2.imwrite(os.path.join(OUT, f"cam02_refit{TAG}.jpg"), img)
print(f"\nwrote cam02_calib_baodian{TAG}.json and cam02_refit{TAG}.jpg")
