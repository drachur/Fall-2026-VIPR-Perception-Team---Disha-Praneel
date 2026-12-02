#!/usr/bin/env python3
"""
Vehicle-as-target roadside camera calibration: SIMULATION TEST.

Idea (from Tianle): the car's pose is known from RTK GPS, so points on the car
(roof LiDAR puck) have known 3D positions. Clicking them in roadside video
frames gives 3D->pixel matches at a height above the ground, which (together
with ground reference points) lets us solve lens (intrinsics K, D) and pose
(extrinsics R, t) of each roadside camera, plus a GPS<->video time offset.

This script makes a fake roadside camera with known parameters, fakes car passes
and clicks (with noise), runs the fit, and reports how close it gets.
No real data needed. Run:   python3 vehicle_target_sim.py
"""
import numpy as np, cv2
from scipy.optimize import least_squares

rng = np.random.default_rng(0)
W, H = 1920, 1080
LIDAR_ON_CAR = np.array([1.74, 0.0, 1.80])   # forward, left, up from base_footprint (m)

# ---------- fake "true" roadside camera ----------
def look_at(cam_pos, target):
    z = target - cam_pos; z /= np.linalg.norm(z)            # camera forward
    x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)    # camera right
    y = np.cross(z, x)                                      # camera down
    R = np.vstack([x, y, z])                                # world -> camera
    return R

TRUE = dict(f=1150.0, cx=972.0, cy=531.0, k1=-0.28, k2=0.08)
CAM_POS = np.array([-18.0, -14.0, 7.5])                    # on a pole, 7.5 m up
R_true = look_at(CAM_POS, np.array([2.0, 3.0, 0.0]))
rvec_true = cv2.Rodrigues(R_true)[0].ravel()
tvec_true = -R_true @ CAM_POS

def K_of(f, cx, cy): return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])

def project(P, f, cx, cy, k1, k2, rvec, tvec):
    uv, _ = cv2.projectPoints(P.reshape(-1, 1, 3), rvec, tvec, K_of(f, cx, cy),
                              np.array([k1, k2, 0, 0, 0.0]))
    return uv.reshape(-1, 2)

def visible(P, rvec, tvec, uv):
    Pc = (cv2.Rodrigues(rvec)[0] @ P.T).T + tvec
    return (Pc[:, 2] > 1) & (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)

# ---------- fake car passes (RTK track at 100 Hz) ----------
def make_passes(n_passes, speed_range=(4, 10)):
    """Straight passes through the intersection along E-W and N-S roads, both directions."""
    dirs = [0, np.pi, np.pi / 2, -np.pi / 2]
    tracks, t0 = [], 0.0
    for i in range(n_passes):
        psi = dirs[i % 4]; v = rng.uniform(*speed_range)
        lane = 1.8 * (1 if i % 2 == 0 else -1)
        d = np.array([np.cos(psi), np.sin(psi)]); nrm = np.array([-d[1], d[0]])
        t = np.arange(0, 60 / v, 0.01)
        xy = (-30 + v * t)[:, None] * d + lane * nrm
        tracks.append((t + t0, xy, np.full_like(t, psi)))
        t0 += t[-1] + 5
    T = np.concatenate([a[0] for a in tracks]); XY = np.concatenate([a[1] for a in tracks])
    PSI = np.concatenate([a[2] for a in tracks])
    return T, XY, PSI

def car_point(T, XY, PSI, tq, offset=LIDAR_ON_CAR):
    x = np.interp(tq, T, XY[:, 0]); y = np.interp(tq, T, XY[:, 1]); psi = np.interp(tq, T, PSI)
    fwd = np.c_[np.cos(psi), np.sin(psi)]; left = np.c_[-np.sin(psi), np.cos(psi)]
    xy = np.c_[x, y] + offset[0] * fwd + offset[1] * left
    return np.c_[xy, np.full(len(tq), offset[2])]

# ---------- the fit (same function will be used on real data) ----------
def fit(car_t, car_uv, T, XY, PSI, gnd_P, gnd_uv, fit_dt=True):
    # initial guess: generic lens, pose from ground points (like our homography)
    f0, cx0, cy0 = 0.8 * W, W / 2, H / 2
    ok, r0, t0 = cv2.solvePnP(gnd_P, gnd_uv, K_of(f0, cx0, cy0), None, flags=cv2.SOLVEPNP_ITERATIVE)
    x0 = np.r_[f0, cx0, cy0, 0, 0, r0.ravel(), t0.ravel(), 0.0]

    def resid(x):
        f, cx, cy, k1, k2 = x[:5]; rv, tv, dt = x[5:8], x[8:11], (x[11] if fit_dt else 0.0)
        r = [project(gnd_P, f, cx, cy, k1, k2, rv, tv) - gnd_uv]
        if len(car_t):
            r.append(project(car_point(T, XY, PSI, car_t + dt), f, cx, cy, k1, k2, rv, tv) - car_uv)
        return np.concatenate(r).ravel()

    sol = least_squares(resid, x0, loss="huber", f_scale=3.0, x_scale="jac")
    return sol.x

def ground_error_m(x, extent=35, step=1.0):
    """Back-project a grid of ground points with the fitted camera; error in meters vs truth."""
    f, cx, cy, k1, k2 = x[:5]; rv, tv = x[5:8], x[8:11]
    g = np.arange(-extent, extent + 1e-9, step)
    P = np.array([[a, b, 0.0] for a in g for b in g])
    uv = project(P, **TRUE, rvec=rvec_true, tvec=tvec_true)
    m = visible(P, rvec_true, tvec_true, uv)
    P, uv = P[m], uv[m]
    # undistort with fitted model -> ray -> intersect z=0
    und = cv2.undistortPoints(uv.reshape(-1, 1, 2), K_of(f, cx, cy), np.array([k1, k2, 0, 0, 0.0])).reshape(-1, 2)
    R = cv2.Rodrigues(rv)[0]; C = -R.T @ tv
    rays = (R.T @ np.c_[und, np.ones(len(und))].T).T
    s = -C[2] / rays[:, 2]
    est = C + s[:, None] * rays
    e = np.linalg.norm(est[:, :2] - P[:, :2], axis=1)
    return np.mean(e), np.percentile(e, 95)

# ---------- one simulated experiment ----------
def run(n_passes, click_px, dt_true, use_car=True, n_gnd=10, gnd_m=0.3):
    T, XY, PSI = make_passes(n_passes)
    # roadside frames every 0.5 s of video time; video clock = GPS clock - dt_true
    vid_t = np.arange(T[0], T[-1], 0.5)
    vid_t = vid_t[(vid_t + dt_true >= T[0]) & (vid_t + dt_true <= T[-1])]
    Ptrue = car_point(T, XY, PSI, vid_t + dt_true)
    uv = project(Ptrue, **TRUE, rvec=rvec_true, tvec=tvec_true)
    m = visible(Ptrue, rvec_true, tvec_true, uv)
    car_t, car_uv = vid_t[m], uv[m] + rng.normal(0, click_px, (m.sum(), 2))
    # hold out 20% of car clicks for checking
    idx = rng.permutation(len(car_t)); n_te = len(idx) // 5
    te, tr = idx[:n_te], idx[n_te:]

    # ground reference points (satellite/LiDAR picked: ~gnd_m meters of map error)
    G = np.c_[rng.uniform(-25, 25, (200, 2)), np.zeros(200)]
    guv = project(G, **TRUE, rvec=rvec_true, tvec=tvec_true)
    gm = visible(G, rvec_true, tvec_true, guv)
    G, guv = G[gm][:n_gnd], guv[gm][:n_gnd]
    G_noisy = G + np.c_[rng.normal(0, gnd_m, (len(G), 2)), np.zeros(len(G))]
    guv_noisy = guv + rng.normal(0, click_px, guv.shape)

    if not use_car:
        tr = tr[:0]
        x = fit(np.array([]), np.zeros((0, 2)), T, XY, PSI, G_noisy, guv_noisy, fit_dt=False)
    else:
        x = fit(car_t[tr], car_uv[tr], T, XY, PSI, G_noisy, guv_noisy)

    f, cx, cy, k1, k2 = x[:5]; dt = x[11] if use_car else 0.0
    R = cv2.Rodrigues(x[5:8])[0]; C = -R.T @ x[8:11]
    te_uv = project(car_point(T, XY, PSI, car_t[te] + dt), *x[:5], x[5:8], x[8:11])
    te_px = np.mean(np.linalg.norm(te_uv - car_uv[te], axis=1)) if len(te) else np.nan
    gmean, g95 = ground_error_m(x)
    return dict(clicks=len(tr), f_err=f - TRUE["f"], k1=k1, pos_err=np.linalg.norm(C - CAM_POS),
                dt=dt, te_px=te_px, g_mean=gmean, g95=g95)

if __name__ == "__main__":
    print(f"True camera: f={TRUE['f']}  k1={TRUE['k1']}  pole at {CAM_POS}  (7.5 m up)")
    print("Ground error = how far off a road point lands in meters, over the whole view.\n")
    hdr = f"{'scenario':42s} {'clicks':>6s} {'f err':>7s} {'k1':>6s} {'cam pos':>8s} {'dt fit':>7s} {'test px':>7s} {'gnd mean':>8s} {'gnd 95%':>8s}"
    print(hdr); print("-" * len(hdr))
    cases = [
        ("Ground points only (10, like now)",        dict(n_passes=4, click_px=2, dt_true=0.10, use_car=False)),
        ("Car + ground, 2 passes",                   dict(n_passes=2, click_px=2, dt_true=0.10)),
        ("Car + ground, 4 passes",                   dict(n_passes=4, click_px=2, dt_true=0.10)),
        ("Car + ground, 8 passes",                   dict(n_passes=8, click_px=2, dt_true=0.10)),
        ("Car + ground, 4 passes, sloppy clicks 5px",dict(n_passes=4, click_px=5, dt_true=0.10)),
        ("Car + ground, 4 passes, 0.5 s clock off",  dict(n_passes=4, click_px=2, dt_true=0.50)),
    ]
    for name, kw in cases:
        r = run(**kw)
        print(f"{name:42s} {r['clicks']:6d} {r['f_err']:7.1f} {r['k1']:6.2f} {r['pos_err']:7.2f}m "
              f"{r['dt']:6.2f}s {r['te_px']:7.1f} {r['g_mean']:7.2f}m {r['g95']:7.2f}m")
    print("\nTrue time offset is 0.10 s (0.50 s in the last row). k1 true = -0.28.")
