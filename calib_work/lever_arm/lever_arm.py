#!/usr/bin/env python3
"""
GPS antenna <-> LiDAR offset from the ROS bag (Baodian).

Idea: the LiDAR map is built by placing every scan where the GPS says the car was.
If the assumed antenna position on the car is wrong, passes driven in different
directions land in slightly different places, so road paint (crosswalks, stop bars)
smears or doubles. This script tries many antenna positions and keeps the one that
makes the paint sharpest. It also checks a small GPS-vs-LiDAR clock offset.

Output is in the frame Tianle asked for: the vehicle LiDAR frame, LiDAR as origin.
Only the horizontal offset (forward/left) is observable from driving; the height
difference must be measured or read from a photo.

Usage (calib_env active, SSD mounted read-only):
  python3 lever_arm.py "/media/ugrad/Extreme SSD/all_20261019_145927"
  python3 lever_arm.py BAG --inspect        # just print topics, fields, tf tree
First run reads the bag (a few minutes) and caches points in ~/calib_work/lever_arm/.
Never writes to the bag/SSD.
"""
import sys, os, json, math, time
import numpy as np

LAT0, LON0 = 33.94754, -83.37636
OUT = os.path.expanduser("~/calib_work/lever_arm")
REGION_M = 45.0          # use scans while the car is within this distance of the intersection
CELL = 0.10              # map cell size (m)

# ---------------- bag reading ----------------
def quat_to_R(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def open_bag(bag):
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
    return Reader(bag), get_typestore(Stores.ROS2_HUMBLE)

def read_topic(r, ts, topic):
    conns = [c for c in r.connections if c.topic == topic]
    if not conns:                       # empty list would read the WHOLE bag
        return
    for conn, t, raw in r.messages(connections=conns):
        yield conn, t, ts.deserialize_cdr(raw, conn.msgtype)

def tf_tree(r, ts):
    edges = {}
    for topic in ("/tf_static",):
        for _, _, m in read_topic(r, ts, topic):
            for tr in m.transforms:
                T = np.eye(4)
                q = tr.transform.rotation; p = tr.transform.translation
                T[:3, :3] = quat_to_R(q.x, q.y, q.z, q.w); T[:3, 3] = [p.x, p.y, p.z]
                edges[(tr.header.frame_id, tr.child_frame_id)] = T     # child -> parent
    return edges

def chain(edges, parent, child):
    """T mapping child-frame coords into parent frame, searching the tf graph both ways."""
    graph = {}
    for (p, c), T in edges.items():
        graph.setdefault(p, []).append((c, T)); graph.setdefault(c, []).append((p, np.linalg.inv(T)))
    # BFS from parent; T_parent_x accumulates
    seen = {parent: np.eye(4)}; queue = [parent]
    while queue:
        f = queue.pop(0)
        for g, T in graph.get(f, []):
            if g not in seen:
                seen[g] = seen[f] @ T; queue.append(g)
    return seen.get(child)

def gps_topic(r):
    names = {c.topic for c in r.connections}
    for t in ("/oxts/fix", "/oxts/fix_raw"):
        if t in names:
            return t
    sys.exit(f"No /oxts/fix or /oxts/fix_raw. Topics: {sorted(names)}")

def lidar_topic(r):
    for c in r.connections:
        if c.msgtype.endswith("PointCloud2"):
            return c.topic
    sys.exit("No PointCloud2 topic in bag")

PC_TYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}

def cloud_array(m):
    names, fmts, offs = [], [], []
    for f in m.fields:
        names.append(f.name); fmts.append(PC_TYPES[f.datatype]); offs.append(f.offset)
    dt = np.dtype({"names": names, "formats": fmts, "offsets": offs, "itemsize": m.point_step})
    data = np.asarray(m.data, dtype=np.uint8)
    if m.row_step != m.width * m.point_step:          # padded rows
        data = data.reshape(m.height, m.row_step)[:, :m.width * m.point_step].ravel()
    return np.frombuffer(data.tobytes(), dtype=dt)

def inspect(bag):
    r, ts = open_bag(bag)
    with r:
        print("Topics:")
        for c in r.connections:
            print(f"  {c.topic:35s} {c.msgtype:40s} {c.msgcount}")
        edges = tf_tree(r, ts)
        print("\n/tf_static edges (parent -> child: translation):")
        for (p, c), T in edges.items():
            print(f"  {p} -> {c}: {np.round(T[:3, 3], 3).tolist()}")
        lt = lidar_topic(r)
        for _, _, m in read_topic(r, ts, lt):
            print(f"\nLiDAR {lt}: frame '{m.header.frame_id}', {m.width}x{m.height}, fields:",
                  [(f.name, f.datatype) for f in m.fields])
            a = cloud_array(m)
            if "t" in a.dtype.names:
                print(f"  per-point t range: {a['t'].min()} .. {a['t'].max()}")
            break

def extract(bag):
    t0 = time.time()
    r, ts = open_bag(bag)
    with r:
        gt = gps_topic(r); lt = lidar_topic(r)
        g = []
        for _, _, m in read_topic(r, ts, gt):
            if m.status.status < 0:
                continue
            g.append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.latitude, m.longitude, m.altitude))
        g = np.array(sorted(g))
        print(f"GPS ({gt}): {len(g)} fixes, {g[-1,0]-g[0,0]:.0f} s")
        E = (g[:, 2] - LON0) * 111320 * math.cos(math.radians(LAT0)); N = (g[:, 1] - LAT0) * 110574
        near_t = g[np.hypot(E, N) < REGION_M, 0]
        edges = tf_tree(r, ts)
        T_bl = None; frame = None
        xs, ys, tt, ii = [], [], [], []
        n_scan = 0
        conns = [c for c in r.connections if c.topic == lt]
        for conn, t_rec, raw in r.messages(connections=conns):
            ts_rec = t_rec * 1e-9
            if not len(near_t) or np.min(np.abs(near_t - ts_rec)) > 0.6:
                continue
            m = ts.deserialize_cdr(raw, conn.msgtype)
            if T_bl is None:
                frame = m.header.frame_id
                T_bl = chain(edges, "base_footprint", frame)
                if T_bl is None:
                    sys.exit(f"No tf path base_footprint -> {frame}. Run with --inspect and send me a photo.")
                print(f"LiDAR frame '{frame}' in base_footprint: {np.round(T_bl[:3,3],3).tolist()}")
            a = cloud_array(m)
            stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            P = np.c_[a["x"], a["y"], a["z"]].astype(np.float64)
            ok = np.isfinite(P).all(1) & (np.abs(P).sum(1) > 0)
            rng = np.hypot(P[:, 0], P[:, 1])
            Q = P @ T_bl[:3, :3].T + T_bl[:3, 3]
            inten = (a["intensity"] if "intensity" in a.dtype.names else a["reflectivity"]).astype(np.float32)
            sel = ok & (rng > 3) & (rng < 30) & (np.abs(Q[:, 2]) < 0.25)
            if sel.sum() < 100:
                continue
            thr = np.percentile(inten[sel], 88)                 # bright paint candidates
            sel &= inten >= thr
            if "t" in a.dtype.names:
                tp = a["t"][sel].astype(np.float64)
                tp = tp * (1e-9 if tp.max() > 1e3 else 1.0)
                tpt = stamp + tp
            else:
                tpt = np.full(sel.sum(), stamp)
            xs.append(Q[sel, 0].astype(np.float32)); ys.append(Q[sel, 1].astype(np.float32))
            tt.append(tpt); ii.append(inten[sel])
            n_scan += 1
            if n_scan % 100 == 0:
                print(f"  {n_scan} scans, {sum(len(x) for x in xs)/1e6:.1f} M paint points, {time.time()-t0:.0f} s")
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "cache_" + os.path.basename(os.path.normpath(bag)) + ".npz")
    np.savez(path, gps=g, qx=np.concatenate(xs), qy=np.concatenate(ys), t=np.concatenate(tt),
             i=np.concatenate(ii), T_bl=T_bl, frame=frame)
    print(f"cached {n_scan} scans to {path} ({time.time()-t0:.0f} s)")
    return path

# ---------------- search ----------------
def prepare(gps, qx, qy, tq):
    t = gps[:, 0]
    E = (gps[:, 2] - LON0) * 111320 * math.cos(math.radians(LAT0)); N = (gps[:, 1] - LAT0) * 110574
    dt = np.gradient(t); k = max(1, int(round(0.5 / np.median(dt)))); ker = np.ones(k) / k
    sm = lambda x: np.convolve(np.pad(x, k, mode="edge"), ker, "same")[k:-k]
    vE, vN = sm(np.gradient(E) / dt), sm(np.gradient(N) / dt)
    spd = np.hypot(vE, vN); hd = np.unwrap(np.arctan2(vN, vE)); ok = spd > 1.0
    H = np.interp(t, t[ok], hd[ok])
    e = np.interp(tq, t, E); n = np.interp(tq, t, N); h = np.interp(tq, t, H)
    ve = np.interp(tq, t, vE); vn = np.interp(tq, t, vN)
    c, s = np.cos(h), np.sin(h)
    W0 = np.c_[e + c * qx - s * qy, n + s * qx + c * qy]        # world xy if antenna at base_footprint
    S1 = np.c_[c, s]; S2 = np.c_[-s, c]; V = np.c_[ve, vn]       # shift per unit fwd / left / clock
    return W0, S1, S2, V, np.interp(tq, t, spd)

def score(W0, S1, S2, V, ax, ay, dt, half=50.0):
    xy = W0 - ax * S1 - ay * S2 + dt * V
    n = int(2 * half / CELL)
    ij = np.floor((xy + half) / CELL).astype(np.int64)
    ok = (ij >= 0).all(1) & (ij < n).all(1)
    H = np.bincount(ij[ok, 0] * n + ij[ok, 1], minlength=n * n).astype(np.float64)
    return (H * H).sum() / (H.sum() ** 2) * 1e6

def grid(W0, S1, S2, V, axs, ays, dt):
    G = np.zeros((len(axs), len(ays)))
    for i, ax in enumerate(axs):
        for j, ay in enumerate(ays):
            G[i, j] = score(W0, S1, S2, V, ax, ay, dt)
    i, j = np.unravel_index(np.argmax(G), G.shape)
    return G, axs[i], ays[j]

def bev_image(W0, S1, S2, V, ax, ay, dt, half=30.0, cell=0.05):
    xy = W0 - ax * S1 - ay * S2 + dt * V
    n = int(2 * half / cell); ij = np.floor((xy + half) / cell).astype(np.int64)
    ok = (ij >= 0).all(1) & (ij < n).all(1)
    H = np.bincount(ij[ok, 0] * n + ij[ok, 1], minlength=n * n).reshape(n, n).astype(np.float32)
    img = np.clip(H / max(1.0, np.percentile(H[H > 0], 97)) * 255, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.flipud(img.T))             # north up, east right

def search(cache):
    import cv2
    z = np.load(cache, allow_pickle=True)
    gps, qx, qy, tq = z["gps"], z["qx"].astype(np.float64), z["qy"].astype(np.float64), z["t"]
    T_bl = z["T_bl"]
    W0, S1, S2, V, spd = prepare(gps, qx, qy, tq)
    keep = spd > 1.0                                          # moving points only
    W0, S1, S2, V = [x[keep].astype(np.float32) for x in (W0, S1, S2, V)]
    print(f"{len(W0)/1e6:.2f} M paint points from moving scans")
    rs = np.random.default_rng(0)
    def sub(n):
        k = rs.choice(len(W0), min(n, len(W0)), replace=False)
        return W0[k], S1[k], S2[k], V[k]
    t0 = time.time()
    w = sub(400_000)
    axs = np.round(np.arange(-3.0, 1.51, 0.2), 3); ays = np.round(np.arange(-1.6, 1.61, 0.2), 3)
    Gc, ax, ay = grid(*w, axs, ays, 0.0)
    print(f"coarse: antenna {ax:+.2f} fwd, {ay:+.2f} left of base_footprint ({time.time()-t0:.0f} s)")
    w = sub(1_000_000)
    dt = 0.0
    for it in range(2):
        # forward offset and clock offset trade off (late clock looks like antenna further back),
        # so search them together, then refine left
        fa = np.round(np.arange(ax - 0.8, ax + 0.801, 0.05), 4); dts = np.round(np.arange(-0.30, 0.301, 0.02), 3)
        G2 = np.array([[score(*w, a_, ay, d_) for d_ in dts] for a_ in fa])
        i, j = np.unravel_index(np.argmax(G2), G2.shape); ax, dt = float(fa[i]), float(dts[j])
        fb = np.round(np.arange(ay - 0.3, ay + 0.301, 0.05), 4)
        sb = [score(*w, ax, b_, dt) for b_ in fb]; ay = float(fb[int(np.argmax(sb))])
        print(f"  refine {it+1}: {ax:+.2f} fwd, {ay:+.2f} left, clock {dt:+.2f} s ({time.time()-t0:.0f} s)")
    # how well is the clock separated from forward? compare best with clock forced to 0
    sd0 = max(score(*w, a_, ay, 0.0) for a_ in np.round(np.arange(ax - 0.8, ax + 0.801, 0.05), 4))
    sep = (score(*w, ax, ay, dt) - sd0) / score(*w, ax, ay, dt) * 100
    print(f"  clock vs forward separation: best is {sep:.1f}% sharper than the best with clock = 0")
    w = sub(2_000_000)
    fa = np.round(np.arange(ax - 0.1, ax + 0.101, 0.02), 4); fb = np.round(np.arange(ay - 0.1, ay + 0.101, 0.02), 4)
    Gf, ax, ay = grid(*w, fa, fb, dt)
    best = score(*w, ax, ay, dt); zero = score(*w, 0, 0, 0)
    def width(axis_vals, prof):
        okv = axis_vals[prof >= prof.max() * 0.995]
        return max(0.02, (okv.max() - okv.min()) / 2)
    ux = width(fa, Gf[:, int(np.argmin(np.abs(fb - ay)))]); uy = width(fb, Gf[int(np.argmin(np.abs(fa - ax))), :])
    print(f"done in {time.time()-t0:.0f} s")

    l = T_bl[:3, 3]; Rbl = T_bl[:3, :3]
    rel_v = np.array([ax - l[0], ay - l[1]])                  # vehicle axes, LiDAR origin
    rel_l = Rbl.T @ np.array([ax - l[0], ay - l[1], 0.0])     # LiDAR axes (height not observable)
    res = {"bag": str(cache), "antenna_rel_base_footprint_m": {"forward": ax, "left": ay},
           "antenna_rel_lidar_vehicle_axes_m": {"forward": round(float(rel_v[0]), 3), "left": round(float(rel_v[1]), 3)},
           "antenna_rel_lidar_lidar_axes_xy_m": [round(float(rel_l[0]), 3), round(float(rel_l[1]), 3)],
           "height_note": "vertical offset not observable from driving; measure or read from photo",
           "lidar_in_base_footprint_m": np.round(l, 3).tolist(),
           "gps_time_minus_lidar_time_s": float(dt), "approx_uncertainty_m": {"forward": ux, "left": uy},
           "sharpness_best": best, "sharpness_antenna_at_base": zero, "clock_separation_pct": sep}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "lever_arm_result.json"), "w"), indent=1)

    print("\n==== RESULT ====")
    print(f"GPS antenna relative to LiDAR (vehicle axes): {rel_v[0]:+.2f} m forward, {rel_v[1]:+.2f} m left"
          f"   (+-{ux:.2f}, +-{uy:.2f})")
    print(f"GPS antenna relative to base_footprint     : {ax:+.2f} m forward, {ay:+.2f} m left")
    print(f"LiDAR in base_footprint (from tf)          : {l[0]:+.2f} fwd, {l[1]:+.2f} left, {l[2]:+.2f} up")
    print(f"clock: GPS time = LiDAR time {dt:+.2f} s")
    print(f"paint sharpness: {zero:.1f} (antenna assumed at base) -> {best:.1f} (best)")

    a_img = bev_image(W0, S1, S2, V, 0, 0, 0); b_img = bev_image(W0, S1, S2, V, ax, ay, dt)
    for img, txt in ((a_img, "antenna assumed at base_footprint"), (b_img, f"best: {ax:+.2f} fwd {ay:+.2f} left")):
        cv2.putText(img, txt, (15, 40), 0, 1.0, 255, 2)
    cv2.imwrite(os.path.join(OUT, "lever_arm_maps.png"), np.hstack([a_img, np.full((a_img.shape[0], 8), 128, np.uint8), b_img]))
    hm = ((Gc - Gc.min()) / (np.ptp(Gc) + 1e-9) * 255).astype(np.uint8)
    hm = cv2.applyColorMap(cv2.resize(np.flipud(hm), (hm.shape[1] * 12, hm.shape[0] * 12), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_VIRIDIS)
    cv2.imwrite(os.path.join(OUT, "lever_arm_heatmap.png"), hm)
    print(f"\nwrote {OUT}/lever_arm_result.json, lever_arm_maps.png, lever_arm_heatmap.png")
    return res

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bag = sys.argv[1]
    if "--inspect" in sys.argv:
        inspect(bag); sys.exit()
    cache = os.path.join(OUT, "cache_" + os.path.basename(os.path.normpath(bag)) + ".npz")
    if not os.path.exists(cache) or "--redo" in sys.argv:
        extract(bag)
    search(cache)
