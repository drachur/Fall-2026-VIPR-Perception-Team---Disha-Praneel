import json, math, sys
import numpy as np
from PIL import Image
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

BAG = '/media/ugrad/Extreme SSD/uga_vehicle_bags/manual_20260901_150809/0901_150809'
LAT0, LON0 = 33.94754, -83.37636          # project grid origin
KX, KY = 111320*math.cos(math.radians(LAT0)), 110574.0
GPS_FWD = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0  # antenna offset ahead of base_footprint (m), unknown for now
RES = 0.05                                 # meters per pixel
MAX_RANGE = 35.0                           # ignore far, sparse points
SCAN_STEP = 2                              # use every 2nd scan

# base_footprint -> lidar (from /tf_static)
T_BL = np.array([1.740, 0.000, 1.762])
qx, qy, qz, qw = -0.0003, 0.0351, 0.0, 0.9994
R_BL = np.array([
    [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
    [2*(qx*qy+qz*qw),   1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
    [2*(qx*qz-qy*qw),   2*(qy*qz+qx*qw),   1-2*(qx*qx+qy*qy)]])

ts = get_typestore(Stores.ROS2_HUMBLE)
DT = {1:'i1',2:'u1',3:'<i2',4:'<u2',5:'<i4',6:'<u4',7:'<f4',8:'<f8'}
stamp = lambda h: h.stamp.sec + h.stamp.nanosec*1e-9

# ---- 1. GPS track ----
gt, ge, gn, goff = [], [], [], []
with Reader(BAG) as r:
    c = [c for c in r.connections if c.topic == '/oxts/fix']
    for conn, t, raw in r.messages(connections=c):
        m = ts.deserialize_cdr(raw, conn.msgtype)
        gt.append(stamp(m.header)); goff.append(stamp(m.header) - t*1e-9)
        ge.append((m.longitude-LON0)*KX); gn.append((m.latitude-LAT0)*KY)
gt, ge, gn = map(np.array, (gt, ge, gn))
o = np.argsort(gt); gt, ge, gn = gt[o], ge[o], gn[o]

# heading from track direction (smoothed over ~0.5 s)
k = np.ones(51)/51
se, sn = np.convolve(np.pad(ge,25,mode='edge'), k, 'valid'), np.convolve(np.pad(gn,25,mode='edge'), k, 'valid')
ve, vn = np.gradient(se, gt), np.gradient(sn, gt)
spd = np.hypot(ve, vn)
hd = np.arctan2(vn, ve)
ok = spd > 1.0
idx = np.where(ok, np.arange(len(hd)), 0); np.maximum.accumulate(idx, out=idx)
hd = hd[idx]; first = np.argmax(ok); hd[:first] = hd[first]
hd = np.unwrap(hd)
print(f'GPS: {len(gt)} fixes, {gt[-1]-gt[0]:.1f} s, max speed {spd.max():.1f} m/s, moving {ok.mean()*100:.0f}% of time')

# ---- 2. LiDAR scans -> world ground points ----
pts_e, pts_n, pts_i = [], [], []
loff = []
with Reader(BAG) as r:
    c = [c for c in r.connections if c.topic == '/lidar/points']
    for i, (conn, t, raw) in enumerate(r.messages(connections=c)):
        m = ts.deserialize_cdr(raw, conn.msgtype)
        loff.append(stamp(m.header) - t*1e-9)
        if i % SCAN_STEP: continue
        dt = np.dtype({'names':[f.name for f in m.fields],
                       'formats':[DT[f.datatype] for f in m.fields],
                       'offsets':[f.offset for f in m.fields],
                       'itemsize':m.point_step})
        a = np.frombuffer(bytes(m.data), dtype=dt)
        P = np.stack([a['x'], a['y'], a['z']], 1).astype(np.float64)
        rng = np.linalg.norm(P, axis=1)
        keep = (rng > 2.0) & (rng < MAX_RANGE)
        P, inten, tp = P[keep], a['intensity'][keep].astype(np.float32), a['t'][keep]*1e-9
        B = P @ R_BL.T + T_BL                       # into car frame (x fwd, y left, z up from ground)
        g = np.abs(B[:, 2]) < 0.25                  # near-ground points only
        B, inten, tp = B[g], inten[g], tp[g]
        tt = stamp(m.header) + tp                   # per-point time (deskew)
        if len(tt) == 0 or tt.min() < gt[0] or tt.max() > gt[-1]: continue
        E0, N0, H = np.interp(tt, gt, ge), np.interp(tt, gt, gn), np.interp(tt, gt, hd)
        x = B[:, 0] - GPS_FWD
        ch, sh = np.cos(H), np.sin(H)
        pts_e.append(E0 + x*ch - B[:, 1]*sh)
        pts_n.append(N0 + x*sh + B[:, 1]*ch)
        pts_i.append(inten)

print(f'clock check: median(header - bag time) GPS {np.median(goff):+.3f} s, LiDAR {np.median(loff):+.3f} s')
if abs(np.median(goff) - np.median(loff)) > 1.0:
    print('WARNING: LiDAR and GPS clocks disagree by >1 s. Stop and tell Claude.')

E, N, I = map(np.concatenate, (pts_e, pts_n, pts_i))
print(f'{len(E):,} ground points')

# ---- 3. rasterize (mean intensity per cell) ----
e0, e1 = np.floor(E.min()), np.ceil(E.max())
n0, n1 = np.floor(N.min()), np.ceil(N.max())
W, Hh = int((e1-e0)/RES)+1, int((n1-n0)/RES)+1
col = ((E-e0)/RES).astype(int); row = ((n1-N)/RES).astype(int)
lin = row*W + col
s = np.bincount(lin, I, W*Hh); n = np.bincount(lin, None, W*Hh)
img = np.zeros(W*Hh, np.float32); hit = n > 0
img[hit] = s[hit]/n[hit]
lo, hi = np.percentile(img[hit], [2, 99.5])
g8 = np.clip((img-lo)/(hi-lo)*255, 0, 255).astype(np.uint8)
alpha = np.where(hit, 255, 0).astype(np.uint8)
rgba = np.stack([g8, g8, g8, alpha], 1).reshape(Hh, W, 4)
Image.fromarray(rgba, 'RGBA').save('lidar_bev.png')

bounds = [[LAT0+n0/KY, LON0+e0/KX], [LAT0+n1/KY, LON0+e1/KX]]
json.dump({'bounds': bounds, 'res_m': RES, 'gps_fwd_m': GPS_FWD}, open('lidar_bev.json', 'w'), indent=1)
print(f'saved lidar_bev.png ({W}x{Hh} px), bounds {bounds}')
