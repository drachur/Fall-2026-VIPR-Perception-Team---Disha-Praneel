#!/usr/bin/env python3
"""Extract /oxts/fix from manual_20260901_150809 -> CSV with local east/north meters (read-only on the SSD)."""
import os, math, statistics
from collections import Counter
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import NavSatFix

BAG = "/media/ugrad/Extreme SSD/uga_vehicle_bags/manual_20260901_150809/0901_150809"
NAME = "manual_20260901_150809"
OUT = os.path.expanduser("~/calib_work/gps")
LAT0, LON0 = 33.94754, -83.37636          # same origin as the camera point fit
CENTER = (33.947554, -83.376504)          # intersection center

def to_m(lat, lon):
    return ((lon - LON0) * 111320 * math.cos(math.radians(LAT0)), (lat - LAT0) * 110574)

r = rosbag2_py.SequentialReader()
r.open(rosbag2_py.StorageOptions(uri=BAG, storage_id="mcap"),
       rosbag2_py.ConverterOptions("cdr", "cdr"))
r.set_filter(rosbag2_py.StorageFilter(topics=["/oxts/fix"]))
rows = []
while r.has_next():
    _, data, t = r.read_next()
    m = deserialize_message(data, NavSatFix)
    if m.status.status < 0 or not (math.isfinite(m.latitude) and math.isfinite(m.longitude)):
        continue
    if m.latitude == 0 and m.longitude == 0:
        continue
    e, n = to_m(m.latitude, m.longitude)
    rows.append((t * 1e-9, m.latitude, m.longitude, m.altitude, m.status.status,
                 m.position_covariance[0], e, n))

with open(os.path.join(OUT, NAME + ".csv"), "w") as f:
    f.write("time_s,lat,lon,alt,status,var_east,east_m,north_m\n")
    for row in rows:
        f.write(",".join(f"{v:.9f}" if isinstance(v, float) else str(v) for v in row) + "\n")

ce, cn = to_m(*CENTER)
d = [math.hypot(x[6] - ce, x[7] - cn) for x in rows]
k = d.index(min(d))
near = [x for x, dist in zip(rows, d) if dist < 60]
stds = [math.sqrt(x[5]) for x in rows if x[5] > 0]
print(f"valid fixes        : {len(rows)}")
print(f"duration (s)       : {rows[-1][0] - rows[0][0]:.1f}")
print(f"status codes       : {dict(Counter(x[4] for x in rows))}")
print(f"median horiz std(m): {statistics.median(stds):.3f}")
print(f"closest to center  : {min(d):.1f} m at t+{rows[k][0] - rows[0][0]:.1f} s")
print(f"fixes within 60 m  : {len(near)}")
if near:
    print(f"  time window      : t+{near[0][0] - rows[0][0]:.1f} to t+{near[-1][0] - rows[0][0]:.1f} s")
    print(f"  east range (m)   : {min(x[6] for x in near):.1f} to {max(x[6] for x in near):.1f}")
    print(f"  north range (m)  : {min(x[7] for x in near):.1f} to {max(x[7] for x in near):.1f}")
print("saved", os.path.join(OUT, NAME + ".csv"))
