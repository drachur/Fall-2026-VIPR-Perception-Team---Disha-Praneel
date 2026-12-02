#!/usr/bin/env python3
"""Extract /oxts/fix GPS tracks from ROS 2 MCAP bags -> CSV + KML (read-only on the SSD)."""
import os, math, statistics
from collections import Counter
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import NavSatFix

BAG_ROOT = "/media/ugrad/Extreme SSD/uga_vehicle_bags"
BAGS = ["manual_20260829_171118", "manual_20260829_173113", "manual_20260901_150809"]
TOPIC = "/oxts/fix"
OUT = os.path.expanduser("~/calib_work/gps")

def read_fix(path):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id="mcap"),
           rosbag2_py.ConverterOptions("cdr", "cdr"))
    r.set_filter(rosbag2_py.StorageFilter(topics=[TOPIC]))
    rows = []
    while r.has_next():
        _, data, t = r.read_next()
        m = deserialize_message(data, NavSatFix)
        if m.status.status < 0 or not (math.isfinite(m.latitude) and math.isfinite(m.longitude)):
            continue
        if m.latitude == 0 and m.longitude == 0:
            continue
        rows.append((t * 1e-9, m.latitude, m.longitude, m.altitude,
                     m.status.status, m.position_covariance[0]))
    return rows

for name in BAGS:
    rows = read_fix(os.path.join(BAG_ROOT, name))
    if not rows:
        print(f"{name}: no valid GPS"); continue
    with open(os.path.join(OUT, f"{name}.csv"), "w") as f:
        f.write("time_s,lat,lon,alt,status,var_east\n")
        for row in rows:
            f.write(",".join(f"{v:.9f}" if isinstance(v, float) else str(v) for v in row) + "\n")
    coords = " ".join(f"{lon:.8f},{lat:.8f},0" for _, lat, lon, *_ in rows[::10])
    with open(os.path.join(OUT, f"{name}.kml"), "w") as f:
        f.write(f'<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2">'
                f'<Document><name>{name}</name><Placemark><name>{name}</name>'
                f'<Style><LineStyle><color>ff0000ff</color><width>4</width></LineStyle></Style>'
                f'<LineString><tessellate>1</tessellate><coordinates>{coords}</coordinates>'
                f'</LineString></Placemark></Document></kml>')
    lats = [r[1] for r in rows]; lons = [r[2] for r in rows]
    stds = [math.sqrt(r[5]) for r in rows if r[5] > 0]
    print(f"\n=== {name} ===")
    print(f"  valid fixes : {len(rows)}")
    print(f"  start       : {rows[0][1]:.6f}, {rows[0][2]:.6f}")
    print(f"  end         : {rows[-1][1]:.6f}, {rows[-1][2]:.6f}")
    print(f"  center      : {statistics.mean(lats):.6f}, {statistics.mean(lons):.6f}")
    print(f"  status codes: {dict(Counter(r[4] for r in rows))}")
    if stds:
        print(f"  median horiz std (m): {statistics.median(stds):.3f}")
print(f"\nSaved CSV + KML files to {OUT}")
