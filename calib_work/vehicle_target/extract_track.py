#!/usr/bin/env python3
"""
Extract the car's RTK GPS track from a ROS 2 bag and find when it was at the intersection.

Usage:
  python3 extract_track.py "<bag folder>" [out.csv]

Prints the bag start/end time in UTC and Eastern time (to match the roadside video
file name), and the time windows when the car was within 40 m of the intersection.
Writes a CSV: t_unix, local time, lat, lon, E (m), N (m), speed (m/s), heading (deg).
Read-only: it never writes into the bag folder.
"""
import sys, csv, math
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np

LAT0, LON0 = 33.94754, -83.37636          # project origin (intersection)
NEAR_M = 40.0                              # "at the intersection" radius
TOPIC = "/oxts/fix_raw"   # identical to /oxts/fix on Sept 1; Oct 19 has only fix_raw

def read_fix(bag):
    # Plain rosbag2 Reader: decodes only the GPS topic. (AnyReader parses every message
    # definition in the bag and fails on the car's ds_dbw_msgs types.)
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore
    ts = get_typestore(Stores.ROS2_HUMBLE)
    rows = []
    with Reader(Path(bag)) as r:
        conns = [c for c in r.connections if c.topic == TOPIC]
        if not conns:   # must check: an empty list would make messages() read the whole bag
            sys.exit(f"No {TOPIC} in bag. Topics: {sorted({c.topic for c in r.connections})}")
        for conn, t_rec, raw in r.messages(connections=conns):
            m = ts.deserialize_cdr(raw, conn.msgtype)
            t_hdr = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            rows.append((t_hdr, t_rec * 1e-9, m.latitude, m.longitude, m.status.status))
    return np.array(rows)

def eastern(t):
    # EDT (UTC-4) applies Mar-Nov; both our drives are in that window
    return datetime.fromtimestamp(t, timezone.utc) + timedelta(hours=-4)

def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bag = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "track_" + Path(bag).name + ".csv"
    a = read_fix(bag)
    t_hdr, t_rec, lat, lon, status = a.T
    bad = status < 0   # status -1 = no GPS fix; positions are junk
    print(f"Dropping {int(bad.sum())} of {len(status)} GPS msgs with no fix")
    t_hdr, t_rec, lat, lon, status = t_hdr[~bad], t_rec[~bad], lat[~bad], lon[~bad], status[~bad]
    # use header time if it looks like real unix time, else record time
    t = t_hdr if t_hdr[0] > 1.6e9 else t_rec
    if abs(t_hdr[0] - t_rec[0]) > 1:
        print(f"NOTE: header vs record time differ by {t_hdr[0]-t_rec[0]:.2f} s (using {'header' if t is t_hdr else 'record'})")
    o = np.argsort(t); t, lat, lon, status = t[o], lat[o], lon[o], status[o]

    E = (lon - LON0) * 111320 * math.cos(math.radians(LAT0))
    N = (lat - LAT0) * 110574
    # speed and heading from track, smoothed over ~0.5 s
    dt = np.gradient(t)
    k = max(1, int(round(0.5 / np.median(dt))))
    ker = np.ones(k) / k
    pad = lambda x: np.pad(x, (k//2, k-1-k//2), mode="edge")   # edge-pad so the ends are not pulled toward 0
    vE = np.convolve(pad(np.gradient(E) / dt), ker, "valid"); vN = np.convolve(pad(np.gradient(N) / dt), ker, "valid")
    speed = np.hypot(vE, vN)
    heading = (np.degrees(np.arctan2(vN, vE)) + 360) % 360   # 0 = east, 90 = north (math convention)

    print(f"Bag: {bag}")
    print(f"GPS msgs: {len(t)}  rate ~{1/np.median(dt):.0f} Hz  RTK status values: {sorted({int(x) for x in status})}")
    print(f"Start  UTC {datetime.fromtimestamp(t[0], timezone.utc):%Y-%m-%d %H:%M:%S.%f}"[:-3] +
          f"   Eastern {eastern(t[0]):%H:%M:%S.%f}"[:-3])
    print(f"End    UTC {datetime.fromtimestamp(t[-1], timezone.utc):%Y-%m-%d %H:%M:%S.%f}"[:-3] +
          f"   Eastern {eastern(t[-1]):%H:%M:%S.%f}"[:-3])
    print(f"Duration {t[-1]-t[0]:.1f} s, max speed {speed.max():.1f} m/s\n")

    d = np.hypot(E, N)
    near = d < NEAR_M
    print(f"Times the car was within {NEAR_M:.0f} m of the intersection (look for it in the video then):")
    if not near.any():
        print(f"  never. Closest approach {d.min():.0f} m at Eastern {eastern(t[d.argmin()]):%H:%M:%S}")
    else:
        edges = np.flatnonzero(np.diff(np.r_[0, near.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2] - 1):
            i = s + np.argmin(d[s:e + 1])
            print(f"  Eastern {eastern(t[s]):%H:%M:%S} to {eastern(t[e]):%H:%M:%S}  ({t[e]-t[s]:4.1f} s)  "
                  f"closest {d[i]:.0f} m, heading {heading[i]:.0f} deg, speed {speed[i]:.1f} m/s")

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_unix", "eastern_time", "lat", "lon", "E_m", "N_m", "speed_mps", "heading_deg"])
        for row in zip(t, lat, lon, E, N, speed, heading):
            w.writerow([f"{row[0]:.3f}", eastern(row[0]).strftime("%H:%M:%S.%f")[:-3],
                        f"{row[1]:.8f}", f"{row[2]:.8f}", f"{row[3]:.3f}", f"{row[4]:.3f}",
                        f"{row[5]:.2f}", f"{row[6]:.1f}"])
    print(f"\nWrote {out}")

if __name__ == "__main__":
    main()
