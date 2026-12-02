import math, numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
ts = get_typestore(Stores.ROS2_HUMBLE)
SEP = '/media/ugrad/Extreme SSD/uga_vehicle_bags/manual_20260901_150809/0901_150809'
OCT = '/media/ugrad/Extreme SSD/all_20261019_145927'
KX, KY = 111320*math.cos(math.radians(33.94754)), 110574.0

def load(bag, topic):
    rows, frames = [], set()
    with Reader(bag) as r:
        c = [c for c in r.connections if c.topic == topic and c.msgtype.endswith('NavSatFix')]
        if not c:
            return np.array([]), frames
        for conn, t, raw in r.messages(connections=c):
            m = ts.deserialize_cdr(raw, conn.msgtype)
            frames.add(m.header.frame_id)
            rows.append((m.header.stamp.sec + m.header.stamp.nanosec*1e-9,
                         m.latitude, m.longitude, m.altitude, m.status.status,
                         math.sqrt(max(m.position_covariance[0], 0))))
    return np.array(rows), frames

for name, bag in [('Sept 1', SEP), ('Oct 19', OCT)]:
    for topic in ['/oxts/fix', '/oxts/fix_raw']:
        a, fr = load(bag, topic)
        if len(a) == 0:
            print(f'{name} {topic}: not present'); continue
        print(f'{name} {topic}: {len(a)} msgs, frame {fr}, status {sorted(set(a[:,4].astype(int)))}, '
              f'median std {np.median(a[:,5]):.3f} m, alt {np.median(a[:,3]):.2f} m')

f, _ = load(SEP, '/oxts/fix'); r, _ = load(SEP, '/oxts/fix_raw')
lat = np.interp(f[:,0], r[:,0], r[:,1]); lon = np.interp(f[:,0], r[:,0], r[:,2])
d = np.hypot((lon - f[:,2])*KX, (lat - f[:,1])*KY)
print(f'\nSept 1 fix vs fix_raw horizontal difference: median {np.median(d):.3f} m, max {d.max():.3f} m')
