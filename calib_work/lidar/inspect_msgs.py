from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
import math
ts = get_typestore(Stores.ROS2_HUMBLE)
BAG = '/media/ugrad/Extreme SSD/uga_vehicle_bags/manual_20260901_150809/0901_150809'
want = {'/lidar/points', '/oxts/fix', '/oxts/imu'}
seen = set()
with Reader(BAG) as r:
    conns = [c for c in r.connections if c.topic in want]
    for conn, t, raw in r.messages(connections=conns):
        if conn.topic in seen: continue
        seen.add(conn.topic)
        m = ts.deserialize_cdr(raw, conn.msgtype)
        print(conn.topic, '| frame_id =', m.header.frame_id)
        if conn.topic == '/lidar/points':
            print('  fields:', [f.name for f in m.fields], '| width x height =', m.width, 'x', m.height)
        if conn.topic == '/oxts/fix':
            print(f'  lat lon alt = {m.latitude:.8f} {m.longitude:.8f} {m.altitude:.2f}')
        if conn.topic == '/oxts/imu':
            q = m.orientation
            yaw = math.degrees(math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z)))
            print(f'  orientation xyzw = {q.x:.4f} {q.y:.4f} {q.z:.4f} {q.w:.4f} | yaw = {yaw:.1f} deg')
        if seen == want: break
