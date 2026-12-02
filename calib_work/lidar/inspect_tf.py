from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
ts = get_typestore(Stores.ROS2_HUMBLE)
BAG = '/media/ugrad/Extreme SSD/uga_vehicle_bags/manual_20260901_150809/0901_150809'
with Reader(BAG) as r:
    for c in r.connections:
        if c.topic in ('/tf_static', '/lidar/metadata'):
            for conn, t, raw in r.messages(connections=[c]):
                msg = ts.deserialize_cdr(raw, conn.msgtype)
                if c.topic == '/tf_static':
                    for tf in msg.transforms:
                        tr, q = tf.transform.translation, tf.transform.rotation
                        print(f'{tf.header.frame_id} -> {tf.child_frame_id}')
                        print(f'  xyz = {tr.x:.3f} {tr.y:.3f} {tr.z:.3f}')
                        print(f'  quat xyzw = {q.x:.4f} {q.y:.4f} {q.z:.4f} {q.w:.4f}')
                else:
                    print('lidar metadata (first 600 chars):')
                    print(msg.data[:600])
