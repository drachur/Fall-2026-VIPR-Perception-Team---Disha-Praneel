#!/usr/bin/env python3

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy

from sensor_msgs.msg import PointCloud2, PointField


class OusterToXYZIRC(Node):

    def __init__(self):
        super().__init__('ouster_to_xyzirc')

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.sub = self.create_subscription(
            PointCloud2,
            '/lidar/points',
            self.callback,
            qos,
        )

        self.pub = self.create_publisher(
            PointCloud2,
            '/sensing/lidar/top/pointcloud_before_sync',
            qos,
        )

        self.count = 0

        self.get_logger().info(
            'Converting /lidar/points -> '
            '/sensing/lidar/top/pointcloud_before_sync as PointXYZIRC'
        )

    def callback(self, msg):

        n = msg.width * msg.height

        # Native Ouster layout from the Driftmier bag.
        input_dtype = np.dtype({
            'names': [
                'x',
                'y',
                'z',
                'intensity',
                't',
                'reflectivity',
                'ring',
                'ambient',
                'range',
            ],
            'formats': [
                '<f4',
                '<f4',
                '<f4',
                '<f4',
                '<u4',
                '<u2',
                '<u2',
                '<u2',
                '<u4',
            ],
            'offsets': [
                0,
                4,
                8,
                16,
                20,
                24,
                26,
                28,
                32,
            ],
            'itemsize': 48,
        })

        src = np.frombuffer(
            msg.data,
            dtype=input_dtype,
            count=n,
        )

        # Exact Autoware PointXYZIRC memory layout:
        # x float32          offset 0
        # y float32          offset 4
        # z float32          offset 8
        # intensity uint8    offset 12
        # return_type uint8  offset 13
        # channel uint16     offset 14
        output_dtype = np.dtype({
            'names': [
                'x',
                'y',
                'z',
                'intensity',
                'return_type',
                'channel',
            ],
            'formats': [
                '<f4',
                '<f4',
                '<f4',
                'u1',
                'u1',
                '<u2',
            ],
            'offsets': [
                0,
                4,
                8,
                12,
                13,
                14,
            ],
            'itemsize': 16,
        })

        dst = np.empty(n, dtype=output_dtype)

        dst['x'] = src['x']
        dst['y'] = src['y']
        dst['z'] = src['z']

        # Feasibility conversion:
        # Autoware XYZIRC requires uint8 intensity.
        intensity = np.nan_to_num(
            src['intensity'],
            nan=0.0,
            posinf=255.0,
            neginf=0.0,
        )

        dst['intensity'] = np.clip(
            np.rint(intensity),
            0,
            255,
        ).astype(np.uint8)

        # Source bag contains no explicit return type.
        # Autoware ReturnType::INVALID = 0.
        dst['return_type'] = 0

        # Ouster ring corresponds to the physical laser channel.
        dst['channel'] = src['ring']

        out = PointCloud2()

        out.header = msg.header

        # Keep the real Driftmier frame.
        out.header.frame_id = msg.header.frame_id

        out.height = msg.height
        out.width = msg.width

        out.fields = [
            PointField(
                name='x',
                offset=0,
                datatype=PointField.FLOAT32,
                count=1,
            ),
            PointField(
                name='y',
                offset=4,
                datatype=PointField.FLOAT32,
                count=1,
            ),
            PointField(
                name='z',
                offset=8,
                datatype=PointField.FLOAT32,
                count=1,
            ),
            PointField(
                name='intensity',
                offset=12,
                datatype=PointField.UINT8,
                count=1,
            ),
            PointField(
                name='return_type',
                offset=13,
                datatype=PointField.UINT8,
                count=1,
            ),
            PointField(
                name='channel',
                offset=14,
                datatype=PointField.UINT16,
                count=1,
            ),
        ]

        out.is_bigendian = False
        out.point_step = 16
        out.row_step = out.width * out.point_step
        out.is_dense = msg.is_dense
        out.data = dst.tobytes()

        self.pub.publish(out)

        self.count += 1

        if self.count % 100 == 0:
            self.get_logger().info(
                f'Converted {self.count} pointclouds; '
                f'{n} points/frame'
            )


def main():
    rclpy.init()

    node = OusterToXYZIRC()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
