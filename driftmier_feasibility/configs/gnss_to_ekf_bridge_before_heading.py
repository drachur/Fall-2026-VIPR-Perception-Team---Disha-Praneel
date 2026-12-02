#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped


class GnssEkfBridge(Node):
    def __init__(self):
        super().__init__('gnss_to_ekf_bridge')

        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/localization/pose_estimator/pose_with_covariance',
            10
        )

        self.init_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            '/initialpose3d',
            10
        )

        self.sub = self.create_subscription(
            PoseWithCovarianceStamped,
            '/sensing/gnss/pose_with_covariance',
            self.callback,
            10
        )

        self.initialized = False
        self.init_remaining = 0
        self.first_pose = None

        self.create_timer(0.2, self.init_timer)

    def callback(self, msg):
        self.pose_pub.publish(msg)

        if not self.initialized:
            self.first_pose = msg
            self.init_remaining = 10
            self.initialized = True

            self.get_logger().info(
                'Received first GNSS pose; initializing EKF.'
            )

    def init_timer(self):
        if self.init_remaining > 0 and self.first_pose is not None:
            self.init_pub.publish(self.first_pose)
            self.init_remaining -= 1


def main():
    rclpy.init()
    node = GnssEkfBridge()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
