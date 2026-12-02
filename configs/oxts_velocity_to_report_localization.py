#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from autoware_vehicle_msgs.msg import VelocityReport


class VelocityAdapter(Node):
    def __init__(self):
        super().__init__('oxts_velocity_to_report_localization')

        self.sub = self.create_subscription(
            TwistStamped,
            '/oxts/velocity',
            self.callback,
            10
        )

        self.pub = self.create_publisher(
            VelocityReport,
            '/vehicle/status/velocity_status',
            10
        )

    def callback(self, msg):
        out = VelocityReport()

        out.header = msg.header

        # FEASIBILITY ASSUMPTION:
        # real oxts_link -> base_link extrinsic is not available.
        out.header.frame_id = 'base_link'

        out.longitudinal_velocity = float(msg.twist.linear.x)
        out.lateral_velocity = float(msg.twist.linear.y)
        out.heading_rate = float(msg.twist.angular.z)

        self.pub.publish(out)


def main():
    rclpy.init()
    node = VelocityAdapter()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
