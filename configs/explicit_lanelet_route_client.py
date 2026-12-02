#!/usr/bin/env python3

import math
import uuid

import rclpy
from rclpy.node import Node

from autoware_planning_msgs.srv import SetLaneletRoute
from autoware_planning_msgs.msg import LaneletSegment, LaneletPrimitive
from autoware_planning_msgs.msg import LaneletRoute


SERVICE = "/planning/set_lanelet_route"
ROUTE_TOPIC = "/planning/route"


class ExplicitRouteClient(Node):

    def __init__(self):
        super().__init__("explicit_driftmier_route_client")

        self.client = self.create_client(
            SetLaneletRoute,
            SERVICE
        )

        self.route_received = None

        self.sub = self.create_subscription(
            LaneletRoute,
            ROUTE_TOPIC,
            self.route_callback,
            10
        )

    def route_callback(self, msg):
        self.route_received = msg


def primitive(lane_id):
    p = LaneletPrimitive()
    p.id = lane_id
    p.primitive_type = "lane"
    return p


def segment(lane_id):
    s = LaneletSegment()

    p = primitive(lane_id)

    s.preferred_primitive = p
    s.primitives = [p]

    return s


def main():

    rclpy.init()
    node = ExplicitRouteClient()

    print()
    print("==============================================")
    print(" EXPLICIT DRIFTMIER LANELET ROUTE")
    print("==============================================")
    print("Forcing route: 330 -> 337 -> 344")
    print()
    print("Waiting for", SERVICE)

    if not node.client.wait_for_service(timeout_sec=30.0):
        print("RESULT: FAIL - SetLaneletRoute service unavailable.")
        node.destroy_node()
        rclpy.shutdown()
        return

    req = SetLaneletRoute.Request()

    req.header.frame_id = "map"
    req.header.stamp = node.get_clock().now().to_msg()

    # Goal well inside lanelet 344 from the previous verified map geometry.
    req.goal_pose.position.x = 80525.18775
    req.goal_pose.position.y = 57880.4938
    req.goal_pose.position.z = 182.05

    yaw = -3.1340130235527233

    req.goal_pose.orientation.z = math.sin(yaw / 2.0)
    req.goal_pose.orientation.w = math.cos(yaw / 2.0)

    req.segments = [
        segment(330),
        segment(337),
        segment(344),
    ]

    u = uuid.uuid4()
    req.uuid.uuid = list(u.bytes)

    req.allow_modification = False

    future = node.client.call_async(req)

    rclpy.spin_until_future_complete(
        node,
        future,
        timeout_sec=30.0
    )

    if not future.done():
        print("RESULT: FAIL - route service timed out.")
        node.destroy_node()
        rclpy.shutdown()
        return

    response = future.result()

    print()
    print("SERVICE RESPONSE:")
    print("  success:", response.status.success)
    print("  code:", response.status.code)
    print("  message:", response.status.message)

    if not response.status.success:
        print()
        print("RESULT: FAIL - explicit lanelet route rejected.")
        node.destroy_node()
        rclpy.shutdown()
        return

    # Wait briefly for published route.
    end_time = node.get_clock().now().nanoseconds + int(5e9)

    while (
        rclpy.ok()
        and node.route_received is None
        and node.get_clock().now().nanoseconds < end_time
    ):
        rclpy.spin_once(node, timeout_sec=0.2)

    if node.route_received is None:
        print()
        print("RESULT: PARTIAL - service accepted but route topic not observed.")

    else:
        route = node.route_received

        print()
        print("PUBLISHED ROUTE:")
        print("  segments:", len(route.segments))

        ids = []

        for seg in route.segments:
            ids.append(seg.preferred_primitive.id)

        print("  preferred lane IDs:", ids)

        if len(route.segments) >= 3:
            print()
            print(
                "RESULT: PASS - explicit 330 -> 337 -> 344 "
                "route published."
            )
        else:
            print()
            print(
                "RESULT: FAIL - route was modified back to fewer "
                "than 3 segments."
            )

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
