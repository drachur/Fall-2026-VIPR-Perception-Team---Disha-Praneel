#!/usr/bin/env python3

import math
import os
import time
import xml.etree.ElementTree as ET

import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
)

from nav_msgs.msg import Odometry
from autoware_planning_msgs.msg import LaneletRoute
from autoware_planning_msgs.srv import SetWaypointRoute


MAP_PATH = os.path.expanduser(
    "~/driftmier_feasibility/autoware_map_aug05/lanelet2_map.osm"
)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_segment_distance(p, a, b):
    vx = b[0] - a[0]
    vy = b[1] - a[1]

    wx = p[0] - a[0]
    wy = p[1] - a[1]

    denom = vx * vx + vy * vy

    if denom < 1e-9:
        return dist(p, a)

    t = (wx * vx + wy * vy) / denom
    t = max(0.0, min(1.0, t))

    q = (
        a[0] + t * vx,
        a[1] + t * vy,
    )

    return dist(p, q)


def load_lanelets():
    root = ET.parse(MAP_PATH).getroot()

    nodes = {}

    for node in root.findall("node"):
        tags = {
            t.attrib["k"]: t.attrib["v"]
            for t in node.findall("tag")
        }

        if "local_x" in tags and "local_y" in tags:
            nodes[node.attrib["id"]] = (
                float(tags["local_x"]),
                float(tags["local_y"]),
            )

    ways = {}

    for way in root.findall("way"):
        refs = [
            nd.attrib["ref"]
            for nd in way.findall("nd")
            if nd.attrib["ref"] in nodes
        ]

        ways[way.attrib["id"]] = refs

    lanelets = []

    for relation in root.findall("relation"):
        tags = {
            t.attrib["k"]: t.attrib["v"]
            for t in relation.findall("tag")
        }

        if tags.get("type") != "lanelet":
            continue

        left_id = None
        right_id = None

        for m in relation.findall("member"):
            if m.attrib.get("type") != "way":
                continue

            if m.attrib.get("role") == "left":
                left_id = m.attrib.get("ref")

            elif m.attrib.get("role") == "right":
                right_id = m.attrib.get("ref")

        if left_id not in ways or right_id not in ways:
            continue

        left_refs = ways[left_id]
        right_refs = ways[right_id]

        if len(left_refs) < 2 or len(right_refs) < 2:
            continue

        left = [nodes[r] for r in left_refs]
        right = [nodes[r] for r in right_refs]

        # Detect whether the right boundary is reversed.
        same = (
            dist(left[0], right[0])
            + dist(left[-1], right[-1])
        )

        reverse = (
            dist(left[0], right[-1])
            + dist(left[-1], right[0])
        )

        if reverse < same:
            right = list(reversed(right))

        start = (
            (left[0][0] + right[0][0]) / 2.0,
            (left[0][1] + right[0][1]) / 2.0,
        )

        end = (
            (left[-1][0] + right[-1][0]) / 2.0,
            (left[-1][1] + right[-1][1]) / 2.0,
        )

        n = min(len(left), len(right))

        centerline = [
            (
                (left[i][0] + right[i][0]) / 2.0,
                (left[i][1] + right[i][1]) / 2.0,
            )
            for i in range(n)
        ]

        lanelets.append(
            {
                "id": relation.attrib["id"],
                "start": start,
                "end": end,
                "centerline": centerline,
            }
        )

    return lanelets


class RouteTester(Node):

    def __init__(self):
        super().__init__("driftmier_route_feasibility_client")

        self.odom = None
        self.route = None

        self.create_subscription(
            Odometry,
            "/localization/kinematic_state",
            self.odom_cb,
            20,
        )

        route_qos = QoSProfile(depth=1)
        route_qos.reliability = ReliabilityPolicy.RELIABLE
        route_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL

        self.create_subscription(
            LaneletRoute,
            "/planning/route",
            self.route_cb,
            route_qos,
        )

        self.client = self.create_client(
            SetWaypointRoute,
            "/planning/set_waypoint_route",
        )

    def odom_cb(self, msg):
        self.odom = msg

    def route_cb(self, msg):
        self.route = msg


def main():
    rclpy.init()

    node = RouteTester()

    print("Waiting for /localization/kinematic_state...")

    start_time = time.monotonic()

    while node.odom is None:
        rclpy.spin_once(node, timeout_sec=0.1)

        if time.monotonic() - start_time > 10:
            print("RESULT: FAIL - no localization state.")
            node.destroy_node()
            rclpy.shutdown()
            return

    current = (
        node.odom.pose.pose.position.x,
        node.odom.pose.pose.position.y,
    )

    print()
    print("Current EKF position:")
    print("  x:", current[0])
    print("  y:", current[1])

    lanelets = load_lanelets()

    if not lanelets:
        print("RESULT: FAIL - no lanelets parsed from map.")
        node.destroy_node()
        rclpy.shutdown()
        return

    nearest = min(
        lanelets,
        key=lambda l: min(
            point_segment_distance(current, a, b)
            for a, b in zip(
                l["centerline"][:-1],
                l["centerline"][1:]
            )
        ),
    )

    # ------------------------------------------------------
    # LONG-ROUTE FEASIBILITY TEST
    #
    # Instead of a ~33 m goal on lanelet 330, deliberately
    # target lanelet 344.  The Lanelet2 routing graph is:
    #
    #     330 -> 337 -> 344
    #
    # This gives path_generator substantially more forward
    # geometry to work with.
    # ------------------------------------------------------

    target_lane = next(
        l for l in lanelets
        if str(l["id"]) == "344"
    )

    centerline = target_lane["centerline"]

    # Pick a point well inside lanelet 344, not at a junction.
    target_idx = max(
        1,
        min(
            int(0.55 * (len(centerline) - 1)),
            len(centerline) - 2
        )
    )

    goal_x, goal_y = centerline[target_idx]

    next_x, next_y = centerline[target_idx + 1]

    yaw = math.atan2(
        next_y - goal_y,
        next_x - goal_x,
    )

    qz = math.sin(yaw / 2.0)
    qw = math.cos(yaw / 2.0)

    print()
    print("Nearest lanelet:", nearest["id"])
    print("Target lanelet:", target_lane["id"])
    print("Selected goal:")
    print("  x:", goal_x)
    print("  y:", goal_y)
    print("  yaw:", yaw)

    print()
    print("Waiting for /planning/set_waypoint_route...")

    if not node.client.wait_for_service(timeout_sec=10.0):
        print("RESULT: FAIL - route service unavailable.")
        node.destroy_node()
        rclpy.shutdown()
        return

    req = SetWaypointRoute.Request()

    # Use the bag/localization timestamp.
    req.header.stamp = node.odom.header.stamp
    req.header.frame_id = "map"

    req.goal_pose.position.x = goal_x
    req.goal_pose.position.y = goal_y
    req.goal_pose.position.z = node.odom.pose.pose.position.z

    req.goal_pose.orientation.z = qz
    req.goal_pose.orientation.w = qw

    req.waypoints = []

    req.uuid.uuid = [
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
        13, 14, 15, 16,
    ]

    req.allow_modification = True

    future = node.client.call_async(req)

    rclpy.spin_until_future_complete(
        node,
        future,
        timeout_sec=10.0,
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
        print("RESULT: FAIL - mission planner rejected route.")
        node.destroy_node()
        rclpy.shutdown()
        return

    # Route may arrive shortly after service response.
    start_time = time.monotonic()

    while node.route is None:
        rclpy.spin_once(node, timeout_sec=0.1)

        if time.monotonic() - start_time > 5:
            break

    if node.route is None:
        print()
        print(
            "RESULT: PARTIAL PASS - route service accepted goal, "
            "but /planning/route was not observed."
        )

    else:
        print()
        print("ROUTE:")
        print("  frame_id:", node.route.header.frame_id)
        print("  segments:", len(node.route.segments))
        print(
            "  start:",
            node.route.start_pose.position.x,
            node.route.start_pose.position.y,
        )
        print(
            "  goal:",
            node.route.goal_pose.position.x,
            node.route.goal_pose.position.y,
        )

        if len(node.route.segments) > 0:
            print()
            print(
                "RESULT: PASS - Driftmier Lanelet2 map + EKF "
                "localization successfully produced an Autoware route."
            )
        else:
            print()
            print(
                "RESULT: PARTIAL PASS - route published "
                "but contains zero lanelet segments."
            )

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
