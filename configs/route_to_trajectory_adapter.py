#!/usr/bin/env python3

import math
import os
import xml.etree.ElementTree as ET

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
)

from nav_msgs.msg import Odometry
from autoware_planning_msgs.msg import (
    LaneletRoute,
    Trajectory,
    TrajectoryPoint,
)


MAP_PATH = os.path.expanduser(
    "~/driftmier_feasibility/autoware_map_aug05/lanelet2_map.osm"
)


def dist(a, b):
    return math.hypot(
        a[0] - b[0],
        a[1] - b[1],
    )


def load_lanelets():

    root = ET.parse(MAP_PATH).getroot()

    nodes = {}

    for n in root.findall("node"):

        tags = {
            t.attrib["k"]: t.attrib["v"]
            for t in n.findall("tag")
        }

        if "local_x" in tags and "local_y" in tags:
            nodes[n.attrib["id"]] = (
                float(tags["local_x"]),
                float(tags["local_y"]),
            )

    ways = {}

    for w in root.findall("way"):

        pts = []

        for nd in w.findall("nd"):
            ref = nd.attrib["ref"]

            if ref in nodes:
                pts.append(nodes[ref])

        ways[w.attrib["id"]] = pts

    lanelets = {}

    for rel in root.findall("relation"):

        tags = {
            t.attrib["k"]: t.attrib["v"]
            for t in rel.findall("tag")
        }

        if tags.get("type") != "lanelet":
            continue

        left_id = None
        right_id = None

        for member in rel.findall("member"):

            if member.attrib.get("type") != "way":
                continue

            if member.attrib.get("role") == "left":
                left_id = member.attrib["ref"]

            elif member.attrib.get("role") == "right":
                right_id = member.attrib["ref"]

        if left_id not in ways or right_id not in ways:
            continue

        left = list(ways[left_id])
        right = list(ways[right_id])

        if len(left) < 2 or len(right) < 2:
            continue

        # Ensure both boundaries point in the same direction.
        normal = (
            dist(left[0], right[0])
            + dist(left[-1], right[-1])
        )

        flipped = (
            dist(left[0], right[-1])
            + dist(left[-1], right[0])
        )

        if flipped < normal:
            right.reverse()

        count = min(len(left), len(right))

        center = []

        for i in range(count):

            center.append(
                (
                    (left[i][0] + right[i][0]) / 2.0,
                    (left[i][1] + right[i][1]) / 2.0,
                )
            )

        lanelets[int(rel.attrib["id"])] = center

    return lanelets


LANELETS = load_lanelets()


class RouteToTrajectory(Node):

    def __init__(self):

        super().__init__("driftmier_route_to_trajectory")

        route_qos = QoSProfile(depth=1)
        route_qos.reliability = ReliabilityPolicy.RELIABLE
        route_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL

        self.route_sub = self.create_subscription(
            LaneletRoute,
            "/planning/route",
            self.route_callback,
            route_qos,
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            "/localization/kinematic_state",
            self.odom_callback,
            10,
        )

        self.pub = self.create_publisher(
            Trajectory,
            "/planning/trajectory",
            10,
        )

        self.route = None
        self.odom = None
        self.trajectory = None

        self.timer = self.create_timer(
            0.1,
            self.publish_trajectory,
        )

        self.get_logger().info(
            "Route -> Trajectory feasibility adapter READY"
        )


    def route_callback(self, msg):

        self.route = msg

        ids = [
            int(segment.preferred_primitive.id)
            for segment in msg.segments
        ]

        self.get_logger().info(
            f"Received route IDs: {ids}"
        )

        self.build_trajectory()


    def odom_callback(self, msg):

        self.odom = msg

        if self.trajectory is None and self.route is not None:
            self.build_trajectory()


    def build_trajectory(self):

        if self.route is None or self.odom is None:
            return

        route_ids = [
            int(segment.preferred_primitive.id)
            for segment in self.route.segments
        ]

        ego = (
            self.odom.pose.pose.position.x,
            self.odom.pose.pose.position.y,
        )

        z = self.odom.pose.pose.position.z

        path = []
        previous_end = None

        for lane_id in route_ids:

            if lane_id not in LANELETS:

                self.get_logger().error(
                    f"Lanelet {lane_id} not found in OSM"
                )

                return

            points = list(LANELETS[lane_id])

            # First lane: choose endpoint nearest the ego as start.
            if previous_end is None:

                if dist(ego, points[-1]) < dist(ego, points[0]):
                    points.reverse()

            # Later lanes: connect whichever endpoint is closest.
            else:

                if (
                    dist(previous_end, points[-1])
                    <
                    dist(previous_end, points[0])
                ):
                    points.reverse()

            if path and dist(path[-1], points[0]) < 0.5:
                points = points[1:]

            path.extend(points)

            if path:
                previous_end = path[-1]

        if len(path) < 2:

            self.get_logger().error(
                "Not enough path points."
            )

            return

        # Crop path to begin at the point nearest the current ego.
        nearest_idx = min(
            range(len(path)),
            key=lambda i: dist(ego, path[i]),
        )

        path = path[nearest_idx:]

        if len(path) < 2:

            self.get_logger().error(
                "Path became too short after ego cropping."
            )

            return

        # Cumulative distance.
        cumulative = [0.0]

        for i in range(1, len(path)):

            cumulative.append(
                cumulative[-1]
                + dist(path[i - 1], path[i])
            )

        total_length = cumulative[-1]

        msg = Trajectory()

        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()

        elapsed = 0.0
        previous_velocity = 2.0

        for i, (x, y) in enumerate(path):

            point = TrajectoryPoint()

            point.pose.position.x = x
            point.pose.position.y = y
            point.pose.position.z = z

            if i < len(path) - 1:

                dx = path[i + 1][0] - x
                dy = path[i + 1][1] - y

            else:

                dx = x - path[i - 1][0]
                dy = y - path[i - 1][1]

            yaw = math.atan2(dy, dx)

            point.pose.orientation.x = 0.0
            point.pose.orientation.y = 0.0
            point.pose.orientation.z = math.sin(yaw / 2.0)
            point.pose.orientation.w = math.cos(yaw / 2.0)

            remaining = total_length - cumulative[i]

            # Conservative 2 m/s feasibility trajectory.
            velocity = 2.0

            # Smoothly reduce speed over final 10 m.
            if remaining < 10.0:
                velocity = max(
                    0.0,
                    2.0 * remaining / 10.0,
                )

            if i == len(path) - 1:
                velocity = 0.0

            point.longitudinal_velocity_mps = velocity
            point.lateral_velocity_mps = 0.0
            point.acceleration_mps2 = 0.0
            point.heading_rate_rps = 0.0
            point.front_wheel_angle_rad = 0.0
            point.rear_wheel_angle_rad = 0.0

            if i > 0:

                ds = (
                    cumulative[i]
                    - cumulative[i - 1]
                )

                elapsed += ds / max(
                    previous_velocity,
                    0.5,
                )

            sec = int(elapsed)
            nanosec = int(
                (elapsed - sec) * 1e9
            )

            point.time_from_start.sec = sec
            point.time_from_start.nanosec = nanosec

            previous_velocity = max(
                velocity,
                0.5,
            )

            msg.points.append(point)

        self.trajectory = msg

        self.get_logger().info(
            f"BUILT TRAJECTORY: "
            f"{len(msg.points)} points, "
            f"{total_length:.1f} m, "
            f"route={route_ids}"
        )


    def publish_trajectory(self):

        if self.trajectory is None:
            return

        self.trajectory.header.stamp = \
            self.get_clock().now().to_msg()

        self.pub.publish(self.trajectory)


def main():

    rclpy.init()

    node = RouteToTrajectory()

    try:
        rclpy.spin(node)

    except (KeyboardInterrupt, ExternalShutdownException):
        pass

    finally:
        try:
            node.destroy_node()
        except Exception:
            pass

        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
