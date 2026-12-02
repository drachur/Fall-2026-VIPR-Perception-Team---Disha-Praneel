#!/usr/bin/env python3

import copy
import math
import os
import xml.etree.ElementTree as ET

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped


MAP_PATH = os.path.expanduser(
    "~/driftmier_feasibility/autoware_map_aug05/lanelet2_map.osm"
)


def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def build_centerlines():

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

        ways[way.attrib["id"]] = [
            nd.attrib["ref"]
            for nd in way.findall("nd")
            if nd.attrib["ref"] in nodes
        ]

    centerlines = []

    for relation in root.findall("relation"):

        tags = {
            t.attrib["k"]: t.attrib["v"]
            for t in relation.findall("tag")
        }

        if tags.get("type") != "lanelet":
            continue

        left_id = None
        right_id = None

        for member in relation.findall("member"):

            if member.attrib.get("type") != "way":
                continue

            if member.attrib.get("role") == "left":
                left_id = member.attrib.get("ref")

            elif member.attrib.get("role") == "right":
                right_id = member.attrib.get("ref")

        if left_id not in ways or right_id not in ways:
            continue

        left = [nodes[x] for x in ways[left_id]]
        right = [nodes[x] for x in ways[right_id]]

        if len(left) < 2 or len(right) < 2:
            continue

        # Make boundary directions consistent.
        same = (
            distance(left[0], right[0])
            + distance(left[-1], right[-1])
        )

        reverse = (
            distance(left[0], right[-1])
            + distance(left[-1], right[0])
        )

        if reverse < same:
            right.reverse()

        n = min(len(left), len(right))

        centerline = [
            (
                (left[i][0] + right[i][0]) / 2.0,
                (left[i][1] + right[i][1]) / 2.0,
            )
            for i in range(n)
        ]

        centerlines.append(
            (relation.attrib["id"], centerline)
        )

    return centerlines


CENTERLINES = build_centerlines()


def segment_projection_distance(p, a, b):

    vx = b[0] - a[0]
    vy = b[1] - a[1]

    wx = p[0] - a[0]
    wy = p[1] - a[1]

    denom = vx * vx + vy * vy

    if denom < 1e-9:
        return distance(p, a)

    t = (wx * vx + wy * vy) / denom
    t = max(0.0, min(1.0, t))

    qx = a[0] + t * vx
    qy = a[1] + t * vy

    return math.hypot(
        p[0] - qx,
        p[1] - qy,
    )


def nearest_lane_heading(x, y):

    p = (x, y)

    best = None

    for lanelet_id, centerline in CENTERLINES:

        for i in range(len(centerline) - 1):

            a = centerline[i]
            b = centerline[i + 1]

            d = segment_projection_distance(
                p,
                a,
                b,
            )

            if best is None or d < best[0]:

                yaw = math.atan2(
                    b[1] - a[1],
                    b[0] - a[0],
                )

                best = (
                    d,
                    lanelet_id,
                    yaw,
                )

    return best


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

        self.first_pose = None
        self.init_remaining = 0
        self.count = 0

        self.create_timer(
            0.2,
            self.init_timer
        )


    def callback(self, msg):

        corrected = copy.deepcopy(msg)

        x = corrected.pose.pose.position.x
        y = corrected.pose.pose.position.y

        result = nearest_lane_heading(x, y)

        if result is not None:

            dist_to_lane, lanelet_id, yaw = result

            corrected.pose.pose.orientation.x = 0.0
            corrected.pose.pose.orientation.y = 0.0
            corrected.pose.pose.orientation.z = math.sin(yaw / 2.0)
            corrected.pose.pose.orientation.w = math.cos(yaw / 2.0)

            # Feasibility-only yaw covariance.
            if corrected.pose.covariance[35] <= 0.0:
                corrected.pose.covariance[35] = 0.05

            self.count += 1

            if self.count % 100 == 1:
                self.get_logger().info(
                    f'Lanelet {lanelet_id}: '
                    f'yaw={yaw:.3f} rad, '
                    f'distance={dist_to_lane:.2f} m'
                )

        self.pose_pub.publish(corrected)

        if self.first_pose is None:

            self.first_pose = corrected
            self.init_remaining = 10

            self.get_logger().info(
                'Received first GNSS pose with '
                'Lanelet2-derived heading; initializing EKF.'
            )


    def init_timer(self):

        if self.init_remaining > 0 and self.first_pose is not None:

            self.init_pub.publish(
                self.first_pose
            )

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
