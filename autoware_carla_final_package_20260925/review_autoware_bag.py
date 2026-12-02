#!/usr/bin/env python3
"""Review an Autoware rosbag offline using its installed ROS message definitions.

Source ROS and the same Autoware workspace that recorded the bag, then run:
    python3 review_autoware_bag.py /path/to/run/rosbag

This reads serialized data only. It does not initialize a ROS node, play the
bag, publish controls, or connect to CARLA. It is an evidence review, not a
complete live smoke test or a collision/diagnostic-graph acceptance test.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import math
import sys


INIT = ("UNKNOWN", "UNINITIALIZED", "INITIALIZING", "INITIALIZED")
STATE_TOPICS = {
    "/localization/initialization_state": ("state", INIT),
    "/api/localization/initialization_state": ("state", INIT),
    "/api/routing/state": ("state", ("UNKNOWN", "UNSET", "SET", "ARRIVED", "CHANGING")),
    "/api/operation_mode/state": ("mode", ("UNKNOWN", "STOP", "AUTONOMOUS", "LOCAL", "REMOTE")),
    "/api/motion/state": ("state", ("UNKNOWN", "STOPPED", "STARTING", "MOVING")),
    "/api/fail_safe/mrm_state": ("state", ("UNKNOWN", "NORMAL", "MRM_OPERATING", "MRM_SUCCEEDED", "MRM_FAILED")),
}
PERIODIC = (
    "/localization/kinematic_state", "/planning/trajectory",
    "/control/command/control_cmd", "/vehicle/status/velocity_status",
)
MODE = "/api/operation_mode/state"
ROUTING = "/api/routing/state"
MRM = "/api/fail_safe/mrm_state"
VELOCITY = "/vehicle/status/velocity_status"
ROUTE = "/planning/mission_planning/route"


def severity_level(value):
    """Normalize ROS severity fields represented as integers or single bytes."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        if len(value) != 1:
            raise ValueError(f"Expected one severity byte, got {len(value)}")
        return int.from_bytes(value, byteorder="little")
    return int(value)


def enum_name(message, field, candidates):
    value = getattr(message, field)
    return next((name for name in candidates if getattr(message, name, None) == value), str(value))


def window_states(events, topic, start, end):
    """Include the last preceding state: latched state continues into a window."""
    selected = [event for event in events if event["topic"] == topic]
    preceding = [event for event in selected if event["time"] <= start]
    inside = [event for event in selected if start < event["time"] <= end]
    return preceding[-1:] + inside


def review(bag):
    try:
        import rosbag2_py
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.utilities import get_message
    except ImportError as exc:
        raise RuntimeError(
            "Source /opt/ros/humble/setup.bash and ~/autoware/install/setup.bash, "
            "then run this with the workstation's ROS-compatible Python."
        ) from exc

    def open_reader():
        reader = rosbag2_py.SequentialReader()
        reader.open(
            rosbag2_py.StorageOptions(uri=str(bag), storage_id="sqlite3"),
            rosbag2_py.ConverterOptions("cdr", "cdr"),
        )
        return reader

    reader = open_reader()
    types = {topic.name: topic.type for topic in reader.get_all_topics_and_types()}
    classes = {}

    def decode(topic, data):
        if topic not in classes:
            classes[topic] = get_message(types[topic])
        return deserialize_message(data, classes[topic])

    counts, bounds = Counter(), {}
    events, velocities, goals = [], [], []
    first_ns = last_ns = None
    nonfinite_velocities = 0
    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        if first_ns is None:
            first_ns = timestamp
        last_ns = timestamp
        seconds = (timestamp - first_ns) / 1e9
        counts[topic] += 1
        if topic not in bounds:
            bounds[topic] = [timestamp, timestamp]
        bounds[topic][1] = timestamp
        if topic in STATE_TOPICS:
            msg = decode(topic, data)
            field, names = STATE_TOPICS[topic]
            event = {"time": seconds, "topic": topic, "label": enum_name(msg, field, names)}
            if topic == MODE:
                event["enabled"] = bool(msg.is_autoware_control_enabled)
                event["transition"] = bool(msg.is_in_transition)
            if topic == MRM:
                event["behavior"] = enum_name(msg, "behavior", ("UNKNOWN", "NONE", "EMERGENCY_STOP", "COMFORTABLE_STOP", "PULL_OVER"))
            events.append(event)
        elif topic == VELOCITY:
            speed = float(decode(topic, data).longitudinal_velocity)
            if math.isfinite(speed):
                velocities.append((seconds, speed))
            else:
                nonfinite_velocities += 1
        elif topic == ROUTE:
            msg = decode(topic, data)
            pose = msg.goal_pose
            goals.append((seconds, msg.header.frame_id,
                          (pose.position.x, pose.position.y, pose.position.z),
                          (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)))
    del reader
    if first_ns is None:
        raise RuntimeError("The bag contains no messages.")

    duration = (last_ns - first_ns) / 1e9
    starts = [event["time"] for event in events if event["topic"] == MODE
              and event["label"] == "AUTONOMOUS" and event["enabled"] and not event["transition"]]
    start = min(starts) if starts else None
    arrivals = [event["time"] for event in events if event["topic"] == ROUTING
                and event["label"] == "ARRIVED" and start is not None and event["time"] >= start]
    arrival = min(arrivals) if arrivals else None
    end = arrival if arrival is not None else duration
    scope_start = start if start is not None else 0.0
    scope_name = "first stable autonomous mode through first arrival (or recording end)" if start is not None else "entire recording; no stable autonomous mode observed"
    speed_samples = [value for seconds, value in velocities if scope_start <= seconds <= end]
    peak = max((abs(value) for value in speed_samples), default=None)
    mrm_events = window_states(events, MRM, scope_start, end)
    nonnormal_mrm = [event for event in mrm_events if event["label"] != "NORMAL" or event.get("behavior") != "NONE"]
    initialization = window_states(events, "/api/localization/initialization_state", scope_start, end)
    initialized = (bool(initialization) and initialization[0]["time"] <= scope_start
                   and all(event["label"] == "INITIALIZED" for event in initialization))
    other_modes = [event for event in window_states(events, MODE, scope_start, end)
                   if event["label"] in ("LOCAL", "REMOTE") or not event.get("enabled", False)]
    functional = start is not None and arrival is not None and peak is not None and peak > 0.1 and initialized

    # A second pass restricts diagnostics to the actual review interval.
    # Console ERROR logs are listed, not automatically classified as critical faults.
    diagnostics, logs = {}, Counter()
    reader = open_reader()
    reader.set_filter(rosbag2_py.StorageFilter(topics=["/diagnostics", "/rosout"]))
    while reader.has_next():
        topic, data, timestamp = reader.read_next()
        seconds = (timestamp - first_ns) / 1e9
        if not scope_start <= seconds <= end:
            continue
        msg = decode(topic, data)
        if topic == "/diagnostics":
            for status in msg.status:
                level = severity_level(status.level)
                if level == 0:
                    continue
                key = (level, status.name, status.hardware_id)
                record = diagnostics.setdefault(key, {"count": 0, "first": seconds, "last": seconds, "messages": []})
                record["count"] += 1
                record["last"] = seconds
                if status.message not in record["messages"]:
                    record["messages"].append(status.message)
        elif topic == "/rosout":
            level = severity_level(msg.level)
            if level >= severity_level(msg.WARN):
                logs[(level, msg.name, msg.msg)] += 1
    del reader

    now = datetime.now(timezone.utc)
    lines = [
        "AUTOWARE-CARLA RECORDED RUN REVIEW",
        f"Generated (UTC): {now.isoformat()}",
        f"Bag: {bag}",
        f"Recorded duration: {duration:.3f} s; messages: {sum(counts.values())}; topics: {len(counts)}",
        "This is an offline evidence review, not a full smoke-test PASS.",
        "",
        "FUNCTIONAL EVIDENCE",
        f"Autonomous control enabled and stable: {'YES' if start is not None else 'NOT OBSERVED'}",
        f"Arrival after autonomous engagement: {'YES' if arrival is not None else 'NOT OBSERVED'}",
        f"Localization initialized throughout review interval: {'YES' if initialized else 'NOT ESTABLISHED'}",
        f"Functional driving evidence: {'PRESENT' if functional else 'INCOMPLETE'}",
        f"Review interval: +{scope_start:.3f} to +{end:.3f} recorded seconds; {scope_name}",
        f"Peak absolute longitudinal speed in interval: {peak:.3f} m/s ({peak * 3.6:.2f} km/h)" if peak is not None else "Speed evidence: MISSING",
        f"Last recorded longitudinal speed: {velocities[-1][1]:.4f} m/s" if velocities else "Final speed: MISSING",
        f"Non-finite velocity samples: {nonfinite_velocities}",
        f"Local/remote mode or disabled Autoware control in interval: {len(other_modes)} state sample(s)",
        f"Non-normal/unknown fail-safe state in interval: {len(nonnormal_mrm)} state sample(s)" if mrm_events else "Fail-safe state evidence: MISSING",
        "Fail-safe sample counts are not counts of distinct emergency episodes.",
        "",
        "PERIODIC TOPICS",
        "Rates use first/last bag receipt timestamps, not simulation-clock timestamps; they are not configured-rate compliance checks.",
    ]
    for topic in PERIODIC:
        count = counts[topic]
        span = (bounds[topic][1] - bounds[topic][0]) / 1e9 if topic in bounds else 0.0
        rate = f"{(count - 1) / span:.3f} Hz" if count > 1 and span > 0 else "not measurable"
        lines.append(f"{topic}: {count} messages; {rate}")
    lines.extend(["", "RECORDED GOAL POSES", "Quaternions are x,y,z,w; positions are x,y,z in the stated ROS frame."])
    for seconds, frame, position, orientation in goals:
        lines.append(f"+{seconds:.3f}s frame={frame!r} position={position} orientation={orientation}")
    if not goals:
        lines.append("No route goal was recorded.")
    lines.extend(["", "STATE TIMELINE (ENTIRE RECORDING)"])
    for event in events:
        extra = " ".join(f"{key}={event[key]}" for key in ("enabled", "transition", "behavior") if key in event)
        lines.append(f"+{event['time']:9.3f}s {event['topic']}: {event['label']} {extra}".rstrip())
    lines.extend(["", "NON-OK DIAGNOSTICS DURING REVIEW INTERVAL", "Counts represent status samples, not distinct incidents."])
    if not diagnostics:
        lines.append("None observed in received diagnostic messages." if counts["/diagnostics"] else "No diagnostics were recorded.")
    for (level, name, hardware), record in sorted(diagnostics.items(), key=lambda item: (-item[0][0], item[0][1], item[0][2])):
        severity = {1: "WARN", 2: "ERROR", 3: "STALE"}.get(level, str(level))
        lines.append(f"{severity} {name!r} hardware={hardware!r}: {record['count']} samples, +{record['first']:.3f} to +{record['last']:.3f}s")
        lines.extend(f"  {message}" for message in record["messages"])
    lines.extend(["", "WARN/ERROR/FATAL CONSOLE LOGS DURING REVIEW INTERVAL", "Log severity alone does not establish a critical system fault."])
    if not logs:
        lines.append("None observed." if counts["/rosout"] else "No rosout messages were recorded.")
    for (level, name, message), count in sorted(logs.items(), key=lambda item: (-item[0][0], item[0][1], item[0][2])):
        severity = {30: "WARN", 40: "ERROR", 50: "FATAL"}.get(level, str(level))
        lines.append(f"{severity} {name} ({count} messages): {message}")
    lines.extend([
        "", "LIMITS OF THIS REVIEW",
        "Video, collision absence, diagnostic graph structure, rate thresholds, timing gaps, and second-person reproduction are not established here.",
        "Diagnostics already active before the interval may not be repeated within it; diagnostic graph state requires a separate check.",
        "Review any fail-safe activity or ERROR/STALE diagnostic statuses before calling this a clean run.",
        "Only the first stable autonomous-to-arrival interval is assessed; the full state timeline is retained above.",
    ])
    return "\n".join(lines) + "\n", now


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bag", type=Path, help="rosbag directory containing metadata.yaml")
    args = parser.parse_args()
    bag = args.bag.expanduser().resolve()
    if not (bag / "metadata.yaml").is_file():
        parser.error(f"No metadata.yaml found in {bag}")
    try:
        report, now = review(bag)
        destination = bag.parent / ("run_review_" + now.strftime("%Y%m%dT%H%M%S_%fZ") + ".txt")
        with destination.open("x", encoding="utf-8") as stream:
            stream.write(report)
        print(report)
        print(f"Saved report: {destination}")
    except Exception as exc:
        print(f"Review failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
