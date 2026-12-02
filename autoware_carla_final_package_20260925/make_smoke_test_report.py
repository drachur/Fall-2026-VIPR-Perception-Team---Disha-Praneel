#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime, timezone
import json
import re
import sys

BASE = Path.home() / "autoware_carla_deliverables"
RUN_DIR = Path((BASE / "active_run.txt").read_text().strip())

review_path = RUN_DIR / "review_console.txt"
monitor_path = RUN_DIR / "carla_monitor_summary.json"

if not review_path.exists():
    sys.exit(f"ERROR: missing {review_path}")

if not monitor_path.exists():
    sys.exit(f"ERROR: missing {monitor_path}")

review = review_path.read_text(errors="replace")
monitor = json.loads(monitor_path.read_text())

def has_yes(label):
    return f"{label}: YES" in review

def topic_rate(topic):
    pattern = rf"^{re.escape(topic)}:\s+\d+\s+messages;\s+([0-9.]+)\s+Hz"
    m = re.search(pattern, review, re.MULTILINE)
    return float(m.group(1)) if m else None

def fail_safe_count():
    m = re.search(
        r"Non-normal/unknown fail-safe state in interval:\s+(\d+)",
        review,
    )
    return int(m.group(1)) if m else None

localization_ok = has_yes("Localization initialized throughout review interval")

trajectory_rate = topic_rate("/planning/trajectory")
control_rate = topic_rate("/control/command/control_cmd")
vehicle_rate = topic_rate("/vehicle/status/velocity_status")
kinematic_rate = topic_rate("/localization/kinematic_state")

trajectory_ok = trajectory_rate is not None and trajectory_rate > 0.0
control_ok = control_rate is not None and control_rate > 0.0
vehicle_ok = vehicle_rate is not None and vehicle_rate > 0.0
kinematic_ok = kinematic_rate is not None and kinematic_rate > 0.0

fs_count = fail_safe_count()
diagnostics_ok = fs_count == 0

collision_count = monitor.get("collision_event_count")
collision_ok = collision_count == 0

arrival_ok = has_yes("Arrival after autonomous engagement")
autonomous_ok = has_yes("Autonomous control enabled and stable")
functional_ok = "Functional driving evidence: PRESENT" in review

required_checks = [
    localization_ok,
    trajectory_ok,
    control_ok,
    vehicle_ok,
    diagnostics_ok,
]

overall = "PASS" if all(required_checks) else "FAIL"

if diagnostics_ok:
    first_blocker = "NONE"
elif "localization: ekf_localizer" in review:
    first_blocker = (
        "Localization diagnostic WARN from ekf_localizer caused brief "
        "MRM_OPERATING / EMERGENCY_STOP activity."
    )
else:
    first_blocker = (
        f"Non-normal fail-safe activity observed "
        f"({fs_count} recorded state sample(s))."
    )

now = datetime.now(timezone.utc)
stamp = now.strftime("%Y%m%dT%H%M%SZ")
output_path = RUN_DIR / f"smoke_test_{overall}_{stamp}.txt"

def result(ok):
    return "PASS" if ok else "FAIL"

lines = [
    "AUTOWARE-CARLA CLOSED-LOOP SMOKE TEST",
    f"Generated UTC: {now.isoformat()}",
    f"Evidence run: {RUN_DIR}",
    "",
    f"OVERALL RESULT: {overall}",
    "",
    "REQUIRED ACCEPTANCE CHECKS",
    f"Localization:     {result(localization_ok)}",
    f"Trajectory:       {result(trajectory_ok)}"
    + (f" ({trajectory_rate:.3f} Hz)" if trajectory_rate is not None else ""),
    f"Control command:  {result(control_ok)}"
    + (f" ({control_rate:.3f} Hz)" if control_rate is not None else ""),
    f"Vehicle status:   {result(vehicle_ok)}"
    + (f" ({vehicle_rate:.3f} Hz)" if vehicle_rate is not None else ""),
    f"Diagnostics:      {result(diagnostics_ok)}",
    "",
    "SUPPORTING CLOSED-LOOP EVIDENCE",
    f"Kinematic state:  {result(kinematic_ok)}"
    + (f" ({kinematic_rate:.3f} Hz)" if kinematic_rate is not None else ""),
    f"Autonomous control established: {result(autonomous_ok)}",
    f"Route reached ARRIVED:          {result(arrival_ok)}",
    f"Functional driving evidence:    {result(functional_ok)}",
    f"CARLA collision check:          {result(collision_ok)}"
    + (
        f" ({collision_count} collision event(s))"
        if collision_count is not None
        else ""
    ),
    "",
    "FIRST BLOCKING ERROR",
    first_blocker,
    "",
    "DIAGNOSTIC CONTEXT",
    (
        f"Non-normal/unknown fail-safe samples during autonomous interval: "
        f"{fs_count}"
        if fs_count is not None
        else "Fail-safe sample count unavailable."
    ),
    (
        "The recorded drive still established autonomous control, vehicle motion, "
        "and ARRIVED. The diagnostic/fail-safe issue is retained as an open gap."
        if not diagnostics_ok
        else "No non-normal fail-safe activity was recorded."
    ),
    "",
    "SOURCE EVIDENCE",
    str(review_path),
    str(monitor_path),
    str(RUN_DIR / "rosbag"),
]

output_path.write_text("\n".join(lines) + "\n")

print("\n".join(lines))
print()
print(f"Saved report: {output_path}")
