#!/usr/bin/env python3
"""Read-only CARLA Town01 fixed-spawn check; saves timestamped JSON evidence.

Run after the car has settled, before setting a route or driving:
    python3 check_carla_spawn.py --label restart_1

Requires the workstation's CARLA 0.9.15 Python API. Does not tick the world,
change simulator settings, spawn actors, or send vehicle controls. Autoware
must already be advancing the synchronous simulation. This is a CARLA spawn
check, not a ROS localization, collision, or autonomous-driving acceptance test.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys


SPAWN_STRING = "229.781677,2.020112,0.300000,0.000000,0.000000,-0.000092"
EXPECTED = {"x": 229.781677, "y": 2.020112, "yaw": -0.000092}


def json_safe(value):
    """Retain failed non-finite measurements as text in standards-compliant JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def assess(data):
    """Check observations, failing closed when required data is absent."""
    checks = []

    def add(name, passed, detail):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    add("CARLA versions", data["client_version"] == data["server_version"] == "0.9.15",
        f"client={data['client_version']}, server={data['server_version']}")
    add("Town01 map", data["map"].split("/")[-1] == "Town01", data["map"])
    delta = data["fixed_delta_seconds"]
    add("Synchronous 0.05 s steps", data["synchronous_mode"] and delta is not None
        and math.isfinite(delta) and abs(delta - 0.05) < 1e-6,
        f"sync={data['synchronous_mode']}, fixed_delta_seconds={delta}")
    frames = data["frames"]
    add("Fresh advancing frames", len(frames) >= 2
        and all(b["frame"] > a["frame"] and b["simulation_seconds"] > a["simulation_seconds"]
                for a, b in zip(frames, frames[1:])), str(frames))
    egos = data["egos"]
    add("Exactly one ego_vehicle", len(egos) == 1, f"ego count={len(egos)}")
    if len(egos) != 1:
        return checks
    ego = egos[0]
    add("Prius blueprint", ego["type"] == "vehicle.toyota.prius", ego["type"])
    pose = ego.get("pose")
    if pose is None:
        add("Ego in received snapshot", False, "Actor state missing from the fresh snapshot")
        return checks
    finite = all(math.isfinite(v) for v in pose.values()) and math.isfinite(ego["speed_mps"])
    add("Finite pose and velocity", finite, "All pose/velocity values must be finite")
    if not finite:
        return checks
    error_xy = math.hypot(pose["x"] - EXPECTED["x"], pose["y"] - EXPECTED["y"])
    error_yaw = abs((pose["yaw"] - EXPECTED["yaw"] + 180) % 360 - 180)
    add("Fixed spawn XY", error_xy <= 0.5, f"error={error_xy:.6f} m; tolerance=0.5 m")
    add("Fixed spawn heading", error_yaw <= 2.0, f"error={error_yaw:.6f} deg; tolerance=2 deg")
    add("Settled on this road", -0.1 <= pose["z"] <= 0.2
        and abs(pose["roll"]) <= 2.0 and abs(pose["pitch"]) <= 2.0,
        f"z={pose['z']:.6f} m, roll={pose['roll']:.6f} deg, pitch={pose['pitch']:.6f} deg")
    add("Stationary", ego["speed_mps"] <= 0.1, f"speed={ego['speed_mps']:.6f} m/s; limit=0.1 m/s")
    return checks


def observe(host, port, timeout):
    import carla

    client = carla.Client(host, port)
    client.set_timeout(timeout)
    world = client.get_world()
    # A new client's actor cache can be empty until it receives a frame.
    snapshots = [world.wait_for_tick(timeout) for _ in range(2)]
    actors = world.get_actors()
    vehicles = list(actors.filter("vehicle.*"))
    egos = [v for v in vehicles if v.attributes.get("role_name") == "ego_vehicle"]
    # Use a subsequent snapshot for coherent pose and velocity observations.
    snapshot = world.wait_for_tick(timeout)
    snapshots.append(snapshot)
    settings = world.get_settings()
    data = {
        "client_version": client.get_client_version(),
        "server_version": client.get_server_version(),
        "map": world.get_map().name,
        "synchronous_mode": settings.synchronous_mode,
        "fixed_delta_seconds": settings.fixed_delta_seconds,
        "actor_count": len(actors),
        "vehicle_count": len(vehicles),
        "frames": [{"frame": s.frame, "simulation_seconds": s.timestamp.elapsed_seconds}
                   for s in snapshots],
        "egos": [],
    }
    for ego in egos:
        record = {"id": ego.id, "type": ego.type_id, "role": "ego_vehicle", "pose": None}
        state = snapshot.find(ego.id)
        if state is not None:
            transform, velocity = state.get_transform(), state.get_velocity()
            p, r = transform.location, transform.rotation
            record["pose"] = {"x": p.x, "y": p.y, "z": p.z,
                              "roll": r.roll, "pitch": r.pitch, "yaw": r.yaw}
            record["speed_mps"] = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
        data["egos"].append(record)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="spawn_check", help="For example restart_1 or restart_2")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=15.0)
    parser.add_argument("--output-dir", type=Path,
                        default=Path.home() / "autoware_carla_deliverables/evidence/spawn_checks")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive finite number")
    started = datetime.now(timezone.utc)
    report = {
        "schema_version": 1, "started_utc": started.isoformat(), "label": args.label,
        "endpoint": {"host": args.host, "port": args.port},
        "expected_spawn_string": SPAWN_STRING,
        "scope": "CARLA fixed-spawn check only; ROS parameters, localization, route, collision absence, and driving are not assessed.",
        "status": "ERROR", "checks": [],
    }
    try:
        report["observations"] = observe(args.host, args.port, args.timeout)
        report["checks"] = assess(report["observations"])
        report["status"] = "PASS" if report["checks"] and all(c["passed"] for c in report["checks"]) else "FAIL"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    for check in report["checks"]:
        print(f"{'PASS' if check['passed'] else 'FAIL'}  {check['name']}: {check['detail']}")
    if "error" in report:
        print("ERROR:", report["error"])
    print("CARLA SPAWN CHECK:", report["status"])
    print(report["scope"])
    try:
        output = args.output_dir.expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        label = re.sub(r"[^A-Za-z0-9_-]", "_", args.label)[:80] or "spawn_check"
        destination = output / (started.strftime("%Y%m%dT%H%M%S_%fZ_") + label + ".json")
        with destination.open("x", encoding="utf-8") as stream:
            json.dump(json_safe(report), stream, indent=2, allow_nan=False)
            stream.write("\n")
        print("Saved:", destination)
    except (OSError, ValueError) as exc:
        print(f"Could not save complete evidence: {exc}", file=sys.stderr)
        return 2
    return {"PASS": 0, "FAIL": 1, "ERROR": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
