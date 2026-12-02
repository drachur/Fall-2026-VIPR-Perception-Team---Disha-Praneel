#!/usr/bin/env python3
"""Monitor the ego vehicle and collisions while Autoware drives CARLA.

Usage: python3 monitor_carla_run.py RUN_DIRECTORY
Start before recording/engagement. Wait for MONITOR READY. Stop with Ctrl+C
after ARRIVED and at least ten seconds of post-arrival recording.

Attaches one owned collision sensor and removes it on orderly shutdown.
Never ticks, changes world settings, reloads a map, moves the spectator, or
sends vehicle controls. Autoware remains the simulation's ticking client.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import signal
import threading
import time


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def snapshot_row(snapshot, ego_id):
    state = snapshot.find(ego_id)
    if state is None:
        raise RuntimeError("The ego actor is missing from a fresh simulation snapshot")
    transform, velocity = state.get_transform(), state.get_velocity()
    p, r = transform.location, transform.rotation
    row = {"received_utc": utc_now(), "frame": snapshot.frame,
           "simulation_seconds": snapshot.timestamp.elapsed_seconds,
           "x": p.x, "y": p.y, "z": p.z,
           "roll": r.roll, "pitch": r.pitch, "yaw": r.yaw,
           "speed_mps": math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)}
    if not all(math.isfinite(value) for value in row.values() if isinstance(value, (int, float))):
        raise RuntimeError("Non-finite vehicle or clock measurement")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    args = parser.parse_args()
    root = args.run_directory.expanduser().resolve()
    if not root.is_dir():
        parser.error("Create the run directory first")
    names = ("carla_collisions.jsonl", "carla_vehicle.jsonl", "carla_monitor_ready.json", "carla_monitor_summary.json")
    if any((root / name).exists() for name in names):
        parser.error("This directory already contains CARLA monitor output; use a new run directory")

    stop = threading.Event()
    previous_handlers = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(signum, lambda *_: stop.set())
    queue = SimpleQueue()
    summary = {"started_utc": utc_now(), "ready": False, "monitor_complete": False,
               "collision_event_count": 0, "callback_errors": [], "errors": [],
               "vehicle_samples": 0, "peak_speed_mps": 0.0, "max_observed_frame_gap": 0,
               "scope": "CARLA ego observations and collision sensor events only. Compare coverage with the rosbag autonomous interval; arrival, MRM, and video are assessed separately."}
    sensor = None
    first = last = None

    def on_collision(event):
        try:
            impulse = event.normal_impulse
            queue.put({"received_utc": utc_now(), "frame": event.frame,
                       "simulation_seconds": event.timestamp,
                       "ego_id": event.actor.id, "other_actor_id": event.other_actor.id,
                       "other_actor_type": event.other_actor.type_id,
                       "normal_impulse": {"x": impulse.x, "y": impulse.y, "z": impulse.z}})
        except Exception as exc:
            queue.put({"callback_error": f"{type(exc).__name__}: {exc}"})

    try:
        with (root / names[0]).open("x", encoding="utf-8", buffering=1) as collisions, \
             (root / names[1]).open("x", encoding="utf-8", buffering=1) as telemetry:

            def drain():
                while True:
                    try:
                        event = queue.get_nowait()
                    except Empty:
                        return
                    if "callback_error" in event:
                        summary["callback_errors"].append(event["callback_error"])
                        print("COLLISION CALLBACK ERROR:", event["callback_error"], flush=True)
                    else:
                        try:
                            collisions.write(json.dumps(event, allow_nan=False) + "\n")
                        except (TypeError, ValueError) as exc:
                            summary["callback_errors"].append(f"Could not serialize collision: {exc}")
                            continue
                        summary["collision_event_count"] += 1
                        print(f"COLLISION: frame={event['frame']} other={event['other_actor_type']}", flush=True)

            try:
                import carla
                client = carla.Client(args.host, args.port)
                client.set_timeout(15.0)
                world = client.get_world()
                world.wait_for_tick(15.0)
                world.wait_for_tick(15.0)
                egos = [v for v in world.get_actors().filter("vehicle.*")
                        if v.attributes.get("role_name") == "ego_vehicle"]
                if len(egos) != 1:
                    raise RuntimeError(f"Expected one ego_vehicle; found {len(egos)}")
                ego = egos[0]
                summary.update({"ego_id": ego.id, "ego_type": ego.type_id,
                                "client_version": client.get_client_version(),
                                "server_version": client.get_server_version(),
                                "map": world.get_map().name})
                if summary["client_version"] != "0.9.15" or summary["server_version"] != "0.9.15":
                    raise RuntimeError("This demo expects CARLA client and server 0.9.15")
                if summary["map"].split("/")[-1] != "Town01":
                    raise RuntimeError("Expected Town01")
                initial = snapshot_row(world.wait_for_tick(15.0), ego.id)
                if initial["speed_mps"] > 0.1:
                    raise RuntimeError("Start the monitor while the ego vehicle is stopped")
                sensor = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"),
                                           carla.Transform(), attach_to=ego)
                sensor.listen(on_collision)
                snapshot = world.wait_for_tick(15.0)
                listening = sensor.is_listening
                if callable(listening):
                    listening = listening()
                if not listening or not sensor.is_alive:
                    raise RuntimeError("Collision sensor is not active and listening")
                first = snapshot_row(snapshot, ego.id)
                if stop.is_set():
                    raise RuntimeError("Stopped before monitor startup finished")
                summary.update({"ready": True, "sensor_id": sensor.id,
                                "coverage_start": first, "ready_utc": utc_now()})
                with (root / names[2]).open("x", encoding="utf-8") as stream:
                    json.dump(summary, stream, indent=2, allow_nan=False)
                    stream.write("\n")
                print(f"MONITOR READY: ego={ego.id}, collision_sensor={sensor.id}, frame={first['frame']}", flush=True)
                print(f"Evidence directory: {root}", flush=True)
                print("Keep this terminal running through arrival and the post-arrival recording period.", flush=True)

                while not stop.is_set():
                    row = snapshot_row(snapshot, ego.id)
                    if last is not None:
                        if row["frame"] <= last["frame"] or row["simulation_seconds"] <= last["simulation_seconds"]:
                            raise RuntimeError("Simulation frame/time did not advance monotonically")
                        summary["max_observed_frame_gap"] = max(summary["max_observed_frame_gap"], row["frame"] - last["frame"])
                    if not sensor.is_alive:
                        raise RuntimeError("Owned collision sensor disappeared")
                    telemetry.write(json.dumps(row, allow_nan=False) + "\n")
                    summary["vehicle_samples"] += 1
                    summary["peak_speed_mps"] = max(summary["peak_speed_mps"], row["speed_mps"])
                    last = row
                    drain()
                    snapshot = world.wait_for_tick(10.0)
                summary["stopped_by_user"] = True
            except Exception as exc:
                summary["errors"].append(f"{type(exc).__name__}: {exc}")
                print("MONITOR ERROR:", summary["errors"][-1], flush=True)
            finally:
                if sensor is not None:
                    try:
                        sensor.stop()
                    except Exception as exc:
                        summary["errors"].append(f"Sensor stop: {exc}")
                    time.sleep(0.2)
                    try:
                        if not sensor.destroy():
                            summary["errors"].append("Owned sensor destruction returned false")
                    except Exception as exc:
                        summary["errors"].append(f"Sensor cleanup: {exc}")
                drain()
    except Exception as exc:
        summary["errors"].append(f"Evidence output failure: {type(exc).__name__}: {exc}")
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)

    summary["finished_utc"] = utc_now()
    summary["coverage_end"] = last
    summary["monitor_complete"] = bool(summary["ready"] and summary.get("stopped_by_user")
                                        and summary["vehicle_samples"] >= 2
                                        and not summary["errors"] and not summary["callback_errors"])
    if summary["collision_event_count"]:
        summary["collision_result"] = "COLLISION_EVENTS_OBSERVED"
    elif summary["monitor_complete"]:
        summary["collision_result"] = "NO_COLLISION_EVENTS_OBSERVED"
    else:
        summary["collision_result"] = "INCOMPLETE"
    try:
        with (root / names[3]).open("x", encoding="utf-8") as stream:
            json.dump(summary, stream, indent=2, allow_nan=False)
            stream.write("\n")
    except OSError as exc:
        print(f"Could not save summary: {exc}", flush=True)
        return 2
    print("Monitor complete:", summary["monitor_complete"], flush=True)
    print("Collision result:", summary["collision_result"], flush=True)
    print("Collision events:", summary["collision_event_count"], flush=True)
    print("Peak CARLA speed:", summary["peak_speed_mps"], "m/s", flush=True)
    print("Saved:", root / names[3], flush=True)
    return 2 if not summary["monitor_complete"] else (1 if summary["collision_event_count"] else 0)


if __name__ == "__main__":
    raise SystemExit(main())
