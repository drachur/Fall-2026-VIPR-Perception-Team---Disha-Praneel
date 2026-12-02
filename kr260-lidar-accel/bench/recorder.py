"""Benchmark run recorder: one fixed format for every latency/power measurement.

Usage (see bench/bench_raster_cpu.py for a complete example):

    rec = Run(model="interfuser", pipeline="raster=cpu_numpy", warmup=50, measured=500)
    with rec:                         # starts power sampling, captures idle power first
        for frame in frames:
            with rec.frame():         # end-to-end span = one frame
                with rec.stage("raster"):
                    ...
    print(rec.summary["e2e_ms"]["p50"])

Every run writes results/runs/<run_id>/{env.json, manifest.yaml, latency.csv, power.csv,
summary.json} and appends one row to results/results.csv (columns in RESULT_COLUMNS).
'Official' runs refuse to start unless the manifest's board and measurement_protocol fields are
filled, and must use the manifest's warmup/measured frame counts.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as _dt
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

from . import minyaml
from .power import PowerSampler, energy_j, make_reader, mean_power

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "manifest" / "run_manifest.yaml"
DEFAULT_RESULTS = ROOT / "results"

RESULT_COLUMNS = [
    "run_id", "utc", "official", "manifest_version", "manifest_sha256", "host", "model",
    "pipeline", "batch", "n_warmup", "n_measured",
    "e2e_mean_ms", "e2e_std_ms", "e2e_p50_ms", "e2e_p90_ms", "e2e_p99_ms", "e2e_max_ms", "fps",
    "power_source", "power_idle_w", "power_active_w", "energy_per_frame_mj",
    "dyn_energy_per_frame_mj", "power_samples", "stage_p50_ms", "notes",
]

OFFICIAL_REQUIRED = [
    "board.os_image", "board.kernel", "board.boot_firmware", "board.app_overlay",
    "board.dpu_arch_json", "board.dpu_fingerprint", "board.vart_xir_version", "board.power_mode",
    "measurement_protocol.warmup_frames", "measurement_protocol.measured_frames",
    "measurement_protocol.latency_boundary", "measurement_protocol.power_boundary",
]


def _get(d: dict, dotted: str):
    for k in dotted.split("."):
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def check_manifest(manifest: dict) -> list[str]:
    """Return the dotted names of required fields that are still null/empty."""
    return [k for k in OFFICIAL_REQUIRED if _get(manifest, k) in (None, "", [], {})]


def percentile(xs: list[float], q: float) -> float:
    """Linear-interpolated percentile (numpy's default 'linear' method)."""
    s = sorted(xs)
    if not s:
        return float("nan")
    pos = (len(s) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def stats_ms(durs_ns: list[int]) -> dict:
    ms = [d / 1e6 for d in durs_ns]
    n = len(ms)
    if n == 0:
        return {"n": 0}
    mean = sum(ms) / n
    std = (sum((x - mean) ** 2 for x in ms) / (n - 1)) ** 0.5 if n > 1 else 0.0
    return {"n": n, "mean": mean, "std": std, "min": min(ms), "max": max(ms),
            "p50": percentile(ms, 50), "p90": percentile(ms, 90), "p99": percentile(ms, 99)}


def _read(path: str) -> str | None:
    try:
        return open(path).read().strip().replace("\x00", "")
    except OSError:
        return None


def collect_env() -> dict:
    env = {
        "hostname": socket.gethostname(),
        "uname": " ".join(platform.uname()),
        "python": sys.version.split()[0],
        "argv": sys.argv,
        "cpu_count": os.cpu_count(),
        "device_tree_model": _read("/proc/device-tree/model"),
        "cpufreq_governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "cpufreq_cur_khz": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
    }
    commits = {}
    for d in sorted((ROOT / "third_party").glob("*")):
        try:
            commits[d.name] = subprocess.check_output(
                ["git", "-C", str(d), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            commits[d.name] = None
    env["third_party_commits"] = commits
    return env


class Run:
    def __init__(self, model: str, pipeline: str, *, warmup: int, measured: int, batch: int = 1,
                 power_source: str = "none", power_period_s: float = 0.02, idle_s: float = 0.0,
                 official: bool = False, notes: str = "", tag: str = "",
                 manifest_path: str | Path = DEFAULT_MANIFEST,
                 results_dir: str | Path = DEFAULT_RESULTS, hwmon_root: str | None = None):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", model):
            raise ValueError("model must be [A-Za-z0-9_.-]+")
        self.model, self.pipeline, self.batch = model, pipeline, batch
        self.warmup, self.measured = int(warmup), int(measured)
        self.official, self.notes, self.idle_s = official, notes, idle_s
        self.manifest_path = Path(manifest_path)
        self.manifest_text = self.manifest_path.read_text()
        self.manifest = minyaml.loads(self.manifest_text)
        self.manifest_sha = hashlib.sha256(self.manifest_text.encode()).hexdigest()

        if official:
            missing = check_manifest(self.manifest)
            if missing:
                raise RuntimeError("official run refused; manifest fields still null: " + ", ".join(missing))
            mp = self.manifest["measurement_protocol"]
            if (self.warmup, self.measured) != (int(mp["warmup_frames"]), int(mp["measured_frames"])):
                raise RuntimeError(f"official run must use manifest warmup/measured = "
                                   f"{mp['warmup_frames']}/{mp['measured_frames']}")
            if batch != int(mp.get("batch_size") or 1):
                raise RuntimeError("official run batch size differs from manifest")

        kw = {} if hwmon_root is None else {"hwmon_root": hwmon_root}
        reader, self.power_desc = make_reader(power_source, **kw)
        self.sampler = PowerSampler(reader, power_period_s)

        utc = _dt.datetime.now(_dt.timezone.utc)
        self.utc = utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        self.run_id = f"{utc.strftime('%Y%m%dT%H%M%S%fZ')}_{model}" + (f"_{tag}" if tag else "")
        self.results_dir = Path(results_dir)
        self.run_dir = self.results_dir / "runs" / self.run_id

        self.frames: list[dict] = []        # {"i", "warmup", "t0", "t1", "stages": [(name, t0, t1)]}
        self._cur: dict | None = None
        self.idle_window: tuple[int, int] | None = None
        self.summary: dict | None = None

    # ---------------------------------------------------------------- context managers
    def __enter__(self):
        self.sampler.start()
        if self.idle_s > 0:
            t0 = time.monotonic_ns()
            time.sleep(self.idle_s)
            self.idle_window = (t0, time.monotonic_ns())
        return self

    def __exit__(self, et, ev, tb):
        self.sampler.stop()
        if et is None:
            self.finish()
        return False

    @contextlib.contextmanager
    def frame(self):
        i = len(self.frames)
        if i >= self.warmup + self.measured:
            raise RuntimeError("more frames than warmup + measured")
        self._cur = {"i": i, "warmup": i < self.warmup, "stages": [], "t0": time.monotonic_ns()}
        try:
            yield self._cur
        finally:
            self._cur["t1"] = time.monotonic_ns()
            self.frames.append(self._cur)
            self._cur = None

    @contextlib.contextmanager
    def stage(self, name: str):
        if self._cur is None:
            raise RuntimeError("stage() must be inside frame()")
        t0 = time.monotonic_ns()
        try:
            yield
        finally:
            self._cur["stages"].append((name, t0, time.monotonic_ns()))

    # ---------------------------------------------------------------- results
    def finish(self) -> dict:
        meas = [f for f in self.frames if not f["warmup"]]
        if len(meas) != self.measured:
            raise RuntimeError(f"expected {self.measured} measured frames, got {len(meas)}")
        e2e = stats_ms([f["t1"] - f["t0"] for f in meas])
        stage_names: list[str] = []
        for f in meas:
            for n, _, _ in f["stages"]:
                if n not in stage_names:
                    stage_names.append(n)
        stages = {n: stats_ms([t1 - t0 for f in meas for (m, t0, t1) in f["stages"] if m == n])
                  for n in stage_names}

        w0, w1 = meas[0]["t0"], meas[-1]["t1"]
        active = self.sampler.window(w0, w1)
        idle = self.sampler.window(*self.idle_window) if self.idle_window else []
        p_act, p_idle = mean_power(active), mean_power(idle)
        e_tot = energy_j(self.sampler.samples, w0, w1)
        e_frame = e_tot / len(meas) * 1e3 if e_tot is not None else None
        dyn = None
        if e_tot is not None and p_idle is not None:
            dyn = (e_tot - p_idle * (w1 - w0) * 1e-9) / len(meas) * 1e3

        self.summary = {
            "run_id": self.run_id, "utc": self.utc, "official": self.official,
            "model": self.model, "pipeline": self.pipeline, "batch": self.batch,
            "manifest_version": self.manifest.get("manifest_version"),
            "manifest_sha256": self.manifest_sha,
            "n_warmup": self.warmup, "n_measured": len(meas),
            "e2e_ms": e2e, "stages_ms": stages,
            "fps": 1e3 / e2e["mean"] * self.batch if e2e.get("mean") else None,
            "window_s": (w1 - w0) * 1e-9,
            "power": {"source": self.power_desc, "idle_w": p_idle, "active_w": p_act,
                      "energy_per_frame_mj": e_frame, "dyn_energy_per_frame_mj": dyn,
                      "samples_active": len(active), "samples_idle": len(idle),
                      "sample_errors": self.sampler.errors,
                      "boundary": _get(self.manifest, "measurement_protocol.power_boundary")},
            "latency_boundary": _get(self.manifest, "measurement_protocol.latency_boundary"),
            "notes": self.notes,
        }
        self._write()
        return self.summary

    def _write(self):
        d = self.run_dir
        d.mkdir(parents=True, exist_ok=False)
        (d / "manifest.yaml").write_text(self.manifest_text)
        (d / "env.json").write_text(json.dumps(collect_env(), indent=2) + "\n")
        (d / "summary.json").write_text(json.dumps(self.summary, indent=2) + "\n")
        with open(d / "latency.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "warmup", "stage", "t_start_ns", "t_end_ns", "dur_us"])
            for f in self.frames:
                w.writerow([f["i"], int(f["warmup"]), "e2e", f["t0"], f["t1"], (f["t1"] - f["t0"]) / 1e3])
                for n, t0, t1 in f["stages"]:
                    w.writerow([f["i"], int(f["warmup"]), n, t0, t1, (t1 - t0) / 1e3])
        with open(d / "power.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_ns", "watts"])
            w.writerows(self.sampler.samples)
        append_result_row(self.results_dir / "results.csv", self.summary)


def _fmt(x, nd=3):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def append_result_row(path: Path, s: dict):
    e, p = s["e2e_ms"], s["power"]
    row = {
        "run_id": s["run_id"], "utc": s["utc"], "official": int(s["official"]),
        "manifest_version": s["manifest_version"], "manifest_sha256": s["manifest_sha256"][:12],
        "host": socket.gethostname(), "model": s["model"], "pipeline": s["pipeline"],
        "batch": s["batch"], "n_warmup": s["n_warmup"], "n_measured": s["n_measured"],
        "e2e_mean_ms": _fmt(e["mean"]), "e2e_std_ms": _fmt(e["std"]), "e2e_p50_ms": _fmt(e["p50"]),
        "e2e_p90_ms": _fmt(e["p90"]), "e2e_p99_ms": _fmt(e["p99"]), "e2e_max_ms": _fmt(e["max"]),
        "fps": _fmt(s["fps"], 2), "power_source": p["source"],
        "power_idle_w": _fmt(p["idle_w"]), "power_active_w": _fmt(p["active_w"]),
        "energy_per_frame_mj": _fmt(p["energy_per_frame_mj"]),
        "dyn_energy_per_frame_mj": _fmt(p["dyn_energy_per_frame_mj"]),
        "power_samples": p["samples_active"],
        "stage_p50_ms": ";".join(f"{k}={v['p50']:.3f}" for k, v in s["stages_ms"].items()),
        "notes": s["notes"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    if not new:
        with open(path, newline="") as fh:
            header = next(csv.reader(fh), None)
        if header != RESULT_COLUMNS:
            raise RuntimeError(f"{path} has a different column set; start a new results file")
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RESULT_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
