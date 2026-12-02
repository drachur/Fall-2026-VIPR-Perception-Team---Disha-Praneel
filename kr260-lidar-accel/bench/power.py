"""Power sampling in a background thread (stdlib only).

Sources
  hwmon:<name>   a Linux hwmon device by its 'name' (e.g. an INA260 rail monitor on the SOM).
                 Reads power1_input (uW) if present, else in1_input (mV) * curr1_input (mA).
                 NOTE: an on-SOM sensor measures the SOM rail only, NOT the 12 V barrel jack.
                 Record which boundary you used in manifest measurement_protocol.power_boundary.
  cmd:<shell>    any command that prints one number in watts per call (external meter bridge).
  file:<path>    a file that holds one number in watts (tests, or a meter daemon that writes it).
  none           no power measurement.

Nothing here assumes a sensor name exists: list_hwmon() shows what the board exposes, and the
chosen source string is stored with every run.
"""
from __future__ import annotations

import glob
import os
import subprocess
import threading
import time

HWMON_ROOT = "/sys/class/hwmon"


def list_hwmon(root: str = HWMON_ROOT) -> list[dict]:
    out = []
    for d in sorted(glob.glob(os.path.join(root, "hwmon*"))):
        try:
            name = open(os.path.join(d, "name")).read().strip()
        except OSError:
            continue
        files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(d, "*_input")))
        out.append({"dir": d, "name": name, "inputs": files})
    return out


class _HwmonReader:
    def __init__(self, name: str, root: str):
        matches = [h for h in list_hwmon(root) if h["name"] == name]
        if not matches:
            avail = ", ".join(h["name"] for h in list_hwmon(root)) or "none"
            raise RuntimeError(f"hwmon device {name!r} not found (available: {avail})")
        if len(matches) > 1:
            raise RuntimeError(f"hwmon name {name!r} is ambiguous: {[m['dir'] for m in matches]}")
        d = matches[0]["dir"]
        p = os.path.join(d, "power1_input")
        if os.path.exists(p):
            self._read = lambda: int(open(p).read()) * 1e-6
            self.method = "power1_input[uW]"
        else:
            v, c = os.path.join(d, "in1_input"), os.path.join(d, "curr1_input")
            if not (os.path.exists(v) and os.path.exists(c)):
                raise RuntimeError(f"{d} has neither power1_input nor in1_input+curr1_input")
            self._read = lambda: int(open(v).read()) * 1e-3 * int(open(c).read()) * 1e-3
            self.method = "in1_input[mV]*curr1_input[mA]"

    def __call__(self) -> float:
        return self._read()


def make_reader(source: str, hwmon_root: str = HWMON_ROOT):
    """Return (callable -> watts, description) or (None, 'none')."""
    if source in (None, "", "none"):
        return None, "none"
    kind, _, arg = source.partition(":")
    if kind == "hwmon":
        r = _HwmonReader(arg, hwmon_root)
        return r, f"hwmon:{arg} ({r.method})"
    if kind == "cmd":
        return (lambda: float(subprocess.check_output(arg, shell=True, text=True).strip())), source
    if kind == "file":
        return (lambda: float(open(arg).read().strip())), source
    raise ValueError(f"unknown power source {source!r}")


class PowerSampler:
    """Samples watts every `period_s` on a monotonic clock shared with the latency timer."""

    def __init__(self, reader, period_s: float = 0.02):
        self.reader, self.period_s = reader, period_s
        self.samples: list[tuple[int, float]] = []   # (t_ns, watts)
        self.errors = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self):
        if self.reader is None:
            return self
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join()

    def _loop(self):
        nxt = time.monotonic_ns()
        step = int(self.period_s * 1e9)
        while not self._stop.is_set():
            try:
                self.samples.append((time.monotonic_ns(), float(self.reader())))
            except Exception:  # a dropped sample must not kill the benchmark; it is counted
                self.errors += 1
            nxt += step
            delay = (nxt - time.monotonic_ns()) / 1e9
            if delay > 0:
                self._stop.wait(delay)
            else:
                nxt = time.monotonic_ns()

    def window(self, t0_ns: int, t1_ns: int) -> list[tuple[int, float]]:
        return [s for s in self.samples if t0_ns <= s[0] <= t1_ns]


def mean_power(samples) -> float | None:
    return sum(w for _, w in samples) / len(samples) if samples else None


def energy_j(samples, t0_ns: int, t1_ns: int) -> float | None:
    """Trapezoidal integral of power over [t0, t1], holding the edge samples flat to the bounds."""
    s = [x for x in samples if t0_ns <= x[0] <= t1_ns]
    if not s:
        return None
    pts = [(t0_ns, s[0][1])] + s + [(t1_ns, s[-1][1])]
    return sum((b[0] - a[0]) * 1e-9 * (a[1] + b[1]) / 2 for a, b in zip(pts, pts[1:]))


if __name__ == "__main__":   # python3 -m bench.power : show what power sensors this machine exposes
    hs = list_hwmon()
    if not hs:
        print("no hwmon devices")
    for h in hs:
        print(f"{h['name']:24s} {h['dir']}  {' '.join(h['inputs'])}")
