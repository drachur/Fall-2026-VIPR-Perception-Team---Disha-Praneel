"""Time the board round trip of the split TransFuser deployment from the host, as Disha's agent does it:
one persistent SSH connection to board/seed1_stem_worker.py, 196,608 bytes of int8 NHWC stem input in,
294,912 bytes of int8 stem features out per frame. Also times an echo-only remote process that moves the
same bytes over SSH without touching the DPU, to separate transport from compute.

  python3 tools/time_split_roundtrip.py --inputs <run>/board/policy-inputs --frames 200 --out results/split_roundtrip.json
Runs the worker unmodified (it checks the deployed model digest itself). Host-side only: numpy + ssh.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

IN_BYTES, OUT_BYTES = 1 * 256 * 256 * 3, 1 * 64 * 64 * 72
ECHO = ("import sys; i=sys.stdin.buffer; o=sys.stdout.buffer; o.write(b'ECHO\\n'); o.flush(); z=bytes(%d)\n"
        "while True:\n d=i.read(%d)\n if not d: break\n o.write(z); o.flush()" % (OUT_BYTES, IN_BYTES))


def board_inputs(d: Path, n: int) -> list[bytes]:
    out = []
    for p in sorted(d.glob("step_*.npz"))[:n]:
        with np.load(p, allow_pickle=False) as z:
            x = np.concatenate((z["lidar_bev"], z["target_point_image"]), 1)[0]           # (3,256,256) float
        q = np.clip(np.floor(x.astype(np.float64) * 2.0 ** 6 + 0.5), -128, 127).astype(np.int8)  # input fp 6
        out.append(q.transpose(1, 2, 0).tobytes(order="C"))                               # NHWC
    return out


def read_exact(f, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError("remote closed the stream")
        buf += chunk
    return bytes(buf)


def run(cmd: list[str], header: bytes, frames: list[bytes], warmup: int) -> dict:
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    t0 = time.perf_counter()
    h = p.stdout.readline()
    startup = time.perf_counter() - t0
    if h.strip() != header.strip():
        p.kill()
        raise RuntimeError(f"unexpected header {h!r}")
    times = []
    for i, x in enumerate(frames[:warmup] + frames):
        t = time.perf_counter()
        p.stdin.write(x)
        p.stdin.flush()
        read_exact(p.stdout, OUT_BYTES)
        if i >= warmup:
            times.append(time.perf_counter() - t)
    p.stdin.close()
    p.wait(timeout=30)
    ms = np.array(times) * 1e3
    return {"frames": len(ms), "startup_s": startup, "p50_ms": float(np.median(ms)), "p90_ms": float(np.percentile(ms, 90)),
            "p99_ms": float(np.percentile(ms, 99)), "mean_ms": float(ms.mean()), "max_ms": float(ms.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--host", default="kr260")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    frames = board_inputs(a.inputs, a.frames)
    ssh = ["ssh", "-o", "BatchMode=yes", a.host]
    res = {"frames_from": str(a.inputs), "bytes_in": IN_BYTES, "bytes_out": OUT_BYTES}
    import base64
    enc = base64.b64encode(ECHO.encode()).decode()          # avoids remote-shell quoting; nothing written on the board
    res["echo_only"] = run(ssh + [f"python3 -u -c \"import base64; exec(base64.b64decode('{enc}'))\""], b"ECHO",
                           frames, a.warmup)
    res["worker"] = run(ssh + ["cd ~/kr260-lidar-accel && python3 board/seed1_stem_worker.py"], b"TFSTEM1", frames, a.warmup)
    for k in ("echo_only", "worker"):
        r = res[k]
        print(f"{k:10s}: p50 {r['p50_ms']:.2f} ms  p90 {r['p90_ms']:.2f}  p99 {r['p99_ms']:.2f}  max {r['max_ms']:.2f}  "
              f"(startup {r['startup_s']:.1f} s, {r['frames']} frames)")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
