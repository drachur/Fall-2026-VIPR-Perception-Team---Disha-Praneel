"""InterFuser's host-side part (encoder 6 + decoder 6 layers, GRU waypoints, heads) on the A53 with
ONNX Runtime. Model from tools/export_interfuser_head_onnx.py (build/interfuser_head_onnx). ON THE BOARD:
  PYTHONPATH=.pylib python3 board/bench_interfuser_head_onnx.py --threads 4 --power hwmon:ina260_u14 --idle-s 5
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="build/interfuser_head_onnx")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--measured", type=int, default=30)
    ap.add_argument("--power", default="none")
    ap.add_argument("--idle-s", type=float, default=0.0)
    ap.add_argument("--suffix", default="", help="'_int8' for tools/quantize_onnx_int8.py models")
    a = ap.parse_args()
    import onnxruntime as ort
    d = Path(a.dir)
    idx = json.loads((d / "index.json").read_text())
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = a.threads, 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(str(d / f"interfuser_head{a.suffix}.onnx"), so, providers=["CPUExecutionProvider"])
    wanted = {i.name for i in s.get_inputs()}
    feeds = {k: np.load(d / f"interfuser_head_{k}.npy") for k in ("features", "measurements", "target_point") if k in wanted}
    outs = s.run(idx["outputs"], feeds)
    for nm, y in zip(idx["outputs"], outs):
        ref = np.load(d / f"interfuser_head_{nm}.npy").astype(np.float64).ravel()
        y = y.astype(np.float64).ravel()
        rel = np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-30)
        print(f"{nm:20s} rel L2 vs torch {rel:.2e}  max abs {np.abs(y - ref).max():.2e}")

    from bench.recorder import Run
    rec = Run(model="interfuser", pipeline=f"head=onnxruntime-1.16.3 CPU, {a.threads} threads (A53), {'int8 dynamic' if a.suffix else 'fp32'}",
              warmup=a.warmup, measured=a.measured, power_source=a.power, idle_s=a.idle_s,
              notes="random weights; encoder 6 + decoder 6 layers + GRU waypoints + heads", tag=f"head_onnx{a.suffix}_t{a.threads}")
    with rec:
        for _ in range(a.warmup + a.measured):
            with rec.frame():
                with rec.stage("transformer_heads"):
                    s.run(None, feeds)
    sm = rec.summary
    pw = sm["power"]
    ptxt = (f"; active {pw['active_w']:.2f} W, dyn {pw['dyn_energy_per_frame_mj']:.0f} mJ/frame"
            if pw["active_w"] is not None and pw["dyn_energy_per_frame_mj"] is not None else "; no power source")
    print(f"{sm['run_id']}: p50 {sm['e2e_ms']['p50']:.1f} ms p99 {sm['e2e_ms']['p99']:.1f} ms{ptxt}")


if __name__ == "__main__":
    main()
