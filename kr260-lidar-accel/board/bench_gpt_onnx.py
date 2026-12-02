"""TransFuser GPT fusion transformers on the KR260's A53 cores with ONNX Runtime (CPU provider).

Models from tools/export_gpt_onnx.py (copied to build/gpt_onnx on the board). Run ON THE BOARD:
  PYTHONPATH=.pylib python3 board/bench_gpt_onnx.py --dir build/gpt_onnx --threads 4 \
      --warmup 2 --measured 10 --power hwmon:ina260_u14 --idle-s 5

1. verify: each model's ONNX Runtime outputs vs the PyTorch outputs saved at export (rel L2, cosine).
2. bench: one "frame" = gpt1, gpt2, gpt3 (full) + gpt4_l1 (one of 8 layers) + gpt3_l1 (scaling check).
   Estimated full gpt4 = gpt4_l1 + (n_layer - 1) * (gpt3-per-layer-style marginal cost), computed as
   gpt4_l1_time * n_layer minus the (n_layer - 1) copies of the non-layer overhead, estimated from
   gpt3: overhead3 = (8 * gpt3_l1 - gpt3) / 7 scaled by (1512/576)^1 (embedding/LN/IO are O(tokens*C)).
   The report states the plain 8 x gpt4_l1 upper bound as well.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(d: Path, name: str, threads: int, suffix: str = ""):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.perf_counter()
    s = ort.InferenceSession(str(d / f"{name}{suffix}.onnx"), so, providers=["CPUExecutionProvider"])
    wanted = {i.name for i in s.get_inputs()}          # velocity is dropped when use_velocity=0
    feeds = {k: np.load(d / f"{name}_{k}.npy") for k in ("image", "lidar", "velocity") if k in wanted}
    return s, feeds, time.perf_counter() - t0


def verify(d: Path, name: str, s, feeds) -> dict:
    yi, yl = s.run(["image_out", "lidar_out"], feeds)
    r = {}
    for nm, y in (("image_out", yi), ("lidar_out", yl)):
        ref = np.load(d / f"{name}_{nm}.npy").astype(np.float64).ravel()
        y = y.astype(np.float64).ravel()
        r[nm] = {"rel_l2": float(np.linalg.norm(y - ref) / np.linalg.norm(ref)),
                 "cosine": float(y @ ref / (np.linalg.norm(y) * np.linalg.norm(ref)))}
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="build/gpt_onnx")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--measured", type=int, default=10)
    ap.add_argument("--power", default="none")
    ap.add_argument("--idle-s", type=float, default=0.0)
    ap.add_argument("--suffix", default="", help="'_int8' for tools/quantize_onnx_int8.py models")
    a = ap.parse_args()
    d = Path(a.dir)
    index = json.loads((d / "index.json").read_text())
    names = [n for n in ("gpt1", "gpt2", "gpt3", "gpt3_l1", "gpt4_l1") if n in index["models"]]
    sess = {}
    for n in names:
        s, feeds, t_load = load(d, n, a.threads, a.suffix)
        v = verify(d, n, s, feeds)
        sess[n] = (s, feeds)
        print(f"{n}: load {t_load:.1f} s; lidar_out rel L2 {v['lidar_out']['rel_l2']:.2e} cos {v['lidar_out']['cosine']:.6f}; "
              f"image_out rel L2 {v['image_out']['rel_l2']:.2e}", flush=True)

    from bench.recorder import Run
    rec = Run(model="transfuser_2022", pipeline=f"gpt=onnxruntime-1.16.3 CPU, {a.threads} threads (A53), {'int8 dynamic' if a.suffix else 'fp32'}",
              warmup=a.warmup, measured=a.measured, power_source=a.power, idle_s=a.idle_s,
              notes="random weights; gpt4 timed as 1 of 8 layers (gpt4_l1); gpt3_l1 for the scaling check",
              tag=f"gpt_onnx{a.suffix}_t{a.threads}")
    with rec:
        for _ in range(a.warmup + a.measured):
            with rec.frame():
                for n in names:
                    s, feeds = sess[n]
                    with rec.stage(n):
                        s.run(None, feeds)
    st = rec.summary["stages_ms"]
    L = index["n_layer"]
    g3, g3l1, g4l1 = st["gpt3"]["mean"], st["gpt3_l1"]["mean"], st["gpt4_l1"]["mean"]
    ovh3 = (L * g3l1 - g3) / (L - 1)               # non-layer cost counted L times in L*gpt3_l1
    ovh4 = ovh3 * (1512 / 576)                     # embedding / LN / IO scale ~ linearly with C
    est4 = L * g4l1 - (L - 1) * ovh4
    total = st["gpt1"]["mean"] + st["gpt2"]["mean"] + g3 + est4
    res = {"run_id": rec.run_id, "threads": a.threads,
           "mean_ms": {n: st[n]["mean"] for n in names},
           "gpt3_scaling_check": {"gpt3_full": g3, "8x_gpt3_l1": L * g3l1, "ratio": g3 / (L * g3l1)},
           "gpt4_full_estimate_ms": est4, "gpt4_upper_bound_8x_l1_ms": L * g4l1,
           "all_four_gpt_estimate_ms": total,
           "power": {k: rec.summary["power"][k] for k in ("source", "idle_w", "active_w")}}
    (rec.run_dir / "gpt_estimate.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
