"""Where does an ONNX model's time go on the A53? ONNX Runtime's built-in profiler, aggregated by
op type and by model part (first component of the node name, e.g. encoder / decoder / heads).

  PYTHONPATH=.pylib python3 board/profile_onnx.py --model build/interfuser_head_onnx/interfuser_head.onnx \
      --feeds build/interfuser_head_onnx/interfuser_head --threads 4 --runs 10
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np


def part_of(name: str) -> str:
    """'/decoder/layers.3/multihead_attn/MatMul' -> 'decoder.layers.3' ; '/traffic_pred_head/...' -> 'traffic_pred_head'."""
    comps = [c for c in name.split("/") if c]
    if not comps:
        return "(other)"
    if len(comps) > 1 and re.match(r"(layers|blocks)\.\d+$", comps[1]):
        return f"{comps[0]}.{comps[1]}"
    return comps[0]


def group(name: str) -> str:
    p = part_of(name)
    return re.sub(r"\.(layers|blocks)\.\d+$", "", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--feeds", required=True, help="prefix of the saved input .npy files")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--out")
    a = ap.parse_args()
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = a.threads, 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.enable_profiling = True
    so.profile_file_prefix = str(Path(a.out or "/tmp").with_suffix("")) + "_ortprof" if a.out else "ortprof"
    s = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    feeds = {i.name: np.load(f"{a.feeds}_{i.name}.npy") for i in s.get_inputs()}
    for _ in range(2):
        s.run(None, feeds)                                  # warmup (also profiled; excluded below by run count)
    for _ in range(a.runs):
        s.run(None, feeds)
    prof = s.end_profiling()
    ev = json.load(open(prof))
    runs = [e for e in ev if e.get("cat") == "Session" and e.get("name") == "model_run"]
    keep_from = runs[2]["ts"] if len(runs) > 2 else 0       # drop the 2 warmup runs
    nodes = [e for e in ev if e.get("cat") == "Node" and e.get("name", "").endswith("_kernel_time") and e["ts"] >= keep_from]
    by_op, by_part, by_group = collections.Counter(), collections.Counter(), collections.Counter()
    for e in nodes:
        nm = e["name"][: -len("_kernel_time")]
        us = e["dur"]
        by_op[e.get("args", {}).get("op_name", "?")] += us
        by_part[part_of(nm)] += us
        by_group[group(nm)] += us
    total = sum(by_op.values())
    run_ms = [r["dur"] / 1e3 for r in runs[2:]]
    res = {"model": a.model, "threads": a.threads, "runs": len(run_ms),
           "mean_run_ms": float(np.mean(run_ms)), "kernel_ms_per_run": total / 1e3 / max(len(run_ms), 1),
           "by_group_pct": {k: round(100 * v / total, 1) for k, v in by_group.most_common()},
           "by_op_pct": {k: round(100 * v / total, 1) for k, v in by_op.most_common(10)},
           "by_part_ms": {k: round(v / 1e3 / max(len(run_ms), 1), 1) for k, v in by_part.most_common(20)}}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    Path(prof).unlink()


if __name__ == "__main__":
    main()
