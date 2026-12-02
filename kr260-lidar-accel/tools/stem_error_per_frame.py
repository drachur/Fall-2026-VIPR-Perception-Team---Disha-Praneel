"""Per-frame stem feature error (FP32 vs quantized config) for every saved policy input of a run.

The quantizer simulation equals the KR260 DPU output bit-for-bit (board/check_bench_xmodel.py), so the
'deployed' numbers are the feature errors the closed-loop board run actually had.

  VAI_DATA=<outputs> tools/vai.sh tf python tools/stem_error_per_frame.py --inputs /data/<run>/board/policy-inputs \
      --quant deployed=build/stem_study/deployed/quantize --quant searched=build/stem_study/searched_in6/quantize \
      --weights ... --args-txt ... --out build/stem_study/per_frame_board_run.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import quantize_compile as qc                                  # noqa: E402
from stem_quant_study import build, load_inputs, frame_metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--quant", action="append", required=True, help="name=quant_dir (one per process is safest; several work for test mode)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--args-txt", required=True)
    ap.add_argument("--image-architecture", default="regnety_032")
    ap.add_argument("--lidar-architecture", default="regnety_032")
    ap.add_argument("--use-velocity", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from pytorch_nndct.apis import torch_quantizer
    torch.set_num_threads(4)
    stem, _ = build(a)
    xs, names = load_inputs(a.inputs, 0)
    with torch.no_grad():
        ref = [stem(x) for x in xs]
    res = {"inputs": str(a.inputs), "frames": names,
           "occupied_cells": [int((x[0, :2].sum(0) > 0).sum()) for x in xs], "rel_l2": {}, "cosine": {}}
    for spec in a.quant:
        name, qd = spec.split("=", 1)
        with torch.no_grad():
            q = torch_quantizer("test", stem, (xs[0],), output_dir=str(Path(qd).resolve()),
                                device=torch.device("cpu"), target=qc.TARGET)
            m = [frame_metrics(y, q.quant_model(x)) for x, y in zip(xs, ref)]
        res["rel_l2"][name] = [v[0] for v in m]
        res["cosine"][name] = [v[1] for v in m]
        r = np.array(res["rel_l2"][name])
        print(f"{name}: {len(r)} frames, rel L2 median {np.median(r):.4f} p95 {np.percentile(r, 95):.4f} max {r.max():.4f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res) + "\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
