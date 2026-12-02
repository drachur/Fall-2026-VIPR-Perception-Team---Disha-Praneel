"""Greedy search over the activation fix points of a TransFuser stem quant config (power-of-two, int8).

Starts from an existing quant_info.json (e.g. the deployed build) and tries moving each activation node's
fix point by +/-1, keeping a move only if the stem's output error vs FP32 on CALIBRATION frames drops.
Weights/bias fix points are left unchanged. The result is written as a new quant config dir; score it on
HELD-OUT frames with tools/stem_quant_study.py --mode eval, then export and check bit-exactness on the board
(an edited config must still compile to a DPU program that matches the quantizer simulation).

  VAI_DATA=<outputs> tools/vai.sh tf python tools/stem_fixpos_search.py --start build/stem_study/deployed/quantize \
      --calib-dir /data/<run>/reference/policy-inputs --calib 48 --out-quant build/stem_study/searched/quantize \
      --weights ... --args-txt ...
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import quantize_compile as qc                       # noqa: E402
from stem_quant_study import build, load_inputs, frame_metrics   # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=Path, required=True, help="quant config dir to start from")
    ap.add_argument("--out-quant", type=Path, required=True)
    ap.add_argument("--calib-dir", type=Path, required=True)
    ap.add_argument("--calib", type=int, default=48)
    ap.add_argument("--passes", type=int, default=2)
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
    xs, names = load_inputs(a.calib_dir, a.calib)
    with torch.no_grad():
        ref = [stem(x) for x in xs]

    work = a.out_quant.resolve().parent / "search_tmp"
    base = json.loads((a.start / "quant_info.json").read_text())

    def score(info: dict) -> float:
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        shutil.copy(a.start / "bias_corr.pth", work / "bias_corr.pth")
        (work / "quant_info.json").write_text(json.dumps(info))
        with torch.no_grad():
            q = torch_quantizer("test", stem, (xs[0],), output_dir=str(work), device=torch.device("cpu"),
                                target=qc.TARGET)
            rel = [frame_metrics(y, q.quant_model(x))[0] for x, y in zip(xs, ref)]
        return float(np.mean(rel))

    cur = copy.deepcopy(base)
    best = score(cur)
    print(f"start: mean rel L2 on {len(xs)} calib frames = {best:.4f}", flush=True)
    log = [{"step": "start", "mean_rel_l2": best}]
    nodes = list(cur["output"])
    for p in range(a.passes):
        improved = False
        for node in nodes:
            fp0 = cur["output"][node][0][1]
            for d in (+1, -1):
                cand = copy.deepcopy(cur)
                cand["output"][node][0][1] = fp0 + d
                s = score(cand)
                if s < best - 1e-5:
                    print(f"pass {p}: {node.split('::')[-1]:28s} fp {fp0} -> {fp0 + d}: {best:.4f} -> {s:.4f}", flush=True)
                    log.append({"pass": p, "node": node, "from": fp0, "to": fp0 + d, "mean_rel_l2": s})
                    cur, best, improved = cand, s, True
                    break
        if not improved:
            break
    out = a.out_quant.resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy(a.start / "bias_corr.pth", out / "bias_corr.pth")
    (out / "quant_info.json").write_text(json.dumps(cur, indent=1))
    (out / "search_log.json").write_text(json.dumps({"start": str(a.start), "calib_dir": str(a.calib_dir),
                                                     "calib_frames": names, "log": log}, indent=1) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    print(f"final: mean rel L2 on calib frames = {best:.4f} ({len(log) - 1} moves) -> {out}")


if __name__ == "__main__":
    main()
