"""Generic DPU check + timing for one compiled xmodel and its test vectors (tools/quantize_compile.py).

  python3 board/check_bench_xmodel.py --xmodel X --vectors DIR [--runner cpp] [--measured 100] \
      [--model interfuser --tag if_rgb] [--power hwmon:ina260_u14 --idle-s 5]

check: input float -> float2fix (NHWC) -> DPU (+ CPU subgraphs) -> output vs the quantizer simulation (LSB)
       and vs the float model (cosine).
bench: the same xmodel run repeatedly on the first vector, recorded with bench/recorder.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "board")]
from xgraph import _f2f  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xmodel", required=True)
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--runner", choices=["py", "cpp"], default="cpp")
    ap.add_argument("--model", default="interfuser")
    ap.add_argument("--tag", default="xmodel")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--measured", type=int, default=100)
    ap.add_argument("--power", default="none")
    ap.add_argument("--idle-s", type=float, default=0.0)
    a = ap.parse_args()
    if a.runner == "cpp":
        from xgraph_cpp import CXGraph as G
    else:
        from xgraph import XGraph as G
    g = G(a.xmodel)
    print(f"{a.tag}: {g.n_dpu} DPU / {g.n_cpu} CPU subgraphs, in {g.input_dims} fp {g.input_fix_point}, "
          f"out {g.output_dims} fp {g.output_fix_point}")
    vd = Path(a.vectors)
    worst, cos_min, first = 0, 1.0, None
    for pin in sorted(vd.glob("*_input.npy")):
        i = pin.name[:2]
        x = np.load(pin)[0]
        q_in = _f2f(x, g.input_fix_point).transpose(1, 2, 0)[None].copy()
        first = q_in if first is None else first
        q = g.run({g.input_name: q_in})[g.output_name][0].astype(np.int32)
        qs = np.rint(np.load(vd / f"{i}_quantsim.npy")[0].transpose(1, 2, 0) * 2.0 ** g.output_fix_point).astype(np.int32)
        f = np.load(vd / f"{i}_float.npy")[0].transpose(1, 2, 0).ravel().astype(np.float64)
        y = (q * 2.0 ** -g.output_fix_point).ravel()
        worst = max(worst, int(np.abs(q - qs).max()))
        cos_min = min(cos_min, float(y @ f / (np.linalg.norm(y) * np.linalg.norm(f))))
    print(f"{a.tag} check: max LSB vs quantizer sim {worst}; min cosine vs float {cos_min:.5f}")

    from bench.recorder import Run
    rec = Run(model=a.model, pipeline=f"{a.tag}=dpu(B4096),runner={a.runner}", warmup=a.warmup,
              measured=a.measured, power_source=a.power, idle_s=a.idle_s,
              notes=f"{a.tag}; random weights; check max_lsb {worst}", tag=f"{a.tag}_{a.runner}")
    with rec:
        for _ in range(a.warmup + a.measured):
            with rec.frame():
                with rec.stage("dpu"):
                    g.run({g.input_name: first})
    s = rec.summary
    pw = s["power"]
    ptxt = (f"; active {pw['active_w']:.2f} W; dyn {pw['dyn_energy_per_frame_mj']:.1f} mJ/frame"
            if pw["active_w"] is not None and pw["dyn_energy_per_frame_mj"] is not None else "")
    print(f"{s['run_id']}: p50 {s['e2e_ms']['p50']:.3f} ms p99 {s['e2e_ms']['p99']:.3f} ms{ptxt}")
    print(json.dumps({"tag": a.tag, "max_lsb": worst, "min_cos_vs_float": cos_min, "p50_ms": s["e2e_ms"]["p50"]}))


if __name__ == "__main__":
    main()
