"""Quantization study for the TRAINED TransFuser LiDAR stem (tf_s1, 3 channels incl. target-point image).

Uses the exact inputs the deployed model saw in closed-loop runs (policy-inputs/step_*.npz saved by the
diagnostic agent: lidar_bev (1,2,256,256) + target_point_image (1,1,256,256), concatenated as upstream
forward_ego does). Upstream TransFuser runs the network only every other tick (action_repeat = 2), so these
inputs are always dense front-half LiDAR frames.

Variants, all evaluated against the FP32 stem on the same held-out inputs:
  deployed      the quantizer config of an existing build (--deployed-quant DIR, test mode only)
  dense_cal<N>  recalibrated on N evenly spaced inference inputs from a different run (--calib-dir)
Per variant: per-frame relative L2 and cosine, plus the error from rounding the FP32 output to the
variant's output grid alone (separates output quantization from accumulated internal error).
Each step runs in its own process (the Vitis AI quantizer keeps global state, so several quantizers in one
process contaminate each other):  --mode calib (write a quant config), --mode eval (score one config,
append to study.json), --mode export (xmodel + board compile + test vectors for one config).

  VAI_DATA=<outputs dir> tools/vai.sh tf python tools/stem_quant_study.py \
      --weights /data/checkpoints/transfuser/model_seed1_39.pth --args-txt /data/checkpoints/transfuser/args.txt \
      --calib-dir /data/<run>/reference/policy-inputs --eval-dir /data/<run>/board/policy-inputs \
      --deployed-quant build/trained_tp/transfuser_2022/w_71520f0f6d89/tf_s1/quantize \
      --arch /work/configs/dpu/kr260_board_arch.json --out build/stem_study
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import dump_reference as dr                       # noqa: E402
import quantize_compile as qc                     # noqa: E402

TARGET = qc.TARGET


def load_inputs(d: Path, n: int) -> tuple[list, list]:
    paths = sorted(d.glob("step_*.npz"))
    if not paths:
        raise SystemExit(f"no step_*.npz in {d}")
    if n and n < len(paths):
        paths = [paths[i] for i in np.linspace(0, len(paths) - 1, n).round().astype(int)]
    xs = []
    for p in paths:
        with np.load(p, allow_pickle=False) as z:
            xs.append(torch.from_numpy(np.concatenate((z["lidar_bev"], z["target_point_image"]), 1).astype(np.float32)))
    return xs, [p.name for p in paths]


def frame_metrics(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    r, g = ref.flatten().double(), got.flatten().double()
    return float((r - g).norm() / r.norm()), float(torch.nn.functional.cosine_similarity(r, g, dim=0))


def summarize(vals: list[float]) -> dict:
    v = np.asarray(vals)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
            "max": float(v.max()), "min": float(v.min())}


def output_fix_point(yq: torch.Tensor) -> int:
    """Smallest fix point fp such that every quantized output value is an integer multiple of 2^-fp."""
    v = yq.detach().double().flatten()
    for fp in range(-8, 16):
        s = v * 2.0 ** fp
        if torch.equal(s, torch.round(s)):
            return fp
    raise RuntimeError("quantized output is not on a power-of-two grid")


def build(a):
    net, cfg, info = dr.build_transfuser(a)
    net.eval()
    SE, _, new = qc.patch_se_pool()
    SE.forward = new                                         # float-identical, as in the deployed build
    qc.split_grouped_convs(net.lidar_encoder._model)         # float-identical, as in the deployed build
    return qc.TFStem1(net.lidar_encoder._model).eval(), info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["calib", "eval", "export"], required=True)
    ap.add_argument("--name", required=True, help="variant name (study.json key)")
    ap.add_argument("--quant-dir", type=Path, required=True, help="quant config dir (written by calib, read by eval/export)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--args-txt", required=True)
    ap.add_argument("--calib-dir", type=Path)
    ap.add_argument("--calib", type=int, default=128)
    ap.add_argument("--eval-dir", type=Path)
    ap.add_argument("--eval", type=int, default=200)
    ap.add_argument("--arch", default=qc.ARCH)
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "stem_study")
    ap.add_argument("--image-architecture", default="regnety_032")
    ap.add_argument("--lidar-architecture", default="regnety_032")
    ap.add_argument("--use-velocity", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from pytorch_nndct.apis import torch_quantizer
    torch.set_num_threads(4)
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    qd = a.quant_dir.resolve()
    stem, info = build(a)

    if a.mode == "calib":
        xs, names = load_inputs(a.calib_dir, a.calib)
        with torch.no_grad():
            q = torch_quantizer("calib", stem, (xs[0],), output_dir=str(qd), device=torch.device("cpu"), target=TARGET)
            for x in xs:
                q.quant_model(x)
            q.export_quant_config()
        (qd / "calib_frames.json").write_text(json.dumps({"dir": str(a.calib_dir), "frames": names}, indent=0) + "\n")
        print(f"{a.name}: calibrated on {len(xs)} frames -> {qd}")
        return

    evals, eval_names = load_inputs(a.eval_dir, a.eval)
    with torch.no_grad():
        ref = [stem(x) for x in evals]
        q = torch_quantizer("test", stem, (evals[0],), output_dir=str(qd), device=torch.device("cpu"), target=TARGET)
        outs = [q.quant_model(x) for x in evals]
    fp = output_fix_point(outs[0])

    if a.mode == "eval":
        step = 2.0 ** -fp
        rel, cos, rnd = [], [], []
        for y, yq in zip(ref, outs):
            r, c = frame_metrics(y, yq)
            rel.append(r)
            cos.append(c)
            yr = torch.clamp(torch.floor(y / step + 0.5), -128, 127) * step   # FP32 output on the int8 grid
            rnd.append(frame_metrics(y, yr)[0])
        sj = out / "study.json"
        study = json.loads(sj.read_text()) if sj.exists() else {"variants": {}}
        study.update({"weights_sha256": dr.sha256_file(a.weights), "eval_dir": str(a.eval_dir),
                      "n_eval": len(evals), "eval_frames": eval_names, "build_info": info})
        study["variants"][a.name] = {"quant_dir": str(qd), "output_fix_point": fp, "rel_l2": summarize(rel),
                                     "cosine": summarize(cos), "output_rounding_only_rel_l2": summarize(rnd),
                                     "per_frame_rel_l2": rel}
        sj.write_text(json.dumps(study, indent=1) + "\n")
        print(f"{a.name:16s} out fp {fp}: rel L2 median {np.median(rel):.4f} p95 {np.percentile(rel, 95):.4f} "
              f"max {max(rel):.4f}; cosine min {min(cos):.4f}; output rounding alone median {np.median(rnd):.4f}")
        return

    # export: xmodel + board compile + check vectors
    q.export_xmodel(output_dir=str(qd), deploy_check=False)
    xm = sorted(qd.glob("*_int.xmodel"))[-1]
    cdir = qd.parent / "compiled"
    r = subprocess.run(["vai_c_xir", "-x", str(xm), "-a", a.arch, "-o", str(cdir), "-n", "tf_s1"],
                       capture_output=True, text=True)
    (qd.parent / "compile.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        raise SystemExit(f"compile failed; see {qd.parent / 'compile.log'}")
    xinfo = qc.inspect_xmodel(cdir / "tf_s1.xmodel")
    vdir = qd.parent / "vectors"
    vdir.mkdir(exist_ok=True)
    for i in range(4):
        j = i * (len(evals) // 4)
        np.save(vdir / f"{i:02d}_input.npy", evals[j].numpy())
        np.save(vdir / f"{i:02d}_quantsim.npy", outs[j].numpy())
        np.save(vdir / f"{i:02d}_float.npy", ref[j].numpy())
    meta = {"name": a.name, "xmodel_sha256": qc.sha256(cdir / "tf_s1.xmodel"), "n_dpu": xinfo["n_dpu"],
            "n_cpu": xinfo["n_cpu"], "workload_gop": xinfo["workload_gop"], "output_fix_point": fp,
            "subgraphs": xinfo["subgraphs"]}
    (qd.parent / "export.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{a.name}: exported {xinfo['n_dpu']} DPU / {xinfo['n_cpu']} CPU subgraphs, output fp {fp} -> {cdir}")


if __name__ == "__main__":
    main()
