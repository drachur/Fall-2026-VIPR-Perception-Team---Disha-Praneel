"""Export TransFuser-2022's four GPT fusion transformers to ONNX for timing on the A53 (ONNX Runtime).

Runs in the Vitis AI container (tools/vai.sh tf). Builds TransfuserBackbone from the upstream code
(same builder as tools/dump_reference.py), runs one forward pass on a synthetic frame, captures each
GPT block's real inputs, and exports:
  gpt1..gpt3  full (8 layers)
  gpt4        full is ~880 MB fp32 (n_embd 1512); exported as a 1-layer copy (gpt4_l1) whose time is
              scaled by n_layer. gpt3_l1 is exported too, to check that scaling against the full gpt3.
For each model it saves the inputs and the PyTorch outputs, so the board can verify ONNX Runtime.

  tools/vai.sh tf python tools/export_gpt_onnx.py --out build/gpt_onnx

Random weights (no checkpoint): timing does not depend on weight values.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import dump_reference as dr                          # noqa: E402
from bench.bench_raster_cpu import synthetic_cloud   # noqa: E402
import upstream_reference as up                       # noqa: E402  (tests/ is on path via dump_reference)


class GPTWrap(nn.Module):
    """ONNX-friendly signature: (image_anchors, lidar_anchors, velocity) -> (image_out, lidar_out)."""

    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt

    def forward(self, image, lidar, velocity):
        return self.gpt(image, lidar, velocity)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "build" / "gpt_onnx"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opset", type=int, default=13)
    # forwarded to the upstream builder
    ap.add_argument("--weights")
    ap.add_argument("--args-txt")
    ap.add_argument("--image-architecture", default="regnety_032")
    ap.add_argument("--lidar-architecture", default="regnety_032")
    ap.add_argument("--use-velocity", type=int, default=0)
    ap.add_argument("--velocity", type=float, default=5.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    net, cfg, info = dr.build_transfuser(a)
    net.eval()
    cap = {}
    for k in range(1, 5):
        getattr(net, f"transformer{k}").register_forward_pre_hook(
            lambda m, inp, k=k: cap.__setitem__(k, tuple(x.detach().clone() for x in inp)))
    rng = np.random.default_rng(a.seed)
    dr.run_transfuser(net, cfg, a, synthetic_cloud(rng, 30000), np.random.default_rng([a.seed, 0]))

    index = {"build_info": info, "n_layer": cfg.n_layer, "n_head": cfg.n_head, "block_exp": cfg.block_exp,
             "opset": a.opset, "torch": torch.__version__, "models": {}}
    jobs = [(f"gpt{k}", k, None) for k in (1, 2, 3)] + [("gpt3_l1", 3, 1), ("gpt4_l1", 4, 1)]
    for name, k, layers in jobs:
        gpt = getattr(net, f"transformer{k}")
        if layers is not None:
            gpt = copy.deepcopy(gpt)
            gpt.blocks = nn.Sequential(*list(gpt.blocks)[:layers])
        m = GPTWrap(gpt).eval()
        img, lid, vel = cap[k]
        with torch.no_grad():
            yi, yl = m(img, lid, vel)
        path = out / f"{name}.onnx"
        torch.onnx.export(m, (img, lid, vel), str(path), opset_version=a.opset,
                          input_names=["image", "lidar", "velocity"], output_names=["image_out", "lidar_out"],
                          do_constant_folding=True)
        for nm, arr in (("image", img), ("lidar", lid), ("velocity", vel), ("image_out", yi), ("lidar_out", yl)):
            np.save(out / f"{name}_{nm}.npy", arr.numpy())
        e = {"stage": k, "layers": layers or cfg.n_layer, "n_embd": gpt.n_embd, "params": n_params(gpt),
             "tokens": int(img.shape[2] * img.shape[3] + lid.shape[2] * lid.shape[3]),
             "image_shape": list(img.shape), "lidar_shape": list(lid.shape),
             "onnx_bytes": path.stat().st_size, "full_model_params": n_params(getattr(net, f"transformer{k}"))}
        index["models"][name] = e
        print(name, json.dumps(e), flush=True)
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(f"-> {out}/index.json")


if __name__ == "__main__":
    main()
