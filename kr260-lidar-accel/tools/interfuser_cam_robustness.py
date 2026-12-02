"""Score an InterFuser camera-branch quant config on varied scenes: frames sampled across a full-route
front-camera video (TransFuser rig, 960x480; Disha's diagnostic recordings), through the same rig
approximation + agent transforms as tools/interfuser_trained_build.py.
  view front224 -> if_rgb224 configs;  view center128 -> if_rgb128 configs (center crop of the front image)
The video frames carry a text label at rows ~12-28; both agent crops exclude those rows.
One config per process (the Vitis AI quantizer keeps global state).

  VAI_DATA=<outputs> tools/vai.sh if python tools/interfuser_cam_robustness.py --video /data/<run>/reference/front-camera.mp4 \
      --view center128 --name ft --quant-dir build/interfuser_trained_ft/if_rgb128/quantize --fast-finetune \
      --weights /data/checkpoints/interfuser/interfuser.pth.tar --out build/interfuser_trained/robustness.json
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
import dump_reference as dr                                                  # noqa: E402
import quantize_compile as qc                                                # noqa: E402
from interfuser_trained_build import agent_transform, rig_approx, frame_metrics   # noqa: E402


def video_frames(path: str, n: int):
    import cv2
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(0, total - 1, n).round().astype(int)
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"cannot read frame {i}")
        out.append((int(i), bgr[:, :, ::-1].copy()))                     # BGR -> RGB, as the agent's PIL input
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--view", choices=["front224", "center128"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--quant-dir", type=Path, required=True)
    ap.add_argument("--fast-finetune", action="store_true", help="the config was fast-finetuned (load its params)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from pytorch_nndct.apis import torch_quantizer
    torch.set_num_threads(4)
    net, _, _ = dr.build_interfuser(a)
    net.eval()
    mod = qc.IFLidarDPU(net.rgb_patch_embed).eval()
    tf = agent_transform(224) if a.view == "front224" else agent_transform(128, need_scale=False)
    frames = video_frames(a.video, a.frames)
    xs = [tf(rig_approx(img, (800, 600)))[None] for _, img in frames]
    with torch.no_grad():
        ref = [mod(x) for x in xs]
    q = torch_quantizer("test", mod, (xs[0],), output_dir=str(a.quant_dir.resolve()), device=torch.device("cpu"),
                        target=qc.TARGET)
    if a.fast_finetune:
        q.load_ft_param()
    with torch.no_grad():
        m = [frame_metrics(y, q.quant_model(x)) for x, y in zip(xs, ref)]
    rel, cos = np.array([v[0] for v in m]), np.array([v[1] for v in m])
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    res[f"{a.view}:{a.name}"] = {"video": a.video, "frame_indices": [i for i, _ in frames],
                                 "rel_l2": {"median": float(np.median(rel)), "p95": float(np.percentile(rel, 95)),
                                            "max": float(rel.max())}, "cosine_min": float(cos.min())}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"{a.view}:{a.name}: {len(xs)} video frames; rel L2 median {np.median(rel):.4f} p95 {np.percentile(rel, 95):.4f} "
          f"max {rel.max():.4f}; cosine min {cos.min():.4f}")


if __name__ == "__main__":
    main()
