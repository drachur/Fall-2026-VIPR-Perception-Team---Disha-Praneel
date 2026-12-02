"""Quantize + compile the TRAINED InterFuser DPU subgraphs on agent-faithful real inputs, and score them on
held-out frames against the FP32 model. One subgraph per process (the Vitis AI quantizer keeps global state).

Subgraphs (same wrapper as tools/quantize_compile.py IFLidarDPU: backbone features[-1] -> 1x1 proj 256):
  if_lidar    resnet18d LiDAR branch, input (1,3,224,224) from interfuser_tick_lidar (below/above/sum)
  if_rgb224   resnet50d camera branch, front view: Resize2FixedSize((341,256)) -> CenterCrop 224
  if_rgb128   same weights, left/right views (Resize (195,146) -> CenterCrop 128) and the center view
              (front image, CenterCrop 128, no resize): one xmodel for all three 128x128 inputs
Input construction follows leaderboard/team_code/interfuser_agent.py:
  - LiDAR: the agent only stores the BEV on even steps (prev_lidar), i.e. one half-sweep per pair of ticks;
    near-empty back-half ticks (< --min-occupied cells) never reach the model and are skipped.
  - Cameras: the recordings use TransFuser's rig (960x480, fov 120, yaw 0/-60/60). InterFuser's rig is
    800x600 (front) / 400x300 (sides) at fov 100. Approximation: center-crop 640x480 (~98 deg horizontal fov,
    4:3) and resize to 800x600 / 400x300, then the agent's own PIL resize + center crop + ImageNet normalize.

  VAI_DATA=<outputs> tools/vai.sh if python tools/interfuser_trained_build.py --only if_lidar \
      --weights /data/checkpoints/interfuser/interfuser.pth.tar \
      --lidar-calib 'build/data/town05_lidar/points/tick_*.npz' --lidar-eval '/data/Town05-RGB-ZMXqPw/packets/tick_*.npz' \
      --camera-packets '/data/Town05-RGB-ZMXqPw/packets/tick_*.npz' --camera-eval 6 \
      --arch /work/configs/dpu/kr260_board_arch.json --out build/interfuser_trained
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import dump_reference as dr                          # noqa: E402
import quantize_compile as qc                        # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # timm IMAGENET_DEFAULT_MEAN / STD


def lidar_inputs(pattern: str, min_occ: int):
    out, names = [], []
    for p in sorted(glob.glob(pattern)):
        with np.load(p, allow_pickle=False) as d:
            xyz = np.asarray(d["lidar"], np.float32)[:, :3].copy()
        bev = dr.up.interfuser_tick_lidar(xyz, 0.0, (0.0, 0.0), apply_transform=True)   # agent tick(), identity pose
        if int((bev[2] > 0).sum()) >= min_occ:
            out.append(torch.from_numpy(bev)[None])
            names.append(Path(p).name)
    return out, names


def agent_transform(size, need_scale=True):
    """create_carla_rgb_transform from interfuser_agent.py (Resize2FixedSize = PIL Image.resize(size))."""
    from torchvision import transforms
    pre = {224: (341, 256), 128: (195, 146)}[size]
    t = [transforms.CenterCrop(size), transforms.ToTensor(), transforms.Normalize(mean=MEAN, std=STD)]
    return (lambda img: transforms.Compose(t)(img.resize(pre))) if need_scale else transforms.Compose(t)


def rig_approx(img: np.ndarray, size: tuple):
    """TransFuser-rig 960x480 fov120 -> approx. InterFuser fov100 4:3 image of `size` (PIL)."""
    from PIL import Image
    h, w, _ = img.shape
    crop = img[:, (w - 640) // 2:(w + 640) // 2]          # 640x480, ~98 deg horizontal fov
    return Image.fromarray(crop).resize(size, Image.BILINEAR)


def camera_inputs(pattern: str):
    front224, side128, names = [], [], []
    t224, t128, tcen = agent_transform(224), agent_transform(128), agent_transform(128, need_scale=False)
    for p in sorted(glob.glob(pattern)):
        with np.load(p, allow_pickle=False) as d:
            fr, le, ri = d["front"], d["left"], d["right"]
        front = rig_approx(fr, (800, 600))
        front224.append(t224(front)[None])
        side128.append([t128(rig_approx(le, (400, 300)))[None], t128(rig_approx(ri, (400, 300)))[None],
                        tcen(front)[None]])
        names.append(Path(p).name)
    return front224, side128, names


def frame_metrics(ref, got):
    r, g = ref.flatten().double(), got.flatten().double()
    return float((r - g).norm() / r.norm()), float(torch.nn.functional.cosine_similarity(r, g, dim=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", required=True, choices=["if_lidar", "if_rgb224", "if_rgb128"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--lidar-calib", required=True)
    ap.add_argument("--lidar-eval", required=True)
    ap.add_argument("--min-occupied", type=int, default=1000)
    ap.add_argument("--camera-packets", required=True)
    ap.add_argument("--camera-eval", type=int, default=6, help="last N camera packets are held out")
    ap.add_argument("--arch", default=qc.ARCH)
    ap.add_argument("--out", type=Path, default=ROOT / "build" / "interfuser_trained")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fast-finetune", action="store_true", help="Vitis AI fast finetune (AdaQuant) on the calib inputs")
    ap.add_argument("--camera-calib-video", help="full-route front-camera video for camera calibration (varied scenes)")
    ap.add_argument("--camera-eval-video", help="a DIFFERENT run's video for held-out camera evaluation")
    ap.add_argument("--camera-video-frames", type=int, default=48)
    a = ap.parse_args()
    from pytorch_nndct.apis import torch_quantizer
    torch.set_num_threads(4)
    net, _, info = dr.build_interfuser(a)                 # strict state_dict load (raises on mismatch)
    net.eval()

    if a.only == "if_lidar":
        mod = qc.IFLidarDPU(net.lidar_patch_embed).eval()
        calib, cnames = lidar_inputs(a.lidar_calib, a.min_occupied)
        evals, enames = lidar_inputs(a.lidar_eval, a.min_occupied)
    else:
        mod = qc.IFLidarDPU(net.rgb_patch_embed).eval()
        f224, s128, names = camera_inputs(a.camera_packets)
        n = len(names) - a.camera_eval
        if a.only == "if_rgb224":
            calib, evals = f224[:n], f224[n:]
        else:
            calib, evals = [x for v in s128[:n] for x in v], [x for v in s128[n:] for x in v]
        cnames, enames = names[:n], names[n:]
        if a.camera_calib_video:
            # varied scenes: front-camera frames sampled across a full-route video (front224 / center128 views);
            # the 128 path keeps the capture's left/right views (no side-camera video exists)
            from interfuser_cam_robustness import video_frames
            def views(path, k):
                fr = video_frames(path, k)
                t224, tcen = agent_transform(224), agent_transform(128, need_scale=False)
                imgs = [rig_approx(img, (800, 600)) for _, img in fr]
                return ([t224(i)[None] for i in imgs] if a.only == "if_rgb224" else [tcen(i)[None] for i in imgs]), \
                       [f"{Path(path).parent.name}/frame{i}" for i, _ in fr]
            vc, vcn = views(a.camera_calib_video, a.camera_video_frames)
            ve, ven = views(a.camera_eval_video, a.camera_video_frames)
            side_c = [x for v in s128[:n] for x in v[:2]]
            side_e = [x for v in s128[n:] for x in v[:2]]
            calib = vc + ([] if a.only == "if_rgb224" else side_c)
            evals = ve + ([] if a.only == "if_rgb224" else side_e)
            cnames, enames = vcn + names[:n], ven + names[n:]

    out = (a.out / a.only).resolve()
    qd = out / "quantize"
    with torch.no_grad():
        ref = [mod(x) for x in evals]
    q = torch_quantizer("calib", mod, (calib[0],), output_dir=str(qd), device=torch.device("cpu"), target=qc.TARGET)

    def run(model, xs):                                   # forward-only pass (no labels needed)
        with torch.no_grad():
            for x in xs:
                model(x)

    if a.fast_finetune:                                   # Vitis AI AdaQuant: layer-wise weight reconstruction
        q.fast_finetune(run, (q.quant_model, calib))
    run(q.quant_model, calib)                             # activation calibration
    q.export_quant_config()
    # test mode in a second process would be cleanest; quant_info was just written, reload it here in test mode
    q = torch_quantizer("test", mod, (calib[0],), output_dir=str(qd), device=torch.device("cpu"), target=qc.TARGET)
    if a.fast_finetune:
        q.load_ft_param()
    with torch.no_grad():
        outs = [q.quant_model(x) for x in evals]
        m = [frame_metrics(y, yq) for y, yq in zip(ref, outs)]
        q.export_xmodel(output_dir=str(qd), deploy_check=False)
    rel, cos = np.array([v[0] for v in m]), np.array([v[1] for v in m])
    xm = sorted(qd.glob("*_int.xmodel"))[-1]
    cdir = out / "compiled"
    r = subprocess.run(["vai_c_xir", "-x", str(xm), "-a", a.arch, "-o", str(cdir), "-n", a.only],
                       capture_output=True, text=True)
    (out / "compile.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        raise SystemExit(f"compile failed; see {out / 'compile.log'}")
    xinfo = qc.inspect_xmodel(cdir / f"{a.only}.xmodel")
    vdir = out / "vectors"
    vdir.mkdir(exist_ok=True)
    for i in range(min(4, len(evals))):
        np.save(vdir / f"{i:02d}_input.npy", evals[i].numpy())
        np.save(vdir / f"{i:02d}_quantsim.npy", outs[i].numpy())
        np.save(vdir / f"{i:02d}_float.npy", ref[i].numpy())
    res = {"subgraph": a.only, "fast_finetune": a.fast_finetune, "camera_calib_video": a.camera_calib_video,
           "camera_eval_video": a.camera_eval_video, "weights_sha256": dr.sha256_file(a.weights), "build_info": info,
           "calib_frames": cnames, "eval_frames": enames, "n_calib_inputs": len(calib), "n_eval_inputs": len(evals),
           "rel_l2": {"median": float(np.median(rel)), "p95": float(np.percentile(rel, 95)), "max": float(rel.max()),
                      "per_input": rel.tolist()},
           "cosine": {"min": float(cos.min()), "median": float(np.median(cos))},
           "xmodel_sha256": qc.sha256(cdir / f"{a.only}.xmodel"), "n_dpu": xinfo["n_dpu"], "n_cpu": xinfo["n_cpu"],
           "workload_gop": xinfo["workload_gop"], "subgraphs": xinfo["subgraphs"]}
    (out / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
    din = [g for g in xinfo["subgraphs"] if g["device"] == "DPU"]
    print(f"{a.only}: calib {len(calib)} / eval {len(evals)} inputs; rel L2 median {np.median(rel):.4f} max {rel.max():.4f}; "
          f"cosine min {cos.min():.4f}; {xinfo['n_dpu']} DPU subgraph(s), {xinfo['workload_gop']:.2f} GOP, "
          f"in fp {din[0]['inputs'][0]['fix_point']} out fp {din[-1]['outputs'][0]['fix_point']}")


if __name__ == "__main__":
    main()
