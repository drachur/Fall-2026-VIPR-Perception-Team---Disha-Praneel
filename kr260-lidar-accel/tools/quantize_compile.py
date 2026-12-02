"""PTQ (vai_q_pytorch) + compile (vai_c_xir) of the DPU-bound LiDAR subgraphs, built from UPSTREAM
modules (same builders as tools/dump_reference.py), for the K26 DPU (DPUCZDX8G_ISA1_B4096).

  tools/vai.sh if python tools/quantize_compile.py --model interfuser      [--weights ...]
  tools/vai.sh tf python tools/quantize_compile.py --model transfuser_2022 [--weights ... --args-txt ...]

Subgraphs (what the DPU runs; everything else stays on the ARM host):
  interfuser       if_lidar        resnet18d features[-1] -> 1x1 proj 512->256   (spatial mean: host)
  transfuser_2022  tf_s1 .. tf_s4  RegNetY-032 stem+s1, s2, s3, s4 (GPT fusion between them: host)
                   tf_cc           1x1 conv 1512->512 after fusion 4
TransFuser SE blocks are rewritten x.mean((2,3),keepdim) -> adaptive_avg_pool2d(x,1) (identical in
float; checked here numerically) so the mean runs on the DPU; the sigmoid still goes to the CPU.

Calibration/eval inputs are produced by running the full float upstream model on synthetic point
clouds (and synthetic camera images for TransFuser fusion). Without --weights everything is random:
the run proves the FLOW (quantize -> xmodel -> compile -> partition, fix positions, workload);
its accuracy numbers mean nothing. Arch: the container's KV260 arch.json (= generic B4096);
RECOMPILE with the board's arch.json once the overlay is known.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]
import dump_reference as dr                          # noqa: E402
from bench.bench_raster_cpu import synthetic_cloud   # noqa: E402

TARGET = "DPUCZDX8G_ISA1_B4096"
ARCH = "/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json"


# ------------------------------------------------------------------------------------ subgraphs
class IFLidarDPU(nn.Module):
    def __init__(self, embed):
        super().__init__()
        self.backbone, self.proj = embed.backbone, embed.proj

    def forward(self, x):
        return self.proj(self.backbone(x)[-1])


class TFStem1(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.conv1, self.bn1, self.act1, self.maxpool, self.layer1 = m.conv1, m.bn1, m.act1, m.maxpool, m.layer1

    def forward(self, x):
        return self.layer1(self.maxpool(self.act1(self.bn1(self.conv1(x)))))


class Wrap(nn.Module):
    def __init__(self, mod):
        super().__init__()
        self.mod = mod

    def forward(self, x):
        return self.mod(x)


def patch_se_pool():
    """timm 0.6.7 SEModule: x.mean((2,3), keepdim=True) -> adaptive_avg_pool2d(x, 1). Float-identical."""
    from timm.models.layers.squeeze_excite import SEModule
    orig = SEModule.forward

    def forward(self, x):
        x_se = F.adaptive_avg_pool2d(x, 1)
        x_se = self.fc1(x_se)
        x_se = self.act(self.bn(x_se))
        x_se = self.fc2(x_se)
        return x * self.gate(x_se)
    return SEModule, orig, forward


class GroupSplitConv(nn.Module):
    """A grouped Conv2d (groups G > 1, not depthwise) as G ordinary convs on channel slices + concat.
    Same function as the original (identical weights, same per-group arithmetic); used to test whether
    the DPU compiler stops expanding grouped convs to dense ones."""

    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        G = conv.groups
        self.cin_g, cout_g = conv.in_channels // G, conv.out_channels // G
        self.convs = nn.ModuleList()
        for g in range(G):
            c = nn.Conv2d(self.cin_g, cout_g, conv.kernel_size, conv.stride, conv.padding, conv.dilation,
                          groups=1, bias=conv.bias is not None, padding_mode=conv.padding_mode)
            c.weight.data = conv.weight.data[g * cout_g:(g + 1) * cout_g].clone()
            if conv.bias is not None:
                c.bias.data = conv.bias.data[g * cout_g:(g + 1) * cout_g].clone()
            self.convs.append(c)

    def forward(self, x):
        return torch.cat([c(x[:, g * self.cin_g:(g + 1) * self.cin_g]) for g, c in enumerate(self.convs)], dim=1)


class GroupSplitConvBnAct(nn.Module):
    """timm ConvNormAct(grouped conv, BatchNormAct2d) as G branches conv -> BN slice -> act, then concat.
    BN and the activation are per-channel, so moving them before the concat is the same function; it
    keeps each ReLU fused with its conv on the DPU (a ReLU after a concat would go to the CPU)."""

    def __init__(self, cna):
        super().__init__()
        conv, bn = cna.conv, cna.bn
        G = conv.groups
        self.cin_g, cout_g = conv.in_channels // G, conv.out_channels // G
        self.branches = nn.ModuleList()
        for g in range(G):
            sl = slice(g * cout_g, (g + 1) * cout_g)
            c = nn.Conv2d(self.cin_g, cout_g, conv.kernel_size, conv.stride, conv.padding, conv.dilation,
                          groups=1, bias=conv.bias is not None, padding_mode=conv.padding_mode)
            c.weight.data = conv.weight.data[sl].clone()
            if conv.bias is not None:
                c.bias.data = conv.bias.data[sl].clone()
            b = nn.BatchNorm2d(cout_g, eps=bn.eps, momentum=bn.momentum)
            b.weight.data, b.bias.data = bn.weight.data[sl].clone(), bn.bias.data[sl].clone()
            b.running_mean.data, b.running_var.data = bn.running_mean[sl].clone(), bn.running_var[sl].clone()
            act = nn.ReLU() if isinstance(bn.act, nn.ReLU) else bn.act
            self.branches.append(nn.Sequential(c, b, act))

    def forward(self, x):
        return torch.cat([br(x[:, g * self.cin_g:(g + 1) * self.cin_g]) for g, br in enumerate(self.branches)], dim=1)


def split_grouped_convs(root: nn.Module) -> list:
    """Replace every non-depthwise grouped conv under root; returns [(name, groups, cin, cout)].
    A timm ConvNormAct around it is replaced as a whole (GroupSplitConvBnAct), a bare Conv2d by
    GroupSplitConv."""
    from timm.models.layers import ConvNormAct
    from timm.models.layers.norm_act import BatchNormAct2d
    grouped = lambda c: type(c) is nn.Conv2d and c.groups > 1 and c.groups != c.in_channels
    done, replaced = [], set()
    for name, parent in list(root.named_modules()):
        if any(name == r or name.startswith(r + ".") for r in replaced):
            continue                                   # inside a module that was already replaced
        for child_name, child in list(parent.named_children()):
            full = f"{name}.{child_name}".strip(".")
            # (TransFuser's LidarEncoder deletes stem.conv, so a ConvNormAct may have no .conv)
            if (isinstance(child, ConvNormAct) and grouped(getattr(child, "conv", None))
                    and type(getattr(child, "bn", None)) is BatchNormAct2d
                    and isinstance(child.bn.drop, nn.Identity)):
                c = child.conv
                setattr(parent, child_name, GroupSplitConvBnAct(child).train(child.training))
                replaced.add(full)
                done.append((full, c.groups, c.in_channels, c.out_channels))
            elif grouped(child):
                setattr(parent, child_name, GroupSplitConv(child).train(child.training))
                done.append((full, child.groups, child.in_channels, child.out_channels))
    return done


# ------------------------------------------------------------------------------------ data
def collect(model, net, cfg, a, n, seed):
    """Run the full float upstream model on n synthetic clouds; return {boundary: [tensors]}."""
    rng = np.random.default_rng(seed)
    run = dr.MODELS[model][1]
    out: dict[str, list] = {}
    for i in range(n):
        xyz = synthetic_cloud(rng, a.n_points)
        t = run(net, cfg, a, xyz, np.random.default_rng([seed, i]))
        t["points"] = torch.from_numpy(xyz)
        for k, v in t.items():
            out.setdefault(k, []).append(v)
    return out


def stage1_packets(net, cfg, paths):
    from golden.transfuser_input import target_image
    stage = TFStem1(net.lidar_encoder._model).eval()
    data = {"points": [], "target_point": [], "lidar_bev": [], "lidar_s1": []}
    with torch.no_grad():
        for path in paths:
            with np.load(path, allow_pickle=False) as packet:
                cloud = np.asarray(packet["lidar"], np.float32)
                target = packet["target_point"].copy()
            bev = dr.up.transfuser_prepare_lidar(cloud[:, :3].copy())
            if cfg.use_target_point_image:
                bev = np.concatenate((bev, target_image(target)[None]))
            tensor = torch.from_numpy(bev)[None]
            data["points"].append(torch.from_numpy(cloud))
            data["target_point"].append(torch.from_numpy(target))
            data["lidar_bev"].append(tensor)
            data["lidar_s1"].append(stage(tensor))
    return data


def subgraphs(model, net):
    if model == "interfuser":
        return [("if_lidar", IFLidarDPU(net.lidar_patch_embed), "lidar_bev", "lidar_token"),
                # camera branch: ResNet50-D features[-1] -> 1x1 proj (same wrapper); 224x224 views and
                # the 128x128 center view are separate xmodels (different input sizes)
                ("if_rgb", IFLidarDPU(net.rgb_patch_embed), "input_rgb", "rgb_token_1"),
                ("if_rgb_center", IFLidarDPU(net.rgb_patch_embed), "input_rgb_center", "rgb_token_4")]
    m = net.lidar_encoder._model
    return [("tf_s1", TFStem1(m), "lidar_bev", "lidar_s1"),
            ("tf_s2", Wrap(m.layer2), "lidar_s1_fused", "lidar_s2"),
            ("tf_s3", Wrap(m.layer3), "lidar_s2_fused", "lidar_s3"),
            ("tf_s4", Wrap(m.layer4), "lidar_s3_fused", "lidar_s4"),
            ("tf_cc", Wrap(net.change_channel_conv_lidar), "lidar_s4_fused", "lidar_cc"),
            # camera branch (RegNetY-032 on the 160x704 image), same stage split around the fusions
            ("tf_img_s1", TFStem1(net.image_encoder.features), "image_norm", "image_s1"),
            ("tf_img_s2", Wrap(net.image_encoder.features.layer2), "image_s1_fused", "image_s2"),
            ("tf_img_s3", Wrap(net.image_encoder.features.layer3), "image_s2_fused", "image_s3"),
            ("tf_img_s4", Wrap(net.image_encoder.features.layer4), "image_s3_fused", "image_s4"),
            ("tf_img_cc", Wrap(net.change_channel_conv_image), "image_s4_fused", "image_cc")]


def metrics(ref: torch.Tensor, got: torch.Tensor) -> dict:
    r, g = ref.flatten().double(), got.flatten().double()
    cos = float(F.cosine_similarity(r, g, dim=0)) if r.norm() > 0 and g.norm() > 0 else float("nan")
    return {"cosine": cos, "rel_l2": float((r - g).norm() / (r.norm() + 1e-30)),
            "max_abs": float((r - g).abs().max())}


# ------------------------------------------------------------------------------------ xir
def inspect_xmodel(path: Path) -> dict:
    import xir
    g = xir.Graph.deserialize(str(path))
    subs = g.get_root_subgraph().toposort_child_subgraph()
    info = {"subgraphs": []}
    for s in subs:
        dev = s.get_attr("device") if s.has_attr("device") else "?"
        e = {"name": s.get_name(), "device": dev}
        if dev == "DPU":
            for k in ("workload", "dpu_fingerprint", "dpu_name"):
                if s.has_attr(k):
                    v = s.get_attr(k)
                    e[k] = int(v) if isinstance(v, int) else str(v)
            e["inputs"] = [{"name": t.name, "shape": list(t.dims),
                            "fix_point": t.get_attr("fix_point") if t.has_attr("fix_point") else None}
                           for t in s.get_input_tensors()]
            e["outputs"] = [{"name": t.name, "shape": list(t.dims),
                             "fix_point": t.get_attr("fix_point") if t.has_attr("fix_point") else None}
                            for t in s.get_output_tensors()]
        info["subgraphs"].append(e)
    info["n_dpu"] = sum(e["device"] == "DPU" for e in info["subgraphs"])
    info["n_cpu"] = sum(e["device"] == "CPU" for e in info["subgraphs"])
    info["workload_gop"] = sum(e.get("workload", 0) for e in info["subgraphs"]) / 1e9
    return info


def bev_input_lut(fix_point: int, model: str) -> dict:
    """The DPU input is int8 = clamp(round(x * 2^fix_point), -128, 127). BEV values are count/5
    (count 0..5 for below/above, 0..10 for InterFuser's sum channel), so the HLS kernel can emit the
    DPU-ready int8 directly with this LUT. Reports where the int8 grid is inexact or saturates."""
    max_count = 10 if model == "interfuser" else 5
    lut, worst = [], 0.0
    for c in range(max_count + 1):
        x = c / 5
        q = max(-128, min(127, int(np.floor(x * 2 ** fix_point + 0.5))))
        lut.append(q)
        worst = max(worst, abs(q / 2 ** fix_point - x))
    return {"fix_point": fix_point, "count_to_int8": lut, "max_abs_error": worst,
            "saturated_counts": [c for c, q in enumerate(lut) if q == 127 and c / 5 * 2 ** fix_point > 127]}


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(dr.MODELS), required=True)
    ap.add_argument("--weights")
    ap.add_argument("--args-txt")
    ap.add_argument("--calib", type=int, default=32, help="synthetic calibration frames")
    ap.add_argument("--eval", type=int, default=8, help="held-out synthetic frames for quant error")
    ap.add_argument("--n-points", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--stage1-packets", type=Path, help="directory of recorded tick_*.npz with XYZI and target_point, for --only tf_s1")
    ap.add_argument("--group-split", action="store_true",
                    help="TransFuser: rewrite grouped convs as per-group convs + concat (float-identical)")
    ap.add_argument("--arch", default=ARCH)
    ap.add_argument("--out", default=str(ROOT / "build" / "vai"))
    # forwarded to the upstream builders / runners
    ap.add_argument("--image-architecture", default="regnety_032")
    ap.add_argument("--lidar-architecture", default="regnety_032")
    ap.add_argument("--use-velocity", type=int, default=0)
    ap.add_argument("--velocity", type=float, default=5.0)
    ap.add_argument("--compass", type=float, default=0.0)
    ap.add_argument("--target-x", type=float, default=0.0)
    ap.add_argument("--target-y", type=float, default=20.0)
    a = ap.parse_args(argv)
    from pytorch_nndct.apis import torch_quantizer

    torch.set_num_threads(4)
    net, cfg, info = dr.MODELS[a.model][0](a)
    tag = f"w_{dr.sha256_file(a.weights)[:12]}" if a.weights else f"random_seed{a.seed}"
    out = Path(a.out) / a.model / tag
    out.mkdir(parents=True, exist_ok=True)

    print(f"collecting {a.calib} calib + {a.eval} eval frames from the float model ...", flush=True)
    packet_paths = []
    if a.stage1_packets:
        if a.model != "transfuser_2022" or a.only != ["tf_s1"]:
            ap.error("--stage1-packets requires TransFuser and --only tf_s1")
        packet_paths = sorted(a.stage1_packets.glob("tick_*.npz"))
        if min(a.calib, a.eval) < 1 or len(packet_paths) < a.calib + a.eval:
            ap.error("insufficient distinct recorded frames for calibration and evaluation")
        packet_paths = packet_paths[:a.calib + a.eval]
        calib = stage1_packets(net, cfg, packet_paths[:a.calib])
        evals = stage1_packets(net, cfg, packet_paths[a.calib:])
    else:
        calib = collect(a.model, net, cfg, a, a.calib, a.seed + 1000)
        evals = collect(a.model, net, cfg, a, a.eval, a.seed + 2000)

    se_check = None
    if a.model == "transfuser_2022":
        SE, orig, new = patch_se_pool()
        if a.stage1_packets:
            probe = TFStem1(net.lidar_encoder._model)
            x = calib["lidar_bev"][0]
        else:
            probe = net.lidar_encoder._model.layer2
            x = calib["lidar_s1_fused"][0]
        with torch.no_grad():
            y0 = probe(x)
            SE.forward = new
            y1 = probe(x)
        se_check = metrics(y0, y1)
        if se_check["rel_l2"] > 1e-5:
            raise SystemExit(f"SE mean->avgpool rewrite is not float-equivalent: {se_check}")
    split_info = None
    if a.group_split:
        if a.model != "transfuser_2022":
            raise SystemExit("--group-split is for TransFuser's RegNetY")
        split = split_grouped_convs(net.lidar_encoder._model) + split_grouped_convs(net.image_encoder.features)
        if a.stage1_packets:
            probe, x, expected = TFStem1(net.lidar_encoder._model), calib["lidar_bev"][0], calib["lidar_s1"][0]
        else:
            probe, x, expected = net.lidar_encoder._model.layer3, calib["lidar_s2_fused"][0], calib["lidar_s3"][0]
        with torch.no_grad():
            y1 = probe(x)
        split_info = {"n_convs_split": len(split), "groups": sorted({s[1] for s in split}),
                      "check_vs_upstream": metrics(expected, y1)}
        if split_info["check_vs_upstream"]["rel_l2"] > 1e-5:
            raise RuntimeError(f"group split changed the float output: {split_info}")
        if not a.stage1_packets:
            split_info["check_vs_upstream_layer3"] = split_info["check_vs_upstream"]
        print(f"group split: {len(split)} convs, groups {split_info['groups']}, "
              f"vs upstream rel L2 {split_info['check_vs_upstream']['rel_l2']:.2e}", flush=True)

    summary = {"model": a.model, "tag": tag, "target": TARGET, "arch_json": a.arch,
               "arch_json_sha256": sha256(Path(a.arch)), "build_info": info,
               "weights": {"sha256": dr.sha256_file(a.weights)} if a.weights else
                          {"random_init_seed": a.seed, "note": "flow check only; accuracy meaningless"},
               "calib_frames": a.calib, "eval_frames": a.eval, "calib_data": "recorded" if packet_paths else "synthetic",
               "se_rewrite_check": se_check, "group_split": split_info, "subgraphs": {}}
    if packet_paths:
        summary["packets"] = [{"name": p.name, "sha256": sha256(p), "split": "calib" if i < a.calib else "eval"} for i, p in enumerate(packet_paths)]
    for name, mod, in_key, out_key in subgraphs(a.model, net):
        if a.only and name not in a.only:
            continue
        mod = mod.eval()
        qdir, cdir = out / name / "quantize", out / name / "compiled"
        print(f"\n######## {name}: {tuple(calib[in_key][0].shape)} -> {out_key}", flush=True)
        with torch.no_grad():
            float_err = [metrics(evals[out_key][i], mod(evals[in_key][i])) for i in range(a.eval)]
            q = torch_quantizer("calib", mod, (calib[in_key][0],), output_dir=str(qdir),
                                device=torch.device("cpu"), target=TARGET)
            for x in calib[in_key]:
                q.quant_model(x.clone())
            q.export_quant_config()
            q = torch_quantizer("test", mod, (calib[in_key][0],), output_dir=str(qdir),
                                device=torch.device("cpu"), target=TARGET)
            q_err = [metrics(evals[out_key][i], q.quant_model(evals[in_key][i].clone())) for i in range(a.eval)]
            # DPU test vectors: input, quantizer-simulated output (what the DPU should reproduce)
            # and float output, for the first eval frames (+ raw points when the input is the BEV).
            vdir = out / name / "vectors"
            vdir.mkdir(parents=True, exist_ok=True)
            for i in range(a.eval if a.stage1_packets else min(a.eval, 4)):
                np.save(vdir / f"{i:02d}_input.npy", evals[in_key][i].numpy())
                np.save(vdir / f"{i:02d}_quantsim.npy", q.quant_model(evals[in_key][i].clone()).numpy())
                np.save(vdir / f"{i:02d}_float.npy", evals[out_key][i].numpy())
                if in_key == "lidar_bev":
                    np.save(vdir / f"{i:02d}_points.npy", evals["points"][i].numpy())
                    if "target_point" in evals:
                        np.save(vdir / f"{i:02d}_target.npy", evals["target_point"][i].numpy())
            q.export_xmodel(output_dir=str(qdir), deploy_check=False)
        xm = sorted(qdir.glob("*_int.xmodel"))[-1]
        cmd = ["vai_c_xir", "-x", str(xm), "-a", a.arch, "-o", str(cdir), "-n", name]
        r = subprocess.run(cmd, capture_output=True, text=True)
        (out / name / "compile.log").write_text(r.stdout + r.stderr)
        if r.returncode:
            raise SystemExit(f"compile failed for {name}; see {out / name / 'compile.log'}")
        compiled = cdir / f"{name}.xmodel"
        xinfo = inspect_xmodel(compiled)
        agg = lambda L, k, f: f(e[k] for e in L)
        summary["subgraphs"][name] = {
            "input": in_key, "output": out_key, "input_shape": list(calib[in_key][0].shape),
            "float_wrapper_vs_upstream": {"max_rel_l2": agg(float_err, "rel_l2", max)},
            "quant_vs_float": {"min_cosine": agg(q_err, "cosine", min), "max_rel_l2": agg(q_err, "rel_l2", max),
                               "mean_rel_l2": sum(e["rel_l2"] for e in q_err) / len(q_err)},
            "quantized_xmodel": {"path": str(xm.relative_to(ROOT)), "sha256": sha256(xm)},
            "compiled_xmodel": {"path": str(compiled.relative_to(ROOT)), "sha256": sha256(compiled)},
            "compiled": xinfo,
            "compiler_summary": [l.split("]")[-1].strip() for l in (r.stdout + r.stderr).splitlines()
                                 if re.search(r"subgraph number", l)],
        }
        if in_key == "lidar_bev":
            s_in = [i for g in xinfo["subgraphs"] if g["device"] == "DPU" for i in g["inputs"]]
            summary["subgraphs"][name]["bev_input_int8"] = bev_input_lut(s_in[0]["fix_point"], a.model)
        s = summary["subgraphs"][name]
        print(f"{name}: DPU {xinfo['n_dpu']} / CPU {xinfo['n_cpu']} subgraphs, "
              f"{xinfo['workload_gop']:.3f} GOP, quant min cos {s['quant_vs_float']['min_cosine']:.4f}")
        if s["float_wrapper_vs_upstream"]["max_rel_l2"] > 1e-5:
            raise SystemExit(f"{name}: deploy wrapper does not reproduce the upstream float boundary")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"\n-> {out / 'summary.json'}")


if __name__ == "__main__":
    main()
