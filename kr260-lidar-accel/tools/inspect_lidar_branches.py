"""Vitis AI inspector on the LiDAR CNN branches of TransFuser-2022 and InterFuser.

Architecture only (random weights): operator support and DPU/CPU partitioning do not depend on
weight values. Rerun with the real arch.json fingerprint from the board once known.

Run inside xilinx/vitis-ai-pytorch-cpu:ubuntu2004-3.5.0.306 (see tools/run_inspector.sh):
  python tools/inspect_lidar_branches.py --target DPUCZDX8G_ISA1_B4096 --out reports/inspector
"""
import argparse
import os

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_nndct.apis import Inspector


# --------------------------------------------------------------------------- SE variants
def patch_se(variant):
    """orig      : timm 0.6.7 SEModule as-is (x.mean -> fc1 -> act -> fc2 -> sigmoid -> mul)
    pool      : mean -> adaptive_avg_pool2d(1). Identical in float: semantics preserved.
    pool_hsig : pool + sigmoid -> hardsigmoid. CHANGES THE MODEL (needs fine-tuning); inspected
                only to quantify what a retrained variant would gain. Not the deployment plan."""
    if variant == "orig":
        return
    from timm.models.layers.squeeze_excite import SEModule

    def forward(self, x):
        x_se = F.adaptive_avg_pool2d(x, 1)
        x_se = self.fc2(self.act(self.bn(self.fc1(x_se))))
        g = F.hardsigmoid(x_se) if variant == "pool_hsig" else torch.sigmoid(x_se)
        return x * g
    SEModule.forward = forward


# --------------------------------------------------------------------------- TransFuser 2022
def transfuser_lidar_regnet(in_ch):
    """Mirror of transfuser.py LidarEncoder for regnety_032 (stem conv replaced for in_ch)."""
    m = timm.create_model("regnety_032", pretrained=False)
    old = m.stem.conv
    m.stem.conv = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding,
                            bias=old.bias is not None)
    return m


class TFLidarBackbone(nn.Module):
    """stem -> s1..s4 -> 1x1 change_channel_conv_lidar (1512->512); no fusion in between."""
    def __init__(self, in_ch=2):
        super().__init__()
        m = transfuser_lidar_regnet(in_ch)
        self.stem, self.s1, self.s2, self.s3, self.s4 = m.stem, m.s1, m.s2, m.s3, m.s4
        self.change_channel = nn.Conv2d(1512, 512, 1)

    def forward(self, x):
        return self.change_channel(self.s4(self.s3(self.s2(self.s1(self.stem(x))))))


class TFStage(nn.Module):
    """One stage as it would be deployed between two fusion transformers."""
    def __init__(self, stage, in_ch=2):
        super().__init__()
        m = transfuser_lidar_regnet(in_ch)
        self.body = nn.Sequential(m.stem, m.s1) if stage == 1 else getattr(m, f"s{stage}")

    def forward(self, x):
        return self.body(x)


class TFFusionGlue(nn.Module):
    """Ops around each GPT block (transformer itself replaced by identity): pool to 8x8 anchors,
    bilinear upsample back, residual add."""
    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((8, 8))

    def forward(self, x):
        t = self.pool(x)
        up = F.interpolate(t, size=(x.shape[2], x.shape[3]), mode="bilinear", align_corners=False)
        return x + up


# --------------------------------------------------------------------------- InterFuser
class IFLidarBranch(nn.Module):
    """resnet18d(features_only, out_indices=[4]) -> 1x1 proj 512->256 -> spatial mean (HybridEmbed)."""
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("resnet18d", pretrained=False, in_chans=3,
                                          features_only=True, out_indices=[4])
        self.proj = nn.Conv2d(512, 256, 1)

    def forward(self, x):
        x = self.proj(self.backbone(x)[-1])
        return x, torch.mean(x, [2, 3], keepdim=False)


CASES = {
    "tf_lidar_backbone_2ch": (lambda: TFLidarBackbone(2), (1, 2, 256, 256)),
    "tf_lidar_backbone_3ch": (lambda: TFLidarBackbone(3), (1, 3, 256, 256)),  # with target-point channel
    "tf_stage1": (lambda: TFStage(1), (1, 2, 256, 256)),
    "tf_stage2": (lambda: TFStage(2), (1, 72, 64, 64)),
    "tf_stage3": (lambda: TFStage(3), (1, 216, 32, 32)),
    "tf_stage4": (lambda: TFStage(4), (1, 576, 16, 16)),
    "tf_fusion_glue_s1": (TFFusionGlue, (1, 72, 64, 64)),
    "if_lidar_branch": (IFLidarBranch, (1, 3, 224, 224)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="DPUCZDX8G_ISA1_B4096")
    ap.add_argument("--out", default="reports/inspector")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--se-variant", default="orig", choices=["orig", "pool", "pool_hsig"])
    a = ap.parse_args()
    patch_se(a.se_variant)
    torch.manual_seed(0)
    for name, (ctor, shape) in CASES.items():
        if a.only and name not in a.only:
            continue
        model = ctor().eval()
        suffix = "" if a.se_variant == "orig" else f"__se_{a.se_variant}"
        out_dir = os.path.join(a.out, a.target, name + suffix)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n######## {name} {shape}", flush=True)
        Inspector(a.target).inspect(model, (torch.randn(*shape),), device=torch.device("cpu"),
                                    output_dir=out_dir, image_format="svg")


if __name__ == "__main__":
    main()
