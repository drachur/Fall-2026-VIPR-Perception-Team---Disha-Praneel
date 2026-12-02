"""TransFuser-2022 perception frame on the KR260, both branches in one loop (GPT transformers excluded:
they run on the A53 at ~3-5 s/frame, measured separately by board/bench_gpt_onnx.py; zero stand-ins here).

  raster (A53, int8, rot90) ; image input (test vector, float -> float2fix)
  for k in 1..4:  LiDAR stage k (DPU + CPU sigmoid) ; image stage k (DPU + CPU sigmoid)
                  glue: pool anchors (LiDAR 8x8, image 5x22) -> [GPT k: zero stand-in] -> upsample + add
                        + requant for stage k+1   (host/glue.cpp, fused NHWC)
  1x1 change-channel convs (LiDAR + image) on the DPU

  python3 board/transfuser_frame.py --power hwmon:ina260_u14 --idle-s 5
Uses the grouped-conv-split xmodels (build/vai_board_gsplit, build/vai_board_img), C++ runner.
"""
from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "board")]
from xgraph import _f2f                                 # noqa: E402
from xgraph_cpp import CXGraph                          # noqa: E402
from golden.transfuser_input import BoardInput
from golden import bev_raster as br, hw_config as hc    # noqa: E402

B = ROOT / "build"


class Glue:
    def __init__(self):
        g = ctypes.CDLL(str(ROOT / "host/libhostglue.so"))
        p, i = ctypes.c_void_p, ctypes.c_int
        g.glue_pool_anchors_nhwc.argtypes = [p, i, i, i, i, i, i, p]
        g.glue_fuse_residual_nhwc.argtypes = [p, i, i, i, i, p, i, i, i, p]
        self.g, self.zero = g, {}

    def pool(self, q, fp_in, ah, aw):
        _, H, W, C = q.shape
        anchors = np.empty((C, ah, aw), np.float32)
        self.g.glue_pool_anchors_nhwc(q.ctypes.data, H, W, C, fp_in, ah, aw, anchors.ctypes.data)
        return anchors

    def residual(self, q, gpt, fp_in, fp_out, ah, aw):
        _, H, W, C = q.shape
        out = np.empty_like(q)
        self.g.glue_fuse_residual_nhwc(q.ctypes.data, H, W, C, fp_in, gpt.ctypes.data, ah, aw, fp_out,
                                       out.ctypes.data)
        return out

    def fuse(self, q, fp_in, fp_out, ah, aw):
        _, H, W, C = q.shape
        anchors = np.empty((C, ah, aw), np.float32)                     # GPT input tokens
        self.g.glue_pool_anchors_nhwc(q.ctypes.data, H, W, C, fp_in, ah, aw, anchors.ctypes.data)
        gpt = self.zero.setdefault((C, ah, aw), np.zeros((C, ah, aw), np.float32))  # GPT stand-in
        out = np.empty_like(q)
        self.g.glue_fuse_residual_nhwc(q.ctypes.data, H, W, C, fp_in, gpt.ctypes.data, ah, aw, fp_out,
                                       out.ctypes.data)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--measured", type=int, default=50)
    ap.add_argument("--target-point", type=float, nargs=2, metavar=("RIGHT", "NEG_FORWARD"))
    ap.add_argument("--points", type=int, default=30000)
    ap.add_argument("--power", default="none")
    ap.add_argument("--idle-s", type=float, default=0.0)
    ap.add_argument("--parallel", action="store_true",
                    help="run the LiDAR and image branch in two threads, joined at every GPT fusion point")
    ap.add_argument("--lidar-root", type=Path, default=B / "vai_board_gsplit/transfuser_2022/random_seed0")
    ap.add_argument("--image-root", type=Path, default=B / "vai_board_img/transfuser_2022/random_seed0")
    a = ap.parse_args()
    LR = a.lidar_root
    IR = a.image_root
    if LR.name != IR.name:
        raise ValueError("image and LiDAR checkpoint tags must match")
    lid = [CXGraph(str(LR / s / "compiled" / f"{s}.xmodel")) for s in ("tf_s1", "tf_s2", "tf_s3", "tf_s4", "tf_cc")]
    img = [CXGraph(str(IR / s / "compiled" / f"{s}.xmodel"))
           for s in ("tf_img_s1", "tf_img_s2", "tf_img_s3", "tf_img_s4", "tf_img_cc")]
    glue = Glue()
    k = ctypes.CDLL(str(ROOT / "hls/libbev_raster.so"))
    k.bev_raster.restype = ctypes.c_uint32
    k.bev_raster.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    cfg = br.RasterConfig.from_yaml(ROOT / "configs/adapters/transfuser_2022.yaml")
    words = np.frombuffer(hc.compile_config(cfg, 4, dpu_fix_point=lid[0].input_fix_point), np.uint32).copy()
    from bench.bench_raster_cpu import synthetic_cloud
    rng = np.random.default_rng(0)
    clouds = []
    for _ in range(8):
        p = np.zeros((a.points, 4), np.float32)
        p[:, :3] = synthetic_cloud(rng, a.points)
        clouds.append(p)
    image_q = _f2f(np.load(sorted((IR / "tf_img_s1/vectors").glob("*_input.npy"))[0])[0],
                   img[0].input_fix_point).transpose(1, 2, 0)[None].copy()
    packer = BoardInput(lid[0])
    if packer.tensor.shape[-1] == 3 and a.target_point is None:
        raise ValueError("--target-point is required for the three-channel benchmark")

    from bench.recorder import Run
    rec = Run(model="transfuser_2022",
              pipeline="perception: raster(A53)+lidar 5 stages+image 5 stages (DPU, grouped-conv split, C++ runner)"
                       "+fused glue (lidar 8x8, image 5x22 anchors); GPT excluded (zero stand-in)",
              warmup=a.warmup, measured=a.measured, power_source=a.power, idle_s=a.idle_s,
              notes=f"weight tag {LR.name}; {a.points} synthetic pts; GPT ~3-5 s/frame on the A53 not included",
              tag="perception_both_branches" + ("_parallel" if a.parallel else ""))
    if a.parallel:
        from concurrent.futures import ThreadPoolExecutor
        pool = ThreadPoolExecutor(2)
        zero = {}

        def branch_stage(g, x, ah, aw, last):
            y = g.run({g.input_name: x})[g.output_name].copy()           # DPU + CPU sigmoid
            return y, (None if last else glue.pool(y, g.output_fix_point, ah, aw))

        def branch_fuse(y, g, gnext, ah, aw):
            gpt = zero.setdefault((y.shape[3], ah, aw), np.zeros((y.shape[3], ah, aw), np.float32))
            return glue.residual(y, gpt, g.output_fix_point, gnext.input_fix_point, ah, aw)

        with rec:
            for f in range(a.warmup + a.measured):
                with rec.frame():
                    with rec.stage("raster"):
                        bev = packer.fill(k, clouds[f % 8], words, a.target_point)
                    xl, xi = bev, image_q
                    for s in range(5):
                        last = s == 4
                        with rec.stage("stage_both_branches"):
                            fl = pool.submit(branch_stage, lid[s], xl, 8, 8, last)
                            fi = pool.submit(branch_stage, img[s], xi, 5, 22, last)
                            (yl, _al), (yi, _ai) = fl.result(), fi.result()
                        # (GPT k would run here on _al, _ai; zero stand-in)
                        if not last:
                            with rec.stage("fuse_both_branches"):
                                fl = pool.submit(branch_fuse, yl, lid[s], lid[s + 1], 8, 8)
                                fi = pool.submit(branch_fuse, yi, img[s], img[s + 1], 5, 22)
                                xl, xi = fl.result(), fi.result()
        s = rec.summary
        pw = s["power"]
        print(f"{s['run_id']}: e2e p50 {s['e2e_ms']['p50']:.1f} ms p99 {s['e2e_ms']['p99']:.1f} ms; per frame raster "
              f"{s['stages_ms']['raster']['mean']:.1f}, stages {5 * s['stages_ms']['stage_both_branches']['mean']:.1f}, "
              f"fuse {4 * s['stages_ms']['fuse_both_branches']['mean']:.1f}"
              + (f"; active {pw['active_w']:.2f} W, dyn {pw['dyn_energy_per_frame_mj']:.0f} mJ/frame"
                 if pw["active_w"] is not None else ""))
        return
    with rec:
        for f in range(a.warmup + a.measured):
            with rec.frame():
                with rec.stage("raster"):
                    bev = packer.fill(k, clouds[f % 8], words, a.target_point)
                xl, xi = bev, image_q
                for s in range(5):
                    gl, gi = lid[s], img[s]
                    with rec.stage("lidar_dpu"):
                        yl = gl.run({gl.input_name: xl})[gl.output_name].copy()
                    with rec.stage("image_dpu"):
                        yi = gi.run({gi.input_name: xi})[gi.output_name].copy()
                    if s < 4:
                        with rec.stage("glue_lidar"):
                            xl = glue.fuse(yl, gl.output_fix_point, lid[s + 1].input_fix_point, 8, 8)
                        with rec.stage("glue_image"):
                            xi = glue.fuse(yi, gi.output_fix_point, img[s + 1].input_fix_point, 5, 22)
    s = rec.summary
    per_frame = {n: v["mean"] * (1 if n == "raster" else (5 if n.endswith("dpu") else 4))
                 for n, v in s["stages_ms"].items()}
    pw = s["power"]
    print(f"{s['run_id']}: e2e p50 {s['e2e_ms']['p50']:.1f} ms p99 {s['e2e_ms']['p99']:.1f} ms; per frame "
          + ", ".join(f"{n} {v:.1f}" for n, v in per_frame.items())
          + (f"; active {pw['active_w']:.2f} W, dyn {pw['dyn_energy_per_frame_mj']:.0f} mJ/frame"
             if pw["active_w"] is not None else ""))


if __name__ == "__main__":
    main()
