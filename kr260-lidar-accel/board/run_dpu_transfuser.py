"""TransFuser-2022 LiDAR branch on the KR260 DPU: per-stage xmodels (tf_s1..tf_s4, tf_cc), each
split by the SE sigmoids into several DPU subgraphs with CPU sigmoid in between (board/xgraph.py).

Run ON THE BOARD from ~/kr260-lidar-accel after board/load_dpu_overlay.sh:

  python3 board/run_dpu_transfuser.py check --root build/vai_board/transfuser_2022/random_seed0
  python3 board/run_dpu_transfuser.py bench --root ... --power hwmon:ina260_u14 --idle-s 5

check: per stage, feed the test-vector input (float -> float2fix) and compare the DPU output with
the quantizer simulation (LSB statistics) and the float model (cosine).
bench: LiDAR branch chain without the GPT transformers (they run on the host and need torch):
  raster (A53, int8 NHWC, written into tf_s1's input) -> tf_s1 -> [glue] -> tf_s2 -> [glue] -> tf_s3
  -> [glue] -> tf_s4 -> [glue] -> tf_cc, where glue = dequant, 8x8 avg-pool (GPT input), bilinear
  upsample of the (stand-in, zero) GPT output, residual add, requant for the next stage.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "board")]
from xgraph import XGraph, _f2f                       # noqa: E402
from golden.transfuser_input import BoardInput
from golden import bev_raster as br, hw_config as hc  # noqa: E402

STAGES = ["tf_s1", "tf_s2", "tf_s3", "tf_s4", "tf_cc"]


def load(root: Path, use_lut: bool = True, runner: str = "py") -> dict:
    if runner == "cpp":
        from xgraph_cpp import CXGraph as G
    else:
        G = XGraph
    gs = {}
    for s in STAGES:
        t0 = time.perf_counter()
        gs[s] = G(str(root / s / "compiled" / f"{s}.xmodel"), use_lut=use_lut)
        g = gs[s]
        print(f"{s}: {g.n_dpu} DPU / {g.n_cpu} CPU subgraphs ({g.n_lut} as sigmoid LUT, {g.n_dropped} unused dropped), in {g.input_dims} fp {g.input_fix_point}, "
              f"out {g.output_dims} fp {g.output_fix_point} (load {time.perf_counter() - t0:.1f} s)", flush=True)
    return gs


def check(gs: dict, root: Path) -> dict:
    res = {}
    for s, g in gs.items():
        rows = []
        for pin in sorted((root / s / "vectors").glob("*_input.npy")):
            i = pin.name[:2]
            x = np.load(pin)[0]                                          # float CHW
            qsim = np.load(root / s / "vectors" / f"{i}_quantsim.npy")[0]
            flt = np.load(root / s / "vectors" / f"{i}_float.npy")[0]
            out = g.run({g.input_name: _f2f(x, g.input_fix_point).transpose(1, 2, 0)[None]})
            q = out[g.output_name][0].astype(np.int32)                   # HWC
            qs = np.rint(qsim.transpose(1, 2, 0) * 2.0 ** g.output_fix_point).astype(np.int32)
            d = np.abs(q - qs)
            y = (q * 2.0 ** -g.output_fix_point).ravel()
            f = flt.transpose(1, 2, 0).ravel().astype(np.float64)
            rows.append({"frame": i, "exact_frac": float((d == 0).mean()), "max_lsb": int(d.max()),
                         "n_off_by_1": int((d == 1).sum()), "n": int(d.size),
                         "cos_vs_float": float(y @ f / (np.linalg.norm(y) * np.linalg.norm(f))),
                         "cos_quantsim_vs_float": float((qs.ravel() * 2.0 ** -g.output_fix_point) @ f /
                                                        (np.linalg.norm(qs * 2.0 ** -g.output_fix_point) * np.linalg.norm(f)))})
            print(s, json.dumps(rows[-1]), flush=True)
        res[s] = {"n_dpu": g.n_dpu, "n_cpu": g.n_cpu, "frames": rows}
    return res


class Glue:
    def __init__(self):
        g = ctypes.CDLL(str(ROOT / "host/libhostglue.so"))
        p, i = ctypes.c_void_p, ctypes.c_int
        g.glue_dequant_nhwc_to_nchw.argtypes = [p, i, i, i, i, p]
        g.glue_quant_nchw_to_nhwc.argtypes = [p, i, i, i, i, p]
        g.glue_adaptive_avg_pool_nchw.argtypes = [p, i, i, i, i, i, p]
        g.glue_upsample_bilinear_nchw.argtypes = [p, i, i, i, i, i, p]
        g.glue_add_inplace.argtypes = [p, p, ctypes.c_size_t]
        g.glue_pool_anchors_nhwc.argtypes = [p, i, i, i, i, i, i, p]
        g.glue_fuse_residual_nhwc.argtypes = [p, i, i, i, i, p, i, i, i, p]
        self.g = g
        self.gpt = {}                                                    # zero GPT stand-ins

    def fuse_fast(self, q_nhwc: np.ndarray, fp_in: int, fp_out: int) -> np.ndarray:
        """Same result as fuse(), via the fused NHWC kernels (bit-identical, tests/test_host_glue.py)."""
        _, H, W, C = q_nhwc.shape
        anchors = np.empty((C, 8, 8), np.float32)                        # GPT input
        self.g.glue_pool_anchors_nhwc(q_nhwc.ctypes.data, H, W, C, fp_in, 8, 8, anchors.ctypes.data)
        gpt_out = self.gpt.setdefault(C, np.zeros((C, 8, 8), np.float32))  # stand-in: GPT not on board
        q = np.empty((1, H, W, C), np.int8)
        self.g.glue_fuse_residual_nhwc(q_nhwc.ctypes.data, H, W, C, fp_in, gpt_out.ctypes.data, 8, 8,
                                       fp_out, q.ctypes.data)
        return q

    def fuse(self, q_nhwc: np.ndarray, fp_in: int, fp_out: int) -> np.ndarray:
        """DPU stage output -> (pool to GPT anchors, GPT stand-in, upsample, add) -> next stage input."""
        _, H, W, C = q_nhwc.shape
        x = np.empty((C, H, W), np.float32)
        self.g.glue_dequant_nhwc_to_nchw(q_nhwc.ctypes.data, H, W, C, fp_in, x.ctypes.data)
        anchors = np.empty((C, 8, 8), np.float32)                        # GPT input
        self.g.glue_adaptive_avg_pool_nchw(x.ctypes.data, C, H, W, 8, 8, anchors.ctypes.data)
        gpt_out = np.zeros_like(anchors)                                 # stand-in: GPT not on board
        up = np.empty_like(x)
        self.g.glue_upsample_bilinear_nchw(gpt_out.ctypes.data, C, 8, 8, H, W, up.ctypes.data)
        self.g.glue_add_inplace(x.ctypes.data, up.ctypes.data, x.size)
        q = np.empty((1, H, W, C), np.int8)
        self.g.glue_quant_nchw_to_nhwc(x.ctypes.data, C, H, W, fp_out, q.ctypes.data)
        return q


def bench(gs: dict, root: Path, a):
    from bench.recorder import Run
    k = ctypes.CDLL(str(ROOT / "hls/libbev_raster.so"))
    k.bev_raster.restype = ctypes.c_uint32
    k.bev_raster.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    cfg = br.RasterConfig.from_yaml(ROOT / "configs/adapters/transfuser_2022.yaml")
    g1 = gs["tf_s1"]
    words = np.frombuffer(hc.compile_config(cfg, 4, dpu_fix_point=g1.input_fix_point), np.uint32).copy()
    sys.path.insert(0, str(ROOT))
    from bench.bench_raster_cpu import synthetic_cloud
    rng = np.random.default_rng(0)
    clouds = []
    for _ in range(8):
        p = np.zeros((a.points, 4), np.float32)
        p[:, :3] = synthetic_cloud(rng, a.points)
        clouds.append(p)
    packer = BoardInput(g1)
    if packer.tensor.shape[-1] == 3 and a.target_point is None:
        raise ValueError("--target-point is required for the three-channel benchmark")
    glue = Glue()
    fuse = glue.fuse_fast if a.glue == "fused" else glue.fuse
    rec = Run(model="transfuser_2022",
              pipeline=f"raster=c_kernel_i8(A53);lidar=dpu(B4096)x5 stages+cpu sigmoid({'lut' if a.lut else 'ops'});runner={a.runner};glue=host_{a.glue};GPT=excluded",
              warmup=a.warmup, measured=a.measured, power_source=a.power, idle_s=a.idle_s,
              notes=f"weight tag {root.name}; GPT transformers excluded (zero stand-in); {a.points} synthetic pts",
              tag=f"dpu_lidar_branch_{a.runner}_{a.glue}_{'lut' if a.lut else 'ops'}")
    dpu_ns = cpu_ns = 0
    with rec:
        for f in range(a.warmup + a.measured):
            if f == a.warmup:
                for g in gs.values():
                    g.dpu_ns = g.cpu_ns = 0
            with rec.frame():
                with rec.stage("raster"):
                    bev = packer.fill(k, clouds[f % 8], words, a.target_point)
                x = bev
                for si, s in enumerate(STAGES):
                    g = gs[s]
                    with rec.stage(s):
                        y = g.run({g.input_name: x})[g.output_name]
                    if si < 4:
                        with rec.stage(f"glue{si + 1}"):
                            x = fuse(y, g.output_fix_point, gs[STAGES[si + 1]].input_fix_point)
    s = rec.summary
    split = {n: {"dpu_ms": g.dpu_ns / a.measured / 1e6, "cpu_sigmoid_ms": g.cpu_ns / a.measured / 1e6}
             for n, g in gs.items()}
    (rec.run_dir / "dpu_cpu_split.json").write_text(json.dumps(split, indent=1) + "\n")
    print(f"{s['run_id']}: e2e p50 {s['e2e_ms']['p50']:.2f} ms; "
          + ", ".join(f"{n} {v['p50']:.2f}" for n, v in s["stages_ms"].items()))
    print("per-stage mean DPU / CPU-sigmoid ms:", {n: (round(v["dpu_ms"], 2), round(v["cpu_sigmoid_ms"], 2)) for n, v in split.items()})
    print(f"power active {s['power']['active_w']:.3f} W, idle {s['power']['idle_w']}, dyn {s['power']['dyn_energy_per_frame_mj']} mJ/frame")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "bench"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--target-point", type=float, nargs=2, metavar=("RIGHT", "NEG_FORWARD"))
    ap.add_argument("--points", type=int, default=30000)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--measured", type=int, default=100)
    ap.add_argument("--power", default="none")
    ap.add_argument("--idle-s", type=float, default=0.0)
    ap.add_argument("--out")
    ap.add_argument("--glue", choices=["fused", "ref"], default="fused")
    ap.add_argument("--runner", choices=["py", "cpp"], default="py",
                    help="py: board/xgraph.py; cpp: board/cpp/libxgraph.so (make -C board/cpp)")
    ap.add_argument("--no-lut", dest="lut", action="store_false", help="run CPU sigmoid subgraphs op by op")
    a = ap.parse_args()
    root = Path(a.root)
    gs = load(root, a.lut, a.runner)
    if a.mode == "check":
        res = check(gs, root)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    else:
        bench(gs, root, a)


if __name__ == "__main__":
    main()
