"""InterFuser LiDAR front-end on the KR260: raster (HLS kernel source on the A53, int8 NHWC mode,
writing straight into the DPU input buffer) -> DPU (ResNet18-D + 1x1 proj) -> host global token.

Run ON THE BOARD from ~/kr260-lidar-accel (VART/XIR 2.5 python bindings, numpy, pyyaml):

  python3 board/run_dpu_interfuser.py check  --xmodel X --vectors DIR
  python3 board/run_dpu_interfuser.py bench  --xmodel X --vectors DIR --power hwmon:ina260_u14 --idle-s 5

check: for each test vector (made by tools/quantize_compile.py)
  1. raster kernel int8 output == float2fix(upstream float BEV, input fix_point)   (exact)
  2. DPU output vs the quantizer's simulation of the same xmodel                     (LSB statistics)
  3. DPU output vs the float model                                                   (cosine, rel L2)
  4. host global token (glue mean) vs float model mean
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from golden import bev_raster as br, hw_config as hc  # noqa: E402

CFG_YAML = ROOT / "configs/adapters/interfuser.yaml"


def load_libs():
    k = ctypes.CDLL(str(ROOT / "hls/libbev_raster.so"))
    k.bev_raster.restype = ctypes.c_uint32
    k.bev_raster.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    g = ctypes.CDLL(str(ROOT / "host/libhostglue.so"))
    i = ctypes.c_int
    g.glue_dequant_nhwc_to_nchw.argtypes = [ctypes.c_void_p, i, i, i, i, ctypes.c_void_p]
    g.glue_spatial_mean_nchw.argtypes = [ctypes.c_void_p, i, i, i, ctypes.c_void_p]
    return k, g


class Frontend:
    def __init__(self, xmodel: str, runner: str = "py"):
        import vart
        import xir
        self.runner_kind = runner
        self.graph = xir.Graph.deserialize(xmodel)
        subs = [s for s in self.graph.get_root_subgraph().toposort_child_subgraph()
                if s.has_attr("device") and s.get_attr("device").upper() == "DPU"]
        if len(subs) != 1:
            raise SystemExit(f"expected 1 DPU subgraph, got {len(subs)}")
        self.sub = subs[0]
        if runner == "cpp":                                   # board/cpp/libxgraph.so via ctypes
            sys.path.insert(0, str(ROOT / "board"))
            from xgraph_cpp import CXGraph
            self.cx = CXGraph(xmodel)
        self.runner = vart.Runner.create_runner(self.sub, "run")
        it, ot = self.runner.get_input_tensors()[0], self.runner.get_output_tensors()[0]
        self.in_dims, self.out_dims = tuple(it.dims), tuple(ot.dims)
        self.in_fp, self.out_fp = it.get_attr("fix_point"), ot.get_attr("fix_point")
        self.inp = np.zeros(self.in_dims, np.int8, order="C")      # [1, H, W, C]
        self.out = np.zeros(self.out_dims, np.int8, order="C")     # [1, h, w, c]
        self.kernel, self.glue = load_libs()
        cfg = br.RasterConfig.from_yaml(CFG_YAML)
        self.cfg_words = np.frombuffer(hc.compile_config(cfg, point_stride=4, dpu_fix_point=self.in_fp),
                                       np.uint32).copy()
        _, h, w, c = self.out_dims
        self.feat = np.zeros((c, h, w), np.float32)
        self.token = np.zeros(c, np.float32)

    def raster(self, pts4: np.ndarray):
        st = self.kernel.bev_raster(pts4.ctypes.data, len(pts4), self.cfg_words.ctypes.data, self.inp.ctypes.data)
        if st:
            raise RuntimeError(f"bev_raster status {st}")

    def dpu(self):
        if self.runner_kind == "cpp":
            self.out[...] = self.cx.run({self.cx.input_name: self.inp})[self.cx.output_name]
            return
        job = self.runner.execute_async([self.inp], [self.out])
        self.runner.wait(job)

    def host(self):
        _, h, w, c = self.out_dims
        self.glue.glue_dequant_nhwc_to_nchw(self.out.ctypes.data, h, w, c, self.out_fp, self.feat.ctypes.data)
        self.glue.glue_spatial_mean_nchw(self.feat.ctypes.data, c, h, w, self.token.ctypes.data)


def pts4_of(xyz: np.ndarray) -> np.ndarray:
    p = np.zeros((len(xyz), 4), np.float32)
    p[:, :3] = xyz
    return p


def check(fe: Frontend, vdir: Path) -> dict:
    res = {"in_fix_point": fe.in_fp, "out_fix_point": fe.out_fp, "frames": []}
    for pin in sorted(vdir.glob("*_input.npy")):
        i = pin.name[:2]
        bev = np.load(pin)[0]                                    # float CHW, upstream semantics
        qsim = np.load(vdir / f"{i}_quantsim.npy")[0]            # float CHW on the int8 grid
        flt = np.load(vdir / f"{i}_float.npy")[0]
        fe.raster(pts4_of(np.load(vdir / f"{i}_points.npy")))
        exp_in = hc.float2fix(bev, fe.in_fp).transpose(1, 2, 0)
        raster_ok = bool(np.array_equal(fe.inp[0], exp_in))
        fe.dpu()
        fe.host()
        q_dpu = fe.out[0].astype(np.int32)                       # HWC int8
        q_sim = np.rint(qsim.transpose(1, 2, 0) * 2.0 ** fe.out_fp).astype(np.int32)
        d = np.abs(q_dpu - q_sim)
        r, gt = fe.feat.ravel().astype(np.float64), flt.ravel().astype(np.float64)
        cos = float(r @ gt / (np.linalg.norm(r) * np.linalg.norm(gt)))
        tok_ref = flt.mean(axis=(1, 2))
        fr = {"frame": i, "raster_int8_exact": raster_ok,
              "dpu_vs_quantsim": {"exact_frac": float((d == 0).mean()), "max_lsb": int(d.max()),
                                  "n_off_by_1": int((d == 1).sum()), "n": int(d.size)},
              "dpu_vs_float": {"cosine": cos, "rel_l2": float(np.linalg.norm(r - gt) / np.linalg.norm(gt))},
              "token_vs_float_rel_l2": float(np.linalg.norm(fe.token - tok_ref) / np.linalg.norm(tok_ref))}
        res["frames"].append(fr)
        print(json.dumps(fr))
    return res


def bench(fe: Frontend, vdir: Path, a):
    from bench.recorder import Run
    clouds = [pts4_of(np.load(p)) for p in sorted(vdir.glob("*_points.npy"))]
    rec = Run(model="interfuser", pipeline=f"raster=c_kernel_i8(A53);lidar=dpu(B4096),runner={fe.runner_kind};token=host",
              warmup=a.warmup, measured=a.measured, power_source=a.power, idle_s=a.idle_s,
              notes=f"{len(clouds)} synthetic clouds cycled; random weights; {a.notes}".strip("; "),
              tag=f"dpu_frontend_{fe.runner_kind}")
    with rec:
        for k in range(a.warmup + a.measured):
            with rec.frame():
                with rec.stage("raster"):
                    fe.raster(clouds[k % len(clouds)])
                with rec.stage("dpu_lidar"):
                    fe.dpu()
                with rec.stage("host_token"):
                    fe.host()
    s = rec.summary
    print(f"{s['run_id']}: e2e p50 {s['e2e_ms']['p50']:.3f} ms, stages "
          + ", ".join(f"{n} {v['p50']:.3f}" for n, v in s["stages_ms"].items())
          + f"; active {s['power']['active_w']:.3f} W, dyn {s['power']['dyn_energy_per_frame_mj']:.2f} mJ/frame")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "bench"])
    ap.add_argument("--xmodel", required=True)
    ap.add_argument("--vectors", required=True)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--measured", type=int, default=300)
    ap.add_argument("--power", default="none")
    ap.add_argument("--idle-s", type=float, default=0.0)
    ap.add_argument("--notes", default="")
    ap.add_argument("--out")
    ap.add_argument("--runner", choices=["py", "cpp"], default="py")
    a = ap.parse_args()
    fe = Frontend(a.xmodel, a.runner)
    print(f"DPU subgraph {fe.sub.get_name()}: in {fe.in_dims} fp {fe.in_fp}, out {fe.out_dims} fp {fe.out_fp}")
    if a.mode == "check":
        res = check(fe, Path(a.vectors))
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    else:
        bench(fe, Path(a.vectors), a)


if __name__ == "__main__":
    main()
