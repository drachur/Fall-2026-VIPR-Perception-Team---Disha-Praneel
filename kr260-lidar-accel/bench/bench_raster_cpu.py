"""CPU baseline for the LiDAR -> BEV stage (the work the HLS kernel replaces).

Pipelines
  upstream_numpy  verbatim upstream preprocessing (tests/upstream_reference.py): the true baseline
  c_kernel        hls/bev_raster.cpp compiled for the CPU (make -C hls lib) + uint8 -> float scale
  c_kernel_i8     same kernel in out_mode 1: writes the DPU input (int8 NHWC, fix_point 6) directly

Both are checked for identical output on the first frame before timing starts.

  python3 -m bench.bench_raster_cpu --model interfuser --pipeline upstream_numpy \
      --points 30000 --warmup 20 --measured 200 [--power hwmon:<name>] [--idle-s 5]

The point count per frame is a placeholder until Disha confirms the CARLA LiDAR settings
(points per tick); always pass it explicitly and it is stored in the run notes.
"""
from __future__ import annotations

import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from bench.recorder import Run                    # noqa: E402
import upstream_reference as up                    # noqa: E402

MODELS = ["interfuser", "transfuser_2022"]


def synthetic_cloud(rng: np.random.Generator, n: int) -> np.ndarray:
    """CARLA-like sensor-frame cloud: ~60% ground ring returns, ~40% obstacles. Not real data."""
    n_g = int(n * 0.6)
    r = rng.uniform(2.0, 50.0, n_g); a = rng.uniform(-np.pi, np.pi, n_g)
    ground = np.stack([r * np.cos(a), r * np.sin(a), rng.normal(-2.5, 0.05, n_g)], 1)
    n_o = n - n_g
    c = rng.uniform(-40, 40, (16, 2))
    idx = rng.integers(0, 16, n_o)
    obj = np.concatenate([c[idx] + rng.normal(0, 1.0, (n_o, 2)), rng.uniform(-2.4, 0.5, (n_o, 1))], 1)
    return np.concatenate([ground, obj]).astype(np.float32)


def upstream(model: str, xyz: np.ndarray) -> np.ndarray:
    if model == "transfuser_2022":
        return up.transfuser_prepare_lidar(xyz)
    return up.interfuser_tick_lidar(xyz, 0.0, (0.0, 0.0), apply_transform=True)


class CKernel:
    """hls/bev_raster.cpp as a CPU library, driven by the same config blob the FPGA will get
    (hls/vectors/<model>.bevcfg, point stride 4), so no PyYAML is needed on the board."""

    def __init__(self, model: str, cfg_name: str | None = None):
        lib_path = ROOT / "hls" / "libbev_raster.so"
        if not lib_path.exists():
            raise SystemExit("build it first: make -C hls lib")
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.bev_raster.restype = ctypes.c_uint32
        self.lib.bev_raster.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
        self.cfg = np.fromfile(ROOT / "hls" / "vectors" / (cfg_name or f"{model}.bevcfg"), np.uint32)
        nx, ny, clip, n_ch, rot = (int(self.cfg[i]) for i in (2, 3, 12, 13, 18))
        self.out = np.zeros((n_ch, ny, nx) if rot else (n_ch, nx, ny), np.uint8)
        self.clip = float(clip)

    def raster(self, pts4: np.ndarray) -> np.ndarray:
        st = self.lib.bev_raster(pts4.ctypes.data, len(pts4), self.cfg.ctypes.data, self.out.ctypes.data)
        if st:
            raise RuntimeError(f"bev_raster status {st}")
        return self.out

    def to_float(self, counts: np.ndarray) -> np.ndarray:
        return (counts / self.clip).astype(np.float32)   # float64 divide then cast, as upstream


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--pipeline", choices=["upstream_numpy", "c_kernel", "c_kernel_i8"], required=True)
    ap.add_argument("--points", type=int, required=True)
    ap.add_argument("--frames-distinct", type=int, default=16, help="distinct synthetic clouds, cycled")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--measured", type=int, default=200)
    ap.add_argument("--power", default="none", help="none | hwmon:<name> | cmd:<shell> | file:<path>")
    ap.add_argument("--power-period-s", type=float, default=0.02)
    ap.add_argument("--idle-s", type=float, default=0.0)
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--notes", default="")
    ap.add_argument("--results-dir", default=None)
    a = ap.parse_args(argv)

    rng = np.random.default_rng(a.seed)
    clouds = [synthetic_cloud(rng, a.points) for _ in range(a.frames_distinct)]
    pts4 = []
    for c in clouds:
        p = np.zeros((len(c), 4), np.float32); p[:, :3] = c; pts4.append(p)

    ck = None
    if a.pipeline == "c_kernel":
        ck = CKernel(a.model)
        if not np.array_equal(upstream(a.model, clouds[0]), ck.to_float(ck.raster(pts4[0]))):
            raise SystemExit("c_kernel output differs from upstream on frame 0; not benchmarking")
    elif a.pipeline == "c_kernel_i8":
        ck = CKernel(a.model, f"{a.model}_i8fp6.bevcfg")
        ref = upstream(a.model, clouds[0]).astype(np.float64)
        exp = np.clip(np.floor(ref * 64 + 0.5), -128, 127).astype(np.int8).transpose(1, 2, 0).ravel()
        if not np.array_equal(ck.raster(pts4[0]).view(np.int8).ravel(), exp):
            raise SystemExit("c_kernel_i8 output differs from float2fix(upstream) on frame 0")

    kw = {"results_dir": a.results_dir} if a.results_dir else {}
    notes = f"synthetic clouds, {a.points} pts/frame, seed {a.seed}" + (f"; {a.notes}" if a.notes else "")
    rec = Run(model=a.model, pipeline=f"raster={a.pipeline}", warmup=a.warmup, measured=a.measured,
              power_source=a.power, power_period_s=a.power_period_s, idle_s=a.idle_s,
              official=a.official, notes=notes, tag=a.pipeline, **kw)
    with rec:
        for i in range(a.warmup + a.measured):
            k = i % len(clouds)
            with rec.frame():
                if ck is None:
                    with rec.stage("raster"):
                        upstream(a.model, clouds[k])
                elif a.pipeline == "c_kernel_i8":
                    with rec.stage("raster"):
                        ck.raster(pts4[k])          # output is already the DPU input tensor
                else:
                    with rec.stage("raster"):
                        c = ck.raster(pts4[k])
                    with rec.stage("to_float"):
                        ck.to_float(c)
    s = rec.summary
    e = s["e2e_ms"]
    print(f"{s['run_id']}: p50 {e['p50']:.3f} ms  p99 {e['p99']:.3f} ms  mean {e['mean']:.3f} ms  "
          f"fps {s['fps']:.1f}  power {s['power']['source']}")
    print(f"-> {rec.run_dir}")
    return s


if __name__ == "__main__":
    main()
