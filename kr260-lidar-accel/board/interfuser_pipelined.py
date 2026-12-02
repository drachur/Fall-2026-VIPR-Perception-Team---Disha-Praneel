"""InterFuser fully on the KR260, pipelined: perception (raster + LiDAR DPU + 4 camera DPU runs (front 224, left/right/center 128) + token)
for frame n+1 runs in one thread while the transformer + heads (ONNX Runtime, A53) for frame n runs in
another. Reports each side's per-frame time alone and concurrently, i.e. the achievable frame rate and
how much the two slow each other down. Random weights; inputs are saved test vectors.

  PYTHONPATH=.pylib python3 board/interfuser_pipelined.py --frames 20 --threads 4 [--power hwmon:ina260_u14]
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "board")]
from xgraph import _f2f                              # noqa: E402
from xgraph_cpp import CXGraph                       # noqa: E402
from run_dpu_interfuser import Frontend, pts4_of     # noqa: E402

B = ROOT / "build"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import onnxruntime as ort
    li = B / "vai_board/interfuser/random_seed0/if_lidar"
    rg = B / "vai_board_rgb/interfuser/random_seed0"
    hd = B / "interfuser_head_onnx_v2"   # 151 tokens (side cameras 128x128, as the agent)
    fe = Frontend(str(li / "compiled/if_lidar.xmodel"), runner="cpp")
    cam = CXGraph(str(rg / "if_rgb/compiled/if_rgb.xmodel"))
    cen = CXGraph(str(rg / "if_rgb_center/compiled/if_rgb_center.xmodel"))
    clouds = [pts4_of(np.load(p)) for p in sorted((li / "vectors").glob("*_points.npy"))]
    cam_in = _f2f(np.load(sorted((rg / "if_rgb/vectors").glob("*_input.npy"))[0])[0],
                  cam.input_fix_point).transpose(1, 2, 0)[None].copy()
    cen_in = _f2f(np.load(sorted((rg / "if_rgb_center/vectors").glob("*_input.npy"))[0])[0],
                  cen.input_fix_point).transpose(1, 2, 0)[None].copy()
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = a.threads, 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    head = ort.InferenceSession(str(hd / "interfuser_head.onnx"), so, providers=["CPUExecutionProvider"])
    feeds = {i.name: np.load(hd / f"interfuser_head_{i.name}.npy") for i in head.get_inputs()}

    def perception(n, out):
        t = []
        for f in range(n):
            t0 = time.perf_counter()
            fe.raster(clouds[f % len(clouds)])
            cam.run({cam.input_name: cam_in})                      # front 224x224
            for _ in range(3):                                      # left, right, center 128x128
                cen.run({cen.input_name: cen_in})
            fe.dpu()
            fe.host()
            t.append(time.perf_counter() - t0)
        out["perception"] = t

    def transformer(n, out):
        t = []
        for _ in range(n):
            t0 = time.perf_counter()
            head.run(None, feeds)
            t.append(time.perf_counter() - t0)
        out["transformer"] = t

    for _ in range(2):                                   # warmup both
        perception(1, {})
        transformer(1, {})
    alone = {}
    perception(a.frames, alone)
    transformer(max(5, a.frames // 2), alone)
    both = {}
    n_tr = max(5, a.frames // 2)
    # run the transformer for n_tr frames while perception keeps running in the other thread
    stop = threading.Event()
    per_t = []

    def perception_loop():
        f = 0
        while not stop.is_set():
            t0 = time.perf_counter()
            fe.raster(clouds[f % len(clouds)])
            cam.run({cam.input_name: cam_in})                      # front 224x224
            for _ in range(3):                                      # left, right, center 128x128
                cen.run({cen.input_name: cen_in})
            fe.dpu()
            fe.host()
            per_t.append(time.perf_counter() - t0)
            f += 1
    th = threading.Thread(target=perception_loop)
    th.start()
    t0 = time.perf_counter()
    transformer(n_tr, both)
    wall = time.perf_counter() - t0
    stop.set()
    th.join()
    # lockstep pipeline (realistic): per frame, ONE perception run (next frame) overlaps ONE transformer run
    lock_wall, lock_tr, lock_pe = [], [], []
    for f in range(n_tr):
        res = {}
        th = threading.Thread(target=perception, args=(1, res))
        t0 = time.perf_counter()
        th.start()
        t1 = time.perf_counter()
        head.run(None, feeds)
        lock_tr.append(time.perf_counter() - t1)
        th.join()
        lock_wall.append(time.perf_counter() - t0)
        lock_pe.append(res["perception"][0])
    med = lambda x: 1e3 * float(np.median(x))
    print(f"lockstep:   perception {med(lock_pe):.1f} ms, transformer {med(lock_tr):.1f} ms, "
          f"frame period {med(lock_wall):.1f} ms -> {1e3 / med(lock_wall):.2f} frames/s")
    print(f"alone:      perception {med(alone['perception']):.1f} ms/frame, transformer {med(alone['transformer']):.1f} ms/frame")
    print(f"continuous perception load (stress, unrealistic): perception {med(per_t):.1f} ms/frame, transformer {med(both['transformer']):.1f} ms/frame")
    print(f"  (under continuous perception load the transformer runs at {n_tr / wall:.2f} frames/s)")


if __name__ == "__main__":
    main()
