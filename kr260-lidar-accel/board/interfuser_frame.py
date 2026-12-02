"""InterFuser perception frame on the KR260, all parts in one loop (transformer excluded: A53, ~1 s):
  raster (A53, int8 into the LiDAR DPU input) -> LiDAR DPU -> front camera DPU (224) -> left, right, center camera DPU
  (128, as interfuser_agent.py) -> host LiDAR token. With --overlap the raster runs in a second thread while the DPU processes the
camera views (ctypes releases the GIL, so the A53 raster and the DPU really run concurrently).

  python3 board/interfuser_frame.py --power hwmon:ina260_u14 --idle-s 5 [--overlap]
Random weights; camera inputs are the saved test vectors (float -> float2fix), LiDAR from saved clouds.
"""
from __future__ import annotations

import argparse
import sys
import threading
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
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--measured", type=int, default=100)
    ap.add_argument("--power", default="none")
    ap.add_argument("--idle-s", type=float, default=0.0)
    ap.add_argument("--overlap", action="store_true")
    a = ap.parse_args()
    li = B / "vai_board/interfuser/random_seed0/if_lidar"
    rg = B / "vai_board_rgb/interfuser/random_seed0"
    fe = Frontend(str(li / "compiled/if_lidar.xmodel"), runner="cpp")
    cam = CXGraph(str(rg / "if_rgb/compiled/if_rgb.xmodel"))
    cen = CXGraph(str(rg / "if_rgb_center/compiled/if_rgb_center.xmodel"))
    clouds = [pts4_of(np.load(p)) for p in sorted((li / "vectors").glob("*_points.npy"))]
    cam_in = [_f2f(np.load(p)[0], cam.input_fix_point).transpose(1, 2, 0)[None].copy()
              for p in sorted((rg / "if_rgb/vectors").glob("*_input.npy"))]
    cen_in = _f2f(np.load(sorted((rg / "if_rgb_center/vectors").glob("*_input.npy"))[0])[0],
                  cen.input_fix_point).transpose(1, 2, 0)[None].copy()

    from bench.recorder import Run
    rec = Run(model="interfuser", pipeline="perception: raster(A53)+lidar dpu+front cam dpu(224)+3x cam dpu(128: left,right,center)+token"
              + (" [raster overlapped with camera DPU]" if a.overlap else ""),
              warmup=a.warmup, measured=a.measured, power_source=a.power, idle_s=a.idle_s,
              notes="random weights; transformer excluded", tag="perception_overlap" if a.overlap else "perception_seq")
    with rec:
        for f in range(a.warmup + a.measured):
            pts = clouds[f % len(clouds)]
            with rec.frame():
                if a.overlap:
                    th = threading.Thread(target=fe.raster, args=(pts,))
                    th.start()
                    with rec.stage("cameras_dpu"):
                        cam.run({cam.input_name: cam_in[0]})                     # front 224x224
                        for _ in range(3):                                         # left, right, center 128x128
                            cen.run({cen.input_name: cen_in})
                    with rec.stage("raster_wait"):
                        th.join()
                else:
                    with rec.stage("raster"):
                        fe.raster(pts)
                    with rec.stage("cameras_dpu"):
                        cam.run({cam.input_name: cam_in[0]})                     # front 224x224
                        for _ in range(3):                                         # left, right, center 128x128
                            cen.run({cen.input_name: cen_in})
                with rec.stage("lidar_dpu"):
                    fe.dpu()
                with rec.stage("host_token"):
                    fe.host()
    s = rec.summary
    print(f"{s['run_id']}: e2e p50 {s['e2e_ms']['p50']:.2f} ms p99 {s['e2e_ms']['p99']:.2f}; "
          + ", ".join(f"{n} {v['p50']:.2f}" for n, v in s["stages_ms"].items())
          + f"; active {s['power']['active_w']:.2f} W, dyn {s['power']['dyn_energy_per_frame_mj']:.1f} mJ/frame")


if __name__ == "__main__":
    main()
