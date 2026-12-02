"""Check that the two-thread branch schedule (board/transfuser_frame.py --parallel) produces exactly the
same final tensors as the sequential schedule, for a few frames. Run ON THE BOARD after the DPU loader.
"""
import ctypes
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "board")]
from transfuser_frame import Glue, B                     # noqa: E402
from xgraph import _f2f                                   # noqa: E402
from xgraph_cpp import CXGraph                            # noqa: E402
from golden import bev_raster as br, hw_config as hc      # noqa: E402
from bench.bench_raster_cpu import synthetic_cloud        # noqa: E402

LR = B / "vai_board_gsplit/transfuser_2022/random_seed0"
IR = B / "vai_board_img/transfuser_2022/random_seed0"
lid = [CXGraph(str(LR / s / "compiled" / f"{s}.xmodel")) for s in ("tf_s1", "tf_s2", "tf_s3", "tf_s4", "tf_cc")]
img = [CXGraph(str(IR / s / "compiled" / f"{s}.xmodel")) for s in ("tf_img_s1", "tf_img_s2", "tf_img_s3", "tf_img_s4", "tf_img_cc")]
glue = Glue()
k = ctypes.CDLL(str(ROOT / "hls/libbev_raster.so"))
k.bev_raster.restype = ctypes.c_uint32
k.bev_raster.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
cfg = br.RasterConfig.from_yaml(ROOT / "configs/adapters/transfuser_2022.yaml")
words = np.frombuffer(hc.compile_config(cfg, 4, dpu_fix_point=lid[0].input_fix_point), np.uint32).copy()
imgs = [_f2f(np.load(p)[0], img[0].input_fix_point).transpose(1, 2, 0)[None].copy()
        for p in sorted((IR / "tf_img_s1/vectors").glob("*_input.npy"))]
zero = {}


def gpt0(y, ah, aw):
    return zero.setdefault((y.shape[3], ah, aw), np.zeros((y.shape[3], ah, aw), np.float32))


def sequential(bev, iq):
    xl, xi, al, ai = bev, iq, [], []
    for s in range(5):
        yl = lid[s].run({lid[s].input_name: xl})[lid[s].output_name].copy()
        yi = img[s].run({img[s].input_name: xi})[img[s].output_name].copy()
        if s < 4:
            al.append(glue.pool(yl, lid[s].output_fix_point, 8, 8))
            ai.append(glue.pool(yi, img[s].output_fix_point, 5, 22))
            xl = glue.residual(yl, gpt0(yl, 8, 8), lid[s].output_fix_point, lid[s + 1].input_fix_point, 8, 8)
            xi = glue.residual(yi, gpt0(yi, 5, 22), img[s].output_fix_point, img[s + 1].input_fix_point, 5, 22)
    return yl, yi, al, ai


def parallel(bev, iq, ex):
    def st(g, x, ah, aw, last):
        y = g.run({g.input_name: x})[g.output_name].copy()
        return y, (None if last else glue.pool(y, g.output_fix_point, ah, aw))
    xl, xi, al, ai = bev, iq, [], []
    for s in range(5):
        fl, fi = ex.submit(st, lid[s], xl, 8, 8, s == 4), ex.submit(st, img[s], xi, 5, 22, s == 4)
        (yl, a1), (yi, a2) = fl.result(), fi.result()
        if s < 4:
            al.append(a1)
            ai.append(a2)
            fl = ex.submit(glue.residual, yl, gpt0(yl, 8, 8), lid[s].output_fix_point, lid[s + 1].input_fix_point, 8, 8)
            fi = ex.submit(glue.residual, yi, gpt0(yi, 5, 22), img[s].output_fix_point, img[s + 1].input_fix_point, 5, 22)
            xl, xi = fl.result(), fi.result()
    return yl, yi, al, ai


rng = np.random.default_rng(1)
ok = True
with ThreadPoolExecutor(2) as ex:
    for f in range(4):
        p = np.zeros((30000, 4), np.float32)
        p[:, :3] = synthetic_cloud(rng, 30000)
        bev = np.zeros(lid[0].input_dims, np.int8)
        k.bev_raster(p.ctypes.data, 30000, words.ctypes.data, bev.ctypes.data)
        a, b = sequential(bev, imgs[f % len(imgs)]), parallel(bev, imgs[f % len(imgs)], ex)
        same = (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
                and all(np.array_equal(x, y) for x, y in zip(a[2] + a[3], b[2] + b[3])))
        ok &= same
        print(f"frame {f}: final LiDAR/image tensors and all 8 GPT anchor sets identical: {same}")
print("PASS" if ok else "FAIL")
