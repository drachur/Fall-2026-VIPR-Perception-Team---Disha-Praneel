"""Kernel out_mode 1 (DPU-ready int8 NHWC via LUT): exhaustive proof that the LUT equals XIR
float2fix of the upstream float BEV value for EVERY reachable count combination, plus blob
layout and kernel error paths."""
import ctypes
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from golden import bev_raster as br, hw_config as hc  # noqa: E402
import test_golden as tg                               # noqa: E402

CFGS = [tg.TF, tg.IF]


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: c.model)
@pytest.mark.parametrize("fp", range(0, 10))
def test_lut_equals_float2fix_of_upstream_values_exhaustive(cfg, fp):
    clip = cfg.count_clip
    lut = hc.dpu_lut(cfg, fp)
    for b in range(clip + 1):
        # single channel: upstream value = float32(min(count, clip) / clip) (float64 divide, cast)
        assert lut[b] == hc.float2fix(np.float32(b / clip), fp)
        for a in range(clip + 1):
            # InterFuser sum channel: float32(below/clip + above/clip), added in float64 upstream
            s = np.float32(np.float64(b) / clip + np.float64(a) / clip)
            assert lut[a + b] == hc.float2fix(s, fp), (b, a)


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: c.model)
def test_blob_layout_v2(cfg):
    for fp in (None, 6):
        blob = hc.compile_config(cfg, point_stride=4, dpu_fix_point=fp)
        assert len(blob) == hc.BLOB_BYTES == 4 * (26 + 2 * 257)
        w = np.frombuffer(blob, np.uint32)
        assert blob[:4] == b"BEV1" and w[1] == 2
        assert w[20] == (0 if fp is None else 1)
        lut = np.frombuffer(blob[84:100], np.int8)
        assert np.array_equal(lut, np.zeros(16, np.int8) if fp is None else hc.dpu_lut(cfg, fp))
        # edges moved behind the larger header
        assert struct.unpack("<f", blob[104:108])[0] == np.float32(hc.HwAxis.build(cfg.x_edges).e32[0])


def test_host_glue_lut_matches_kernel_lut():
    subprocess.run(["make", "-s", "-C", str(ROOT / "host"), "lib"], check=True)
    g = ctypes.CDLL(str(ROOT / "host" / "libhostglue.so"))
    for cfg in CFGS:
        for fp in range(10):
            lut = np.zeros(11, np.int8)
            g.glue_make_bev_lut(ctypes.c_int(fp), ctypes.c_int(cfg.count_clip), ctypes.c_int(10),
                                lut.ctypes.data_as(ctypes.c_void_p))
            assert np.array_equal(lut, hc.dpu_lut(cfg, fp)[:11]), (cfg.model, fp)


@pytest.fixture(scope="module")
def kernel():
    subprocess.run(["make", "-s", "-C", str(ROOT / "hls"), "lib"], check=True)
    k = ctypes.CDLL(str(ROOT / "hls" / "libbev_raster.so"))
    k.bev_raster.restype = ctypes.c_uint32
    k.bev_raster.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    return k


def run(kernel, blob, pts):
    cfg = np.frombuffer(blob, np.uint32).copy()
    p = np.zeros((max(len(pts), 1), 4), np.float32)
    p[:len(pts), :3] = pts
    out = np.zeros(4 * 256 * 256, np.uint8)
    st = kernel.bev_raster(p.ctypes.data, len(pts), cfg.ctypes.data, out.ctypes.data)
    return st, out


def test_kernel_rejects_old_version_and_bad_mode(kernel):
    blob = bytearray(hc.compile_config(tg.IF, dpu_fix_point=6))
    v1 = blob.copy(); v1[4:8] = struct.pack("<I", 1)
    assert run(kernel, bytes(v1), np.zeros((0, 3)))[0] == 4      # ST_BAD_VERSION
    bad = blob.copy(); bad[80:84] = struct.pack("<I", 2)
    assert run(kernel, bytes(bad), np.zeros((0, 3)))[0] == 8     # ST_BAD_MODE


@pytest.mark.parametrize("cfg", CFGS, ids=lambda c: c.model)
def test_kernel_int8_mode_equals_golden_and_count_mode(kernel, cfg):
    xyz = tg.random_cloud(3, 20000)
    st0, u8 = run(kernel, hc.compile_config(cfg), xyz)
    st1, i8 = run(kernel, hc.compile_config(cfg, dpu_fix_point=6), xyz)
    assert st0 == st1 == 0
    ref = br.rasterize(xyz, cfg, "hw_fp32")                       # golden float tensor, CHW
    C, H, W = ref.shape
    counts = u8[:C * H * W].reshape(C, H, W)
    assert np.array_equal(hc.dpu_lut(cfg, 6)[counts].view(np.int8).transpose(1, 2, 0),
                          i8[:C * H * W].view(np.int8).reshape(H, W, C))
    assert np.array_equal(i8[:C * H * W].view(np.int8).reshape(H, W, C),
                          hc.float2fix(ref, 6).transpose(1, 2, 0))
