"""host/glue.cpp checked against numpy semantics and against tensors dumped from the UPSTREAM
float models (tools/dump_reference.py, torch 1.13 in the Vitis AI container)."""
import ctypes
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "host" / "libhostglue.so"
subprocess.run(["make", "-s", "-C", str(ROOT / "host"), "lib"], check=True)
g = ctypes.CDLL(str(LIB))
P = np.ctypeslib.ndpointer
F32 = P(np.float32, flags="C_CONTIGUOUS")
I8 = P(np.int8, flags="C_CONTIGUOUS")
U8 = P(np.uint8, flags="C_CONTIGUOUS")
i, sz = ctypes.c_int, ctypes.c_size_t
g.glue_dequant_nhwc_to_nchw.argtypes = [I8, i, i, i, i, F32]
g.glue_quant_nchw_to_nhwc.argtypes = [F32, i, i, i, i, I8]
g.glue_make_bev_lut.argtypes = [i, i, i, I8]
g.glue_bev_counts_to_int8_nhwc.argtypes = [U8, i, i, i, I8, i, I8]
g.glue_adaptive_avg_pool_nchw.argtypes = [F32, i, i, i, i, i, F32]
g.glue_upsample_bilinear_nchw.argtypes = [F32, i, i, i, i, i, F32]
g.glue_add_inplace.argtypes = [F32, F32, sz]
g.glue_spatial_mean_nchw.argtypes = [F32, i, i, i, F32]
g.glue_sigmoid_inplace.argtypes = [F32, sz]

REF = {m: sorted((ROOT / "reference" / m).glob("*/frame_*")) for m in ("transfuser_2022", "interfuser")}


def float2fix_np(x, fp):
    return np.clip(np.floor(x.astype(np.float64) * 2.0 ** fp + 0.5), -128, 127).astype(np.int8)


def quant(x, fp):
    C, H, W = x.shape
    q = np.zeros((H, W, C), np.int8)
    g.glue_quant_nchw_to_nhwc(np.ascontiguousarray(x, np.float32), C, H, W, fp, q)
    return q


def test_quant_dequant_layout_and_rounding():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (5, 3, 4)).astype(np.float32)
    fp = 5
    q = quant(x, fp)
    assert np.array_equal(q, float2fix_np(x, fp).transpose(1, 2, 0))
    back = np.zeros_like(x)
    g.glue_dequant_nhwc_to_nchw(q, 3, 4, 5, fp, back)
    assert np.array_equal(back, q.transpose(2, 0, 1).astype(np.float32) / 2 ** fp)
    # DPU_ROUND ties go toward +inf; saturation at both ends
    t = np.array([0.5, -0.5, 1.5, -1.5, 1000, -1000], np.float32).reshape(6, 1, 1) / 2 ** fp
    assert quant(t, fp).ravel().tolist() == [1, 0, 2, -1, 127, -128]


@pytest.mark.parametrize("fp,clip,maxc", [(6, 5, 5), (6, 5, 10), (5, 5, 10), (7, 5, 5)])
def test_bev_lut_matches_float2fix_of_count_over_clip(fp, clip, maxc):
    lut = np.zeros(maxc + 1, np.int8)
    g.glue_make_bev_lut(fp, clip, maxc, lut)
    exp = float2fix_np((np.arange(maxc + 1) / clip).astype(np.float32), fp)
    assert np.array_equal(lut, exp)


def test_bev_lut_matches_compiled_model_report():
    for p in sorted((ROOT / "build/vai").glob("*/*/summary.json")):
        for v in json.loads(p.read_text())["subgraphs"].values():
            b = v.get("bev_input_int8")
            if b:
                n = len(b["count_to_int8"])
                lut = np.zeros(n, np.int8)
                g.glue_make_bev_lut(b["fix_point"], 5, n - 1, lut)
                assert lut.tolist() == b["count_to_int8"]


@pytest.mark.skipif(not (REF["transfuser_2022"] or REF["interfuser"]), reason="no reference dumps")
@pytest.mark.parametrize("model", ["transfuser_2022", "interfuser"])
def test_bev_int8_via_lut_equals_float2fix_of_upstream_bev(model):
    """HLS counts -> LUT -> int8 must equal what VART's float2fix makes of the upstream float BEV,
    including InterFuser's sum channel (computed upstream as below/5 + above/5)."""
    for fd in REF[model]:
        bev = np.load(fd / "lidar_bev.npy")[0]
        counts = np.rint(bev.astype(np.float64) * 5).astype(np.uint8)
        C, H, W = counts.shape
        maxc = int(counts.max()) if counts.size else 0
        for fp in (5, 6, 7):
            lut = np.zeros(11, np.int8)
            g.glue_make_bev_lut(fp, 5, 10, lut)
            out = np.zeros((H, W, C), np.int8)
            assert g.glue_bev_counts_to_int8_nhwc(np.ascontiguousarray(counts), C, H, W, lut, 10, out) == 0
            assert np.array_equal(out, float2fix_np(bev, fp).transpose(1, 2, 0)), (fd, fp, maxc)


def pool(x, oh, ow):
    C, H, W = x.shape
    out = np.zeros((C, oh, ow), np.float32)
    g.glue_adaptive_avg_pool_nchw(np.ascontiguousarray(x), C, H, W, oh, ow, out)
    return out


def up(x, H, W):
    C, h, w = x.shape
    out = np.zeros((C, H, W), np.float32)
    g.glue_upsample_bilinear_nchw(np.ascontiguousarray(x), C, h, w, H, W, out)
    return out


@pytest.mark.skipif(not REF["transfuser_2022"], reason="no TransFuser reference dumps")
def test_transfuser_fusion_glue_vs_upstream():
    """avgpool(lidar_sk) == lidar_anchor_k;  lidar_sk + up(gpt_k) == lidar_sk_fused (upstream torch)."""
    worst = 0.0
    for fd in REF["transfuser_2022"]:
        for k in range(1, 5):
            s = np.load(fd / f"lidar_s{k}.npy")[0]
            anchor = np.load(fd / f"lidar_anchor_{k}.npy")[0]
            a = pool(s, 8, 8)
            np.testing.assert_allclose(a, anchor, rtol=1e-5, atol=1e-6 * np.abs(anchor).max())
            gpt = np.load(fd / f"lidar_gpt{k}.npy")[0]
            fused_ref = np.load(fd / f"lidar_s{k}_fused.npy")[0]
            fused = s.copy()
            u = up(gpt, s.shape[1], s.shape[2])
            g.glue_add_inplace(fused.ravel(), u.ravel(), fused.size)
            err = np.abs(fused - fused_ref).max() / max(np.abs(fused_ref).max(), 1e-30)
            worst = max(worst, err)
            assert err < 1e-6, (fd.name, k, err)
    print(f"worst relative error vs upstream fusion: {worst:.2e}")


@pytest.mark.skipif(not REF["interfuser"], reason="no InterFuser reference dumps")
def test_interfuser_global_token_vs_upstream():
    for fd in REF["interfuser"]:
        tok = np.load(fd / "lidar_token.npy")[0]
        ref = np.load(fd / "lidar_token_glob.npy")[0, :, 0]
        out = np.zeros(tok.shape[0], np.float32)
        g.glue_spatial_mean_nchw(np.ascontiguousarray(tok), *tok.shape, out)
        np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-6 * np.abs(ref).max())


@pytest.mark.parametrize("shape,size", [((3, 8, 8), (64, 64)), ((2, 5, 7), (13, 22)), ((1, 8, 8), (8, 8))])
def test_upsample_and_pool_vs_torch(shape, size):
    torch = pytest.importorskip("torch")
    x = np.random.default_rng(1).normal(size=shape).astype(np.float32)
    ref = torch.nn.functional.interpolate(torch.from_numpy(x)[None], size=size, mode="bilinear",
                                          align_corners=False)[0].numpy()
    np.testing.assert_allclose(up(x, *size), ref, rtol=1e-6, atol=1e-6)
    big = np.random.default_rng(2).normal(size=(2,) + size).astype(np.float32)
    ref = torch.nn.functional.adaptive_avg_pool2d(torch.from_numpy(big)[None], (5, 3))[0].numpy()
    np.testing.assert_allclose(pool(big, 5, 3), ref, rtol=1e-5, atol=1e-6)


def test_sigmoid():
    x = np.linspace(-20, 20, 101).astype(np.float32)
    y = x.copy()
    g.glue_sigmoid_inplace(y, y.size)
    np.testing.assert_allclose(y, 1 / (1 + np.exp(-x.astype(np.float64))), rtol=1e-6, atol=1e-7)


# ------------------------------------------------------------------ fused NHWC glue (board pipeline)
g.glue_pool_anchors_nhwc.argtypes = [I8, i, i, i, i, i, i, F32]
g.glue_fuse_residual_nhwc.argtypes = [I8, i, i, i, i, F32, i, i, i, I8]


def ref_glue(q_hwc, fp_in, gpt_chw, fp_out):
    """The previous (reference) sequence: dequant NCHW -> pool; upsample -> add -> quant NHWC."""
    H, W, C = q_hwc.shape
    x = np.zeros((C, H, W), np.float32)
    g.glue_dequant_nhwc_to_nchw(np.ascontiguousarray(q_hwc), H, W, C, fp_in, x)
    anchors = pool(x, 8, 8)
    u = up(gpt_chw, H, W)
    g.glue_add_inplace(x.ravel(), u.ravel(), x.size)
    return anchors, quant(x, fp_out)


def fused_glue(q_hwc, fp_in, gpt_chw, fp_out):
    H, W, C = q_hwc.shape
    q = np.ascontiguousarray(q_hwc)
    anchors = np.zeros((C, 8, 8), np.float32)
    g.glue_pool_anchors_nhwc(q, H, W, C, fp_in, 8, 8, anchors)
    out = np.zeros_like(q)
    g.glue_fuse_residual_nhwc(q, H, W, C, fp_in, np.ascontiguousarray(gpt_chw, np.float32), 8, 8, fp_out, out)
    return anchors, out


@pytest.mark.parametrize("H,C", [(64, 72), (32, 216), (16, 576), (8, 1512), (13, 5)])
@pytest.mark.parametrize("fp_in,fp_out", [(9, 5), (5, 4), (5, 5), (3, 7)])
def test_fused_glue_bit_identical_to_reference_random(H, C, fp_in, fp_out):
    rng = np.random.default_rng(H * 100 + C + fp_in)
    q = rng.integers(-128, 128, (H, H, C)).astype(np.int8)
    gpt = rng.normal(0, 2.0, (C, 8, 8)).astype(np.float32)
    a_ref, o_ref = ref_glue(q, fp_in, gpt, fp_out)
    a_fus, o_fus = fused_glue(q, fp_in, gpt, fp_out)
    assert np.array_equal(a_fus, a_ref)
    assert np.array_equal(o_fus, o_ref)


def test_fused_glue_rounding_edges():
    """Values landing exactly on / just below .5 after scaling, and saturation both ways."""
    H = W = 8
    C = 16
    fp_in, fp_out = 4, 4
    q = np.zeros((H, W, C), np.int8)
    vals = np.array([0.5, -0.5, 1.5, -1.5, 0.49999997, -0.49999997, 2.4999998, 1e4, -1e4,
                     0.0, 3.0, -3.0, 126.5, -128.5, 127.49, 0.25], np.float32) / 2 ** fp_out
    gpt = np.broadcast_to(vals[:, None, None], (C, 8, 8)).copy()   # constant -> upsample is exact
    _, o_ref = ref_glue(q, fp_in, gpt, fp_out)
    _, o_fus = fused_glue(q, fp_in, gpt, fp_out)
    assert np.array_equal(o_fus, o_ref)
    assert o_fus[0, 0, :4].tolist() == [1, 0, 2, -1]                 # DPU_ROUND: half toward +inf
    assert o_fus[0, 0, 4] == 0 and o_fus[0, 0, 7] == 127 and o_fus[0, 0, 8] == -128


@pytest.mark.skipif(not REF["transfuser_2022"], reason="no TransFuser reference dumps")
def test_fused_glue_on_upstream_tensors():
    for fd in REF["transfuser_2022"]:
        for k, (fp_in, fp_out) in zip(range(1, 5), [(9, 5), (5, 4), (5, 4), (5, 4)]):
            s = np.load(fd / f"lidar_s{k}.npy")[0]
            q = quant(s, fp_in)                                       # DPU-like stage output
            gpt = np.load(fd / f"lidar_gpt{k}.npy")[0]
            a_ref, o_ref = ref_glue(q, fp_in, gpt, fp_out)
            a_fus, o_fus = fused_glue(q, fp_in, gpt, fp_out)
            assert np.array_equal(a_fus, a_ref) and np.array_equal(o_fus, o_ref), (fd.name, k)
