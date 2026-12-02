import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from golden import bev_raster as br  # noqa: E402
import upstream_reference as up      # noqa: E402

TF = br.RasterConfig.from_yaml(ROOT / "configs/adapters/transfuser_2022.yaml")
IF = br.RasterConfig.from_yaml(ROOT / "configs/adapters/interfuser.yaml")
F32 = np.float32


# ----------------------------------------------------------------------------- point generators
def random_cloud(seed, n=30000):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(-40, 40, n), rng.uniform(-40, 40, n),
                     rng.uniform(-3.5, 1.5, n)], 1).astype(F32)


def dense_scene(seed):
    """Ground rings + a few dense objects so many cells saturate past count_clip."""
    rng = np.random.default_rng(seed)
    r = np.repeat(np.linspace(3, 35, 32), 1800); a = rng.uniform(0, 2 * np.pi, r.size)
    ground = np.stack([r * np.cos(a), r * np.sin(a), rng.normal(-2.45, 0.08, r.size)], 1)
    objs = [np.stack([rng.normal(cx, 0.6, 3000), rng.normal(cy, 0.6, 3000), rng.uniform(-2.5, 0.5, 3000)], 1)
            for cx, cy in [(5, 8), (-4, 12), (2, 20), (-10, 3)]]
    return np.concatenate([ground] + objs).astype(F32)


def adversarial(cfg, seed=0):
    """Points exactly on every bin edge and one float32 ulp either side, plus threshold neighbours.

    Coordinates are generated in the post-negation frame and converted back to raw sensor y.
    """
    rng = np.random.default_rng(seed)
    pts = []
    for axis, edges in ((0, cfg.x_edges), (1, cfg.y_edges)):
        e = np.concatenate([edges.astype(F32), br.ceil_to_f32(edges)])
        e = np.concatenate([e, np.nextafter(e, F32(np.inf)), np.nextafter(e, F32(-np.inf))])
        other = cfg.y_edges if axis == 0 else cfg.x_edges
        o = rng.uniform(other[0], other[-1], e.size).astype(F32)
        xy = np.stack([e, o], 1) if axis == 0 else np.stack([o, e], 1)
        pts.append(xy)
    # corners incl. the inclusive last edge on both axes
    cx = np.array([cfg.x_edges[0], cfg.x_edges[-1]], dtype=F32)
    cy = np.array([cfg.y_edges[0], cfg.y_edges[-1]], dtype=F32)
    pts.append(np.array(np.meshgrid(cx, cy)).reshape(2, -1).T)
    xy = np.concatenate(pts)
    t = F32(cfg.threshold)
    zc = np.array([t, np.nextafter(t, F32(9)), np.nextafter(t, F32(-9)), F32(-2.3), F32(-2.0)], dtype=F32)
    z = zc[rng.integers(0, zc.size, len(xy))]
    p = np.column_stack([xy, z]).astype(F32)
    p[:, 1] = -p[:, 1]  # back to raw sensor frame
    return p


CLOUDS = [("random", random_cloud(s)) for s in range(3)] + [("dense", dense_scene(s)) for s in range(2)]


# ----------------------------------------------------------------------------- TransFuser
@pytest.mark.parametrize("name,pts", CLOUDS + [("adversarial", adversarial(TF))])
@pytest.mark.parametrize("mode", ["reference", "hw_fp32"])
def test_transfuser_bit_exact(name, pts, mode):
    want = up.transfuser_prepare_lidar(pts)
    got = br.rasterize(pts, TF, mode)
    assert got.shape == want.shape == (2, 256, 256) and got.dtype == want.dtype
    assert np.array_equal(got, want), f"{(got != want).sum()} cells differ"


def test_transfuser_threshold_is_float32_semantics():
    z = F32(-2.3)  # rounds to -2.2999999523 (> -2.3 in float64)
    pts = np.array([[0.0, 5.0, z]], dtype=F32)  # raw y=+5 -> -5 after negation (inside grid)
    want = up.transfuser_prepare_lidar(pts)
    assert want[1].sum() > 0  # upstream: "below" channel (index 1)
    assert np.array_equal(br.rasterize(pts, TF, "hw_fp32"), want)


# ----------------------------------------------------------------------------- InterFuser
POSES = [(0.0, (0.0, 0.0)), (0.7, (123.4, -56.7)), (-2.1, (-310.25, 88.125))]


@pytest.mark.parametrize("name,pts", CLOUDS + [("adversarial", adversarial(IF))])
@pytest.mark.parametrize("compass,pos", POSES)
def test_interfuser_reference_bit_exact(name, pts, compass, pos):
    want = up.interfuser_tick_lidar(pts, compass, pos)
    got = br.rasterize(pts, IF, "reference", pose=(compass, *pos))
    assert got.shape == want.shape == (3, 224, 224)
    assert np.array_equal(got, want), f"{(got != want).sum()} cells differ"


@pytest.mark.parametrize("name,pts", CLOUDS + [("adversarial", adversarial(IF))])
def test_interfuser_hw_matches_upstream_without_roundtrip(name, pts):
    want = up.interfuser_tick_lidar(pts, 0.0, (0.0, 0.0), apply_transform=False)
    assert np.array_equal(br.rasterize(pts, IF, "hw_fp32"), want)


@pytest.mark.parametrize("compass,pos", POSES)
def test_interfuser_roundtrip_deviation_is_tiny(compass, pos):
    """HW skips the identity round-trip. Quantify the cells it changes on realistic clouds."""
    diff = 0
    for _, pts in CLOUDS:
        want = up.interfuser_tick_lidar(pts, compass, pos)
        diff += int((br.rasterize(pts, IF, "hw_fp32") != want).any(0).sum())
    total = len(CLOUDS) * 224 * 224
    print(f"\n[interfuser] compass={compass} pos={pos}: {diff}/{total} cells differ")
    assert diff / total < 1e-4


# ----------------------------------------------------------------------------- HW contract details
@pytest.mark.parametrize("cfg", [TF, IF], ids=["transfuser", "interfuser"])
def test_one_correction_step_suffices(cfg):
    stats = {}
    for _, pts in CLOUDS + [("adv", adversarial(cfg))]:
        br.counts(br.hw_points(pts, cfg), cfg, "hw_fp32", stats)
    assert stats["unresolved"] == 0
    print(f"\n[{cfg.model}] index corrections applied: {stats['corrections']}")


@pytest.mark.parametrize("cfg", [TF, IF], ids=["transfuser", "interfuser"])
def test_uint8_counts_then_scale_equals_model_tensor(cfg):
    pts = dense_scene(7)
    c = br.counts(br.hw_points(pts, cfg), cfg, "hw_fp32")
    hw = br.to_hw_counts(c, cfg)
    assert hw.dtype == np.uint8 and hw.max() <= 2 * cfg.count_clip
    assert np.array_equal((hw.astype(np.float64) / cfg.count_clip).astype(F32), br.to_model_tensor(c, cfg))


def test_rot90_cw_address_mapping():
    """HW writes TransFuser output with out[c, i, j] = hist[c, H-1-j, i] (no buffer rotation)."""
    a = np.arange(2 * 256 * 256).reshape(2, 256, 256)
    r = np.rot90(a, -1, axes=(1, 2))
    i, j = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    assert np.array_equal(r, a[:, 255 - j, i])


@pytest.mark.parametrize("cfg", [TF, IF], ids=["transfuser", "interfuser"])
@pytest.mark.parametrize("mode", ["reference", "hw_fp32"])
def test_nonfinite_points_match_upstream(cfg, mode):
    """NaN z is in neither channel upstream; NaN/inf x,y are out of range."""
    bad = np.array([[np.nan, -5, 0], [1, np.nan, 0], [1, 5, np.nan], [np.inf, 5, 0], [1, 5, -np.inf]], F32)
    pts = np.concatenate([bad, random_cloud(11, 2000)])
    with np.errstate(invalid="ignore"):
        want = (up.transfuser_prepare_lidar(pts) if cfg is TF
                else up.interfuser_tick_lidar(pts, 0.0, (0.0, 0.0), apply_transform=False))
        got = br.rasterize(pts, cfg, mode)
    assert np.array_equal(got, want)
