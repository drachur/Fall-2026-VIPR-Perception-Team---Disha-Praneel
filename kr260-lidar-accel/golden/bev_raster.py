"""Config-driven golden model for LiDAR point cloud -> BEV histogram rasterization.

One implementation covers both TransFuser-2022 (histogram path) and InterFuser by reading an
adapter config (configs/adapters/*.yaml). Two binning modes:

  reference : float64 numpy.histogramdd semantics, bit-identical to the upstream functions.
  hw_fp32   : what the HLS kernel implements. Float32 arithmetic only:
                idx = floor((v - e0) * inv_w), clamped, then one +/-1 correction step against a
                table of float32 edges rounded UP from the float64 numpy edges. Because input
                points are float32, `v >= ceil32(edge64)` is equivalent to `v >= edge64`, so this
                reproduces numpy's bin assignment exactly without float64 hardware.

Both modes can return integer counts (what the FPGA writes, uint8 after clipping) or the
model-ready float tensor (counts * scale, channel stacking, spatial transform).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


@dataclass(frozen=True)
class RasterConfig:
    model: str
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    x_bins: int
    y_bins: int
    threshold: float
    threshold_dtype: str               # "float32" | "float64": precision of upstream's z <= threshold
    count_clip: int
    scale: float
    channels: tuple[str, ...]          # subset/order of {"below", "above", "sum"}
    spatial_transform: str             # "none" | "rot90_cw"
    negate_y: bool
    rigid_identity_roundtrip: bool     # InterFuser's transform_2d_points(r, t, r, t)

    @staticmethod
    def from_yaml(path: str | Path) -> "RasterConfig":
        if yaml is None:
            raise RuntimeError("pyyaml is required to load adapter configs")
        c = yaml.safe_load(Path(path).read_text())
        r, o, p = c["raster"], c["output"], c["pre_transform"]
        rigid = p.get("rigid_2d") or {}
        return RasterConfig(
            model=c["model"],
            x_range=tuple(r["x_range"]), y_range=tuple(r["y_range"]),
            x_bins=int(r["x_bins"]), y_bins=int(r["y_bins"]),
            threshold=float(r["height_split"]["threshold"]),
            threshold_dtype=r["height_split"]["compare_dtype"],
            count_clip=int(r["count_clip"]), scale=float(r["scale"]),
            channels=tuple(o["channels"]),
            spatial_transform=o["spatial_transform"],
            negate_y=bool(p["negate_y"]),
            rigid_identity_roundtrip=rigid.get("kind") == "identity_roundtrip",
        )

    # Edges exactly as upstream builds them (np.linspace in float64).
    @property
    def x_edges(self) -> np.ndarray:
        return np.linspace(self.x_range[0], self.x_range[1], self.x_bins + 1)

    @property
    def y_edges(self) -> np.ndarray:
        return np.linspace(self.y_range[0], self.y_range[1], self.y_bins + 1)


# ----------------------------------------------------------------------------- pre-transform
def preprocess(points: np.ndarray, cfg: RasterConfig, pose: tuple[float, float, float] | None = None) -> np.ndarray:
    """Apply the adapter pre-transform. Returns float64 (N,3) when the upstream does, else float32.

    pose = (theta, gps_x, gps_y) is only used for InterFuser's identity round-trip, to reproduce
    its float64 rounding bit-for-bit. The hardware path skips this (see hw_points()).
    """
    xyz = np.array(points[:, :3], copy=True)
    if cfg.negate_y:
        xyz[:, 1] *= -1
    if cfg.rigid_identity_roundtrip and pose is not None:
        theta, gx, gy = pose
        r, tx, ty = np.pi / 2 - theta, -gx, -gy
        xy1 = xyz.copy()
        xy1[:, 2] = 1
        c, s = np.cos(r), np.sin(r)
        m = np.matrix([[c, s, tx], [-s, c, ty], [0, 0, 1]])
        world = np.asarray(m @ xy1.T)
        out = np.asarray(np.linalg.inv(m) @ world).T
        out[:, 2] = xyz[:, 2]
        return out
    return xyz


def hw_points(points: np.ndarray, cfg: RasterConfig) -> np.ndarray:
    """Points as the FPGA sees them: float32 x,y,z with y negated. No rigid transform."""
    xyz = np.asarray(points[:, :3], dtype=np.float32).copy()
    if cfg.negate_y:
        xyz[:, 1] = -xyz[:, 1]
    return xyz


# ----------------------------------------------------------------------------- binning
def _bin_reference(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """numpy.histogramdd per-axis rule: searchsorted(side='right')-1, last edge inclusive, else -1."""
    idx = np.searchsorted(edges, v, side="right") - 1
    idx[v == edges[-1]] = len(edges) - 2
    idx[(idx < 0) | (idx > len(edges) - 2)] = -1
    return idx


def ceil_to_f32(edges64: np.ndarray) -> np.ndarray:
    """Smallest float32 >= each float64 edge."""
    e32 = edges64.astype(np.float32)
    low = e32.astype(np.float64) < edges64
    e32[low] = np.nextafter(e32[low], np.float32(np.inf))
    return e32


@dataclass(frozen=True)
class HwAxis:
    """Per-axis constants the HLS kernel stores (all float32)."""
    e32: np.ndarray            # ceil32 of every float64 edge, length n+1
    origin: np.float32         # e32[0]
    inv_w: np.float32          # n / (max - min)
    last_inclusive: bool       # float64 last edge is exactly representable in float32
    n: int

    @staticmethod
    def build(edges64: np.ndarray) -> "HwAxis":
        e32 = ceil_to_f32(edges64)
        n = len(edges64) - 1
        inv_w = np.float32(n / (edges64[-1] - edges64[0]))
        return HwAxis(e32, e32[0], inv_w, bool(e32[-1].astype(np.float64) == edges64[-1]), n)


def _bin_hw(v: np.ndarray, ax: HwAxis, stats: dict | None = None) -> np.ndarray:
    v = v.astype(np.float32)
    in_lo = v >= ax.e32[0]
    in_hi = (v < ax.e32[-1]) | ((v == ax.e32[-1]) & ax.last_inclusive)
    with np.errstate(invalid="ignore", over="ignore"):
        est = np.floor((v - ax.origin) * ax.inv_w)
    est = np.clip(np.nan_to_num(est, nan=0.0), 0, ax.n - 1).astype(np.int64)
    # one correction step each way (asserted sufficient by tests)
    down = v < ax.e32[est]
    est = est - down
    nxt = np.minimum(est + 1, ax.n)
    up = (est + 1 <= ax.n - 1) & (v >= ax.e32[nxt])
    est = est + up
    if stats is not None:
        stats["corrections"] = stats.get("corrections", 0) + int(down.sum() + up.sum())
        still_low = v < ax.e32[est]
        nxt2 = np.minimum(est + 1, ax.n)
        still_high = (est + 1 <= ax.n - 1) & (v >= ax.e32[nxt2])
        stats["unresolved"] = stats.get("unresolved", 0) + int(((still_low | still_high) & in_lo & in_hi).sum())
    return np.where(in_lo & in_hi, est, -1)


# ----------------------------------------------------------------------------- histogram
def counts(xyz: np.ndarray, cfg: RasterConfig, mode: str = "reference", stats: dict | None = None) -> dict[str, np.ndarray]:
    """Unclipped per-cell counts for 'below' and 'above', shape (x_bins, y_bins), int32."""
    if mode == "reference":
        ix = _bin_reference(xyz[:, 0], cfg.x_edges)
        iy = _bin_reference(xyz[:, 1], cfg.y_edges)
        z = xyz[:, 2]
        zz, t = ((z.astype(np.float32), np.float32(cfg.threshold)) if cfg.threshold_dtype == "float32"
                 else (z.astype(np.float64), cfg.threshold))
        below, above = zz <= t, zz > t           # NaN z: in neither (as upstream)
    elif mode == "hw_fp32":
        ix = _bin_hw(xyz[:, 0], HwAxis.build(cfg.x_edges), stats)
        iy = _bin_hw(xyz[:, 1], HwAxis.build(cfg.y_edges), stats)
        z = xyz[:, 2].astype(np.float32)
        # Single float32 compare reproducing either upstream precision:
        #   float32: z <= round_nearest32(t)
        #   float64: z <= t64  <=>  z < ceil32(t64) when t64 is not representable
        #   above is the explicit complement compare, so NaN z lands in neither channel.
        if cfg.threshold_dtype == "float32":
            thr, strict = np.float32(cfg.threshold), False
        else:
            thr = ceil_to_f32(np.array([cfg.threshold]))[0]
            strict = thr.astype(np.float64) != cfg.threshold
        below, above = ((z < thr), (z >= thr)) if strict else ((z <= thr), (z > thr))
    else:
        raise ValueError(mode)
    ok = (ix >= 0) & (iy >= 0)
    out = {}
    for name, sel in (("below", below), ("above", above)):
        m = ok & sel
        h = np.zeros((cfg.x_bins, cfg.y_bins), dtype=np.int32)
        np.add.at(h, (ix[m], iy[m]), 1)
        out[name] = h
    return out


def to_model_tensor(c: dict[str, np.ndarray], cfg: RasterConfig) -> np.ndarray:
    """Clip, scale, stack channels and apply the spatial transform -> float32 CHW."""
    feats = {k: (np.minimum(v, cfg.count_clip) / cfg.count_clip) for k, v in c.items()}
    feats["sum"] = feats["below"] + feats["above"]
    x = np.stack([feats[ch] for ch in cfg.channels], axis=0).astype(np.float32)
    if cfg.spatial_transform == "rot90_cw":
        x = np.rot90(x, -1, axes=(1, 2)).copy()
    elif cfg.spatial_transform != "none":
        raise ValueError(cfg.spatial_transform)
    return x


def to_hw_counts(c: dict[str, np.ndarray], cfg: RasterConfig) -> np.ndarray:
    """What the FPGA writes to DDR: uint8 clipped counts, model channel order and layout.

    'sum' is clip(below)+clip(above) (0..2*clip), matching upstream order of operations.
    Host/DPU input conversion is then counts * scale (or an integer fix_pos shift).
    """
    k = {n: np.minimum(v, cfg.count_clip) for n, v in c.items()}
    k["sum"] = k["below"] + k["above"]
    x = np.stack([k[ch] for ch in cfg.channels], axis=0).astype(np.uint8)
    if cfg.spatial_transform == "rot90_cw":
        x = np.rot90(x, -1, axes=(1, 2)).copy()
    return x


def rasterize(points: np.ndarray, cfg: RasterConfig, mode: str = "reference",
              pose: Sequence[float] | None = None) -> np.ndarray:
    xyz = preprocess(points, cfg, pose) if mode == "reference" else hw_points(points, cfg)
    return to_model_tensor(counts(xyz, cfg, mode), cfg)
