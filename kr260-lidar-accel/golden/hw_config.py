"""Compile an adapter config into the BEV kernel's configuration blob.

Same bytes the host writes into the kernel's config buffer at runtime. Adding a model that fits
the dense-histogram family therefore needs a new YAML only, with no new bitstream, as long as it
fits the limits below.

Blob layout (little-endian, 4-byte words; must match hls/bev_raster.h):
  0  magic 'BEV1'          8  nx              12 ny
  4  version (1)           16 x_last_incl     20 y_last_incl
  24 x_origin f32          28 x_inv_w f32     32 y_origin f32     36 y_inv_w f32
  40 thr f32               44 thr_strict (1: z < thr, 0: z <= thr)
  48 clip                  52 n_out_ch        56..68 ch_map[4] (0 below, 1 above, 2 sum)
  72 rot90_cw              76 point_stride (floats per point)
  80 out_mode (0: uint8 clipped counts, CHW;  1: DPU-ready int8, NHWC, via lut)
  84..96 lut[16] int8, packed 4 per word little-endian: lut[k] = float2fix(k / clip, dpu_fix_point)
  100 reserved (0)
  104 x_edges[MAX_BINS+1] f32 (ceil-to-f32, padded +inf)
  104+4*(MAX_BINS+1) y_edges[MAX_BINS+1]

Version 2 (day 2) added out_mode/lut; version-1 blobs are rejected by the kernel.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .bev_raster import HwAxis, RasterConfig, ceil_to_f32

MAX_BINS = 256
MAX_CH = 4
MAX_CLIP = 7                      # 3-bit saturating counters in BRAM
CH_CODE = {"below": 0, "above": 1, "sum": 2}
HEADER_WORDS = 26
VERSION = 2
OUT_U8_COUNTS_CHW = 0
OUT_I8_NHWC_LUT = 1
LUT_SIZE = 16                     # covers counts 0 .. 2*MAX_CLIP (sum channel)
BLOB_BYTES = 4 * (HEADER_WORDS + 2 * (MAX_BINS + 1))


def threshold_regs(cfg: RasterConfig) -> tuple[np.float32, int]:
    """(thr_f32, strict) so that one float32 compare reproduces upstream semantics."""
    if cfg.threshold_dtype == "float32":
        return np.float32(cfg.threshold), 0
    thr = ceil_to_f32(np.array([cfg.threshold]))[0]
    return thr, 0 if thr.astype(np.float64) == cfg.threshold else 1


def float2fix(x, fix_point: int) -> np.ndarray:
    """XIR float2fix, round_mode DPU_ROUND (half toward +inf), int8 saturation."""
    return np.clip(np.floor(np.asarray(x, np.float64) * 2.0 ** fix_point + 0.5), -128, 127).astype(np.int8)


def dpu_lut(cfg: RasterConfig, fix_point: int) -> np.ndarray:
    """lut[k] = float2fix(float32(k / clip)). k / clip is formed in float64 and cast to float32,
    exactly as the upstream numpy code produces the float BEV value for a count k."""
    k = np.arange(LUT_SIZE)
    lut = float2fix((k / cfg.count_clip).astype(np.float32), fix_point)
    lut[2 * cfg.count_clip + 1:] = 0                 # unreachable counts
    return lut


def compile_config(cfg: RasterConfig, point_stride: int = 4, dpu_fix_point: int | None = None) -> bytes:
    """dpu_fix_point=None: uint8 counts (CHW). Otherwise the kernel writes the DPU input tensor
    directly: int8 NHWC, value = float2fix(model_float_value, dpu_fix_point)."""
    if max(cfg.x_bins, cfg.y_bins) > MAX_BINS:
        raise ValueError(f"{cfg.model}: grid {cfg.x_bins}x{cfg.y_bins} exceeds MAX_BINS={MAX_BINS}")
    if cfg.count_clip > MAX_CLIP or len(cfg.channels) > MAX_CH:
        raise ValueError(f"{cfg.model}: clip/channels exceed kernel limits")
    if cfg.spatial_transform not in ("none", "rot90_cw"):
        raise ValueError(f"{cfg.model}: unsupported spatial transform {cfg.spatial_transform}")
    ax, ay = HwAxis.build(cfg.x_edges), HwAxis.build(cfg.y_edges)
    thr, strict = threshold_regs(cfg)
    ch = [CH_CODE[c] for c in cfg.channels] + [0] * (MAX_CH - len(cfg.channels))
    mode = OUT_U8_COUNTS_CHW if dpu_fix_point is None else OUT_I8_NHWC_LUT
    lut = np.zeros(LUT_SIZE, np.int8) if dpu_fix_point is None else dpu_lut(cfg, int(dpu_fix_point))
    hdr = struct.pack(
        "<4s5I5f3I4I3I16sI",
        b"BEV1", VERSION, cfg.x_bins, cfg.y_bins, int(ax.last_inclusive), int(ay.last_inclusive),
        ax.origin, ax.inv_w, ay.origin, ay.inv_w, thr, strict,
        cfg.count_clip, len(cfg.channels), *ch, int(cfg.spatial_transform == "rot90_cw"), point_stride,
        mode, lut.tobytes(), 0,
    )
    assert len(hdr) == 4 * HEADER_WORDS

    def pad(e):
        out = np.full(MAX_BINS + 1, np.inf, dtype="<f4")
        out[: len(e)] = e
        return out.tobytes()

    blob = hdr + pad(ax.e32) + pad(ay.e32)
    assert len(blob) == BLOB_BYTES
    return blob


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        cfg = RasterConfig.from_yaml(p)
        out = Path(p).with_suffix(".bevcfg")
        out.write_bytes(compile_config(cfg))
        print(f"{cfg.model}: {out} ({BLOB_BYTES} bytes)")
