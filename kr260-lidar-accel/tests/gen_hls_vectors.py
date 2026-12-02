"""Write HLS testbench vectors: config blob, points (xyzi float32), expected outputs.

  <model>.bevcfg         out_mode 0, expected <stem>.exp.u8   = upstream float * clip (uint8 CHW)
  <model>_i8fp<F>.bevcfg out_mode 1, expected <stem>.exp.i8fpF = float2fix(upstream float, F), NHWC

Expected outputs come from the UPSTREAM functions (not the golden model), so the C simulation is
checked against the original model code directly.
  python3 tests/gen_hls_vectors.py hls/vectors
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from golden import bev_raster as br, hw_config  # noqa: E402
import test_golden as tg                         # noqa: E402
import upstream_reference as up                  # noqa: E402


def upstream_counts(model, xyz):
    """Upstream float tensor -> integer counts (exact: values are k/5 in float32)."""
    if model == "transfuser_2022":
        f = up.transfuser_prepare_lidar(xyz)
    else:
        f = up.interfuser_tick_lidar(xyz, 0.0, (0.0, 0.0), apply_transform=False)
    k = np.rint(f.astype(np.float64) * 5).astype(np.uint8)
    assert np.array_equal((k / 5).astype(np.float32), f)
    return k


# DPU input fix points to test: 6 is what vai_q chose for both models (reports/compile/summary.md);
# 4 and 7 exercise other LUT contents (7 saturates the sum channel earlier, 4 is coarse).
FIX_POINTS = {6: "all", 5: "all", 4: "first", 7: "first"}   # 5: trained InterFuser LiDAR input (2026-11-19)


def upstream_float(model, xyz):
    if model == "transfuser_2022":
        return up.transfuser_prepare_lidar(xyz)
    return up.interfuser_tick_lidar(xyz, 0.0, (0.0, 0.0), apply_transform=False)


def main(out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cases = []
    for cfg in (tg.TF, tg.IF):
        (out / f"{cfg.model}.bevcfg").write_bytes(hw_config.compile_config(cfg, point_stride=4))
        for fp in FIX_POINTS:
            (out / f"{cfg.model}_i8fp{fp}.bevcfg").write_bytes(
                hw_config.compile_config(cfg, point_stride=4, dpu_fix_point=fp))
        clouds = tg.CLOUDS + [("adversarial", tg.adversarial(cfg)), ("empty", np.zeros((0, 3), np.float32))]
        nan = np.array([[np.nan, -5, 0], [1, np.nan, 0], [1, 5, np.nan], [np.inf, 5, 0]], np.float32)
        clouds.append(("nonfinite", np.concatenate([nan, tg.random_cloud(9, 500)])))
        for i, (name, xyz) in enumerate(clouds):
            with np.errstate(invalid="ignore"):
                exp = upstream_counts(cfg.model, xyz)
            pts = np.zeros((len(xyz), 4), np.float32); pts[:, :3] = xyz
            pts[:, 3] = np.float32(0.5)  # intensity, ignored
            stem = f"{cfg.model}_{i:02d}_{name}"
            pts.tofile(out / f"{stem}.pts.f32")
            exp.tofile(out / f"{stem}.exp.u8")
            cases.append(f"{cfg.model}.bevcfg {stem} {len(xyz)} {exp.shape[0]} {exp.shape[1]} {exp.shape[2]}")
            with np.errstate(invalid="ignore"):
                f = upstream_float(cfg.model, xyz)
            for fp, which in FIX_POINTS.items():
                if which == "first" and i != 0:
                    continue
                hwc = hw_config.float2fix(f, fp).transpose(1, 2, 0).copy()   # DPU tensor [H][W][C]
                hwc.tofile(out / f"{stem}.exp.i8fp{fp}")
                cases.append(f"{cfg.model}_i8fp{fp}.bevcfg {stem} {len(xyz)} {exp.shape[0]} "
                             f"{exp.shape[1]} {exp.shape[2]} exp.i8fp{fp}")
    (out / "cases.txt").write_text("\n".join(cases) + "\n")
    print(f"{len(cases)} cases -> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "hls/vectors"))
