"""Consistency checks on reference dumps written by tools/dump_reference.py (skipped if none)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from golden import bev_raster as br  # noqa: E402

INDEXES = sorted((ROOT / "reference").glob("*/*/index.json"))
CFG = {"transfuser_2022": ROOT / "configs/adapters/transfuser_2022.yaml",
       "interfuser": ROOT / "configs/adapters/interfuser.yaml"}


@pytest.mark.parametrize("index", INDEXES or [None],
                         ids=lambda p: f"{p.parent.parent.name}/{p.parent.name}" if p else "none")
def test_dump_files_match_index_and_golden(index):
    if index is None:
        pytest.skip("no reference dumps (made by tools/dump_reference.py)")
    d = json.loads(index.read_text())
    cfg = br.RasterConfig.from_yaml(CFG[d["model"]])
    for fr in d["frames"]:
        fd = index.parent / f"frame_{fr['frame']:04d}"
        for name, meta in fr["tensors"].items():
            a = np.load(fd / f"{name}.npy")
            assert list(a.shape) == meta["shape"], name
            assert hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() == meta["sha256"], name
        pts = np.load(fd / "points.npy")
        # the model's input BEV must equal our golden rasterizer AND the hardware-semantics path
        bev = np.load(fd / "lidar_bev.npy")[0]
        if d["model"] == "transfuser_2022" and d["build_info"].get("use_target_point_image"):
            from golden.transfuser_input import target_image
            assert np.array_equal(bev[2], target_image(d["build_info"]["target_point"]))
            bev = bev[:2]
        assert np.array_equal(br.rasterize(pts, cfg, "reference", pose=(0.0, 0.0, 0.0)), bev)
        assert np.array_equal(br.rasterize(pts, cfg, "hw_fp32"), bev)
        assert np.all(np.isfinite(np.load(fd / "lidar_s1.npy" if d["model"] != "interfuser"
                                          else fd / "lidar_backbone.npy")))
