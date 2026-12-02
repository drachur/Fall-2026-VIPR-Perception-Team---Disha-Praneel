"""board/xgraph.py sigmoid LUT == op-by-op numpy path, for every int8 input and every fix point
pair our compiled TransFuser models use (and more). Runs without VART (pure numpy)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "board"))
import xgraph  # noqa: E402


@pytest.mark.parametrize("fp_in", range(0, 14))
@pytest.mark.parametrize("fp_out", range(0, 9))
def test_sigmoid_lut_equals_op_path(fp_in, fp_out):
    lut = xgraph.sigmoid_lut(fp_in, fp_out)
    rng = np.random.default_rng(fp_in * 10 + fp_out)
    # odd lengths and offsets so numpy's SIMD main loop and scalar tail both get exercised
    for n in (1, 7, 72, 216, 576, 1512, 1513):
        q = rng.integers(-128, 128, n).astype(np.int8)[1:] if n > 1 else np.array([-128], np.int8)
        ops = xgraph._f2f(xgraph._sigmoid(xgraph._fix2float(q, fp_in)), fp_out)
        assert np.array_equal(lut[q.view(np.uint8)], ops), n
    full = np.arange(-128, 128, dtype=np.int16).astype(np.int8)
    assert np.array_equal(lut[full.view(np.uint8)],
                          xgraph._f2f(xgraph._sigmoid(xgraph._fix2float(full, fp_in)), fp_out))
