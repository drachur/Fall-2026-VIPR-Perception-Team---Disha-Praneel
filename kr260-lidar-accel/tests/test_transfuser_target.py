"""Check the target plane against the pinned agent, including clipping at image edges."""
import ast
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from golden.transfuser_input import BoardInput, target_image

ROOT = Path(__file__).resolve().parents[1]


def test_target_channel_matches_pinned_agent():
    source = ROOT / "third_party/transfuser/team_code_transfuser/data.py"
    module = ast.parse(source.read_text())
    module.body = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "draw_target_point"]
    # The pinned function uses the now-removed np.float spelling for the final cast.
    class NumpyCompat:
        float = float

        def __getattr__(self, name):
            return getattr(np, name)

    scope = {"np": NumpyCompat(), "cv2": cv2}
    exec(compile(module, str(source), "exec"), scope)
    for point in [(0., -10.), (2.75, -21.125), (-30., -32.), (20., 4.)]:
        expected = scope["draw_target_point"](np.array(point))[0]
        assert np.array_equal(target_image(point), expected)


@pytest.mark.parametrize("fix", [4, 6, 7])
def test_packed_channel_stride(fix):
    from ctypes import c_int8
    class Kernel:
        def bev_raster(self, pts, n, cfg, output):
            buf = np.ctypeslib.as_array((c_int8 * (256 * 256 * 2)).from_address(output))
            buf[::2], buf[1::2] = 3, 17
            return 0

    for channels in (2, 3):
        g = SimpleNamespace(input_dims=(1,256,256,channels), input_fix_point=fix)
        packed = BoardInput(g).fill(Kernel(), np.zeros((1,4), np.float32), np.empty(0), (1., -10.))
        assert np.all(packed[...,0] == 3) and np.all(packed[...,1] == 17)
        if channels == 3:
            assert np.array_equal(packed[0,:,:,2], target_image((1.,-10.))*min(2**fix,127))
