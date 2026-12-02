"""TransFuser histogram and optional target-point channel in upstream coordinates."""
import numpy as np


def target_image(target):
    import cv2
    point = np.asarray(target, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("expected a finite (right, negative forward) target in metres")
    pixel = np.clip([128 + point[0] * 8, 256 + (point[1] + 1.3) * 8], 0, 256).astype(np.int32)
    mask = np.zeros((256, 256), np.uint8)
    cv2.circle(mask, tuple(pixel), radius=5, color=1, thickness=3)
    return mask


class BoardInput:
    """Keep the raster kernel's two packed channels contiguous before NHWC assembly."""
    def __init__(self, graph):
        shape = tuple(graph.input_dims)
        if shape not in ((1, 256, 256, 2), (1, 256, 256, 3)):
            raise ValueError(f"unexpected TransFuser input shape {shape}")
        self.tensor = np.empty(shape, np.int8)
        self.histogram = self.tensor if shape[-1] == 2 else np.empty((1,256,256,2), np.int8)
        self.one = int(np.clip(np.floor(2.0 ** graph.input_fix_point + 0.5), 0, 127))

    def fill(self, kernel, cloud, words, target=None):
        if cloud.dtype != np.float32 or cloud.ndim != 2 or cloud.shape[1] != 4 or not cloud.flags.c_contiguous:
            raise ValueError("expected contiguous float32 XYZI")
        status = kernel.bev_raster(cloud.ctypes.data, len(cloud), words.ctypes.data, self.histogram.ctypes.data)
        if status:
            raise RuntimeError(f"bev_raster returned {status}")
        if self.tensor.shape[-1] == 3:
            self.tensor[..., :2] = self.histogram
            self.tensor[0, :, :, 2] = target_image(target) * self.one
        return self.tensor
