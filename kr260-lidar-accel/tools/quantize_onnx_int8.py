"""Dynamic int8 quantization (ONNX Runtime) of the exported transformer models, for A53 timing.

Weights -> int8 (per-tensor), activations quantized dynamically at run time (MatMulInteger). This
CHANGES THE NUMERICS: it is an exploratory speed measurement, not a deployment decision; accuracy
must be re-evaluated with real weights and CARLA before using it.

Needs onnx + onnxruntime 1.16.3 (a private venv on the PC is enough; the result is platform-independent):
  <venv>/bin/python tools/quantize_onnx_int8.py build/gpt_onnx build/interfuser_head_onnx
Writes <name>_int8.onnx next to each <name>.onnx and checks it against the PyTorch outputs saved at export.
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process


def check(path, d, stem, outputs):
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    wanted = {i.name for i in s.get_inputs()}
    feeds = {i.name: np.load(d / f"{stem}_{i.name}.npy") for i in s.get_inputs() if i.name in wanted}
    res = {}
    for nm, y in zip(outputs, s.run(outputs, feeds)):
        ref = np.load(d / f"{stem}_{nm}.npy").astype(np.float64).ravel()
        y = y.astype(np.float64).ravel()
        res[nm] = (float(np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-30)),
                   float(y @ ref / max(np.linalg.norm(y) * np.linalg.norm(ref), 1e-30)))
    return res


def main():
    for dd in sys.argv[1:]:
        d = Path(dd)
        for src in sorted(d.glob("*.onnx")):
            if src.stem.endswith("_int8"):
                continue
            dst = d / f"{src.stem}_int8.onnx"
            # ORT's standard pre-processing (shape inference + graph optimization) folds Transposes of
            # weights into constants, so the quantizer can see every MatMul weight.
            pre = d / f"{src.stem}_pre.onnx.tmp"
            quant_pre_process(str(src), str(pre), skip_symbolic_shape=False)
            quantize_dynamic(str(pre), str(dst), weight_type=QuantType.QInt8)
            pre.unlink()
            outs = [o.name for o in ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).get_outputs()]
            r = check(dst, d, src.stem, outs)
            worst = max(v[0] for v in r.values())
            print(f"{dst}: {src.stat().st_size / 1e6:.1f} -> {dst.stat().st_size / 1e6:.1f} MB; "
                  f"vs fp32 PyTorch: worst rel L2 {worst:.3f}; " +
                  ", ".join(f"{k} cos {v[1]:.4f}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    main()
