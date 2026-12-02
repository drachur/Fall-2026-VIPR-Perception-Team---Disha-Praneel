"""Check the trained three-channel stem from raw XYZI and navigation targets on the KR260."""
import argparse
import ctypes
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from golden import bev_raster, hw_config
from golden.transfuser_input import BoardInput
from xgraph import _f2f
from xgraph_cpp import CXGraph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    graph = CXGraph(str(args.stage / "compiled/tf_s1.xmodel"))
    packer = BoardInput(graph)
    if packer.tensor.shape[-1] != 3:
        raise ValueError("expected a trained three-channel stem")
    k = ctypes.CDLL(str(ROOT / "hls/libbev_raster.so"))
    k.bev_raster.restype = ctypes.c_uint32
    k.bev_raster.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    cfg = bev_raster.RasterConfig.from_yaml(ROOT / "configs/adapters/transfuser_2022.yaml")
    words = np.frombuffer(hw_config.compile_config(cfg, 4, dpu_fix_point=graph.input_fix_point), np.uint32)
    vd = args.stage / "vectors"
    rows = []
    for path in sorted(vd.glob("*_input.npy")):
        i = path.name.split("_")[0]
        cloud = np.load(vd / f"{i}_points.npy")
        target = np.load(vd / f"{i}_target.npy")
        packed = packer.fill(k, cloud, words, target)
        expected = _f2f(np.load(path)[0], graph.input_fix_point).transpose(1, 2, 0)
        output = graph.run({graph.input_name: packed})[graph.output_name][0].astype(np.int32)
        qsim = np.load(vd / f"{i}_quantsim.npy")[0].transpose(1, 2, 0)
        ref = np.load(vd / f"{i}_float.npy")[0].transpose(1, 2, 0).astype(np.float64)
        quant = output * 2.0 ** -graph.output_fix_point
        rows.append(dict(vector=i, points=len(cloud), input_mismatches=int(np.count_nonzero(packed[0]!=expected)),
                         max_lsb=int(np.abs(output - np.rint(qsim * 2.0 ** graph.output_fix_point)).max()),
                         float_rel_l2=float(np.linalg.norm(quant-ref)/np.linalg.norm(ref))))
    if not rows:
        raise ValueError("no evaluation vectors")
    result = dict(input_shape=list(graph.input_dims), input_fix_point=graph.input_fix_point,
                  output_shape=list(graph.output_dims), output_fix_point=graph.output_fix_point,
                  dpu_subgraphs=graph.n_dpu, cpu_subgraphs=graph.n_cpu, frames=rows)
    message = json.dumps(result, indent=2)
    print(message)
    if args.out:
        args.out.write_text(message+"\n")
    if any(r["input_mismatches"] or r["max_lsb"] for r in rows):
        raise SystemExit("input or quantizer equivalence failed")


if __name__ == "__main__":
    main()
