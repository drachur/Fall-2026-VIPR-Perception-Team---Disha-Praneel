"""Minimal XIR graph runner for compiled xmodels with several DPU subgraphs (VART 2.5 python).

DPU subgraphs run through vart.Runner; CPU subgraphs are interpreted here. Only the CPU ops that
our compiled LiDAR models contain are implemented (fix2float, sigmoid, float2fix); any other op
type raises, so nothing is silently skipped. Tensors are passed between subgraphs by XIR tensor
name, in the DPU's NHWC int8 layout (CPU ops here are elementwise, so layout does not matter).

  g = XGraph("tf_s1.xmodel")
  outs = g.run({g.input_name: int8_nhwc})      # dict: tensor name -> numpy array
  y = outs[g.output_name]                       # int8 NHWC (fix point g.output_fix_point)

DPU output buffers are allocated once and reused: copy an output if you need it after the next run().
fix2float -> sigmoid -> float2fix CPU subgraphs are replaced by an exact 256-entry int8 table
(sigmoid_lut, same numpy math); XGraph(path, use_lut=False) runs them op by op instead.
"""
from __future__ import annotations

import time

import numpy as np


def _f2f(x: np.ndarray, fix_point: int) -> np.ndarray:
    """XIR float2fix, DPU_ROUND (half toward +inf), int8 saturation."""
    return np.clip(np.floor(x.astype(np.float64) * 2.0 ** fix_point + 0.5), -128, 127).astype(np.int8)


def _fix2float(q: np.ndarray, fix_point: int) -> np.ndarray:
    return q.astype(np.float32) * np.float32(2.0 ** -fix_point)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x.astype(np.float32)))).astype(np.float32)


def sigmoid_lut(fp_in: int, fp_out: int) -> np.ndarray:
    """fix2float -> sigmoid -> float2fix as a 256-entry table indexed by the int8 bit pattern
    (q.view(np.uint8)). Built with the same numpy functions as the op-by-op path."""
    q = np.arange(256, dtype=np.uint16).astype(np.uint8).view(np.int8)
    return _f2f(_sigmoid(_fix2float(q, fp_in)), fp_out)


class XGraph:
    def __init__(self, path: str, use_lut: bool = True):
        import vart
        import xir
        self.graph = xir.Graph.deserialize(path)
        self.steps = []
        produced = set()
        for s in self.graph.get_root_subgraph().toposort_child_subgraph():
            dev = s.get_attr("device").upper() if s.has_attr("device") else "?"
            if dev == "USER":
                continue
            if dev == "DPU":
                r = vart.Runner.create_runner(s, "run")
                ins = [(t.name, tuple(t.dims), t.get_attr("fix_point")) for t in r.get_input_tensors()]
                outs = [(t.name, tuple(t.dims), t.get_attr("fix_point")) for t in r.get_output_tensors()]
                bufs = [np.empty(d, np.int8) for _, d, _ in outs]          # reused every run
                self.steps.append(("DPU", s.get_name(), r, ins, outs, bufs))
                produced |= {o[0] for o in outs}
            elif dev == "CPU":
                ops = []
                for op in s.toposort():
                    t = op.get_type()
                    if t not in ("fix2float", "float2fix", "sigmoid"):
                        raise NotImplementedError(f"CPU op {t} in {s.get_name()}")
                    if t in ("fix2float", "float2fix"):
                        mode = op.get_attr("round_mode") if op.has_attr("round_mode") else "DPU_ROUND"
                        if t == "float2fix" and mode != "DPU_ROUND":
                            raise NotImplementedError(f"float2fix round_mode {mode}")
                        if op.get_attr("bit_width") != 8 or not op.get_attr("if_signed"):
                            raise NotImplementedError("only signed 8-bit fix supported")
                    src = [i.get_output_tensor().name for i in op.get_input_ops().get("input", [])]
                    fp = op.get_attr("fix_point") if op.has_attr("fix_point") else None
                    ops.append((t, src, op.get_output_tensor().name, fp))
                    produced.add(op.get_output_tensor().name)
                types = [o[0] for o in ops]
                if (use_lut and types == ["fix2float", "sigmoid", "float2fix"]
                        and ops[1][1][0] == ops[0][2] and ops[2][1][0] == ops[1][2]):
                    lut = sigmoid_lut(ops[0][3], ops[2][3])
                    self.steps.append(("LUT", s.get_name(), ops[0][1][0], ops[2][2], lut))
                else:
                    self.steps.append(("CPU", s.get_name(), ops))
            else:
                raise NotImplementedError(f"subgraph device {dev}")
        dpu_steps = [st for st in self.steps if st[0] == "DPU"]
        self.n_lut = sum(st[0] == "LUT" for st in self.steps)
        ext = list({i[0]: i for st in dpu_steps for i in st[3] if i[0] not in produced}.values())
        # (one external tensor may feed several DPU subgraphs, e.g. a residual shortcut around an SE gate)
        if len(ext) != 1:
            raise NotImplementedError(f"expected one external input, got {[e[0] for e in ext]}")
        self.input_name, self.input_dims, self.input_fix_point = ext[0]
        last = dpu_steps[-1][4]
        if len(last) != 1:
            raise NotImplementedError("last DPU subgraph must have one output")
        self.output_name, self.output_dims, self.output_fix_point = last[0]
        self.n_dpu = len(dpu_steps)
        self.n_cpu = len(self.steps) - self.n_dpu
        # Dead-step elimination: a trailing fix2float that converts the final DPU output to float is
        # never used (callers take the int8 output_name), so CPU steps feeding nothing are dropped.
        needed, kept = {self.output_name}, []
        for st in reversed(self.steps):
            if st[0] == "DPU":
                kept.append(st)
                needed |= {i[0] for i in st[3]}
            elif st[0] == "LUT":
                if st[3] in needed:
                    kept.append(st)
                    needed.add(st[2])
            else:
                if any(op[2] in needed for op in st[2]):
                    kept.append(st)
                    needed |= {s for op in st[2] for s in op[1]}
        self.n_dropped = len(self.steps) - len(kept)
        self.steps = kept[::-1]
        self.dpu_ns = self.cpu_ns = 0

    def run(self, feeds: dict) -> dict:
        t = dict(feeds)
        for st in self.steps:
            t0 = time.perf_counter_ns()
            if st[0] == "DPU":
                _, _, r, ins, outs, outb = st
                inb = [np.ascontiguousarray(t[n], dtype=np.int8).reshape(d) for n, d, _ in ins]
                r.wait(r.execute_async(inb, outb))
                for (n, _, _), b in zip(outs, outb):
                    t[n] = b
                self.dpu_ns += time.perf_counter_ns() - t0
            elif st[0] == "LUT":
                _, _, src, dst, lut = st
                t[dst] = lut[t[src].view(np.uint8)]
                self.cpu_ns += time.perf_counter_ns() - t0
            else:
                for typ, src, dst, fp in st[2]:
                    x = t[src[0]]
                    if typ == "fix2float":
                        t[dst] = _fix2float(x, fp)
                    elif typ == "sigmoid":
                        t[dst] = _sigmoid(x)
                    else:
                        t[dst] = _f2f(x, fp)
                self.cpu_ns += time.perf_counter_ns() - t0
        return t
