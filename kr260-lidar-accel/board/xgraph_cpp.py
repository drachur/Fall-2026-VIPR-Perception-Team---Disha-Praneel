"""ctypes wrapper around board/cpp/libxgraph.so with the same interface as board/xgraph.XGraph.

Build first ON THE BOARD: make -C board/cpp
"""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

LIB = Path(__file__).resolve().parent / "cpp" / "libxgraph.so"
_lib = None


def lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(str(LIB))
        p, i = ctypes.c_void_p, ctypes.c_int
        L.xg_open.restype = p
        L.xg_open.argtypes = [ctypes.c_char_p, i]
        L.xg_last_error.restype = ctypes.c_char_p
        ip = ctypes.POINTER(ctypes.c_int)
        L.xg_info.argtypes = [p, ip, ip, ip, ip, ip]
        L.xg_run.restype = i
        L.xg_run.argtypes = [p, p, p, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64)]
        L.xg_sigmoid_lut.argtypes = [i, i, p]
        L.xg_close.argtypes = [p]
        _lib = L
    return _lib


def sigmoid_lut(fp_in: int, fp_out: int) -> np.ndarray:
    out = np.zeros(256, np.int8)
    lib().xg_sigmoid_lut(fp_in, fp_out, out.ctypes.data)
    return out


class CXGraph:
    def __init__(self, path: str, use_lut: bool = True):
        L = lib()
        self.h = L.xg_open(str(path).encode(), int(use_lut))
        if not self.h:
            raise RuntimeError(f"xg_open({path}): {L.xg_last_error().decode()}")
        ind, outd = (ctypes.c_int * 4)(), (ctypes.c_int * 4)()
        ifp, ofp, cnt = ctypes.c_int(), ctypes.c_int(), (ctypes.c_int * 4)()
        L.xg_info(self.h, ind, ctypes.byref(ifp), outd, ctypes.byref(ofp), cnt)
        self.input_name, self.output_name = "input", "output"
        self.input_dims, self.output_dims = tuple(ind), tuple(outd)
        self.input_fix_point, self.output_fix_point = ifp.value, ofp.value
        self.n_dpu, self.n_cpu, self.n_lut, self.n_dropped = cnt[0], cnt[1], cnt[2], cnt[3]
        self._out = np.empty(self.output_dims, np.int8)
        self._dpu, self._cpu = ctypes.c_int64(0), ctypes.c_int64(0)

    @property
    def dpu_ns(self):
        return self._dpu.value

    @dpu_ns.setter
    def dpu_ns(self, v):
        self._dpu.value = v

    @property
    def cpu_ns(self):
        return self._cpu.value

    @cpu_ns.setter
    def cpu_ns(self, v):
        self._cpu.value = v

    def run(self, feeds: dict) -> dict:
        x = np.ascontiguousarray(feeds[self.input_name], dtype=np.int8).reshape(self.input_dims)
        if lib().xg_run(self.h, x.ctypes.data, self._out.ctypes.data, ctypes.byref(self._dpu),
                        ctypes.byref(self._cpu)) != 0:
            raise RuntimeError(lib().xg_last_error().decode())
        return {self.output_name: self._out}

    def __del__(self):
        if getattr(self, "h", None):
            lib().xg_close(self.h)
            self.h = None
