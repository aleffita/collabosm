"""Experimental L4 H32 projection backend for the Colab torch image."""

import ctypes as c
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from .compiler import checked, compile_kernel
from .exact import align_q8, decode, matrix_bound, quantize

ROOT = Path(__file__).parent
P, Int, ref = c.c_void_p, c.c_int, c.byref


class Device:
    def __init__(self, matrix=False):
        torch.cuda.init()
        if torch.cuda.get_device_capability() != (8, 9):
            raise RuntimeError("SM89 required")
        self.owner = torch.cuda.current_stream()
        self.stream = P(torch.cuda.current_stream().cuda_stream)
        nv = c.CDLL("/usr/local/cuda/lib64/libnvrtc.so")
        self.driver = c.CDLL("libcuda.so.1")
        src = (ROOT / "hot.cu").read_text().encode()
        if matrix:
            src += (ROOT / "matrix.cu").read_text().encode()
        self.cubin = compile_kernel(nv, src, "sm_89")
        mod = P()
        checked(self.driver, "cuModuleLoadData", ref(mod), c.cast(self.cubin, P))
        self.handles = {}
        for name in ("prepare", "single", "pair", "prepare_offset", "centered", "embed", "embedded") + (
            ("project", "project_embedded", "swiglu") if matrix else ()
        ):
            fn = P()
            checked(self.driver, "cuModuleGetFunction", ref(fn), mod, name.encode())
            self.handles[name] = fn
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "hot.cubin"
            path.write_bytes(self.cubin.raw)
            sass = subprocess.check_output(
                ["/usr/local/cuda/bin/cuobjdump", "--dump-sass", str(path)], text=True
            )
        counts = {f.splitlines()[0].strip(): f.count("IDP.4A") for f in sass.split("Function :")[1:]}
        import re

        ops = sorted(set(re.findall(r"(?m)^\s*/\*[0-9a-f]+\*/\s+(?:@!?\S+\s+)?([A-Z][A-Z0-9_.]*)", sass)))
        if not ops or any(
            re.match(r"^(?:[FDH](?:ADD|MUL|F?MA|SET|MNMX|2|MMA)|MUFU|RRO|I2F|F2|FSEL|FSWZ)", op) for op in ops
        ):
            raise ValueError("unexpected FP instructions")
        self.info = {
            "opcodes": ops,
            "source": hashlib.sha256(src).hexdigest(),
            "cubin": hashlib.sha256(self.cubin.raw).hexdigest(),
            "static_dp4a": counts,
        }

    def launcher(self, name, inputs, rows, grid, batch, *extra, threads=128):
        args = [
            *[P(t.data_ptr()) for t in inputs],
            *([Int(rows)] if rows is not None else []),
            *(Int(v) for v in extra),
        ]
        params = (P * len(args))(*(c.addressof(a) for a in args))

        def launch():
            if torch.cuda.current_stream() != self.owner:
                raise RuntimeError("stream changed; wait on the owning stream before reuse")
            if args and inputs:
                checked(
                    self.driver,
                    "cuLaunchKernel",
                    self.handles[name],
                    grid,
                    batch,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    self.stream,
                    params,
                    None,
                )

        return launch


class Projection:
    """A resident gate, up or down projection. Returns integer numerators and row units.

    Cold preparation reads an unmodified contiguous GGUF expert matrix, including
    packed half scales. Each call takes Q8 codes and one half scale word per 32.
    The resident object and its CUDA tensors belong to exactly one caller stream.
    """

    def __init__(self, device, payload, kind, width, *, embedded=True, pack=quantize):
        if width not in (512, 2048) or len(payload) != 4096 * {23: 136, 12: 144, 13: 176}[kind]:
            raise ValueError("wrong v5 matrix extent")
        self.device = device
        self.embedded = embedded
        self.width = width
        self.identity = (hashlib.sha256(payload).hexdigest(), kind, width, embedded)
        signed, peak = pack(decode(payload, kind), 3)
        self.height = signed.size // width
        self.cycles = width // 32
        rows = self.height * self.cycles
        levels = signed.reshape(self.height, self.cycles, 32).transpose(1, 0, 2).copy()
        w = torch.as_tensor(levels, device="cuda")
        offsets = torch.empty((rows + 1) // 2, device="cuda", dtype=torch.uint8)
        self.cached = torch.empty((8, rows), device="cuda", dtype=torch.int32)
        device.launcher("prepare_offset", [w, self.cached, offsets], rows, (rows + 3) // 4, 1)()
        if embedded:
            device.launcher("embed", [self.cached, offsets], rows, (rows + 127) // 128, 1)()
        self.offsets = None if embedded else offsets
        self.gains = torch.as_tensor(peak.reshape(self.height, -1).T.copy(), device="cuda")
        self.peak = peak
        self.ready = torch.cuda.Event()
        self.ready.record(device.owner)

    def __call__(self, x, scale_words):
        if x.dtype != np.int8 or x.ndim != 2 or not 1 <= len(x) <= 32 or x.shape[1] != self.width:
            raise ValueError("expected C1..C32 int8 activations")
        if scale_words.dtype != np.uint16 or scale_words.shape != (len(x), self.cycles):
            raise ValueError("invalid half activation scales")
        aligned, unit = align_q8(scale_words)
        matrix_bound(self.peak, aligned, self.width)
        scales = torch.as_tensor(np.ascontiguousarray(aligned), device="cuda")
        acts = torch.as_tensor(np.ascontiguousarray(x), device="cuda")
        return self._apply(acts, scales), unit, 320 * 13 * 2**48

    def _apply(self, acts, scales):
        out = torch.empty((len(acts), self.height), device="cuda", dtype=torch.int64)
        tag_inputs = [] if self.embedded else [self.offsets]
        inputs = [self.cached, *tag_inputs, self.gains, acts, scales, out]
        name = "project_embedded" if self.embedded else "project"
        self.device.launcher(name, inputs, self.height, (self.height + 127) // 128, len(acts), self.cycles)()
        return out


class Expert:
    """One actual Mix33G v5 expert, with Q8 inputs at batch unit 2^-shift.

    The result is an unweighted expert projection, before top-k combination.
    The SwiGLU approximation and power-of-two scale are part of this contract.
    """

    def __init__(self, device, payload, gu, down, *, pack=quantize):
        gu_bytes = {23: 136, 12: 144}[gu] * 4096
        self.device = device
        self.gate = Projection(device, payload[:gu_bytes], gu, 2048, pack=pack)
        self.up = Projection(device, payload[gu_bytes : 2 * gu_bytes], gu, 2048, pack=pack)
        self.down = Projection(device, payload[2 * gu_bytes :], down, 512, pack=pack)

    def __call__(self, x, shift=7):
        if type(shift) is not int or not 0 <= shift <= 30:
            raise ValueError("shift outside Q16 domain")
        if x.dtype != np.int8 or x.ndim != 2 or not 1 <= len(x) <= 32 or x.shape[1] != 2048:
            raise ValueError("expected C1..C32 int8 expert inputs")
        gates = np.ones((len(x), 64), dtype=np.int64)
        hidden = np.ones((len(x), 16), dtype=np.int64)
        matrix_bound(self.gate.peak, gates, 2048)
        matrix_bound(self.up.peak, gates, 2048)
        matrix_bound(self.down.peak, hidden, 512)
        a = torch.as_tensor(np.ascontiguousarray(x), device="cuda")
        shared = torch.as_tensor(gates, device="cuda")
        g = self.gate._apply(a, shared)
        u = self.up._apply(a, shared)
        q = torch.empty((len(x), 512), device="cuda", dtype=torch.int8)
        units = torch.empty(len(x), device="cuda", dtype=torch.int64)
        reject = torch.zeros(1, device="cuda", dtype=torch.int32)
        self.device.launcher("swiglu", [g, u, q, units, reject], None, len(x), 1, shift, threads=512)()
        result = self.down._apply(q, torch.as_tensor(hidden, device="cuda"))
        if reject.item():
            raise OverflowError("SwiGLU Q16 out of range")
        return result, units, 320 * 13 * 2**48
