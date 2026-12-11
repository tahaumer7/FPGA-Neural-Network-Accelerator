"""Accelerator jobs: memory layout, expected results and the cycle model."""
from dataclasses import dataclass, field
import numpy as np
from .fixedpoint import layer_ref, gemm_overflowed
from . import regs


@dataclass
class Job:
    A: np.ndarray            # [M, K] int8 values
    Wt: np.ndarray           # [N, K]
    bias: np.ndarray         # [N] int32
    M_q: int = 1             # requant multiplier
    S_q: int = 0             # requant shift
    relu: bool = False
    raw32: bool = False
    bias_en: bool = True
    reuse_a: bool = True
    irq_en: bool = False
    # addresses / strides (filled in by Memory.place_job)
    a_addr: int = 0
    w_addr: int = 0
    b_addr: int = 0
    o_addr: int = 0
    a_stride: int = 0
    w_stride: int = 0
    o_stride: int = 0
    expect_err: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def dims(self):
        return self.A.shape[0], self.Wt.shape[0], self.A.shape[1]

    @property
    def esize(self):
        return 4 if self.raw32 else 1

    def ctrl(self):
        return ((regs.RELU if self.relu else 0) | (regs.RAW32 if self.raw32 else 0) |
                (regs.BIAS_EN if self.bias_en else 0) | (regs.REUSE_A if self.reuse_a else 0) |
                (regs.IRQ_EN if self.irq_en else 0))

    def words(self):
        M, N, K = self.dims
        M, K = self.extra.get("M", M), self.extra.get("K", K)   # deliberate bad configs
        return [self.a_addr, self.w_addr, self.b_addr, self.o_addr, M, N, K,
                self.a_stride, self.w_stride, self.o_stride,
                (self.S_q << 16) | self.M_q, self.ctrl()]

    def expected(self, acc_bits=32):
        b = self.bias if self.bias_en else np.zeros(self.Wt.shape[0], np.int64)
        return layer_ref(self.A, self.Wt, b, self.M_q, self.S_q, self.relu, self.raw32, acc_bits)

    def overflow(self, acc_bits=32):
        return gemm_overflowed(self.A, self.Wt, acc_bits)


class Memory:
    """Byte-addressed memory image with a simple bump allocator."""
    def __init__(self, size, busb, rng=None, fill_random=True):
        self.busb = busb
        self.size = size
        self.mem = (rng.integers(0, 256, size, dtype=np.uint8) if (fill_random and rng is not None)
                    else np.zeros(size, np.uint8))
        self.ptr = 0
        self.rng = rng

    def alloc(self, nbytes, align):
        align = max(align, 1)
        self.ptr = (self.ptr + align - 1) // align * align
        a = self.ptr
        self.ptr += nbytes
        if self.ptr > self.size:
            raise MemoryError("memory image full")
        return a

    def write(self, addr, data_bytes):
        self.mem[addr:addr + len(data_bytes)] = np.frombuffer(bytes(data_bytes), np.uint8)

    def write_matrix(self, addr, mat, stride, dtype):
        b = np.ascontiguousarray(mat.astype(dtype)).view(np.uint8).reshape(mat.shape[0], -1)
        for r in range(mat.shape[0]):
            self.mem[addr + r * stride: addr + r * stride + b.shape[1]] = b[r]

    def read_matrix(self, addr, rows, cols, stride, dtype):
        es = np.dtype(dtype).itemsize
        out = np.empty((rows, cols), dtype)
        for r in range(rows):
            out[r] = self.mem[addr + r * stride: addr + r * stride + cols * es].view(dtype)
        return out

    def place_job(self, job, pad=0):
        """Allocate A, Wt, bias and OUT for `job` (strides = row size + pad)."""
        M, N, K = job.dims
        B = self.busb
        pad_al = lambda: (int(self.rng.integers(0, 3)) * B) if (pad and self.rng is not None) else 0
        job.a_stride = K + pad_al()
        job.w_stride = K + pad_al()
        job.o_stride = N * job.esize + ((int(self.rng.integers(0, 3)) * 4) if (pad and self.rng is not None) else 0)
        job.a_addr = self.alloc(M * job.a_stride, B)
        job.w_addr = self.alloc(N * job.w_stride, B)
        job.b_addr = self.alloc(4 * N, 4 if self.rng is None else 4 * int(self.rng.integers(1, 3)))
        job.o_addr = self.alloc(M * job.o_stride, 4)
        self.write_matrix(job.a_addr, job.A, job.a_stride, np.int8)
        self.write_matrix(job.w_addr, job.Wt, job.w_stride, np.int8)
        self.write(job.b_addr, job.bias.astype(np.int32).tobytes())

    def expected_after(self, jobs, acc_bits=32):
        """Memory image expected after running `jobs` in order."""
        exp = Memory(self.size, self.busb)
        exp.mem = self.mem.copy()
        for j in jobs:
            if j.expect_err:
                continue
            M, N, K = j.dims
            # inputs could be outputs of an earlier job (layer chaining)
            A = exp.read_matrix(j.a_addr, M, K, j.a_stride, np.int8).astype(np.int64)
            j.A = A
            out = j.expected(acc_bits)
            exp.write_matrix(j.o_addr, out, j.o_stride, np.int32 if j.raw32 else np.int8)
        return exp

    def to_hex(self, path):
        B = self.busb
        words = self.mem.reshape(-1, B)[:, ::-1]           # little-endian lanes
        with open(path, "w") as f:
            f.write("\n".join(w.tobytes().hex() for w in words))
            f.write("\n")

    @staticmethod
    def from_hex(path, size, busb):
        m = Memory(size, busb)
        lines = [l.strip() for l in open(path) if l.strip() and not l.startswith("//")]
        data = bytes.fromhex("".join(l for l in lines))
        arr = np.frombuffer(data, np.uint8).reshape(-1, busb)[:, ::-1].reshape(-1)
        m.mem = arr.copy()
        return m


def cycle_model(job, P, B, flush=None):
    """Predicted busy cycles of one job (no memory stalls, read latency 1).
    Returns a dict with the same breakdown as the hardware counters."""
    M, N, K = job.dims
    kb = K // B
    load = comp = drain = 0
    tiles = 0
    rd = 0
    FLS = 10 if flush is None else flush   # 7 requant stages + result FIFO + final write + idle check
    for m0 in range(0, M, P):
        ra = min(P, M - m0)
        for t, n0 in enumerate(range(0, N, P)):
            cw = min(P, N - n0)
            if t == 0 or not job.reuse_a:
                load += ra * kb + 2; rd += ra * kb
            if job.bias_en:
                load += cw + 2; rd += cw
            load += cw * kb + 2; rd += cw * kb
            comp += 1 + K + 2 * P + 1
            drain += ra * cw + FLS + 1
            tiles += 1
    # +1: the configuration check cycle
    return dict(total=1 + load + comp + drain, load=load, compute=comp, drain=drain,
                rd_beats=rd, tiles=tiles)
