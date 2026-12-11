"""Bit-accurate integer arithmetic of the accelerator.

Every function here mirrors one RTL block exactly; the regression tests
compare the RTL against these functions bit for bit.

Requantization (rtl/requant.v), per output element:

    s   = acc + bias                       (33-bit signed, cannot overflow)
    p   = s * M                            (M: 16-bit unsigned multiplier)
    r   = (p + 2**(S-1)) >> S   if S > 0   (arithmetic shift: round half up)
          p                     if S == 0
    y   = clamp(r, -128, 127)              (saturation)
    y   = max(y, 0)             if ReLU enabled

RAW32 mode skips the multiplier and writes clamp(acc + bias) to int32.
"""
import numpy as np

INT8_MIN, INT8_MAX = -128, 127
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1
M_BITS = 16          # requant multiplier width (unsigned)
S_MAX = 47           # largest supported right shift (6-bit field)


def wrap(x, bits):
    """Two's-complement wrap-around of integer array x to `bits` bits."""
    x = np.asarray(x, dtype=np.int64)
    m = 1 << bits
    return ((x + (m >> 1)) % m) - (m >> 1)


def quantize_multiplier(real):
    """Approximate a positive real scale as M * 2**-S with M a 16-bit
    unsigned integer in [2**15, 2**16) (maximum precision)."""
    if not (real > 0):
        raise ValueError("scale must be positive")
    s = 0
    while real * (1 << s) < (1 << (M_BITS - 1)) and s < S_MAX:
        s += 1
    while real * (1 << s) >= (1 << M_BITS) and s > 0:
        s -= 1
    m = int(round(real * (1 << s)))
    if m >= (1 << M_BITS):          # rounding pushed it over: renormalise
        m >>= 1
        s -= 1
    return m, s


def requant(acc, bias, M, S, relu=False, raw32=False):
    """Requantize int32 accumulators (any shape, bias broadcast on the last
    axis). Returns int8 values (or int32 in raw32 mode) as int64 arrays."""
    acc = np.asarray(acc, dtype=np.int64)
    s = acc + np.asarray(bias, dtype=np.int64)          # exact, 33 bits
    if raw32:
        return np.clip(s, INT32_MIN, INT32_MAX)
    p = s * int(M)                                       # exact, < 2**49
    if S > 0:
        r = (p + (1 << (S - 1))) >> S                    # numpy >> is arithmetic
    else:
        r = p
    y = np.clip(r, INT8_MIN, INT8_MAX)
    if relu:
        y = np.maximum(y, 0)
    return y


def gemm_acc(A, Wt, acc_bits=32):
    """Raw accumulators of the systolic array: acc[m, n] = sum_k A[m,k]*Wt[n,k],
    wrapped to `acc_bits` like the RTL accumulator registers. The wrap is
    applied once at the end, which equals per-step wrapping because
    two's-complement addition is associative modulo 2**acc_bits."""
    A = np.asarray(A, dtype=np.int64)
    Wt = np.asarray(Wt, dtype=np.int64)
    return wrap(A @ Wt.T, acc_bits)


def gemm_overflowed(A, Wt, acc_bits=32):
    """True if any running partial sum leaves the accumulator range, which is
    what the RTL's sticky overflow flag reports (checked step by step in k)."""
    A = np.asarray(A, dtype=np.int64)
    Wt = np.asarray(Wt, dtype=np.int64)
    lo, hi = -(1 << (acc_bits - 1)), (1 << (acc_bits - 1)) - 1
    part = np.cumsum(A[:, None, :] * Wt[None, :, :], axis=2)
    return bool(((part < lo) | (part > hi)).any())


def layer_ref(A, Wt, bias, M, S, relu=False, raw32=False, acc_bits=32):
    """One accelerator job: OUT = requant(A @ Wt.T + bias)."""
    return requant(gemm_acc(A, Wt, acc_bits), bias, M, S, relu, raw32)
