"""Tests of the Python reference model itself, against independent
implementations written with plain Python integers / fractions."""
import os, sys
from fractions import Fraction
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nnacc.fixedpoint import quantize_multiplier, requant, gemm_acc, gemm_overflowed, wrap  # noqa: E402
from nnacc.quantize import load_layers, int_forward  # noqa: E402
from nnacc.data import mnist_test_int8               # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
rng = np.random.default_rng(1)


def requant_exact(acc, bias, M, S, relu, raw32):
    """Round-half-up of (acc+bias)*M/2^S using exact rational arithmetic."""
    s = acc + bias
    if raw32:
        return max(-(1 << 31), min((1 << 31) - 1, s))
    v = Fraction(s * M, 1 << S)
    r = int((v + Fraction(1, 2)).__floor__())
    y = max(-128, min(127, r))
    return max(y, 0) if relu else y


@pytest.mark.parametrize("seed", range(5))
def test_requant_matches_exact_rounding(seed):
    r = np.random.default_rng(seed)
    for _ in range(3000):
        acc = int(r.integers(-(1 << 31), 1 << 31)) if r.random() < 0.3 else int(r.integers(-300000, 300000))
        bias = int(r.integers(-(1 << 31), 1 << 31)) if r.random() < 0.1 else int(r.integers(-5000, 5000))
        M, S = int(r.integers(0, 1 << 16)), int(r.integers(0, 48))
        relu, raw = bool(r.integers(2)), bool(r.random() < 0.2)
        assert int(requant(acc, bias, M, S, relu, raw)) == requant_exact(acc, bias, M, S, relu, raw)


def test_quantize_multiplier_precision():
    for real in np.exp(rng.uniform(np.log(1e-6), np.log(0.99), 2000)):
        M, S = quantize_multiplier(real)
        assert (1 << 15) <= M < (1 << 16) and 0 <= S <= 47
        assert abs(M / 2 ** S - real) / real <= 2 ** -16


def test_gemm_wrap_equals_stepwise():
    for bits in (18, 20, 32):
        A = rng.integers(-128, 128, (3, 300)); W = rng.integers(-128, 128, (4, 300))
        step = np.zeros((3, 4), np.int64)
        for k in range(300):
            step = wrap(step + np.outer(A[:, k], W[:, k]), bits)
        assert (gemm_acc(A, W, bits) == step).all()


def test_overflow_detection():
    A = np.full((1, 64), -128); W = np.full((1, 64), -128)    # partial sums reach 2^20
    assert gemm_overflowed(A, W, 20) and not gemm_overflowed(A, W, 32)
    assert not gemm_overflowed(A[:, :31], W[:, :31], 20)      # 31 * 2^14 < 2^19


def test_int8_model_accuracy():
    layers = load_layers(os.path.join(ROOT, "models", "mlp_int8.npz"))
    x, y = mnist_test_int8()
    acc = (int_forward(layers, x).argmax(1) == y).mean()
    assert acc > 0.975, acc
