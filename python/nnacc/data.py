"""MNIST loading. Pixels are kept in [0, 1] (no mean/std normalisation) so
that the INT8 input encoding is simply round(127 * pixel)."""
import os
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data")


def mnist(train):
    import torchvision
    ds = torchvision.datasets.MNIST(ROOT, train=train, download=True)
    x = ds.data.numpy().astype(np.float32) / 255.0
    y = ds.targets.numpy().astype(np.int64)
    return x.reshape(len(x), -1), y


def quantize_input(x):
    """[0,1] float pixels -> int8 codes 0..127 (scale 1/127)."""
    return np.clip(np.round(np.asarray(x) * 127.0), 0, 127).astype(np.int64)


VECTORS = os.path.join(os.path.dirname(__file__), "..", "..", "models", "mnist_test_int8.npz")


def mnist_test_int8():
    """The 10,000 MNIST test images already encoded as int8 (0..127) plus
    labels, stored in the repository so that hardware tests need neither
    PyTorch nor a dataset download. Identical to quantize_input(mnist(False))."""
    z = np.load(VECTORS)
    return z["x"].astype(np.int64), z["y"].astype(np.int64)
