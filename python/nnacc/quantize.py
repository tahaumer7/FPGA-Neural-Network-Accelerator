"""Post-training INT8 quantization of the MLP into the accelerator format.

Scheme (symmetric, zero-point 0 everywhere, per-tensor scales):
  input   x_q = round(127 x),               scale s_0 = 1/127
  weights W_q = round(W / s_w),             s_w = max|W| / (2**(b-1)-1)
  bias    b_q = round(b / (s_in * s_w))     int32
  hidden  out scale s_out = calib / 127,    calib = max (or percentile) of
          the float post-ReLU activation on calibration images
  requant multiplier  s_in*s_w/s_out ~= M * 2**-S   (M 16-bit)
  last layer: RAW32 (int32 logits, argmax taken on the host)
"""
import numpy as np
from .fixedpoint import quantize_multiplier, layer_ref
from .data import quantize_input


def quantize_mlp(model, xcal, wbits=8, pct=100.0):
    import torch
    fcs = list(model.fcs)
    with torch.no_grad():
        acts = [a.numpy() for a in model.activations(torch.tensor(xcal))]
    qmax = (1 << (wbits - 1)) - 1
    s_in = 1.0 / 127.0
    layers = []
    for i, fc in enumerate(fcs):
        W = fc.weight.detach().numpy().astype(np.float64)   # [out, in] = Wt layout
        b = fc.bias.detach().numpy().astype(np.float64)
        s_w = np.abs(W).max() / qmax
        Wq = np.clip(np.round(W / s_w), -qmax, qmax).astype(np.int64)
        bq = np.round(b / (s_in * s_w)).astype(np.int64)
        last = i == len(fcs) - 1
        if last:
            M, S, s_out = 1, 0, s_in * s_w
        else:
            amax = float(np.percentile(acts[i], pct)) if pct < 100 else float(acts[i].max())
            s_out = amax / 127.0
            M, S = quantize_multiplier(s_in * s_w / s_out)
        layers.append(dict(Wt=Wq, bias=bq, M=M, S=S, relu=not last, raw32=last,
                           s_in=s_in, s_w=s_w, s_out=s_out))
        s_in = s_out
    return layers


def int_forward(layers, xq, acc_bits=32, return_all=False):
    """Bit-accurate integer inference (exactly what the RTL computes)."""
    a = np.asarray(xq, dtype=np.int64)
    outs = []
    for L in layers:
        a = layer_ref(a, L["Wt"], L["bias"], L["M"], L["S"], L["relu"], L["raw32"], acc_bits)
        outs.append(a)
    return outs if return_all else a


def save_layers(path, layers):
    d = {}
    for i, L in enumerate(layers):
        for k, v in L.items():
            d[f"l{i}_{k}"] = np.asarray(v)
    d["n_layers"] = np.asarray(len(layers))
    np.savez(path, **d)


def load_layers(path):
    z = np.load(path)
    out = []
    for i in range(int(z["n_layers"])):
        L = {}
        for k in ("Wt", "bias", "M", "S", "relu", "raw32", "s_in", "s_w", "s_out"):
            v = z[f"l{i}_{k}"]
            L[k] = v if v.ndim else v.item()
        L["M"], L["S"] = int(L["M"]), int(L["S"])
        L["relu"], L["raw32"] = bool(L["relu"]), bool(L["raw32"])
        out.append(L)
    return out
