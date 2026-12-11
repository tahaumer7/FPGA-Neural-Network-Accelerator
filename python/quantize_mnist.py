"""Quantize the trained MLP, compare FP32 vs INT8 accuracy, sweep weight
precision, and export the hardware model (models/mlp_int8.npz)."""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from nnacc.model import MLP
from nnacc.data import mnist, quantize_input
from nnacc.quantize import quantize_mlp, int_forward, save_layers

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "results")
os.makedirs(R, exist_ok=True)
model = MLP(); model.load_state_dict(torch.load(os.path.join(HERE, "../models/mlp_fp32.pt")))
model.eval()
xtr, _ = mnist(True); xte, yte = mnist(False)
rng = np.random.default_rng(0)
sel = rng.choice(len(xtr), 7000, replace=False)
xcal = xtr[sel[:2000]]                       # calibration images
xval, yval = xtr[sel[2000:]], mnist(True)[1][sel[2000:]]   # selects the percentile (never the test set)

with torch.no_grad():
    fp_logits = model(torch.tensor(xte)).numpy()
fp_pred = fp_logits.argmax(1)
fp_acc = float((fp_pred == yte).mean())
xq = quantize_input(xte)
with torch.no_grad():   # float model fed the quantized input (isolates input rounding)
    fpq_acc = float((model(torch.tensor(xq / 127.0, dtype=torch.float32)).argmax(1).numpy() == yte).mean())

res = {"fp32_acc": fp_acc, "fp32_acc_quantized_input": fpq_acc, "calibration": {}, "wbits": {}}
best = None
for pct in (100.0, 99.99, 99.9):
    layers = quantize_mlp(model, xcal, 8, pct)
    vacc = float((int_forward(layers, quantize_input(xval)).argmax(1) == yval).mean())
    pred = int_forward(layers, xq).argmax(1)
    acc = float((pred == yte).mean())
    res["calibration"][str(pct)] = {"val_acc": vacc, "test_acc": acc, "agree_fp32": float((pred == fp_pred).mean())}
    print(f"INT8 calib pct={pct}: val {vacc*100:.2f}%  test {acc*100:.2f}%  agreement with FP32 {(pred==fp_pred).mean()*100:.2f}%")
    if best is None or vacc > best[0]:
        best = (vacc, pct, layers, acc)
pct = best[1]
res["chosen_percentile"] = pct
for wb in (8, 6, 5, 4, 3, 2):
    layers = quantize_mlp(model, xcal, wb, pct)
    acc = float((int_forward(layers, xq).argmax(1) == yte).mean())
    res["wbits"][wb] = acc
    print(f"weights {wb}-bit (8-bit activations): {acc*100:.2f}%")
layers = best[2]
res["layers"] = [{"shape": list(L["Wt"].shape), "M": L["M"], "S": L["S"], "relu": L["relu"],
                  "raw32": L["raw32"], "s_w": L["s_w"], "s_out": L["s_out"]} for L in layers]
# effective requant scale error introduced by the 16-bit M
for L, d in zip(layers, res["layers"]):
    if not L["raw32"]:
        real = L["s_in"] * L["s_w"] / L["s_out"]
        d["requant_rel_err"] = abs(L["M"] * 2.0 ** -L["S"] - real) / real
save_layers(os.path.join(HERE, "../models/mlp_int8.npz"), layers)
print(f"FP32 {fp_acc*100:.2f}%  FP32+quantized input {fpq_acc*100:.2f}%  INT8 {best[3]*100:.2f}% (pct {pct})")
res["int8_acc"] = best[3]
json.dump(res, open(os.path.join(R, "quant_accuracy.json"), "w"), indent=1)
