#!/usr/bin/env python3
"""Make the figures in results/ from the CSV/JSON data in results/data/."""
import csv, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D, R = os.path.join(ROOT, "results", "data"), os.path.join(ROOT, "results")
# categorical palette (validated for colour-vision deficiency); markers add a
# second encoding because several slots are below 3:1 contrast on white
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MK = ["o", "s", "^", "D", "v", "P"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
                     "savefig.dpi": 150, "savefig.bbox": "tight"})


def rd(name):
    with open(os.path.join(D, name)) as f:
        return list(csv.DictReader(f))


def num(r, k):
    return float(r[k])


scal = rd("bench_scaling.csv")
Ps = sorted({int(r["P"]) for r in scal})

# ---- fig 1: throughput vs GEMM size, per array size
fig, ax = plt.subplots(figsize=(6.4, 4))
for i, P in enumerate(Ps):
    rows = sorted([r for r in scal if int(r["P"]) == P and r["workload"].startswith("gemm")], key=lambda r: int(r["M"]))
    x = [int(r["M"]) for r in rows]; y = [num(r, "macs_per_cycle") for r in rows]
    ax.plot(x, y, color=C[i], marker=MK[i], markersize=6, label=f"{P}x{P}")
    ax.annotate(f"{P}x{P}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=TXT, fontsize=9)
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
ax.set_xticks([8, 16, 32, 64, 128, 256]); ax.set_xticklabels([8, 16, 32, 64, 128, 256])
ax.set_xlabel("square GEMM size n  (n x n x n, INT8)"); ax.set_ylabel("MACs per clock cycle (measured)")
ax.set_title("Throughput vs array size (32-bit memory bus, RTL simulation)", fontsize=10, color=TXT)
ax.legend(title="array", loc="upper left")
fig.savefig(os.path.join(R, "fig1_scaling.png")); plt.close(fig)

# ---- fig 2: cycle breakdown for MNIST layer 1, batch 1 vs 32
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=False)
for ax, wl, title in zip(axs, ("mnist_L1_b1", "mnist_L1_b32"), ("MNIST layer 1, batch 1", "MNIST layer 1, batch 32")):
    rows = sorted([r for r in scal if r["workload"] == wl], key=lambda r: int(r["P"]))
    x = np.arange(len(rows)); bottom = np.zeros(len(rows))
    for j, (k, lab) in enumerate((("load_cycles", "load (DMA)"), ("compute_cycles", "compute"), ("drain_cycles", "drain + write-back"))):
        v = np.array([num(r, k) for r in rows]) / 1e3
        ax.bar(x, v, bottom=bottom, color=C[j], width=0.6, label=lab, edgecolor="white", linewidth=1.5)
        bottom += v
    ax.set_xticks(x); ax.set_xticklabels([f"{r['P']}x{r['P']}" for r in rows])
    ax.set_title(title, fontsize=10, color=TXT); ax.set_ylabel("thousand cycles")
axs[0].legend(loc="upper right")
fig.suptitle("Where the cycles go (measured by the hardware performance counters)", fontsize=10, color=TXT)
fig.savefig(os.path.join(R, "fig2_cycle_breakdown.png")); plt.close(fig)

# ---- fig 3: roofline - operational intensity vs throughput
bw = rd("bench_bandwidth.csv")
fig, ax = plt.subplots(figsize=(6.4, 4.2))
for i, B in enumerate((4, 8, 16)):
    oi = np.logspace(-1.3, 2.4, 100)
    ax.plot(oi, B * oi, color=C[i], linewidth=1, linestyle="--")
for j, P in enumerate(Ps):
    rows = [r for r in bw if int(r["P"]) == P]
    ax.axhline(P * P, color=GRID, linewidth=1)
    ax.annotate(f"{P}x{P} peak", (180, P * P), xytext=(0, 3), textcoords="offset points", color=TXT2, fontsize=8, ha="right")
    for i, B in enumerate((4, 8, 16)):
        rr = [r for r in rows if int(r["BUSB"]) == B]
        ax.scatter([num(r, "macs") / num(r, "rd_bytes") for r in rr], [num(r, "macs_per_cycle") for r in rr],
                   color=C[i], marker=MK[j], s=28, edgecolor="white", linewidth=0.6, zorder=3)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.05, 250); ax.set_ylim(0.3, 400)
ax.set_xlabel("operational intensity (MACs per byte read from memory)")
ax.set_ylabel("MACs per cycle (measured)")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=C[i], marker="o", linestyle="", label=f"bus {B} B") for i, B in enumerate((4, 8, 16))]
h += [Line2D([], [], color=TXT2, marker=MK[j], linestyle="", label=f"{P}x{P}") for j, P in enumerate(Ps)]
h += [Line2D([], [], color=C[i], linestyle="--", linewidth=1, label=f"{B} B/cycle roof") for i, B in enumerate((4, 8, 16))]
ax.legend(handles=h, loc="upper left", fontsize=7.5, ncol=3)
ax.set_title("Roofline: dashed = memory-bandwidth bound, grey = compute peak", fontsize=10, color=TXT)
fig.savefig(os.path.join(R, "fig3_roofline.png")); plt.close(fig)

# ---- fig 4: bus width x array size on two workloads
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, wl in zip(axs, ("mnist_L1_b1", "gemm256")):
    for i, B in enumerate((4, 8, 16)):
        for reuse, ls in ((1, "-"), (0, ":")):
            rr = sorted([r for r in bw if r["workload"] == wl and int(r["BUSB"]) == B and int(r["reuse_a"]) == reuse], key=lambda r: int(r["P"]))
            ax.plot([int(r["P"]) for r in rr], [num(r, "macs_per_cycle") for r in rr], color=C[i], marker=MK[i],
                    linestyle=ls, markersize=5, label=f"bus {B} B" + ("" if reuse else ", no A reuse"))
    ax.set_xscale("log", base=2); ax.set_yscale("log", base=2)
    ax.set_xticks(Ps); ax.set_xticklabels([f"{p}x{p}" for p in Ps])
    ax.set_title({"mnist_L1_b1": "MNIST layer 1, batch 1 (784x128, M=1)", "gemm256": "GEMM 256x256x256"}[wl], fontsize=10, color=TXT)
    ax.set_ylabel("MACs per cycle")
axs[1].legend(fontsize=8, loc="upper left")
fig.savefig(os.path.join(R, "fig4_bus_width.png")); plt.close(fig)

# ---- fig 5: performance vs resources (P&R)
syn = {r["config"]: r for r in rd("synth.csv")}
g = {int(r["P"]): r for r in scal if r["workload"] == "gemm256"}
fig, ax = plt.subplots(figsize=(6.4, 4))
pts = []
for i, P in enumerate(Ps):
    s = syn.get(f"P{P}")
    if not s or s.get("pnr") != "ok":
        continue
    gops = 2 * num(g[P], "macs_per_cycle") * float(s["fmax_mhz_median"]) / 1e3
    luts = int(s["TRELLIS_COMB"])
    ax.scatter(luts, gops, color=C[i], marker=MK[i], s=60, zorder=3, edgecolor="white")
    ax.annotate(f"{P}x{P}: {gops:.2f} GOPS @ {float(s['fmax_mhz_median']):.0f} MHz\n{luts} LUT, {s['MULT18X18D']} DSP, {s['DP16KD']} BRAM",
                (luts, gops), xytext=(8, -4), textcoords="offset points", fontsize=8, color=TXT)
    pts.append((luts, gops))
ax.set_xlabel("ECP5 logic cells used (TRELLIS_COMB, after place & route)")
ax.set_ylabel("GOPS on GEMM-256 (estimate)")
ax.set_xlim(0, max(p[0] for p in pts) * 1.9)
ax.set_title("Throughput vs FPGA resources (measured cycles x P&R Fmax)", fontsize=10, color=TXT)
fig.savefig(os.path.join(R, "fig5_resources.png")); plt.close(fig)

# ---- fig 6: RISC-V SoC - software vs accelerator per MNIST image
soc = rd("soc.csv")
lib = [r for r in soc if r["sw_multiply"] == "libgcc"]
bm = [r for r in soc if r["sw_multiply"] == "bmul"][0]
labels = ["CPU only\n(libgcc mul)", "CPU only\n(branchless mul)"] + [f"CPU + {r['P']}x{r['P']}\nbatch 1" for r in lib] + ["CPU + 8x8\nbatch 32"]
vals = [num(lib[0], "sw_cycles_per_image"), num(bm, "sw_cycles_per_image")] + \
       [num(r, "hw_batch1_cycles_per_image") for r in lib] + [num([r for r in lib if r["P"] == "8"][0], "hw_batch32_cycles_per_image")]
cols = [C[1], C[1]] + [C[0]] * len(lib) + [C[2]]
fig, ax = plt.subplots(figsize=(8.4, 3.8))
x = np.arange(len(vals))
ax.bar(x, vals, color=cols, width=0.6)
for xi, v in zip(x, vals):
    ax.annotate(f"{v/1e3:,.0f}k" if v >= 1e4 else f"{v:,.0f}", (xi, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=TXT)
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("clock cycles per image (log)")
ax.set_title("MNIST MLP on the RV32I SoC (Verilator, cycle-accurate; all outputs bit-exact)", fontsize=10, color=TXT)
fig.savefig(os.path.join(R, "fig6_soc_mnist.png")); plt.close(fig)

# ---- fig 7: SW vs HW GEMM crossover on the SoC
gm = rd("soc_gemm.csv")
fig, ax = plt.subplots(figsize=(6.4, 3.8))
k = 0
for P in (1, 8):
    for sw, ls in (("libgcc", "-"), ("bmul", "--")):
        rr = sorted([r for r in gm if int(r["P"]) == P and r["sw_multiply"] == sw], key=lambda r: int(r["n"]))
        ax.plot([int(r["n"]) for r in rr], [num(r, "speedup") for r in rr], color=C[0 if P == 1 else 1], marker=MK[0 if P == 1 else 1],
                linestyle=ls, label=f"{P}x{P} vs software ({'libgcc' if sw == 'libgcc' else 'branchless'} multiply)")
ax.axhline(1, color=TXT2, linewidth=1)
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xticks([4, 8, 16, 32, 64]); ax.set_xticklabels([4, 8, 16, 32, 64])
ax.set_xlabel("GEMM size n (n x n x n)"); ax.set_ylabel("speed-up seen by the CPU")
ax.legend(fontsize=8, loc="upper left")
ax.set_title("Offload speed-up vs problem size (driver overhead included)", fontsize=10, color=TXT)
fig.savefig(os.path.join(R, "fig7_offload_crossover.png")); plt.close(fig)

# ---- fig 8: quantization - accuracy vs weight bits
q = json.load(open(os.path.join(R, "quant_accuracy.json")))
wb = sorted(q["wbits"].items(), key=lambda t: -int(t[0]))
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot([int(b) for b, _ in wb], [100 * a for _, a in wb], color=C[0], marker="o")
ax.axhline(100 * q["fp32_acc"], color=TXT2, linestyle="--", linewidth=1)
ax.annotate(f"FP32 {100*q['fp32_acc']:.2f}%", (8, 100 * q["fp32_acc"]), xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=8, color=TXT2)
for b, a in wb:
    ax.annotate(f"{100*a:.2f}", (int(b), 100 * a), xytext=(0, -13), textcoords="offset points", ha="center", fontsize=8, color=TXT)
ax.set_xlabel("weight precision (bits; activations stay 8-bit)"); ax.set_ylabel("MNIST test accuracy (%)")
ax.set_ylim(0, 100); ax.invert_xaxis()
ax.set_title("Post-training quantization of the 784-128-64-10 MLP", fontsize=10, color=TXT)
fig.savefig(os.path.join(R, "fig8_quantization.png")); plt.close(fig)
print("figures written to results/")
