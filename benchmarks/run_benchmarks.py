#!/usr/bin/env python3
"""Cycle-accurate benchmark sweep of the accelerator (RTL simulation,
Verilator). Every run is also checked against the reference model, so each
number below comes from a run whose output was correct.

Experiments
  scaling   : array size P = 1..16 on square GEMMs and on the MNIST layers
  bandwidth : bus width 4/8/16 bytes x P, with and without A-tile reuse
  latency   : memory read latency 1 vs 8 cycles (outstanding requests)
Output: results/data/bench_*.csv
"""
import argparse, csv, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "verification"))
import sim  # noqa: E402
from nnacc.job import Job, Memory, cycle_model  # noqa: E402
from nnacc.quantize import load_layers           # noqa: E402

OUT = os.path.join(sim.ROOT, "results", "data")
MEM = 1 << 21


def workloads(layers):
    w = []
    for n in (8, 16, 32, 64, 128, 256):
        w.append((f"gemm{n}", n, n, n, None))
    for batch in (1, 32):
        for i, L in enumerate(layers):
            N, K = L["Wt"].shape
            w.append((f"mnist_L{i+1}_b{batch}", batch, N, K, L))
    return w


def make_job(rng, M, N, K, L, reuse=True):
    if L is None:
        Wt, bias, mq, sq, relu, raw = rng.integers(-128, 128, (N, K)), rng.integers(-5000, 5000, N), 40000, 24, True, False
    else:
        Wt, bias, mq, sq, relu, raw = L["Wt"], L["bias"], L["M"], L["S"], L["relu"], L["raw32"]
    A = rng.integers(0, 128, (M, K)) if L is not None else rng.integers(-128, 128, (M, K))
    return Job(A=A, Wt=Wt, bias=bias, M_q=mq, S_q=sq, relu=relu, raw32=raw, bias_en=True, reuse_a=reuse)


def run_one(P, B, wl, reuse=True, lat=1, seed=0):
    name, M, N, K, L = wl
    rng = np.random.default_rng(seed)
    mem = Memory(MEM, B, rng, fill_random=False)
    j = make_job(rng, M, N, K, L, reuse)
    mem.place_job(j)
    exe = sim.build(P=P, B=B, KMAX=1024, MAXLAT=lat, MEM=MEM, sim="verilator")
    out, perf = sim.run(exe, mem, [j], sim="verilator")
    errs = sim.check(mem, out, [j], perf, P, B, stalls=lat > 1)
    if errs:
        raise RuntimeError(f"{name} P={P} B={B}: " + "; ".join(errs))
    p = perf[0]
    macs = M * N * K
    model = cycle_model(j, P, B)
    return dict(workload=name, M=M, N=N, K=K, P=P, BUSB=B, reuse_a=int(reuse), read_latency=lat,
                macs=macs, cycles=p["total"], load_cycles=p["load"], compute_cycles=p["compute"],
                drain_cycles=p["drain"], rd_bytes=p["rd_beats"] * B, wr_beats=p["wr_beats"],
                tiles=p["tiles"], macs_per_cycle=round(macs / p["total"], 4),
                pe_utilization=round(macs / p["total"] / (P * P), 4),
                model_cycles=model["total"] if lat == 1 else None)


def write(name, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote results/data/{name} ({len(rows)} runs)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small subset (CI)")
    a = ap.parse_args()
    layers = load_layers(os.path.join(sim.ROOT, "models", "mlp_int8.npz"))
    W = workloads(layers)
    Ps = (1, 2, 4, 8, 16)
    if a.quick:
        W = [w for w in W if w[0] in ("gemm16", "gemm32", "mnist_L2_b1")]
        Ps = (1, 4)
    t0 = time.time()
    rows = [run_one(P, 4, wl) for P in Ps for wl in W]
    write("bench_scaling.csv", rows)
    if not a.quick:
        bw = [wl for wl in W if wl[0] in ("gemm64", "gemm256", "mnist_L1_b1", "mnist_L1_b32")]
        rows = [run_one(P, B, wl, reuse) for P in Ps for B in (4, 8, 16) for wl in bw for reuse in (True, False)]
        write("bench_bandwidth.csv", rows)
        rows = [run_one(P, 4, wl, True, lat) for P in (2, 8) for wl in bw for lat in (1, 8)]
        write("bench_latency.csv", rows)
    print(f"done in {time.time()-t0:.0f} s")
