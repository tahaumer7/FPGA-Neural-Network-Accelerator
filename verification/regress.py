"""Randomised system-level regression: many random GEMM jobs per run, on
several array sizes / bus widths, with and without memory back-pressure.
Every byte of memory after the run is compared with the reference model,
plus status flags (DONE/ERR/OVF) and - in stall-free runs - every
performance counter against the analytic cycle model.

usage: python3 verification/regress.py [--runs N] [--jobs J] [--sim icarus|verilator]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import sim, gen  # noqa: E402

# (P, BUSB, KMAX, ACC_W, STALL_PCT, MAXLAT)
CONFIGS = [
    (1, 4, 1024, 32, 0, 1), (2, 4, 1024, 32, 0, 1), (4, 4, 1024, 32, 0, 1), (8, 4, 1024, 32, 0, 1),
    (4, 8, 1024, 32, 0, 1), (4, 16, 1024, 32, 0, 1), (8, 16, 1024, 32, 0, 1), (16, 4, 256, 32, 0, 1),
    (4, 4, 1024, 18, 0, 1), (2, 4, 256, 20, 20, 3),     # narrow accumulators: overflow + wrap
    (4, 4, 1024, 32, 30, 4), (8, 16, 1024, 32, 30, 4), (2, 8, 256, 32, 50, 6), (1, 16, 256, 32, 30, 3),
    (8, 4, 1024, 32, 70, 4),                            # heavy back-pressure: fills the result FIFO
]

ap = argparse.ArgumentParser()
ap.add_argument("--runs", type=int, default=3, help="simulation runs per config")
ap.add_argument("--jobs", type=int, default=12, help="random jobs per run")
ap.add_argument("--sim", default="icarus")
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--out", default=os.path.join(sim.ROOT, "results", "logs", "regression.json"))
args = ap.parse_args()

summary = {"configs": [], "jobs": 0, "bad_config_jobs": 0, "failures": 0, "sim": args.sim}
t0 = time.time()
for ci, (P, B, KMAX, ACC, STALL, LAT) in enumerate(CONFIGS):
    exe = sim.build(P=P, B=B, KMAX=KMAX, ACC_W=ACC, STALL=STALL, MAXLAT=LAT, sim=args.sim)
    nj = nb = nf = no = 0
    for r in range(args.runs):
        seed = args.seed * 1000 + ci * 100 + r
        rng = np.random.default_rng(seed)
        mem, jobs = gen.make_run(rng, P, B, KMAX, args.jobs, 1 << 20, ACC, n_bad=1)
        out, perf = sim.run(exe, mem, jobs, seed=seed, sim=args.sim)
        no += sum(1 for j in jobs if not j.expect_err and j.overflow(ACC))
        errs = sim.check(mem, out, jobs, perf, P, B, ACC, stalls=STALL > 0)
        nb += sum(j.expect_err for j in jobs)
        nj += len(jobs) - sum(j.expect_err for j in jobs)
        if errs:
            nf += 1
            print(f"FAIL P={P} B={B} stall={STALL} seed={seed}:\n  " + "\n  ".join(errs[:10]))
    tag = f"P={P:<2} BUSB={B:<2} KMAX={KMAX:<4} ACC_W={ACC} stall={STALL:>2}% lat<={LAT}"
    print(f"{tag}: {nj} jobs ({no} overflowing) + {nb} bad-config jobs, {nf} failing runs")
    summary["configs"].append(dict(P=P, BUSB=B, KMAX=KMAX, ACC_W=ACC, stall_pct=STALL, max_lat=LAT,
                                   jobs=nj, overflow_jobs=no, bad_jobs=nb, failing_runs=nf))
    summary["jobs"] += nj; summary["bad_config_jobs"] += nb; summary["failures"] += nf
summary["seconds"] = round(time.time() - t0, 1)
os.makedirs(os.path.dirname(args.out), exist_ok=True)
json.dump(summary, open(args.out, "w"), indent=1)
print(f"TOTAL {summary['jobs']} random jobs + {summary['bad_config_jobs']} bad-config jobs, "
      f"{summary['failures']} failing runs ({summary['seconds']} s)")
sys.exit(1 if summary["failures"] else 0)
