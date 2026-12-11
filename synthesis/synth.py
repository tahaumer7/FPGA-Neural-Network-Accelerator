#!/usr/bin/env python3
"""Synthesise accelerator configurations for a Lattice ECP5 LFE5U-85F with
Yosys (synth_ecp5) and place-and-route them with nextpnr-ecp5.

The designs are placed out-of-context (--out-of-context: no I/O buffers,
the module's ports are not pins), which is the usual way to characterise an
IP block; Fmax therefore excludes I/O timing. Each configuration is placed
with three seeds; the median Fmax is reported.

usage: synthesis/synth.py [name ...]     (default: all configurations)
"""
import csv, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "build", "synth")
ACC = ["mul_s8.v", "mac_pe.v", "systolic_array.v", "skew_buffer.v", "bank_ram.v", "sync_fifo.v", "tile_buffer.v",
       "requant.v", "write_packer.v", "nnacc_top.v"]
ACC = [os.path.join(ROOT, "rtl", f) for f in ACC]
CPU = [os.path.join(ROOT, "riscv_integration", "cpu", f) for f in
       ("rv_alu.v", "rv_regfile.v", "rv_decode.v", "rv_lsu.v", "rv_bpred.v", "rv32i_pipe.v")]
SEEDS = [1, 2, 3]
TARGET_MHZ = 150
CONFIGS = {
    # name: (top, params, extra synth_ecp5 options, sources)
    "P1":          ("nnacc_top", dict(P=1, BUSB=4, KMAX=1024), "", ACC),
    "P2":          ("nnacc_top", dict(P=2, BUSB=4, KMAX=1024), "", ACC),
    "P4":          ("nnacc_top", dict(P=4, BUSB=4, KMAX=1024), "", ACC),
    "P8":          ("nnacc_top", dict(P=8, BUSB=4, KMAX=1024), "", ACC),
    "P16":         ("nnacc_top", dict(P=16, BUSB=4, KMAX=1024), "", ACC),
    "P8_nodsp":    ("nnacc_top", dict(P=8, BUSB=4, KMAX=1024), "-nodsp", ACC),
    "P16_nodsp":   ("nnacc_top", dict(P=16, BUSB=4, KMAX=1024), "-nodsp", ACC),
    "P8_bus16":    ("nnacc_top", dict(P=8, BUSB=16, KMAX=1024), "", ACC),
    "SoC_P8":      ("soc_top", dict(P=8, KMAX=1024), "", CPU + ACC + [os.path.join(ROOT, "riscv_integration", "soc_top.v")]),
    "CPU_only":    ("rv32i_pipe", dict(BP=2, BTB_BITS=4, PHT_BITS=6), "", CPU),
}
CELLS = ["TRELLIS_COMB", "TRELLIS_FF", "TRELLIS_RAMW", "DP16KD", "MULT18X18D", "ALU54B", "CCU2C"]


def run(name):
    top, params, opts, srcs = CONFIGS[name]
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    inc = f"-I{ROOT}/rtl -I{ROOT}/riscv_integration/cpu"
    chp = "\n".join(f"chparam -set {k} {v} {top}" for k, v in params.items())
    ys = (f"read_verilog -DSYNTHESIS {inc} {' '.join(srcs)}\n{chp}\n"
          f"synth_ecp5 {opts} -top {top} -json {d}/top.json\ntee -o {d}/stat.txt stat\n")
    open(os.path.join(d, "synth.ys"), "w").write(ys)
    subprocess.run(["yosys", "-q", "-l", os.path.join(d, "yosys.log"), os.path.join(d, "synth.ys")],
                   check=True, capture_output=True)
    stat = open(os.path.join(d, "stat.txt")).read()
    row = dict(config=name, top=top, params=" ".join(f"{k}={v}" for k, v in params.items()),
               synth_opts=opts or "-")
    row["yosys_LUT4"] = int((re.search(r"\sLUT4\s+(\d+)", stat) or [0, 0])[1])
    fmax, crit = [], None
    for seed in SEEDS:
        rep, log = os.path.join(d, f"report{seed}.json"), os.path.join(d, f"nextpnr{seed}.log")
        r = subprocess.run(["nextpnr-ecp5", "--85k", "--package", "CABGA381", "--out-of-context",
                            "--json", f"{d}/top.json", "--freq", str(TARGET_MHZ), "--seed", str(seed),
                            "--report", rep, "--log", log, "--quiet", "--timing-allow-fail"], capture_output=True, text=True)
        if r.returncode or not os.path.exists(rep):
            row["pnr"] = "failed: " + ((re.search(r"ERROR: (.*)", open(log).read() if os.path.exists(log) else r.stderr) or [None, "?"])[1])
            break
        rj = json.load(open(rep))
        clk = [v for k, v in rj["fmax"].items()]
        fmax.append(min(c["achieved"] for c in clk))
        if seed == 1:
            for c in CELLS:
                u = rj["utilization"].get(c, {})
                row[c] = u.get("used", 0)
                row[c + "_avail"] = u.get("available", 0)
            lg = open(log).read()
            m = re.findall(r"Critical path report for clock '[^']*'.*?\n(.*?)\nInfo: \d+\.\d+ ns logic, \d+\.\d+ ns routing", lg, re.S)
            crit = m[0] if m else None
            if crit:
                open(os.path.join(d, "critical_path.txt"), "w").write(crit)
    if fmax:
        row["pnr"] = "ok"
        row["fmax_mhz_median"] = round(sorted(fmax)[len(fmax) // 2], 1)
        row["fmax_mhz_all"] = " ".join(f"{f:.1f}" for f in fmax)
        if crit:
            nets = re.findall(r"Net (\S+)", crit)
            row["critical_path_end"] = nets[-1] if nets else ""
    print(f"{name:10s} {row.get('pnr')} LUT={row.get('TRELLIS_COMB')} FF={row.get('TRELLIS_FF')} "
          f"BRAM={row.get('DP16KD')} DSP={row.get('MULT18X18D')} Fmax={row.get('fmax_mhz_median')}", flush=True)
    return row


if __name__ == "__main__":
    names = sys.argv[1:] or list(CONFIGS)
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(run, names))
    dst = os.path.join(ROOT, "results", "data")
    os.makedirs(dst, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(dst, "synth.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    print("wrote results/data/synth.csv")
