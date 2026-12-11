"""Build and run the system testbench (testbench/tb_nnacc.v) with Icarus
Verilog or Verilator, and compare against the Python reference model."""
import os, subprocess, sys, tempfile, hashlib
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "python"))
from nnacc.job import Memory, cycle_model   # noqa: E402

RTL = ["mul_s8.v", "mac_pe.v", "systolic_array.v", "skew_buffer.v", "bank_ram.v", "sync_fifo.v",
       "tile_buffer.v", "requant.v", "write_packer.v", "nnacc_top.v"]
RTL_DIR = os.environ.get("NNACC_RTL", os.path.join(ROOT, "rtl"))   # mutation testing overrides it
RTL = [os.path.join(RTL_DIR, f) for f in RTL]
TB = os.path.join(ROOT, "testbench", "tb_nnacc.v")
BUILD = os.path.join(ROOT, "build")


def build(P=4, B=4, KMAX=1024, ACC_W=32, STALL=0, MAXLAT=1, MEM=1 << 20, sim="icarus"):
    params = dict(P=P, BUSB=B, KMAX=KMAX, ACC_W=ACC_W, STALL_PCT=STALL, MAXLAT=MAXLAT, MEM_BYTES=MEM)
    tag = ("mut_" if "NNACC_RTL" in os.environ else "") + f"{sim}_" + "_".join(f"{k}{v}" for k, v in params.items())
    srcs = RTL + [TB]
    h = hashlib.md5(b"".join(open(f, "rb").read() for f in srcs + [os.path.join(RTL_DIR, "nnacc_regs.vh")])).hexdigest()[:8]
    out = os.path.join(BUILD, f"{tag}_{h}")
    os.makedirs(BUILD, exist_ok=True)
    exe = out + (".vvp" if sim == "icarus" else "")
    if os.path.exists(exe):
        return exe
    if sim == "icarus":
        cmd = ["iverilog", "-g2012", "-I", RTL_DIR, "-o", exe]
        cmd += [f"-Ptb_nnacc.{k}={v}" for k, v in params.items()] + srcs
    else:
        mdir = out + "_obj"
        cmd = ["verilator", "--binary", "--timing", "-O3", "-Wno-fatal", "-Wno-lint", "-Wno-style",
               "-I" + RTL_DIR, "--top-module", "tb_nnacc", "--Mdir", mdir,
               "-o", exe, "-j", "4"] + [f"-G{k}={v}" for k, v in params.items()] + srcs
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL if sim != "icarus" else None)
    return exe


def run(exe, mem, jobs, seed=1, sim="icarus", workdir=None):
    """Run `jobs` (list of Job, already placed in `mem`). Returns
    (memory after the run, list of perf dicts)."""
    wd = workdir or tempfile.mkdtemp(prefix="nnacc_")
    mf, jf = os.path.join(wd, "mem.hex"), os.path.join(wd, "jobs.hex")
    of, pf = os.path.join(wd, "mem_out.hex"), os.path.join(wd, "perf.txt")
    mem.to_hex(mf)
    words = [len(jobs)] + [w for j in jobs for w in j.words()]
    with open(jf, "w") as f:
        f.write("\n".join(f"{w & 0xFFFFFFFF:08x}" for w in words) + "\n")
    args = [f"+mem={mf}", f"+jobs={jf}", f"+memout={of}", f"+perf={pf}", f"+seed={seed}"]
    cmd = (["vvp", "-n", exe] if sim == "icarus" else [exe]) + args
    r = subprocess.run(cmd, capture_output=True, text=True)
    if "TB_DONE" not in r.stdout:
        raise RuntimeError("simulation failed:\n" + r.stdout[-3000:] + r.stderr[-2000:])
    perf = []
    for line in open(pf):
        j, st, tot, ld, cp, dr, rb, wb, ti = map(int, line.split())
        perf.append(dict(status=st, total=tot, load=ld, compute=cp, drain=dr,
                         rd_beats=rb, wr_beats=wb, tiles=ti))
    out = Memory.from_hex(of, mem.size, mem.busb)
    return out, perf


def check(mem_before, mem_after, jobs, perf, P, B, acc_bits=32, stalls=False):
    """Compare a finished run against the reference model. Returns a list of
    error strings (empty = pass)."""
    errs = []
    exp = mem_before.expected_after(jobs, acc_bits)
    diff = np.nonzero(exp.mem != mem_after.mem)[0]
    if len(diff):
        errs.append(f"{len(diff)} memory bytes differ, first at 0x{diff[0]:x}: "
                    f"got {mem_after.mem[diff[0]]:02x} want {exp.mem[diff[0]]:02x}")
    for i, (j, p) in enumerate(zip(jobs, perf)):
        st = p["status"]
        if j.expect_err:
            if st != 0b0110:
                errs.append(f"job {i}: expected ERR, status={st:04b}")
            continue
        want_ovf = j.overflow(acc_bits)
        if st != (0b0010 | (0b1000 if want_ovf else 0)):
            errs.append(f"job {i}: status {st:04b}, expected done ovf={want_ovf}")
        if not stalls:
            cm = cycle_model(j, P, B)
            for k in ("total", "load", "compute", "drain", "rd_beats", "tiles"):
                if cm[k] != p[k]:
                    errs.append(f"job {i}: {k} = {p[k]}, cycle model {cm[k]}")
    return errs
