"""Mutation testing: inject one deliberate bug at a time into a copy of the
RTL and check that the randomised regression detects it. A mutant that
survives means the tests have a blind spot."""
import json, os, shutil, subprocess, sys, tempfile
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

MUTANTS = [
    ("requant: truncate instead of round", "requant.v", "(52'sd1 <<< (s - 6'd1))", "52'sd0"),
    ("requant: wrong int8 saturation value", "requant.v", "(r4 > 52'sd127)  ? 8'sd127", "(r4 > 52'sd127)  ? 8'sd126"),
    ("requant: ReLU tests the wrong bit", "requant.v", "(relu && sat8[7])", "(relu && sat8[6])"),
    ("requant: wrong int32 positive saturation value", "requant.v", "(s1 > 33'sd2147483647)  ? 32'h7FFF_FFFF", "(s1 > 33'sd2147483647)  ? 32'h7FFF_FFFE"),
    ("requant: no int32 negative saturation", "requant.v", "(s1 < -33'sd2147483648) ? 32'h8000_0000 : s1[31:0]", "s1[31:0]"),
    ("requant: rounding constant one bit too large", "requant.v", "(52'sd1 <<< (s - 6'd1))", "(52'sd1 <<< s)"),
    ("multiplier: operand b treated as unsigned", "mul_s8.v", "assign p = a * b;", "assign p = a * $signed({1'b0, b[6:0]});"),
    ("PE: overflow flag not sticky", "mac_pe.v", "ovf   <= ovf | sum_ovf;", "ovf   <= sum_ovf;"),
    ("compute phase one cycle too short", "nnacc_top.v", "localparam integer CMP_PAD_I = 2*P;", "localparam integer CMP_PAD_I = 2*P - 1;"),
    ("skew buffer: every lane delayed by one", "skew_buffer.v", "assign dout[i*8 +: 8] = r[i-1];", "assign dout[i*8 +: 8] = r[0];"),
    ("packer: full-word strobes", "write_packer.v", "pk_strb <= pk_strb | in_s;", "pk_strb <= {BUSB{1'b1}};"),
    ("drain: bias of column 0 for all columns", "nnacc_top.v", "bias_r[dr_col[PW-1:0]] : 32'd0", "bias_r[0] : 32'd0"),
    ("tiling: weight tile pointer advances one row", "nnacc_top.v", "w_tile <= w_tile + (r_ws << LP);", "w_tile <= w_tile + r_ws;"),
    ("DMA: beat address step fixed at 4 bytes", "nnacc_top.v", "rq_addr <= rq_addr + BUSB;", "rq_addr <= rq_addr + 4;"),
    ("edge tile: one extra activation lane enabled", "nnacc_top.v", "(kvalid_q && (g < ra))", "(kvalid_q && (g <= ra))"),
    ("write-back FIFO: almost-full threshold too high", "nnacc_top.v", "AFULL = FIFO_DEPTH - 9;", "AFULL = FIFO_DEPTH - 1;"),
    ("config check: K > KMAX accepted", "nnacc_top.v", "(r_k > KMAX) ||", ""),
    ("drain: output row stride ignored", "nnacc_top.v", "o_row  <= o_row + r_os;\n                    o_col  <= o_row + r_os;", "o_row  <= o_row + r_os;\n                    o_col  <= o_col + esize;"),
]

results = []
for name, f, old, new in MUTANTS:
    d = tempfile.mkdtemp(prefix="mut_")
    for x in os.listdir(os.path.join(ROOT, "rtl")):
        shutil.copy(os.path.join(ROOT, "rtl", x), d)
    src = open(os.path.join(d, f)).read()
    assert src.count(old) == 1, f"mutation anchor not unique/found: {name}"
    open(os.path.join(d, f), "w").write(src.replace(old, new))
    env = dict(os.environ, NNACC_RTL=d)
    r = subprocess.run([sys.executable, os.path.join(ROOT, "verification", "regress.py"),
                        "--runs", "1", "--jobs", "8", "--out", os.path.join(d, "r.json")],
                       env=env, capture_output=True, text=True)
    killed = r.returncode != 0
    if not killed:   # system regression missed it: do the unit tests catch it?
        u = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", os.path.join(ROOT, "verification", "unit")],
                           env=dict(env, NNACC_UNIT_RANDOM="4000"), capture_output=True, text=True)
        killed = u.returncode != 0
    results.append(dict(mutant=name, killed=killed))
    print(f"{'KILLED  ' if killed else 'SURVIVED'} {name}")
    shutil.rmtree(d, ignore_errors=True)
k = sum(r["killed"] for r in results)
print(f"{k}/{len(results)} mutants detected")
json.dump(dict(killed=k, total=len(results), mutants=results),
          open(os.path.join(ROOT, "results", "logs", "mutation.json"), "w"), indent=1)
sys.exit(0 if k == len(results) else 1)
