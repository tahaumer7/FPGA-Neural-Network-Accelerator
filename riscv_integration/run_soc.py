#!/usr/bin/env python3
"""Build the MNIST firmware and run it on the RV32I + accelerator SoC
(Verilator) for several array sizes. Writes results/data/soc.csv.

Software inference is run with two software multiply routines: libgcc's
__mulsi3 (default) and the branchless __mulsi3 from the RISC-V CPU project.
"""
import csv, os, re, subprocess, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
B = os.path.join(ROOT, "build", "soc")
PFX = os.environ.get("RISCV_PREFIX", "riscv64-unknown-elf-")
SW = os.path.join(ROOT, "riscv_integration", "sw")
CFLAGS = ["-march=rv32i", "-mabi=ilp32", "-O2", "-ffreestanding", "-fno-builtin", "-nostdlib",
          "-nostartfiles", "-static", "-Wl,--no-warn-rwx-segments", f"-I{SW}", f"-I{SW}/include",
          f"-I{B}", f"-I{ROOT}/firmware", "-T", f"{SW}/link.ld"]
RTL = [f"{ROOT}/rtl/{f}" for f in ("mul_s8.v", "mac_pe.v", "systolic_array.v", "skew_buffer.v",
       "bank_ram.v", "sync_fifo.v", "tile_buffer.v", "requant.v", "write_packer.v", "nnacc_top.v")]
CPU = [f"{ROOT}/riscv_integration/cpu/{f}" for f in ("rv_alu.v", "rv_regfile.v", "rv_decode.v",
       "rv_lsu.v", "rv_bpred.v", "rv32i_pipe.v")]


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def firmware(variant, prog="mnist_soc"):
    elf = os.path.join(B, f"{prog}_{variant}.elf")
    extra = [f"{SW}/mulsi3_branchless.c"] if variant == "bmul" else []
    sh([PFX + "gcc"] + CFLAGS + [f"{SW}/crt0.S", f"{SW}/lib.c", f"{ROOT}/firmware/{prog}.c"] + extra + ["-lgcc", "-o", elf])
    sh([PFX + "objcopy", "-O", "binary", elf, elf[:-4] + ".bin"])
    sh([sys.executable, f"{ROOT}/riscv_integration/elf2hex.py", elf[:-4] + ".bin", elf[:-4] + ".hex"])
    return elf[:-4] + ".hex"


def soc(P):
    exe = os.path.join(B, f"soc_P{P}")
    if not os.path.exists(exe):
        sh(["verilator", "--binary", "--timing", "-O3", "-Wno-fatal", "-Wno-lint", "-Wno-style",
            f"-I{ROOT}/rtl", f"-I{ROOT}/riscv_integration/cpu", "--top-module", "tb_soc", f"-GP={P}",
            "--Mdir", exe + "_obj", "-o", exe, "-j", "4", f"{ROOT}/riscv_integration/tb_soc.v",
            f"{ROOT}/riscv_integration/soc_top.v"] + CPU + RTL, stdout=subprocess.DEVNULL)
    return exe


if __name__ == "__main__":
    quick = "--quick" in sys.argv          # CI: one small run, results/ untouched
    os.makedirs(B, exist_ok=True)
    sh([sys.executable, f"{ROOT}/firmware/gen_model_data.py", "--images", "4" if quick else "32",
        "--sw-images", "1" if quick else "2", "--out", os.path.join(B, "model_data.h")])
    if quick:
        out = subprocess.run([soc(4), f"+hex={firmware('libgcc')}"], capture_output=True, text=True).stdout
        print(out)
        sys.exit(0 if "RESULT PASS" in out else 1)
    rows, ok = [], True
    for variant in ("libgcc", "bmul"):
        hexf = firmware(variant)
        for P in ((1, 2, 4, 8) if variant == "libgcc" else (8,)):
            out = subprocess.run([soc(P), f"+hex={hexf}"], capture_output=True, text=True).stdout
            print(f"--- P={P} firmware={variant}\n" + out.strip())
            m = re.search(r"CSV,(\d+),(\d+),(\d+),(\d+),(\d+),(\d+),(\d+)", out)
            passed = "RESULT PASS" in out
            ok &= passed and m is not None
            if m:
                p, nsw, tsw, nimg, tb1, tbn, fails = map(int, m.groups())
                busy = [list(map(int, x)) for x in re.findall(r"accel busy (\d+)/(\d+)/(\d+)", out)]
                rows.append(dict(P=p, sw_multiply=variant, sw_images=nsw, sw_cycles_per_image=tsw // nsw,
                                 images=nimg, hw_batch1_cycles_per_image=tb1 // nimg,
                                 hw_batch1_accel_busy_per_image=sum(busy[0]) // nimg,
                                 hw_batch32_cycles_per_image=tbn // nimg,
                                 hw_batch32_accel_busy_per_image=sum(busy[1]) // nimg,
                                 mismatches=fails, result="PASS" if passed else "FAIL"))
    with open(os.path.join(ROOT, "results", "data", "soc.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote results/data/soc.csv")
    # software vs accelerator crossover: n x n x n GEMM, both multiply routines
    grows = []
    for variant in ("libgcc", "bmul"):
        hexf = firmware(variant, "gemm_bench")
        for P in (1, 8):
            out = subprocess.run([soc(P), f"+hex={hexf}"], capture_output=True, text=True).stdout
            passed = "RESULT PASS" in out
            ok &= passed
            for n, tsw, thw, busy, bad in re.findall(r"GEMM,(\d+),(\d+),(\d+),(\d+),(\d+)", out):
                grows.append(dict(n=int(n), P=P, sw_multiply=variant, sw_cycles=int(tsw), hw_cycles_cpu_view=int(thw),
                                  hw_accel_busy=int(busy), speedup=round(int(tsw) / int(thw), 2),
                                  mismatches=int(bad), result="PASS" if passed else "FAIL"))
            print(f"--- gemm_bench P={P} {variant}: {'PASS' if passed else 'FAIL'}")
    with open(os.path.join(ROOT, "results", "data", "soc_gemm.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(grows[0])); w.writeheader(); w.writerows(grows)
    print("wrote results/data/soc_gemm.csv")
    sys.exit(0 if ok else 1)
