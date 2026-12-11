# Verification

Every hardware result in this repository is checked against the bit-accurate
Python reference model (`python/nnacc/fixedpoint.py`). The commands and the
numbers below are what was run for the published results.

## Layers of checking

| level | what | tool | size of the run | result |
|---|---|---|---|---|
| reference model | requantization vs an exact rational-arithmetic implementation; multiplier quantization precision; wrap-around; overflow detection; INT8 model accuracy | pytest | 15,000 requant vectors + 2,000 scales + others (9 tests) | pass |
| unit | `mul_s8`: **all 65,536** operand pairs | cocotb + Icarus | exhaustive | pass |
| unit | `requant`: boundary vectors (rounding ties, int8/int32 saturation edges, M = 0/65535, S = 0/47) + random, in all four ReLU / RAW32 modes, latency checked | cocotb + Icarus | 26,912 vectors | pass |
| unit | `mac_pe`: random dot products up to 200 terms with random idle cycles, drain shift, overflow flag; ACC_W = 32 and 18 | cocotb + Icarus | 2 x 300 sequences | pass |
| system | random GEMM jobs through the full accelerator. Random shapes (1..3P+2 rows/columns, K up to 160 or KMAX), seven operand distributions (uniform, extremes, zeros, sparse, small, all +127, all −128), random strides and padding, random flags, random M_q/S, random bias up to ±2³¹. Memory is pre-filled with random bytes, and **the whole 1 MiB image is compared byte for byte** after each run (this catches stray writes and wrong byte strobes) | Icarus | **1,920 jobs + 120 bad-configuration jobs** over 15 configurations | 0 failures |
| system | the same, with random back-pressure (`mem_gnt` low 20–70% of cycles) and random read latency (up to 6 cycles) | Icarus | 5 of the 15 configurations | 0 failures |
| system | narrow accumulators (ACC_W = 18, 20) to force overflow | Icarus | 44 jobs overflowed | wrapped results and OVF flag match |
| performance | the analytic cycle model vs the hardware counters (total, load, compute, drain, read beats, tiles) | Python | every stall-free regression and benchmark job | exact match |
| application | all **10,000 MNIST test images** through the RTL as three chained jobs per batch. Every hidden-layer byte and every logit is compared | Verilator | 10,000 images, 30,000 layer outputs | **0 mismatches**, 97.83% accuracy |
| SoC | RV32I firmware drives the accelerator. Results are compared with the reference logits and with the CPU's own software inference | Verilator | 32 images x 3 modes x 4 array sizes, 5 GEMM sizes x 2 array sizes x 2 software builds | all bit-exact |
| mutation | 18 deliberate bugs injected one at a time into a copy of the RTL | regression + unit tests | 18 mutants | **18/18 detected** |

Configurations in the system regression (`verification/regress.py`):

| P | BUSB | KMAX | ACC_W | stalls | max read latency |
|---|---|---|---|---|---|
| 1, 2, 4, 8 | 4 | 1024 | 32 | 0 | 1 |
| 4 | 8, 16 | 1024 | 32 | 0 | 1 |
| 8 | 16 | 1024 | 32 | 0 | 1 |
| 16 | 4 | 256 | 32 | 0 | 1 |
| 4 | 4 | 1024 | 18 | 0 | 1 |
| 2 | 4 | 256 | 20 | 20% | 3 |
| 4 | 4 | 1024 | 32 | 30% | 4 |
| 8 | 16 | 1024 | 32 | 30% | 4 |
| 2 | 8 | 256 | 32 | 50% | 6 |
| 1 | 16 | 256 | 32 | 30% | 3 |
| 8 | 4 | 1024 | 32 | 70% | 4 |

The testbench also checks reset values, the INFO register, that register writes
are ignored while busy, and the interrupt output.

## Mutation testing

`verification/mutate.py` copies the RTL, injects one bug, and runs the
regression, then the unit tests if the regression passes. Results are in
`results/logs/mutation.json`.

During development, one mutant (int32 saturation threshold off by one) survived.
It turned out to be an *equivalent* mutant: the saturated value equals the
unsaturated one at the boundary, so no test can detect it. It was replaced by
non-equivalent saturation mutants. The unit tests' directed saturation-boundary
vectors were added because of this check.

Later, the mutant that raises the result FIFO's almost-full threshold survived,
because the original stall settings (at most 50% of cycles) never filled the
FIFO. A configuration with 70% back-pressure on the 8x8 array was added, and it
now detects that mutant.

## Commands

```
make verify          # lint + reference tests + unit tests + regression (CI flow)
make regress-full    # 8 runs x 16 jobs per configuration (the published run)
make mutate          # mutation testing
make mnist           # 10,000 images through the RTL (Verilator)
make soc             # firmware on the RV32I SoC
```

Waveforms: run the testbench with `+vcd=wave.vcd` and open the file in GTKWave.

## What is not verified

* No formal verification (no SymbiYosys properties). Correctness rests on
  simulation coverage, as measured above.
* No gate-level or post-place-and-route timing simulation.
* No physical FPGA board run. Nothing here has been measured on hardware.
