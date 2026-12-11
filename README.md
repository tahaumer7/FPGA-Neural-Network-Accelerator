# INT8 Systolic-Array Neural Network Accelerator for FPGA, with RISC-V Integration

[![CI](https://github.com/tahaumer7/FPGA-Neural-Network-Accelerator/actions/workflows/ci.yml/badge.svg)](https://github.com/tahaumer7/FPGA-Neural-Network-Accelerator/actions/workflows/ci.yml)
![Verilog](https://img.shields.io/badge/HDL-Verilog--2005-blue)
![FPGA](https://img.shields.io/badge/FPGA-Lattice%20ECP5-informational)
![License](https://img.shields.io/badge/license-MIT-green)

This is a configurable hardware accelerator for quantized neural-network
inference, written from scratch in synthesizable Verilog. Its core is a P x P
**output-stationary systolic array** of signed INT8 multiply-accumulate units
with 32-bit accumulators. Around it are a DMA engine, on-chip operand buffers, a
requantization / ReLU pipeline and a register interface. It is verified bit for
bit against a Python reference model and runs a quantized MNIST network
end to end. It is synthesized and placed for a Lattice ECP5 with the open-source
Yosys + nextpnr flow, and attached as a memory-mapped peripheral to my own
[RV32I pipelined CPU](https://github.com/tahaumer7/RISCV-RV32I-CPU).

> **Status, stated plainly.** Everything here is **RTL simulation** (Icarus
> Verilog, Verilator) plus **synthesis and place-and-route** (Yosys,
> nextpnr-ecp5). Nothing has been run on a physical FPGA board. The RISC-V
> integration is **implemented and tested in cycle-accurate simulation**. Fmax
> and resource numbers come from place-and-route reports. Throughput in GOPS is
> an estimate: measured cycle counts multiplied by the post-route Fmax.

## Key results

| | |
|---|---|
| **Correctness** | 1,920 random GEMM jobs and 120 deliberately misconfigured jobs over 15 hardware configurations (array 1x1–16x16, bus 4–16 B, random memory back-pressure up to 70%) match the reference model **byte for byte across the whole memory image**. Unit tests cover all 65,536 multiplier input pairs and 26,912 requantization vectors. Mutation testing detects **all 18** injected bugs. |
| **End-to-end inference** | All **10,000 MNIST test images** run through the RTL with **0 mismatches** in any hidden-layer byte or logit. INT8 accuracy **97.83%** (FP32: 97.82%). |
| **FPGA implementation** | 8x8 array on an ECP5 LFE5U-85F: **81.2 MHz**, 9,788 logic cells, 6,641 FFs, 66 DSPs, 16 block RAMs (post place-and-route, median of 3 seeds). The first P&R run reached 51.6 MHz; six timing fixes guided by the critical-path reports raised it. |
| **Throughput** | 8x8, 256x256x256 GEMM: **18.4 MACs/cycle** measured, which is **≈ 3.0 GOPS** at 81.2 MHz (estimate). |
| **Analytic cycle model** | A closed-form cycle model matches the hardware performance counters **exactly** on every stall-free regression and benchmark job. |
| **RISC-V integration** | On the RV32I SoC, MNIST takes **42,688 cycles per image** at batch 1 and **5,796 at batch 32** with the 8x8 accelerator, against **2,467,896** for the best software version on the same core: **58x and 426x** fewer cycles. All outputs are bit-exact. (The core has no `MUL` instruction, so this baseline is weak; see [the integration notes](docs/riscv_integration.md#how-fair-is-this-comparison).) |
| **Main research finding** | With a 32-bit memory port, batch-1 fully connected layers cannot exceed **B·P/(B+P) < 4 MACs/cycle** whatever the array size. At batch 1, the 8x8 array is **4% utilised** (measured 2.60 MACs/cycle against a bound of 2.67). Batching, operand reuse and bus width matter more than adding PEs. |

## Contents

1. [Architecture](#architecture)
2. [Quantization and the reference model](#quantization-and-the-reference-model)
3. [Verification](#verification)
4. [FPGA synthesis](#fpga-synthesis)
5. [Performance study](#performance-study)
6. [RISC-V integration](#risc-v-integration)
7. [Research questions answered](#research-questions-answered)
8. [Prior work and what is different here](#prior-work-and-what-is-different-here)
9. [Repository layout](#repository-layout)
10. [How to reproduce](#how-to-reproduce)
11. [Limitations and future work](#limitations-and-future-work)

Detailed documents: [architecture](docs/architecture.md) ·
[register map](docs/register_map.md) · [verification](docs/verification.md) ·
[RISC-V integration](docs/riscv_integration.md) ·
[technical report (PDF)](docs/report/report.pdf)

## Architecture

```mermaid
flowchart LR
  REG[registers +<br/>perf counters] --> FSM[tile sequencer FSM]
  FSM --> DMA[DMA engine]
  DMA -->|A rows| AB[input buffer<br/>P BRAM banks]
  DMA -->|weight rows| WB[weight buffer<br/>P BRAM banks]
  AB --> SK1[skew] --> SA[P x P systolic array<br/>INT8 x INT8 → INT32]
  WB --> SK2[skew] --> SA
  SA -->|drain one row per step| RQ[requant + ReLU<br/>7-stage pipeline]
  RQ --> FF[result FIFO] --> PK[write packer] --> DMA
  DMA <--> MEM[(memory, B bytes/beat)]
  CPU[host CPU] -->|MMIO| REG
```

A job computes `OUT[M][N] = ReLU(requant(A[M][K] · W[N][K]ᵀ + bias))`. This is
one fully connected layer, or any INT8 matrix product. The weights use
PyTorch's `nn.Linear` layout, and `OUT` has the same layout as `A`, so layers
chain in memory with no copying.

* **Output-stationary dataflow.** Each PE keeps one output's accumulator, while
  activations flow right and weights flow down. The whole reduction (K = 784 for
  MNIST layer 1) stays inside the 32-bit accumulator. No partial sum ever leaves
  the array, and each output is requantized exactly once.
  [Why not weight-stationary?](docs/architecture.md#3-dataflow-choice-output-stationary)
* **Parameterized.** Array size `P` (1, 2, 4, 8, 16), bus width `BUSB` (4, 8,
  16 bytes), maximum reduction `KMAX` and accumulator width `ACC_W` are all
  Verilog parameters.
* **Arithmetic.** Signed INT8 operands, INT32 accumulators with a sticky
  overflow flag, and requantization `(acc + bias)·M·2^−S` with a 16-bit
  multiplier, round-half-up, INT8 saturation and optional ReLU. A RAW32 mode
  writes INT32 results (used for the logits). All of it is exact; the bounds
  are proved in [architecture.md §5](docs/architecture.md#5-arithmetic-and-its-bounds).
* **Memory interface.** A request/grant bus master with in-order read responses
  of any latency, byte-strobed writes, and a configuration check that rejects
  bad jobs before any memory access.
* **Performance counters.** Total, load, compute and drain cycles, bus beats and
  tiles.

## Quantization and the reference model

The workload is a 784-128-64-10 MLP trained on MNIST in PyTorch (10 epochs, Adam,
CPU, fixed seed). It is quantized post-training: symmetric per-tensor INT8
weights, INT8 activations with a calibrated scale, INT32 biases and a 16-bit
fixed-point requantization multiplier per layer. The calibration percentile is
chosen on 5,000 training images, never on the test set.

| model | MNIST test accuracy |
|---|---|
| FP32 | 97.82% |
| FP32, inputs rounded to 7 bits | 97.82% |
| **INT8 (bit-accurate integer model = RTL)** | **97.83%** |
| INT8 vs FP32 top-1 agreement | 99.89% |

<img src="results/fig8_quantization.png" width="520">

Accuracy holds down to 6-bit weights (97.83%), falls slightly at 4 bits
(97.39%), and collapses at 3 bits (90.90%) and 2 bits (14.92%). The hardware
accepts any weight precision up to 8 bits unchanged.

`python/nnacc/fixedpoint.py` is the **bit-accurate model** of the RTL arithmetic.
Every hardware test compares against it, and it is tested itself against an
exact-rational implementation.

## Verification

| level | scale | result |
|---|---|---|
| multiplier (cocotb) | all 65,536 input pairs | pass |
| requant unit (cocotb) | 26,912 directed + random vectors, all modes | pass |
| PE (cocotb) | 600 random dot products, overflow flag, ACC_W = 32 and 18 | pass |
| full accelerator, random jobs (Icarus) | 1,920 jobs + 120 bad-config jobs, 15 configurations, back-pressure up to 70%, read latency up to 6 | **0 failures** |
| performance counters vs analytic model | every stall-free job | exact |
| MNIST through the RTL (Verilator) | 10,000 images x 3 layers | **0 mismatches** |
| RISC-V SoC (Verilator) | MNIST + GEMM firmware, 4 array sizes | bit-exact |
| mutation testing | 18 injected bugs | **18/18 detected** |

Each random job uses a random shape, seven operand distributions (including all
+127 and all −128), random strides, flags, scales and biases up to ±2³¹. The
whole 1 MiB memory image is compared after every run, so stray writes and wrong
byte strobes are caught as well. Details: [docs/verification.md](docs/verification.md).

## FPGA synthesis

Yosys 0.33 `synth_ecp5` + nextpnr-ecp5 0.6, device **LFE5U-85F** (CABGA381).
Placement is out-of-context (module ports are not pins), at a 150 MHz target,
with three seeds and the median Fmax reported. These are **post-place-and-route
results**, not hardware measurements.

| configuration | logic cells (TRELLIS_COMB) | FFs | DSP (MULT18X18D) | BRAM (DP16KD) | Fmax (MHz) |
|---|---|---|---|---|---|
| 1x1 | 4,549 | 2,108 | 3 | 2 | 81.7 |
| 2x2 | 4,949 | 2,289 | 6 | 4 | 83.2 |
| 4x4 | 6,000 | 3,155 | 18 | 8 | 78.5 |
| **8x8** | **9,788** | **6,641** | **66** | **16** | **81.2** |
| 8x8, multipliers in LUTs (`-nodsp`) | 28,259 | 6,641 | 0 | 16 | 75.4 |
| 8x8, 16-byte bus | 12,854 | 6,939 | 66 | 64 | 73.9 |
| 16x16 | does not fit: needs 258 DSPs, the device has 156 | | | | |
| 16x16, `-nodsp` | does not fit: 88,126 of 83,640 logic cells (105%) | | | | |
| RV32I CPU alone | 2,760 | 721 | 0 | 0 | 50.0 |
| **SoC: CPU + 8x8 accelerator** | 11,883 | 7,156 | 66 | 16 | 48.4 (CPU-limited) |

The fixed cost is 3 DSPs and about 4,500 logic cells (DMA, controller, requant
unit, counters). It dominates up to 4x4. Each PE adds one DSP. Implementing the
multipliers in LUTs would cost about 290 logic cells per PE. Critical paths and
the timing-closure steps are in [architecture.md §6](docs/architecture.md#6-pipelining-decisions-from-the-place-and-route-reports).

## Performance study

All cycle counts come from cycle-accurate RTL simulation. Every benchmark run is
also checked for correct output. Raw data are in `results/data/`.

### Array size

<img src="results/fig1_scaling.png" width="560">

| array | GEMM-256 MACs/cycle | PE utilisation | est. GOPS (cycles x Fmax) | MNIST cycles/image, batch 1 | batch 32 |
|---|---|---|---|---|---|
| 1x1 | 0.75 | 75% | 0.12 | 140,975 | 140,972 |
| 2x2 | 2.49 | 62% | 0.41 | 84,666 | 42,555 |
| 4x4 | 7.30 | 46% | 1.15 | 56,556 | 14,473 |
| 8x8 | 18.43 | 29% | 2.99 | 42,507 | 5,703 |
| 16x16 (simulation only) | 39.36 | 15% | – | 35,438 | 2,633 |

Throughput keeps rising with array size, but utilisation falls. In this design,
loading, computing and draining a tile happen one after another. The cost of
loading a tile grows with P while compute time does not. For large GEMMs the
throughput tends to `P²·B/(B+P)` MACs/cycle (21.3 for 8x8 with a 4-byte bus;
measured 18.4 at n = 256). See [architecture.md §7](docs/architecture.md#7-memory-system-and-the-throughput-bound).

### Where the cycles go

<img src="results/fig2_cycle_breakdown.png" width="720">

At batch 1, MNIST layer 1 is dominated by streaming 100 KB of weights through a
4-byte port (about 25,000 cycles, the same for every array size). Compute shrinks
with P, but loading does not. At batch 32, each weight tile is reused across 32
rows, and compute becomes the larger part.

### Memory bandwidth and operand reuse

<img src="results/fig3_roofline.png" width="560">
<img src="results/fig4_bus_width.png" width="720">

* A **wider bus** helps the large arrays most. With an 8x8 array on GEMM-256,
  going from 4 to 16 bytes per beat raises throughput from 18.4 to 33.2
  MACs/cycle (1.8x). On batch-1 MNIST layer 1 it gives 2.0x.
* **A-tile reuse** (one controller bit) keeps the input rows on chip while
  sweeping all weight tiles. On GEMM-256 with the 8x8 array, it halves read
  traffic (4.23 → 2.20 MB) and gives 1.56x higher throughput.
* **Memory latency barely matters.** Going from 1 to 8 cycles of read latency
  costs 0.6–1.5%, because the DMA keeps requests in flight.

### Throughput per resource

<img src="results/fig5_resources.png" width="560">

Estimated GOPS per thousand logic cells: 0.03 (1x1), 0.08 (2x2), 0.19 (4x4) and
**0.31 (8x8)**. On this device, **8x8 has the best throughput-to-logic ratio**,
because the fixed control and requant cost is shared across 64 PEs and the DSPs
are otherwise unused. Per DSP the order changes: 2x2 (0.068 GOPS/DSP) and 4x4
(0.064) beat 8x8 (0.045), because the 8x8 array is more bandwidth-starved. 16x16
does not fit the LFE5U-85F at all.

## RISC-V integration

The accelerator sits on the data bus of my 5-stage RV32I core at `0x2000_0000`.
Its DMA uses the second port of a dual-port RAM, so the CPU only programs about
12 registers per layer and polls STATUS. The core has no interrupts. The
firmware (`firmware/mnist_soc.c`) runs MNIST in software and on the accelerator,
and checks every logit against the Python model.

<img src="results/fig6_soc_mnist.png" width="720">

| (cycle-accurate simulation, bit-exact) | cycles / image | speed-up |
|---|---|---|
| software, libgcc multiply | 13,136,631 | – |
| software, branchless multiply (best software) | 2,467,896 | 1x |
| CPU + 8x8 accelerator, batch 1 | 42,688 | 58x |
| CPU + 8x8 accelerator, batch 32 | 5,796 | 426x |

<img src="results/fig7_offload_crossover.png" width="560">

For n x n x n GEMMs, measured from the CPU's side with driver overhead included,
offloading is faster at every size tested, down to n = 4. On a core without a
hardware multiplier, every software MAC costs 20–120 cycles. Against a core
*with* `MUL`, the picture would be different. That comparison is estimated
rather than measured, in [docs/riscv_integration.md](docs/riscv_integration.md).

## Research questions answered

| question | answer from this project's data |
|---|---|
| How does array size affect throughput and utilisation? | Throughput grows sublinearly: GEMM-256 gives 0.75 → 2.49 → 7.30 → 18.4 → 39.4 MACs/cycle for P = 1..16, while utilisation falls from 75% to 15%. Without load/compute overlap the bound is P²·B/(B+P). |
| What does INT8 quantization cost in accuracy? | Nothing measurable for this MLP: 97.83% INT8 vs 97.82% FP32 on 10,000 images, with 99.89% top-1 agreement. Weights can drop to 6 bits with no loss and to 4 bits with −0.44 points. |
| At what workload size does acceleration pay off? | Against RV32I software, at every size tested (n ≥ 4). Against the accelerator's own peak, it needs large M (batching): for batch-1 FC layers, utilisation is 4% at 8x8. |
| How does memory bandwidth limit performance? | At batch 1, each weight byte is used once, so throughput is below B MACs/cycle (measured 2.60 vs bound 2.67 for 8x8, B = 4). Doubling the bus to 8 bytes gives +49% on batch-1 MNIST layer 1; adding PEs from 8x8 to 16x16 gives +20%. |
| Which configuration gives the best throughput per resource? | 8x8 per logic cell (0.31 GOPS/kLC); 2x2 and 4x4 per DSP. 16x16 does not fit the device. |
| Advantages and limits of RISC-V integration? | Integration needed no CPU change, shows up to 426x fewer cycles, and chains layers in memory. Its limits: polling only, a 32-bit DMA port, no caches or protection, a weak no-`MUL` baseline, and simulation only. |

## Prior work and what is different here

* **Systolic arrays** go back to Kung (1982). Google's TPU (Jouppi et al., 2017)
  uses a large weight-stationary array. Eyeriss and the survey by Sze et al.
  classify dataflows (weight-, output-, row-stationary).
* **Gemmini** (Genc et al., DAC 2021) generates systolic accelerators attached to
  RISC-V Rocket cores. It is a large Chisel/Chipyard framework aimed at ASIC-class
  SoCs. **CFU Playground** (Prakash et al., arXiv 2201.01863) adds small custom
  instructions to a soft RISC-V core on FPGAs.
* **INT8 inference** follows the integer-only scheme of Jacob et al. (CVPR 2018).
  This project uses a simplified symmetric variant.
* Several open-source student projects pair a small systolic array with a soft
  RISC-V core on an ECP5. Those I looked at use a fixed 4x4 array, have the CPU
  copy operands in, and report no end-to-end network or memory-bandwidth study.

What this project adds, at undergraduate scale:

1. a **parameterized** array with its own DMA, verified **bit-exactly on a full
   test set** (10,000 images), not only on matrix tiles;
2. a **measured study of array size against bus width and operand reuse**, with
   a closed-form cycle model that matches the hardware counters exactly and
   explains the batch-1 bandwidth ceiling;
3. **integration with a CPU I designed myself**, with honest baselines measured
   cycle for cycle on the same core.

## Repository layout

```
rtl/                 synthesizable Verilog (accelerator)
testbench/           system testbench (Icarus + Verilator), random back-pressure memory model
verification/        regression, mutation testing, MNIST-through-RTL, cocotb unit tests (unit/)
python/              training, quantization, bit-accurate reference model (nnacc/), tests
models/              trained FP32 weights, INT8 hardware model, INT8 MNIST test vectors
firmware/            C driver (nnacc.h), MNIST and GEMM firmware for the RISC-V SoC
riscv_integration/   SoC top, SoC testbench, CPU RTL (from RISCV-RV32I-CPU), runtime
synthesis/           Yosys + nextpnr flow script
benchmarks/          benchmark sweeps
scripts/             figure generation
results/             figures; data/ (CSV), logs/ (regression, mutation)
diagrams/            Mermaid sources of the diagrams
docs/                architecture, register map, verification, integration, report/
```

## How to reproduce

Tested on Ubuntu 24.04 with Icarus Verilog 12.0, Verilator 5.020, Yosys 0.33,
nextpnr-ecp5 0.6, riscv64-unknown-elf-gcc 13.2 and Python 3.13. Python package
versions are pinned in `requirements.txt`.

```bash
sudo apt-get install iverilog verilator yosys nextpnr-ecp5 gcc-riscv64-unknown-elf
pip install -r requirements.txt       # torch/torchvision only needed for make train/quantize

make verify     # lint + reference tests + cocotb unit tests + random regression  (~2 min)
make mnist      # 10,000 MNIST images through the RTL, bit-exact check            (~1 min)
make soc        # RISC-V firmware on the SoC, all configurations                  (~3 min)
make synth      # Yosys + nextpnr for all configurations                         (~20 min)
make bench      # benchmark sweeps                                                (~6 min)
make plots      # regenerate the figures
make train quantize   # retrain and requantize the model (PyTorch, CPU, ~1 min)
```

## Limitations and future work

**Limitations**

* **No hardware run.** The results are simulation and place-and-route only. No
  power was measured; the open ECP5 flow has no power estimator, so energy
  efficiency is not reported.
* **No load/compute overlap.** Tiles are loaded, computed and drained one after
  another. This is the largest performance limit (29% utilisation at 8x8 on
  GEMM-256).
* **Narrow memory port in the SoC** (32-bit), which caps batch-1 throughput.
* **Per-tensor quantization only.** No per-channel scales, and zero points are
  fixed at 0.
* **Fully connected layers only** in the verified flow. Convolution would map onto
  the same GEMM engine through im2col, but this was not implemented or verified.
* **Simulation-level integration.** The SoC's RAM is a testbench model; the CPU
  polls and has no interrupts.
* The remaining critical paths are in control logic (tile comparisons,
  configuration fan-out), not in the datapath.

**Future work**

1. Double-buffer the weight buffer to overlap DMA with compute. The model
   predicts up to 1.5x on large GEMMs at 8x8 (bound P·min(P, B) instead of
   P²·B/(B+P)).
2. Use a wider or dedicated weight port, which the bandwidth study shows is the
   main lever for batch-1 latency.
3. Add convolution through on-the-fly im2col address generation in the DMA.
4. Add per-channel requantization (one multiplier per output column).
5. Bring up the design on a ULX3S (ECP5-85F) board with a real block-RAM SoC and
   UART, and measure power.
6. Add formal properties (SymbiYosys) for the FIFO, the packer and the DMA
   counters.

## References

1. H. T. Kung, "Why systolic architectures?", *IEEE Computer*, 15(1), 1982.
2. N. P. Jouppi et al., "In-datacenter performance analysis of a Tensor Processing Unit", *ISCA* 2017 (arXiv:1704.04760).
3. Y.-H. Chen, J. Emer, V. Sze, "Eyeriss: A spatial architecture for energy-efficient dataflow for convolutional neural networks", *ISCA* 2016.
4. V. Sze, Y.-H. Chen, T.-J. Yang, J. Emer, "Efficient processing of deep neural networks: A tutorial and survey", *Proc. IEEE*, 105(12), 2017 (arXiv:1703.09039).
5. H. Genc et al., "Gemmini: Enabling systematic deep-learning architecture evaluation via full-stack integration", *DAC* 2021 (arXiv:1911.09925).
6. S. Prakash et al., "CFU Playground: Full-stack open-source framework for tiny machine learning (tinyML) acceleration on FPGAs", arXiv:2201.01863.
7. B. Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference", *CVPR* 2018 (arXiv:1712.05877).
8. S. Williams, A. Waterman, D. Patterson, "Roofline: An insightful visual performance model for multicore architectures", *Commun. ACM*, 52(4), 2009.
9. D. Shah et al., "Yosys+nextpnr: An open source framework from Verilog to bitstream for commercial FPGAs", arXiv:1903.10407.
10. C. Wolf, Yosys Open SYnthesis Suite, https://yosyshq.net/yosys/ ; Project Trellis (ECP5 bitstream documentation), https://github.com/YosysHQ/prjtrellis

## Licence

MIT. See [LICENSE](LICENSE).
