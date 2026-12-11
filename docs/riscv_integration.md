# Integration with the RV32I processor

The processor is the 5-stage pipelined RV32I core from
[RISCV-RV32I-CPU](https://github.com/tahaumer7/RISCV-RV32I-CPU). Its RTL is
copied unchanged into `riscv_integration/cpu/`. It is configured with the small
bimodal predictor (16-entry BTB, 64 counters), which had the best performance
per area in that project's branch study.

## What the core looks like, and what that implies

Before choosing an integration style, the core itself was inspected:

* **Separate instruction and data ports, both combinational read** (`imem_*`,
  `dmem_*`). There is no bus protocol, no wait-state input and no stall-on-memory
  signal. A peripheral that needs more than one cycle to answer cannot stall the
  core.
* **No interrupts, no CSRs.** Completion has to be polled.
* **No custom-instruction hook.** A coprocessor interface (CV-X-IF style, or a
  CFU-style custom opcode) would mean modifying the decoder and the pipeline.
  Since the accelerator works on whole matrices rather than registers, a
  memory-mapped interface is the better fit anyway.
* **RV32I has no multiply instruction.** Software inference calls libgcc's
  `__mulsi3` for every MAC. This makes the CPU baseline very slow, and the
  speed-ups below must be read with this in mind.

Chosen design: **memory-mapped peripheral and bus master**.

```mermaid
flowchart LR
  CPU[rv32i_pipe] -- imem --> RAM[(dual-port RAM)]
  CPU -- dmem --> DEC{address decode}
  DEC -- 0x0xxx_xxxx --> RAM
  DEC -- 0x2000_00xx --> REGS[accelerator registers]
  ACC[nnacc_top P x P] -- DMA port, 32-bit --> RAM
  REGS --- ACC
```

* Registers at `0x2000_0000` on the core's data port. Reads are combinational,
  so they meet the core's single-cycle MEM stage.
* The accelerator's DMA port uses the **second port** of the RAM. FPGA block RAM
  is dual-ported, so no arbiter is needed and the core never stalls. The
  firmware must not write a buffer while the accelerator is using it. The driver
  guarantees this by waiting for DONE.
* `soc_top.v` contains the core, the accelerator and the address decode.
  `tb_soc.v` provides the 256 KiB RAM and the testbench MMIO (cycle counter,
  character output, pass/fail).

## Driver and firmware

`firmware/nnacc.h` has the register definitions and three inline functions:
`nnacc_start`, `nnacc_wait` (polls STATUS) and `nnacc_run`. One layer is one
`nnacc_job_t`:

```c
nnacc_job_t j = {
    .a = image, .a_stride = 784, .w = L0_W, .w_stride = 784, .bias = L0_B,
    .out = h1, .out_stride = 128, .m = 1, .n = 128, .k = 784,
    .qmul = L0_QM, .qshift = L0_QS,
    .flags = NNACC_RELU | NNACC_BIAS_EN | NNACC_REUSE_A };
uint32_t status = nnacc_run(&j);      // DONE, plus ERR / OVF if something went wrong
```

`firmware/mnist_soc.c` runs the 784-128-64-10 MLP in three ways and checks every
logit against the Python reference:

1. software only, with the same integer arithmetic as the hardware;
2. accelerator, one image at a time (batch 1);
3. accelerator, all 32 images in one job per layer (batch 32).

`firmware/gemm_bench.c` runs n x n x n GEMMs in software and on the accelerator
for n = 4..64, compares the outputs, and times both from the CPU's point of view
(register programming and polling included).

## Results (cycle-accurate simulation, Verilator)

**All runs below are bit-exact.** Cycles are core clock cycles. The CPU and the
accelerator share one clock.

MNIST, cycles per image (`results/data/soc.csv`):

| configuration | cycles / image | vs best software |
|---|---|---|
| software, libgcc `__mulsi3` | 13,136,631 | 0.19x |
| software, branchless `__mulsi3` (from the CPU project) | 2,467,896 | 1x |
| CPU + 1x1 accelerator, batch 1 | 141,156 | 17x |
| CPU + 2x2, batch 1 | 84,848 | 29x |
| CPU + 4x4, batch 1 | 56,736 | 43x |
| CPU + 8x8, batch 1 | 42,688 | 58x |
| CPU + 8x8, batch 32 | 5,796 | 426x |

Driver overhead (CPU cycles outside the accelerator's busy time) is about 60
cycles per layer job.

GEMM offload (`results/data/soc_gemm.csv`): the accelerator is faster than
software at every size tried, down to n = 4. With a 1x1 array it is 15x faster
than the branchless software multiply at n = 4. With an 8x8 array it is 65x
faster at n = 4 and 1,308x at n = 64. There is no crossover in the measured
range, because each software MAC costs 20–120 cycles on a core without `MUL`.

### How fair is this comparison?

* Both sides run at the same clock in the same simulation, and the software uses
  exactly the same integer algorithm. So the cycle ratios are real.
* The baseline is weak. RV32I has no multiplier. A core with the M extension
  would need at least about 5 instructions per MAC (two loads, `mul`, `add`, and
  the loop overhead shared out). That is roughly ≥ 5 cycles per MAC against the
  measured ~23. This is an estimate, not a measurement: an RV32IM core was not
  built.
* The SoC's Fmax after place-and-route is 48.4 MHz (CPU-limited; the CPU alone
  reaches 50.0 MHz). At 48.4 MHz, batch-1 MNIST takes about 0.88 ms per image
  with the 8x8 accelerator and about 51 ms in software. These are cycle counts
  converted at the post-route Fmax, not measurements on a board.

## Advantages and limitations of this integration

Advantages:

* No change to the CPU. The CPU only writes about 12 registers per layer. All
  data movement is done by the accelerator's DMA.
* Layer outputs stay in memory in the next layer's input format, so a whole
  network is a sequence of jobs with no CPU copying.
* The dual-port RAM gives the accelerator full memory bandwidth without stalling
  the CPU.

Limitations:

* Polling: the CPU busy-waits. The core has no interrupts. The accelerator
  provides an IRQ output, but nothing consumes it.
* No memory protection, cache or coherence. This only works because the system
  is a single flat RAM.
* The 32-bit DMA port limits batch-1 throughput to below 4 MACs/cycle whatever
  the array size (see [architecture.md](architecture.md), section 7).
* SoC synthesis covers the logic only. The 256 KiB RAM is modelled in the
  testbench. The ECP5-85F has 208 block RAMs of 18 kbit (about 3.7 Mbit in
  total), so 256 KiB (2 Mbit) would fit, but a full SoC with real RAM was not
  built or placed.
* Integration is verified in simulation only.
