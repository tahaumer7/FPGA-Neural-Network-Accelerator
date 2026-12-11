# Register map

All registers are 32 bits wide, on a word-addressed slave port (`cfg_*`): byte
offsets are listed below. Reads are combinational. All writes, including START, are
ignored while `STATUS.BUSY` is set. The source of truth is `rtl/nnacc_regs.vh`. The C driver
(`firmware/nnacc.h`) and the Python constants (`python/nnacc/regs.py`) mirror it.

| offset | name | access | description |
|---|---|---|---|
| 0x00 | `CTRL` | R/W | [0] START (write 1, self-clearing) · [1] RELU · [2] RAW32 (int32 output, no requant) · [3] BIAS_EN · [4] REUSE_A (keep the A tile across N tiles; default 1) · [5] IRQ_EN |
| 0x04 | `STATUS` | R | [0] BUSY · [1] DONE (sticky, cleared by START) · [2] ERR (configuration rejected) · [3] OVF (an accumulator overflowed during the job) |
| 0x08 | `A_ADDR` | R/W | byte address of A[0][0] (must be BUSB-aligned) |
| 0x0C | `W_ADDR` | R/W | byte address of Wt[0][0] (BUSB-aligned) |
| 0x10 | `BIAS_ADDR` | R/W | byte address of bias[0] (4-byte aligned) |
| 0x14 | `OUT_ADDR` | R/W | byte address of OUT[0][0] (4-byte aligned in RAW32 mode) |
| 0x18 | `DIM_M` | R/W | rows of A and OUT (batch) |
| 0x1C | `DIM_N` | R/W | rows of Wt = columns of OUT (output neurons) |
| 0x20 | `DIM_K` | R/W | reduction length, `1 ≤ K ≤ KMAX`, multiple of BUSB |
| 0x24 | `A_STRIDE` | R/W | bytes between rows of A (BUSB-aligned) |
| 0x28 | `W_STRIDE` | R/W | bytes between rows of Wt (BUSB-aligned) |
| 0x2C | `OUT_STRIDE` | R/W | bytes between rows of OUT |
| 0x30 | `QUANT` | R/W | [15:0] multiplier M_q (unsigned) · [21:16] shift S (0..47) |
| 0x34 | `CYC_TOTAL` | R | cycles the last job was busy |
| 0x38 | `CYC_LOAD` | R | cycles in DMA load phases |
| 0x3C | `CYC_COMPUTE` | R | cycles in clear + compute |
| 0x40 | `CYC_DRAIN` | R | cycles in drain, write-back and tile advance |
| 0x44 | `RD_BEATS` | R | bus read beats |
| 0x48 | `WR_BEATS` | R | bus write beats |
| 0x4C | `TILES` | R | output tiles computed |
| 0x50 | `INFO` | R | [7:0] P · [15:8] BUSB · [23:16] log2(KMAX) · [31:24] version (1) |

The performance counters are cleared when a job starts and stop when it
finishes.

## Configuration check

When START is written, the controller spends one cycle checking the
configuration. If any of the following holds, it sets `ERR` and `DONE` without
making a single memory access: `K = 0`, `K > KMAX`, `K mod BUSB ≠ 0`, `M = 0`,
`N = 0`, a misaligned `A_ADDR`, `W_ADDR`, `A_STRIDE` or `W_STRIDE`, a misaligned
`BIAS_ADDR` with BIAS_EN, a misaligned `OUT_ADDR` or `OUT_STRIDE` in RAW32 mode,
or `S > 47`. The regression includes deliberately broken jobs (120 of them) and
checks both the ERR flag and that memory is left untouched.

## Memory port

The accelerator is a bus master. The port carries `BUSB` bytes per beat.

| signal | dir | meaning |
|---|---|---|
| `mem_req`, `mem_we`, `mem_addr`, `mem_wdata`, `mem_wstrb` | out | request; the address is beat-aligned; byte strobes on writes |
| `mem_gnt` | in | request accepted this cycle (the request is held until granted) |
| `mem_rvalid`, `mem_rdata` | in | read data, in request order, any latency ≥ 1 |

The testbench drives `mem_gnt` low at random (up to 50% of cycles) and returns
read data after a random 1..6 cycles. The SoC ties `mem_gnt` high and serves
reads from the second port of a dual-port RAM with 1-cycle latency.
