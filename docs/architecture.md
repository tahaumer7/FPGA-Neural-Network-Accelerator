# Architecture

This page explains how the accelerator is built and why. The register map is in
[register_map.md](register_map.md). The processor integration is in
[riscv_integration.md](riscv_integration.md).

## 1. What one job computes

One job computes one fully connected layer, or any INT8 matrix product:

```
OUT[M][N] = act( requant( A[M][K] · Wt[N][K]ᵀ + bias[N] ) )
```

| symbol | meaning | format |
|---|---|---|
| `A` | input activations, one row per sample (batch = M) | int8, row-major, row stride `A_STRIDE` |
| `Wt` | weights, one row per output neuron (PyTorch `nn.Linear` layout) | int8, row stride `W_STRIDE` |
| `bias` | per output neuron | int32 |
| `OUT` | result, row-major | int8, or int32 in RAW32 mode |
| `requant` | `(s · M_q + 2^(S-1)) >> S` with `s = acc + bias` | 16-bit `M_q`, shift `S` in 0..47 |
| `act` | ReLU or identity | |

`OUT` is row-major and has the same layout as `A`. The output of one layer can
therefore be the input of the next layer without any reformatting (the MNIST
flow chains three jobs this way).

## 2. Block diagram

```mermaid
flowchart LR
  subgraph ACC[nnacc_top]
    REG[register file<br/>+ perf counters] --> FSM[control FSM<br/>tile sequencer]
    FSM --> DMA[DMA / memory controller<br/>req-gnt, in-order reads]
    DMA -->|A rows| AB[input buffer<br/>P banks BRAM]
    DMA -->|Wt rows| WB[weight buffer<br/>P banks BRAM]
    DMA -->|bias| BR[bias registers]
    AB --> SKA[skew buffer]
    WB --> SKW[skew buffer]
    SKA --> SA[P x P systolic array<br/>output-stationary MAC PEs]
    SKW --> SA
    SA -->|drain: one row per step| RQ[requant + ReLU<br/>7-stage pipeline]
    BR --> RQ
    RQ --> FIFO[result FIFO]
    FIFO --> PK[write packer<br/>byte strobes]
    PK --> DMA
  end
  CPU[host / RISC-V core] -->|MMIO registers| REG
  DMA <-->|BUSB-byte bus| MEM[(shared memory)]
```

| block | file | notes |
|---|---|---|
| signed multiplier | `rtl/mul_s8.v` | 8x8 to 16 bit. Maps to one ECP5 `MULT18X18D` (or LUTs with `-nodsp`) |
| processing element | `rtl/mac_pe.v` | registered operands, registered product, ACC_W-bit accumulator, sticky overflow flag, drain shift |
| systolic array | `rtl/systolic_array.v` | generate loop, P x P, drains through a P-wide port |
| skew buffer | `rtl/skew_buffer.v` | delays lane i by i cycles (P(P-1)/2 byte registers) |
| input / weight buffer | `rtl/tile_buffer.v`, `rtl/bank_ram.v` | P banks of `BUSB`-byte words. One bus beat is one bank write. Inferred as `DP16KD` block RAM |
| requantization unit | `rtl/requant.v` | 7-stage pipeline: input reg, add, two 17x17 products, combine, round, shift, saturate + ReLU |
| result FIFO | `rtl/sync_fifo.v` | decouples memory back-pressure from the array (see section 6) |
| write packer | `rtl/write_packer.v` | merges consecutive results into bus beats with byte strobes |
| controller, DMA, counters | `rtl/nnacc_top.v` | tile loops, configuration check, address generation |

## 3. Dataflow choice: output-stationary

The three classic dataflows [Chen et al., ISCA 2016; Sze et al., Proc. IEEE 2017]
keep a different operand fixed in each PE:

| dataflow | stays in the PE | moves | cost for this workload |
|---|---|---|---|
| weight-stationary (TPU style) | one weight | activations and partial sums | partial sums must leave the array every K/P steps. With K = 784 that means extra int32 traffic or a large accumulator SRAM |
| input-stationary | one activation | weights and partial sums | the same partial-sum problem; batch 1 leaves most PEs idle |
| **output-stationary** (chosen) | one output's accumulator | activations (left to right), weights (top to bottom) | **no partial sum ever leaves the array.** The full K reduction happens inside the 32-bit accumulator, then requantization happens once per output |

Output-stationary fits this design for three reasons.

1. **Long reductions.** MNIST layer 1 has K = 784. In an output-stationary array,
   K only changes how long the compute phase lasts. It never creates int32
   partial-sum traffic, and the accumulators never need to be tiled.
2. **Requantization happens once.** Each finished accumulator goes through the
   requant unit exactly once, during the drain. This is why one shared, pipelined
   requant unit is enough.
3. **Operand reuse is symmetric.** Each activation byte is used by P PEs (along a
   row), and each weight byte by P PEs (down a column). A weight-stationary design
   would reuse weights across the batch instead, but at batch 1 there is nothing
   to reuse them across.

The cost of this choice is the drain. The P² accumulators must be read out after
each tile, which takes P x P cycles through the one requant unit. With K = 784
this is 64 cycles against about 800 compute cycles at P = 8.

## 4. Timing of one tile

Let `ra, cw ≤ P` be the valid rows and columns of a tile (edge tiles are partial).
The controller runs:

| phase | cycles (no memory stalls, read latency 1) |
|---|---|
| load A (only when the tile row changes, or always if `REUSE_A=0`) | `1 + ra·K/B + 1` |
| load bias (if `BIAS_EN`) | `1 + cw + 1` |
| load Wt | `1 + cw·K/B + 1` |
| clear + compute | `1 + K + 2P + 1` |
| drain + write-back + flush | `ra·cw + 10 + 1` |

plus one configuration-check cycle per job. `B` is the bus width in bytes. These
formulas are implemented in `python/nnacc/job.py:cycle_model`. The regression
checks them against the hardware's performance counters on every stall-free job.
They matched on every one of the 1,920 random regression jobs and on every
benchmark run.

The compute phase lasts `K + 2P + 1` cycles. Operand `k` of row `i` reaches
PE(i, j) at cycle `k + i + j` after the skew. The last product, at PE(P-1, P-1),
therefore enters its accumulator `2P` cycles after the last operand leaves the
buffer, and the buffer output register adds one more cycle.

## 5. Arithmetic and its bounds

**Products.** `a, w ∈ [-128, 127]`, so `|a·w| ≤ 2^14` (only (-128)·(-128) reaches it).

**Accumulator.** After K terms, `|acc| ≤ K·2^14`. A 32-bit accumulator cannot
overflow for `K ≤ 2^17 = 131,072`. `KMAX = 1024` is far below that, so with
`ACC_W = 32` overflow is impossible by construction. The accumulator still has
an overflow detector: two operands of equal sign give a result of the other sign.
The flag is sticky and is reported in `STATUS.OVF`. The regression builds the
design with `ACC_W = 18` and `20` to exercise the wrap-around and the flag
(44 regression jobs overflowed, and every result and flag matched the reference
model).

**Requantization.** The real scale `s_in·s_w/s_out` is stored as `M_q·2^(−S)` with
`M_q ∈ [2^15, 2^16)` (16 significant bits, relative error ≤ 2^−16). The
datapath is exact:

```
s  = acc + bias                         33 bits, cannot overflow
p  = s · M_q                            50 bits  (computed as (s[32:16]·M_q)·2^16 + s[15:0]·M_q)
q  = p + 2^(S−1)                        52 bits  (S > 0)
r  = q >>> S                            arithmetic shift  => round half up
y  = clamp(r, −128, 127);  y = max(y, 0) if ReLU
```

RAW32 mode outputs `clamp(s, −2^31, 2^31−1)`. The last MNIST layer uses it, so
the argmax runs on full-precision logits.

The Python function `nnacc.fixedpoint.requant` is the bit-accurate model of this
pipeline. The tests in `python/tests` check it against an independent
exact-rational implementation.

## 6. Pipelining decisions (from the place-and-route reports)

The first place-and-route run of the 1x1 design reached only 40 MHz. Each step
below came from reading the nextpnr critical-path report and fixing the path it
named. Intermediate values are single-seed runs. The final row is the median of
three seeds.

| change | path it removed | 1x1 Fmax | 8x8 Fmax |
|---|---|---|---|
| first RTL | requant: variable rounding constant + 52-bit add + barrel shift + saturation in one cycle | 40.4 MHz | not run |
| requant split into stages; rounding constant precomputed (it depends only on `S`) | | 53.0 | not run |
| valid-row/column counts registered | 32-bit `N − n0` compare → lane mask → multiplier | 58.6 | 51.6 |
| buffer output registered before the skew (+1 compute cycle per tile) | block-RAM clock-to-out (5.8 ns) → byte select → mask → multiplier | 84.4 | 65.8 |
| requant input register; int32 saturation one stage later | drain multiplexer → 33-bit add → saturation compare | 88.2 | 67.6 |
| 33x17 product split into two 17x17 DSP products; configuration check moved into its own state | DSP cascade; error check gating every load register | 83.0 | 69.2 |
| **result FIFO** with a registered almost-full flag | write-back stall (32-bit beat compare) → clock enable of all P² accumulators | **81.7** | **81.2** |

The almost-full threshold is `16 − 9`. It leaves room for every result still in
flight in the 7-stage requant pipeline plus the one-cycle flag delay. Mutation
testing confirms the margin matters: raising the threshold to 15 makes the
random-stall regression fail.

The remaining critical paths are in the control logic: tile-index comparisons
and the configuration-error fan-out. They are not in the datapath. At 81 MHz,
the 8x8 accelerator is faster than the RISC-V core it is attached to (about
50 MHz, see the CPU repository).

## 7. Memory system and the throughput bound

The DMA issues one request per cycle and accepts in-order read data of any
latency. In-flight requests overlap the memory latency, so going from 1 to 8
cycles of read latency costs only 0.6–1.5% (`results/data/bench_latency.csv`).
Loads, compute and drain are **not overlapped** (there is no double buffering).
This is the main limitation, and the analysis below quantifies it.

For a large square GEMM (n x n x n, P divides n, A tile reused across N), one
tile does `P²·n` MACs in about `P·n/B` (weight load) `+ n` (compute) `+ P²`
(drain) cycles, so

```
MACs/cycle  →  P² · B / (B + P)          as n → ∞          (no overlap)
MACs/cycle  →  P · min(P, B)                                (with perfect load/compute overlap)
```

For P = 8 and B = 4 bytes, the first bound is 21.3 MACs/cycle. Measured at
n = 256: **18.4**. With overlap, the bound would rise to 32.

For **batch-1 fully connected layers** (M = 1) only one array row has work, and
each weight byte is used exactly once:

```
MACs/cycle  ≤  P · B / (P + B)  <  B
```

So at batch 1, **no array size can beat the bus width in bytes per cycle**. For
P = 8 and B = 4 the bound is 2.67. MNIST layer 1 at batch 1 measures **2.60**.
The array is 4% utilised, and the 25,088 cycles needed to stream the 100 KB of
weights set the latency floor. This is why batch-32 inference is 7.5x faster
per image than batch 1 on the same 8x8 hardware.
