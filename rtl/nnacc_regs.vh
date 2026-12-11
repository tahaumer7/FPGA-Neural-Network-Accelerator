// nnacc_regs.vh - register map of the accelerator (byte offsets).
// Mirrored in firmware/nnacc.h and python/nnacc/regs.py.
`define NNACC_CTRL        8'h00  // [0] START (self-clearing) [1] RELU [2] RAW32
                                 // [3] BIAS_EN [4] REUSE_A [5] IRQ_EN
`define NNACC_STATUS      8'h04  // [0] BUSY [1] DONE [2] ERR [3] OVF   (read-only)
`define NNACC_A_ADDR      8'h08  // input (activation) matrix A[M][K], int8, row-major
`define NNACC_W_ADDR      8'h0C  // weight matrix Wt[N][K], int8 (PyTorch Linear layout)
`define NNACC_BIAS_ADDR   8'h10  // bias[N], int32
`define NNACC_OUT_ADDR    8'h14  // output OUT[M][N], int8 (or int32 in RAW32 mode)
`define NNACC_DIM_M       8'h18
`define NNACC_DIM_N       8'h1C
`define NNACC_DIM_K       8'h20
`define NNACC_A_STRIDE    8'h24  // bytes between rows of A
`define NNACC_W_STRIDE    8'h28  // bytes between rows of Wt
`define NNACC_OUT_STRIDE  8'h2C  // bytes between rows of OUT
`define NNACC_QUANT       8'h30  // [15:0] multiplier M, [21:16] shift S
`define NNACC_CYC_TOTAL   8'h34  // performance counters (read-only, cleared on START)
`define NNACC_CYC_LOAD    8'h38
`define NNACC_CYC_COMPUTE 8'h3C
`define NNACC_CYC_DRAIN   8'h40
`define NNACC_RD_BEATS    8'h44
`define NNACC_WR_BEATS    8'h48
`define NNACC_TILES       8'h4C
`define NNACC_INFO        8'h50  // [7:0] P  [15:8] BUSB  [23:16] log2(KMAX)  [31:24] version
