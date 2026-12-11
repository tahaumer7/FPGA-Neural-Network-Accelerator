/* nnacc.h - bare-metal driver for the INT8 systolic-array accelerator.
 * Register map: rtl/nnacc_regs.vh. The accelerator reads its operands from
 * and writes its results to main memory itself (DMA); the CPU only programs
 * registers and polls STATUS. */
#ifndef NNACC_H
#define NNACC_H
#include <stdint.h>

#define NNACC_BASE 0x20000000u
#define NNACC_REG(off) (*(volatile uint32_t *)(NNACC_BASE + (off)))

enum {
    NNACC_CTRL = 0x00, NNACC_STATUS = 0x04, NNACC_A_ADDR = 0x08, NNACC_W_ADDR = 0x0C,
    NNACC_BIAS_ADDR = 0x10, NNACC_OUT_ADDR = 0x14, NNACC_DIM_M = 0x18, NNACC_DIM_N = 0x1C,
    NNACC_DIM_K = 0x20, NNACC_A_STRIDE = 0x24, NNACC_W_STRIDE = 0x28, NNACC_OUT_STRIDE = 0x2C,
    NNACC_QUANT = 0x30, NNACC_CYC_TOTAL = 0x34, NNACC_CYC_LOAD = 0x38, NNACC_CYC_COMPUTE = 0x3C,
    NNACC_CYC_DRAIN = 0x40, NNACC_RD_BEATS = 0x44, NNACC_WR_BEATS = 0x48, NNACC_TILES = 0x4C,
    NNACC_INFO = 0x50
};
enum { NNACC_START = 1, NNACC_RELU = 2, NNACC_RAW32 = 4, NNACC_BIAS_EN = 8,
       NNACC_REUSE_A = 16, NNACC_IRQ_EN = 32 };
enum { NNACC_ST_BUSY = 1, NNACC_ST_DONE = 2, NNACC_ST_ERR = 4, NNACC_ST_OVF = 8 };

/* One fully connected layer: out[M][N] = act(requant(A[M][K] * W[N][K]^T + bias)).
 * A and W rows must start on 4-byte boundaries and K must be a multiple of 4. */
typedef struct {
    const int8_t  *a;    uint32_t a_stride;
    const int8_t  *w;    uint32_t w_stride;
    const int32_t *bias;
    void          *out;  uint32_t out_stride;
    uint32_t m, n, k;
    uint32_t qmul, qshift;
    uint32_t flags;      /* NNACC_RELU | NNACC_RAW32 | NNACC_BIAS_EN | NNACC_REUSE_A */
} nnacc_job_t;

static inline void nnacc_start(const nnacc_job_t *j)
{
    NNACC_REG(NNACC_A_ADDR)     = (uint32_t)j->a;
    NNACC_REG(NNACC_W_ADDR)     = (uint32_t)j->w;
    NNACC_REG(NNACC_BIAS_ADDR)  = (uint32_t)j->bias;
    NNACC_REG(NNACC_OUT_ADDR)   = (uint32_t)j->out;
    NNACC_REG(NNACC_DIM_M)      = j->m;
    NNACC_REG(NNACC_DIM_N)      = j->n;
    NNACC_REG(NNACC_DIM_K)      = j->k;
    NNACC_REG(NNACC_A_STRIDE)   = j->a_stride;
    NNACC_REG(NNACC_W_STRIDE)   = j->w_stride;
    NNACC_REG(NNACC_OUT_STRIDE) = j->out_stride;
    NNACC_REG(NNACC_QUANT)      = (j->qshift << 16) | (j->qmul & 0xFFFFu);
    NNACC_REG(NNACC_CTRL)       = j->flags | NNACC_START;
}

/* Busy-wait for completion; returns STATUS (DONE plus ERR/OVF bits). */
static inline uint32_t nnacc_wait(void)
{
    uint32_t st;
    while (!((st = NNACC_REG(NNACC_STATUS)) & NNACC_ST_DONE))
        ;
    return st;
}

static inline uint32_t nnacc_run(const nnacc_job_t *j)
{
    nnacc_start(j);
    return nnacc_wait();
}
#endif
