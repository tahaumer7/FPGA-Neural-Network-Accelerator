/* gemm_bench.c - INT8 GEMM (n x n x n, requantized to int8 with ReLU) on the
 * RV32I core in software and on the accelerator, for growing n. Measures the
 * end-to-end cycles seen by the CPU (register programming + polling
 * included) and checks that both results are identical. */
#include <stdint.h>
#include "util.h"
#include "nnacc.h"

#define NMAX 64
static int8_t  A[NMAX * NMAX] __attribute__((aligned(4)));
static int8_t  W[NMAX * NMAX] __attribute__((aligned(4)));
static int32_t BIAS[NMAX]     __attribute__((aligned(4)));
static int8_t  O_SW[NMAX * NMAX] __attribute__((aligned(4)));
static int8_t  O_HW[NMAX * NMAX] __attribute__((aligned(4)));

static uint32_t lcg = 12345;
static int8_t rnd8(void) { lcg = lcg * 1664525u + 1013904223u; return (int8_t)(lcg >> 24); }

static void sw_gemm(int n, uint32_t qm, int qs)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            const int8_t *a = A + i * n, *w = W + j * n;
            int32_t acc = 0;
            for (int k = 0; k < n; k++) acc += (int32_t)a[k] * (int32_t)w[k];
            int64_t p = ((int64_t)acc + BIAS[j]) * (int64_t)qm;
            int64_t r = (p + ((int64_t)1 << (qs - 1))) >> qs;
            int8_t y = r > 127 ? 127 : r < -128 ? -128 : (int8_t)r;
            O_SW[i * n + j] = y < 0 ? 0 : y;
        }
}

int main(void)
{
    static const int sizes[] = {4, 8, 16, 32, 64};
    const uint32_t qm = 40000; const int qs = 24;
    int fails = 0;
    for (int s = 0; s < 5; s++) {
        int n = sizes[s];
        for (int i = 0; i < n * n; i++) { A[i] = rnd8(); W[i] = rnd8(); O_SW[i] = 1; O_HW[i] = 2; }
        for (int i = 0; i < n; i++) BIAS[i] = (int32_t)(rnd8()) * 100;
        uint32_t t0 = MMIO_CYCLE;
        sw_gemm(n, qm, qs);
        uint32_t t_sw = MMIO_CYCLE - t0;
        nnacc_job_t j = { A, (uint32_t)n, W, (uint32_t)n, BIAS, O_HW, (uint32_t)n,
                          (uint32_t)n, (uint32_t)n, (uint32_t)n, qm, (uint32_t)qs,
                          NNACC_RELU | NNACC_BIAS_EN | NNACC_REUSE_A };
        t0 = MMIO_CYCLE;
        uint32_t st = nnacc_run(&j);
        uint32_t t_hw = MMIO_CYCLE - t0;
        uint32_t busy = NNACC_REG(NNACC_CYC_TOTAL);
        int bad = 0;
        for (int i = 0; i < n * n; i++) bad += O_SW[i] != O_HW[i];
        fails += bad + ((st & (NNACC_ST_ERR | NNACC_ST_OVF)) != 0);
        printf("GEMM,%d,%u,%u,%u,%d\n", n, t_sw, t_hw, busy, bad);
    }
    return fails ? 1 : 0;
}
