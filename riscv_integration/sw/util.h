// util.h - minimal runtime for the bare-metal benchmarks (replaces the
// riscv-tests benchmarks/common/util.h, which needs CSRs and a host proxy).
#ifndef __UTIL_H
#define __UTIL_H
#include <stdint.h>
#include <stddef.h>

#define MMIO_PUTC  (*(volatile unsigned int *)0x10000004)
#define MMIO_STATS (*(volatile unsigned int *)0x10000008)
#define MMIO_CYCLE (*(volatile unsigned int *)0x1000000C)

/* the benchmarks use read_csr(mcycle) / read_csr(minstret) */
#define read_csr(reg) ((unsigned long)MMIO_CYCLE)

#define static_assert(cond) switch(0) { case 0: case !!(long)(cond): ; }

static inline void setStats(int enable) { MMIO_STATS = enable; }

int printf(const char *fmt, ...);
int puts(const char *s);
int putchar(int c);
void debug_printf(const char *fmt, ...);

static int verify(int n, const volatile int *test, const int *verify)
{
    for (int i = 0; i < n; i++)
        if (test[i] != verify[i]) return i + 1;
    return 0;
}
#endif
