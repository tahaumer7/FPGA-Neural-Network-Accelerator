// lib.c - tiny freestanding C library: printf, string functions.
#include <stdarg.h>
#include <stddef.h>
#include "util.h"

int putchar(int c) { MMIO_PUTC = (unsigned char)c; return c; }
int puts(const char *s) { while (*s) putchar(*s++); putchar('\n'); return 0; }

static void print_num(unsigned long v, int base, int neg, int width, char pad)
{
    char buf[16]; int i = 0;
    do { int d = v % base; buf[i++] = d < 10 ? '0' + d : 'a' + d - 10; v /= base; } while (v);
    if (neg) buf[i++] = '-';
    while (i < width) { putchar(pad); width--; }
    while (i) putchar(buf[--i]);
}

static int vprintf_(const char *f, va_list ap)
{
    for (; *f; f++) {
        if (*f != '%') { putchar(*f); continue; }
        f++;
        char pad = ' '; int width = 0;
        if (*f == '0') { pad = '0'; f++; }
        while (*f >= '0' && *f <= '9') width = width * 10 + (*f++ - '0');
        while (*f == 'l') f++;
        switch (*f) {
        case 'd': case 'i': { long v = va_arg(ap, long);
                    print_num(v < 0 ? -v : v, 10, v < 0, width, pad); break; }
        case 'u': print_num(va_arg(ap, unsigned long), 10, 0, width, pad); break;
        case 'x': print_num(va_arg(ap, unsigned long), 16, 0, width, pad); break;
        case 'c': putchar(va_arg(ap, int)); break;
        case 's': { const char *s = va_arg(ap, const char *); while (*s) putchar(*s++); break; }
        case '%': putchar('%'); break;
        default: putchar('?');
        }
    }
    return 0;
}

int printf(const char *f, ...) { va_list ap; va_start(ap, f); vprintf_(f, ap); va_end(ap); return 0; }
__attribute__((weak)) void debug_printf(const char *f, ...) { (void)f; }

void *memcpy(void *d, const void *s, size_t n)
{ char *dp = d; const char *sp = s; while (n--) *dp++ = *sp++; return d; }
void *memset(void *d, int c, size_t n)
{ char *dp = d; while (n--) *dp++ = (char)c; return d; }
int memcmp(const void *a, const void *b, size_t n)
{ const unsigned char *x = a, *y = b; for (; n; n--, x++, y++) if (*x != *y) return *x - *y; return 0; }
char *strcpy(char *d, const char *s) { char *r = d; while ((*d++ = *s++)); return r; }
int strcmp(const char *a, const char *b)
{ while (*a && *a == *b) { a++; b++; } return (unsigned char)*a - (unsigned char)*b; }
size_t strlen(const char *s) { size_t n = 0; while (s[n]) n++; return n; }
void __assert_func(const char *f, int l, const char *fn, const char *e)
{ (void)f; (void)l; (void)fn; (void)e; MMIO_PUTC = '!'; *(volatile unsigned *)0x10000000 = 3; for (;;); }
