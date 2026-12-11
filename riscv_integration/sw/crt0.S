# crt0.S - start-up code for C programs on the simulated SoC
    .section .text.init
    .globl _start
_start:
    la   sp, __stack_top
    la   t0, __bss_start
    la   t1, __bss_end
1:  bgeu t0, t1, 2f
    sw   zero, 0(t0)
    addi t0, t0, 4
    j    1b
2:  li   a0, 0
    li   a1, 0
    call main
    # main() == 0 -> PASS (1); otherwise FAIL code (ret<<1)|1
    li   t0, 1
    beqz a0, 3f
    slli t0, a0, 1
    ori  t0, t0, 1
3:  li   t1, 0x10000000
    sw   t0, 0(t1)
4:  j    4b
