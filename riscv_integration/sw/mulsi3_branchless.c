// mulsi3_branchless.c - drop-in replacement for libgcc's __mulsi3.
//
// RV32I has no multiply instruction, so GCC calls __mulsi3. libgcc's
// version tests one multiplier bit per iteration with a branch whose
// direction is effectively random, which no branch predictor can learn.
// Here the conditional add becomes a mask (if-conversion), two bits per
// iteration, looping over the smaller operand. The remaining branches
// (operand swap, loop exit) are highly predictable.
unsigned int __mulsi3(unsigned int a, unsigned int b)
{
    unsigned int r = 0;
    if (b > a) { unsigned int t = a; a = b; b = t; }
    while (b) {
        r += a & -(b & 1u);
        r += (a << 1) & -((b >> 1) & 1u);
        a <<= 2;
        b >>= 2;
    }
    return r;
}
