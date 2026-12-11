"""cocotb unit tests for the arithmetic blocks (run through test_units.py)."""
import os, random, sys
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, FallingEdge, Timer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python"))
from nnacc.fixedpoint import requant, wrap  # noqa: E402

N_RANDOM = int(os.environ.get("NNACC_UNIT_RANDOM", "20000"))


def s(v, bits):
    """signed value of an unsigned bit pattern"""
    v = int(v)
    return v - (1 << bits) if v >> (bits - 1) else v


# ---------------------------------------------------------------- mul_s8
@cocotb.test()
async def mul_s8_exhaustive(dut):
    """All 65,536 operand pairs."""
    for a in range(-128, 128):
        for b in range(-128, 128):
            dut.a.value = a & 0xFF
            dut.b.value = b & 0xFF
            await Timer(1, "ns")
            assert s(dut.p.value, 16) == a * b, (a, b, s(dut.p.value, 16))


# ---------------------------------------------------------------- requant
REQ_LATENCY = 7     # cycles from in_valid to out_valid
REQ_DIRECTED = []
for acc in (0, 1, -1, 127, 128, -128, -129, (1 << 31) - 1, -(1 << 31), 1 << 20, -(1 << 20)):
    for bias in (0, 1, -1, (1 << 31) - 1, -(1 << 31), 12345):
        for (m, sh) in ((1, 0), (65535, 0), (65535, 47), (32768, 15), (32768, 16), (40000, 22), (0, 5), (1, 1)):
            REQ_DIRECTED.append((acc, bias, m, sh))
# exact rounding ties and saturation edges around +-127.5 / -128.5 after scaling
for v in range(-300, 300):
    REQ_DIRECTED.append((v, 0, 32768, 16))       # v * 0.5 : every .5 tie
    REQ_DIRECTED.append((v, 0, 1, 0))            # identity: clamp edges


async def requant_drive(dut, vectors, relu, raw32):
    """One vector at a time: pulse in_valid, hold M/S (quasi-static in the
    accelerator) and check the result three cycles later."""
    dut.ce.value = 1
    dut.relu.value = relu
    dut.raw32.value = raw32
    for (acc, bias, m, sh) in vectors:
        await FallingEdge(dut.clk)
        dut.in_valid.value = 1
        dut.acc.value = acc & 0xFFFFFFFF
        dut.bias.value = bias & 0xFFFFFFFF
        dut.m.value = m
        dut.s.value = sh
        await FallingEdge(dut.clk)
        dut.in_valid.value = 0
        for _ in range(REQ_LATENCY - 1):
            assert int(dut.out_valid.value) == 0
            await FallingEdge(dut.clk)
        assert int(dut.out_valid.value) == 1
        want = int(requant(acc, bias, m, sh, bool(relu), bool(raw32)))
        got = s(dut.out_data.value, 32)
        assert got == want, f"requant(acc={acc}, bias={bias}, M={m}, S={sh}, relu={relu}, raw32={raw32}): got {got} want {want}"
        await FallingEdge(dut.clk)
        assert int(dut.out_valid.value) == 0


@cocotb.test()
async def requant_directed_and_random(dut):
    """Boundary values (rounding ties, int8/int32 saturation, extreme M and S)
    plus random vectors, in all four (ReLU, RAW32) modes."""
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    dut.rst.value = 1
    dut.in_valid.value = 0
    dut.ce.value = 1
    dut.in_tag.value = 0
    await RisingEdge(dut.clk); await RisingEdge(dut.clk)
    dut.rst.value = 0
    rng = random.Random(7)
    rand = []
    for _ in range(N_RANDOM // 4):
        acc = rng.choice([rng.randint(-(1 << 31), (1 << 31) - 1), rng.randint(-(1 << 22), 1 << 22)])
        bias = rng.choice([0, rng.randint(-(1 << 31), (1 << 31) - 1), rng.randint(-50000, 50000)])
        rand.append((acc, bias, rng.randint(0, 65535), rng.randint(0, 47)))
    n = 0
    for relu in (0, 1):
        for raw32 in (0, 1):
            vec = REQ_DIRECTED + rand
            await requant_drive(dut, vec, relu, raw32)
            n += len(vec)
    dut._log.info(f"requant: {n} vectors checked")


# ---------------------------------------------------------------- mac_pe
@cocotb.test()
async def mac_pe_accumulate_and_overflow(dut):
    """Random dot products with clear/enable/shift, and the overflow flag
    with a narrow accumulator (ACC_W from the build)."""
    acc_w = int(dut.ACC_W.value)
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = random.Random(3)
    lo, hi = -(1 << (acc_w - 1)), (1 << (acc_w - 1)) - 1
    for trial in range(300):
        n = rng.randint(1, 200)
        kind = rng.choice(["uni", "max", "min", "mix"])
        a = [rng.choice({"uni": range(-128, 128), "max": [127], "min": [-128], "mix": [-128, 127, 0, -1]}[kind]) for _ in range(n)]
        b = [rng.choice({"uni": range(-128, 128), "max": [127, -128], "min": [-128], "mix": [-128, 127, 1]}[kind]) for _ in range(n)]
        await FallingEdge(dut.clk)
        dut.clr.value = 1; dut.en.value = 0; dut.shift.value = 0; dut.acc_in.value = 0
        dut.a_in.value = 0; dut.b_in.value = 0
        await FallingEdge(dut.clk)
        dut.clr.value = 0
        part, ovf = 0, False
        for x, y in zip(a, b):
            while rng.random() < 0.2:          # random idle cycles must not change anything
                dut.en.value = 0
                dut.a_in.value = rng.randint(0, 255); dut.b_in.value = rng.randint(0, 255)
                await FallingEdge(dut.clk)
            dut.en.value = 1
            dut.a_in.value = x & 0xFF; dut.b_in.value = y & 0xFF
            part += x * y
            ovf |= not (lo <= part <= hi)
            await FallingEdge(dut.clk)
            assert s(dut.a_out.value, 8) == x and s(dut.b_out.value, 8) == y
        dut.en.value = 1; dut.a_in.value = 0; dut.b_in.value = 0
        await FallingEdge(dut.clk)                 # product register -> accumulator
        dut.en.value = 0
        await FallingEdge(dut.clk)
        assert s(dut.acc.value, acc_w) == int(wrap(part, acc_w)), (trial, s(dut.acc.value, acc_w), part)
        assert int(dut.ovf.value) == int(ovf), (trial, part, ovf)
        # drain: shift loads acc_in
        v = rng.randint(0, (1 << acc_w) - 1)
        dut.shift.value = 1; dut.acc_in.value = v
        await FallingEdge(dut.clk)
        dut.shift.value = 0
        assert int(dut.acc.value) == v
