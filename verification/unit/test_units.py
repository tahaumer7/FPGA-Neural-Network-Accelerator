"""pytest entry: builds each block with Icarus Verilog and runs its cocotb tests."""
import os
import pytest
from cocotb_tools.runner import get_runner

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RTL = os.environ.get("NNACC_RTL", os.path.join(ROOT, "rtl"))
CASES = [
    ("mul_s8", ["mul_s8.v"], {}, "mul_s8_exhaustive"),
    ("requant", ["requant.v"], {"ACC_W": 32}, "requant_directed_and_random"),
    ("mac_pe", ["mul_s8.v", "mac_pe.v"], {"ACC_W": 32}, "mac_pe_accumulate_and_overflow"),
    ("mac_pe", ["mul_s8.v", "mac_pe.v"], {"ACC_W": 18}, "mac_pe_accumulate_and_overflow"),
]


@pytest.mark.parametrize("top,files,params,test", CASES,
                         ids=[f"{c[0]}-{c[3]}-{'-'.join(f'{k}{v}' for k, v in c[2].items())}" for c in CASES])
def test_unit(top, files, params, test):
    runner = get_runner("icarus")
    bdir = os.path.join(ROOT, "build", "cocotb", top + "_" + "_".join(f"{k}{v}" for k, v in params.items())
                        + ("_mut" if "NNACC_RTL" in os.environ else ""))
    runner.build(sources=[os.path.join(RTL, f) for f in files], hdl_toplevel=top,
                 parameters=params, build_dir=bdir, always=True, timescale=("1ns", "1ps"))
    runner.test(hdl_toplevel=top, test_module="cocotb_units", testcase=test, build_dir=bdir,
                test_dir=os.path.dirname(__file__))
