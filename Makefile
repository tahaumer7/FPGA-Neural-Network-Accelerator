# FPGA neural network accelerator - main entry points
#   make verify   lint + Python reference tests + cocotb unit tests + system regression (the CI flow)
#   make mnist    all 10,000 MNIST test images through the RTL (Verilator)
#   make soc      RV32I + accelerator SoC: firmware build + cycle-accurate runs
#   make synth    Yosys + nextpnr-ecp5 for every configuration
#   make bench    benchmark sweeps (array size, bus width, reuse, latency)
#   make plots    regenerate the figures in results/
#   make train / make quantize   retrain and requantize the MLP (needs PyTorch)
PY      ?= python3
RTL      = rtl/mul_s8.v rtl/mac_pe.v rtl/systolic_array.v rtl/skew_buffer.v rtl/bank_ram.v \
           rtl/sync_fifo.v rtl/tile_buffer.v rtl/requant.v rtl/write_packer.v rtl/nnacc_top.v
RUNS    ?= 2
JOBS    ?= 10

.PHONY: verify lint test-python test-unit regress regress-full mutate mnist soc synth bench plots train quantize all clean

verify: lint test-python test-unit regress

lint:
	@for p in 1 2 4 8 16; do for b in 4 16; do \
	  verilator --lint-only -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Irtl -GP=$$p -GBUSB=$$b \
	    --top-module nnacc_top $(RTL) || exit 1; done; done; echo "lint: clean (P=1..16, BUSB=4,16)"

test-python:
	$(PY) -m pytest -q python/tests

test-unit:
	cd verification/unit && $(PY) -m pytest -q test_units.py

regress:
	$(PY) verification/regress.py --runs $(RUNS) --jobs $(JOBS) --out build/regression_quick.json

regress-full:
	$(PY) verification/regress.py --runs 8 --jobs 16

mutate:
	$(PY) verification/mutate.py

mnist:
	$(PY) verification/mnist_rtl.py --images 10000 --batch 500 --sim verilator

soc:
	$(PY) riscv_integration/run_soc.py

synth:
	$(PY) synthesis/synth.py

bench:
	$(PY) benchmarks/run_benchmarks.py

plots:
	$(PY) scripts/plot_results.py

train:
	$(PY) python/train_mnist.py

quantize:
	$(PY) python/quantize_mnist.py

all: verify mnist soc synth bench plots

clean:
	rm -rf build verification/unit/results.xml verification/unit/__pycache__
