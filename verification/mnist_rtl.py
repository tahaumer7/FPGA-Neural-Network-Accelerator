"""End-to-end MNIST inference on the RTL accelerator.

The three layers of the quantized MLP run as three chained accelerator jobs
per batch (the int8 output of one layer is the input of the next, in place
in memory). The int32 logits written by the RTL are compared bit for bit with
the Python reference model, and classification accuracy is computed from
the RTL output.

usage: python3 verification/mnist_rtl.py [--images 10000] [--batch 500] [--P 8] [--sim verilator]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import sim  # noqa: E402
from nnacc.job import Job, Memory          # noqa: E402
from nnacc.quantize import load_layers, int_forward   # noqa: E402
from nnacc.data import mnist_test_int8                  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--images", type=int, default=10000)
ap.add_argument("--batch", type=int, default=500)
ap.add_argument("--P", type=int, default=8)
ap.add_argument("--B", type=int, default=4)
ap.add_argument("--sim", default="verilator")
ap.add_argument("--out", default=None)
args = ap.parse_args()

layers = load_layers(os.path.join(sim.ROOT, "models", "mlp_int8.npz"))
xall, yall = mnist_test_int8()
xq, y = xall[:args.images], yall[:args.images]
MEM = 1 << 20
exe = sim.build(P=args.P, B=args.B, KMAX=1024, MEM=MEM, sim=args.sim)


def build_batch(xb):
    mem = Memory(MEM, args.B)
    Mb = len(xb)
    jobs = []
    a_addr = mem.alloc(Mb * 784, args.B)
    mem.write_matrix(a_addr, xb, 784, np.int8)
    a_stride = 784
    for L in layers:
        N, K = L["Wt"].shape
        j = Job(A=np.zeros((Mb, K), np.int64), Wt=L["Wt"], bias=L["bias"], M_q=L["M"], S_q=L["S"],
                relu=L["relu"], raw32=L["raw32"], bias_en=True, reuse_a=True)
        j.a_addr, j.a_stride = a_addr, a_stride
        j.w_addr = mem.alloc(N * K, args.B); j.w_stride = K
        mem.write_matrix(j.w_addr, L["Wt"], K, np.int8)
        j.b_addr = mem.alloc(4 * N, args.B)
        mem.write(j.b_addr, L["bias"].astype(np.int32).tobytes())
        j.o_stride = N * j.esize
        j.o_addr = mem.alloc(Mb * j.o_stride, args.B)
        jobs.append(j)
        a_addr, a_stride = j.o_addr, j.o_stride      # chain: next layer reads this output
    return mem, jobs


t0 = time.time()
logits_rtl, perf_all, mismatches = [], [], 0
for b0 in range(0, len(xq), args.batch):
    xb = xq[b0:b0 + args.batch]
    mem, jobs = build_batch(xb)
    out, perf = sim.run(exe, mem, jobs, sim=args.sim)
    for p in perf:
        assert p["status"] == 0b0010, p
    lj = jobs[-1]
    lr = out.read_matrix(lj.o_addr, len(xb), 10, lj.o_stride, np.int32).astype(np.int64)
    ref = int_forward(layers, xb)
    mismatches += int((lr != ref).any(axis=1).sum())
    # hidden layers too
    for li, j in enumerate(jobs[:-1]):
        N = j.Wt.shape[0]
        h = out.read_matrix(j.o_addr, len(xb), N, j.o_stride, np.int8).astype(np.int64)
        href = int_forward(layers[:li + 1], xb)
        mismatches += int((h != href).any(axis=1).sum())
    logits_rtl.append(lr); perf_all.append(perf)
    print(f"images {b0}-{b0+len(xb)-1}: cycles per layer {[p['total'] for p in perf]}, "
          f"mismatching rows so far {mismatches}", flush=True)
lr = np.concatenate(logits_rtl)
acc = float((lr.argmax(1) == y).mean())
cyc = np.array([[p["total"] for p in pr] for pr in perf_all]).sum(0)
res = dict(P=args.P, BUSB=args.B, images=len(y), batch=args.batch, rtl_accuracy=acc,
           mismatching_rows=mismatches, cycles_per_layer=cyc.tolist(),
           cycles_per_image=float(cyc.sum() / len(y)), sim=args.sim, seconds=round(time.time() - t0, 1))
print(json.dumps(res, indent=1))
out = args.out or os.path.join(sim.ROOT, "results", f"mnist_rtl_P{args.P}_B{args.B}.json")
json.dump(res, open(out, "w"), indent=1)
sys.exit(1 if mismatches else 0)
