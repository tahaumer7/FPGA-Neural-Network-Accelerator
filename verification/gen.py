"""Random and directed job generation for the accelerator."""
import numpy as np
from nnacc.job import Job, Memory

KINDS = ("uniform", "extreme", "zeros", "sparse", "small", "max_pos", "max_neg")


def operand(rng, shape, kind):
    if kind == "uniform":
        return rng.integers(-128, 128, shape)
    if kind == "extreme":
        return rng.choice(np.array([-128, -127, -1, 0, 1, 127]), shape)
    if kind == "zeros":
        return np.zeros(shape, np.int64)
    if kind == "sparse":
        x = rng.integers(-128, 128, shape)
        return np.where(rng.random(shape) < 0.8, 0, x)
    if kind == "small":
        return rng.integers(-3, 4, shape)
    if kind == "max_pos":
        return np.full(shape, 127, np.int64)
    if kind == "max_neg":
        return np.full(shape, -128, np.int64)
    raise ValueError(kind)


def random_job(rng, P, B, kmax, acc_bits=32, max_dim=None, kmax_test=None):
    max_dim = max_dim or 3 * P + 2
    M = int(rng.integers(1, max_dim + 1))
    N = int(rng.integers(1, max_dim + 1))
    kcap = min(kmax, kmax_test or 160)
    K = int(rng.integers(1, kcap // B + 1)) * B
    if rng.random() < 0.1:
        K = kmax if kmax <= 1024 else K          # longest supported reduction
    ka, kw = rng.choice(KINDS), rng.choice(KINDS)
    A, Wt = operand(rng, (M, K), ka), operand(rng, (N, K), kw)
    bias = rng.integers(-(1 << 31), 1 << 31, N) if rng.random() < 0.2 else rng.integers(-20000, 20001, N)
    raw32 = rng.random() < 0.25
    if rng.random() < 0.15:
        M_q, S_q = int(rng.integers(0, 1 << 16)), int(rng.integers(0, 48))   # any legal value
    else:
        M_q, S_q = int(rng.integers(1 << 15, 1 << 16)), int(rng.integers(14, 30))
    return Job(A=A, Wt=Wt, bias=bias, M_q=M_q, S_q=S_q, relu=bool(rng.random() < 0.5),
               raw32=raw32, bias_en=bool(rng.random() < 0.8), reuse_a=bool(rng.random() < 0.7),
               irq_en=bool(rng.random() < 0.3),
               extra=dict(kinds=(str(ka), str(kw))))


def bad_job(rng, P, B, kmax):
    """A job the accelerator must reject with ERR (and not touch memory)."""
    j = random_job(rng, P, B, kmax)
    return j, int(rng.integers(0, 6))


def corrupt(job, how, B, kmax):
    M, N, K = job.dims
    words_fix = {}
    if how == 0:   job.extra["K"] = 0
    elif how == 1: job.extra["K"] = kmax + B
    elif how == 2: job.extra["K"] = K + 1 if B > 1 else K
    elif how == 3: job.a_addr += 1
    elif how == 4: job.w_stride += 2
    elif how == 5: job.extra["M"] = 0
    job.expect_err = True
    return job


def make_run(rng, P, B, kmax, njobs, mem_bytes, acc_bits=32, n_bad=1, kmax_test=None):
    mem = Memory(mem_bytes, B, rng, fill_random=True)
    jobs = []
    for _ in range(njobs):
        j = random_job(rng, P, B, kmax, acc_bits, kmax_test=kmax_test)
        try:
            mem.place_job(j, pad=1)
        except MemoryError:
            break
        jobs.append(j)
    for _ in range(n_bad):
        j = random_job(rng, P, B, kmax, kmax_test=kmax_test)
        try:
            mem.place_job(j, pad=1)
        except MemoryError:
            break
        corrupt(j, int(rng.integers(0, 6)), B, kmax)
        pos = int(rng.integers(0, len(jobs) + 1))
        jobs.insert(pos, j)
    return mem, jobs
