"""Train the 784-128-64-10 MLP on MNIST (CPU, fixed seed)."""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from nnacc.model import MLP
from nnacc.data import mnist

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--out", default="../models/mlp_fp32.pt")
args = ap.parse_args()

torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(4)
xtr, ytr = mnist(True); xte, yte = mnist(False)
xtr, ytr = torch.tensor(xtr), torch.tensor(ytr)
xte, yte = torch.tensor(xte), torch.tensor(yte)

model = MLP()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
t0 = time.time()
for ep in range(args.epochs):
    model.train()
    perm = torch.randperm(len(xtr))
    for i in range(0, len(xtr), 128):
        idx = perm[i:i + 128]
        loss = torch.nn.functional.cross_entropy(model(xtr[idx]), ytr[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    sched.step()
    model.eval()
    with torch.no_grad():
        acc = (model(xte).argmax(1) == yte).float().mean().item()
    print(f"epoch {ep+1}: loss {loss.item():.4f} test acc {acc*100:.2f}%")
os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.save(model.state_dict(), args.out)
print(f"saved {args.out} ({time.time()-t0:.0f} s)")
