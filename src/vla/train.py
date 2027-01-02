"""Train the expert on the precomputed VLM outputs.

Usage: python train.py <precomputed folder> <expert.pt> --mode regression|flow [--steps 10000]
The last two demonstrations of each task are held out, to measure the error on unseen data.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from models.expert import Expert, compute_loss, generate

a = argparse.ArgumentParser()
a.add_argument("data", type=Path)
a.add_argument("output", type=Path)
a.add_argument("--mode", required=True, choices=("regression", "flow"))
a.add_argument("--steps", type=int, default=10000)
a.add_argument("--batch", type=int, default=256)
a.add_argument("--lr", type=float, default=3e-4)
a.add_argument("--seed", type=int, default=0)
a = a.parse_args()

assert (a.data / "done.json").exists(), "precompute is not finished"
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(a.seed)
d = {k: np.load(a.data / f"{k}.npy") for k in ("vlm", "mask", "state", "actions", "valid", "episode", "task")}
held_out = np.concatenate([np.unique(d["episode"][d["task"] == t])[-2:] for t in np.unique(d["task"])])
test = torch.from_numpy(np.isin(d["episode"], held_out)).nonzero().ravel().to(device)
train = torch.from_numpy(~np.isin(d["episode"], held_out)).nonzero().ravel().to(device)
d = {k: torch.from_numpy(d[k]).to(device) for k in ("vlm", "mask", "state", "actions", "valid")}
inputs = lambda i: (d["vlm"][i].float(), d["mask"][i], d["state"][i])

expert = Expert(a.mode).to(device)
opt = torch.optim.AdamW(expert.parameters(), a.lr, weight_decay=1e-4)
warmup = min(500, a.steps // 10 + 1)
schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / a.steps))))
amp = lambda: torch.autocast(device, dtype=torch.bfloat16)
print(f"{a.mode}: {sum(p.numel() for p in expert.parameters()) / 1e6:.1f} M weights, {len(train)} frames, {len(test)} held out", flush=True)


def test_error():
    """Error on the first 10 actions, for demonstrations never seen in training."""
    expert.eval()
    total = count = 0
    for i in test.split(a.batch):
        with amp():
            g = generate(expert, *inputs(i)).float()
        ok = d["valid"][i][:, :10]
        total += ((g[:, :10] - d["actions"][i][:, :10]) ** 2)[ok].sum().item()
        count += ok.sum().item() * g.shape[-1]
    expert.train()
    return total / max(count, 1)


start, losses = time.time(), []
for step in range(1, a.steps + 1):
    i = train[torch.randint(len(train), (a.batch,), device=device)]
    with amp():
        loss = compute_loss(expert, *inputs(i), d["actions"][i], d["valid"][i])
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(expert.parameters(), 1.0)
    opt.step()
    schedule.step()
    losses.append(loss.detach())
    if step % max(1, a.steps // 10) == 0:
        print(f"{a.mode} step {step:>6}/{a.steps}  loss {torch.stack(losses).mean():.4f}  unseen error {test_error():.4f}"
              f"  {(time.time() - start) / 60:.1f} min", flush=True)
        losses = []
a.output.parent.mkdir(parents=True, exist_ok=True)
torch.save({"mode": a.mode, "steps": a.steps, "weights": expert.state_dict(),
            "stats": torch.load(a.data / "stats.pt", weights_only=True)}, a.output)
print(f"TRAINING DONE: {a.output}", flush=True)
