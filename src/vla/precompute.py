"""Run the demonstrations once through our frozen VLM and save its outputs.

The VLM never changes, so there is no need to recompute it at every epoch. Training the expert becomes fast.
Usage: python precompute.py <episodes.json> <output folder> [--every 2] [--max 0]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from models.preprocess import Preprocessor
from models.vlm_features import VLM, vlm_outputs

DATASET, HORIZON = "lerobot/libero", 50
N_TOKENS = 152  # 2 images x 64 + 24 for the instruction

a = argparse.ArgumentParser()
a.add_argument("episodes", type=Path, help="list of demonstrations to use")
a.add_argument("output", type=Path)
a.add_argument("--every", type=int, default=2, help="keep one frame out of ... (neighbouring frames look alike)")
a.add_argument("--max", type=int, default=0, help="maximum number of frames, for a quick test")
a.add_argument("--batch", type=int, default=64)
a = a.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
fps = LeRobotDatasetMetadata(DATASET).fps
dataset = LeRobotDataset(DATASET, episodes=json.loads(a.episodes.read_text()),
                         delta_timestamps={"action": [i / fps for i in range(HORIZON)]})  # the next 50 actions
stats = Preprocessor.stats_of(dataset)
pre, vlm = Preprocessor(stats, device), VLM.from_smolvlm2(device)
indices = list(range(0, len(dataset), a.every))
if a.max:
    indices = indices[:: max(1, len(indices) // a.max)][: a.max]
n = len(indices)
a.output.mkdir(parents=True, exist_ok=True)
shapes = {"vlm": ((n, N_TOKENS, 960), np.float16), "mask": ((n, N_TOKENS), np.bool_), "state": ((n, 8), np.float32),
          "actions": ((n, HORIZON, 7), np.float32), "valid": ((n, HORIZON), np.bool_), "episode": ((n,), np.int64), "task": ((n,), np.int64)}
f = {k: np.lib.format.open_memmap(a.output / f"{k}.npy", mode="w+", dtype=d, shape=s) for k, (s, d) in shapes.items()}
batches = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=a.batch, num_workers=6)
start = 0
for batch in batches:
    end = start + len(batch["episode_index"])
    f["episode"][start:end], f["task"][start:end] = batch["episode_index"].reshape(-1), batch["task_index"].reshape(-1)
    f["valid"][start:end] = ~batch["pad.time.action"].bool()
    v, m = vlm_outputs(vlm, pre.images(batch), *pre.tokens(batch))
    assert v.shape[1] <= N_TOKENS, f"instruction too long: {v.shape[1]} tokens"
    f["vlm"][start:end] = 0
    f["mask"][start:end] = False
    f["vlm"][start:end, : v.shape[1]] = v.half().cpu().numpy()
    f["mask"][start:end, : v.shape[1]] = m.cpu().numpy()
    f["state"][start:end] = pre.state(batch).cpu().numpy()
    f["actions"][start:end] = pre.normalize_actions(batch["action"]).cpu().numpy()
    if start // 6400 != end // 6400 or end == n:
        print(f"PRECOMPUTE {end}/{n}", flush=True)
    start = end
assert start == n and np.isfinite(f["vlm"][:: max(1, n // 200)]).all(), "incomplete or infinite outputs"
for x in f.values():
    x.flush()
torch.save(stats, a.output / "stats.pt")
(a.output / "done.json").write_text(json.dumps({"n": n, "every": a.every, "episodes": str(a.episodes)}))
print(f"PRECOMPUTE DONE: {n} frames, {sum(x.nbytes for x in f.values()) / 1e9:.1f} GB", flush=True)
