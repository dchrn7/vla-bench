"""Raw data → what the VLM and the expert read. Used identically in training and in evaluation."""

import torch
import torch.nn.functional as F

CAMERAS = ("observation.images.image", "observation.images.image2")  # fixed camera, wrist camera
TOKENIZER = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


class Preprocessor:
    def __init__(self, stats, device):
        """stats: mean and std of the state and of the actions, computed by LeRobot on lerobot/libero."""
        from transformers import AutoTokenizer

        self.device, self.stats = device, {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in stats.items()}
        self.tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
        self.tokenizer.padding_side = "right"

    @staticmethod
    def stats_of(dataset):
        s = dataset.meta.stats
        return {f"{name}_{k}": torch.as_tensor(s[key][k], dtype=torch.float32).flatten()
                for name, key in (("state", "observation.state"), ("action", "action")) for k in ("mean", "std")}

    def images(self, batch):
        """Two cameras [B, 3, 256, 256] in [0, 1] → [B, 3, 512, 512] in [-1, 1], the range SigLIP was trained with."""
        out = []
        for key in CAMERAS:
            x = batch[key].to(self.device)
            x = x.float() / 255 if x.dtype == torch.uint8 else x.float()
            if x.ndim != 4 or x.shape[1] != 3 or x.shape[2] != x.shape[3]:
                raise ValueError(f"{key}: expected [B, 3, H, H], got {tuple(x.shape)}")
            out.append(F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False) * 2 - 1)
        return out

    def tokens(self, batch):
        """Instructions → token ids and mask [B, L]."""
        t = self.tokenizer([s.strip() + "\n" for s in batch["task"]], padding=True, return_tensors="pt")
        return t["input_ids"].to(self.device), t["attention_mask"].bool().to(self.device)

    def state(self, batch):
        return (batch["observation.state"].to(self.device).float() - self.stats["state_mean"]) / (self.stats["state_std"] + 1e-8)

    def normalize_actions(self, actions):
        return (actions.to(self.device).float() - self.stats["action_mean"]) / (self.stats["action_std"] + 1e-8)

    def unnormalize_actions(self, actions):
        """Back to the robot's units."""
        return actions * self.stats["action_std"] + self.stats["action_mean"]
