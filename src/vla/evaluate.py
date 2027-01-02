"""Evaluate our VLA in LIBERO, with the same evaluation scripts as the other models.

Our policy is declared to LeRobot as a new type, "our_vla": --policy.type=our_vla
Variables: VLA_EXPERT (.pt file), VLA_STEPS (Euler steps in flow mode, default 10), VLA_EXEC (actions played per
decision, default 1), VLA_SCRIPT (eval_instructions or eval_batched), plus those of the chosen script.
"""

import importlib
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]
from models.expert import Expert, generate  # noqa: E402
from models.preprocess import CAMERAS, Preprocessor  # noqa: E402
from models.vlm_features import VLM, vlm_outputs  # noqa: E402


@PreTrainedConfig.register_subclass("our_vla")
@dataclass
class OurVLAConfig(PreTrainedConfig):
    """Tells LeRobot what our policy reads and what it outputs."""

    def __post_init__(self):
        super().__post_init__()
        self.input_features = {c: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)) for c in CAMERAS}
        self.input_features["observation.state"] = PolicyFeature(type=FeatureType.STATE, shape=(8,))
        self.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}

    observation_delta_indices = action_delta_indices = reward_delta_indices = None

    def get_optimizer_preset(self):  # training is done by train.py, not by LeRobot
        return None

    def get_scheduler_preset(self):
        return None

    def validate_features(self):
        pass


class OurVLA(torch.nn.Module):
    """Images + instruction → our VLM → our expert → 50 actions."""

    def __init__(self, config, path, n_steps, n_exec):
        super().__init__()
        saved = torch.load(path, map_location=config.device, weights_only=True)
        self.config, self.mode, self.n_steps, self.n_exec = config, saved["mode"], n_steps, n_exec
        self.pre = Preprocessor(saved["stats"], config.device)
        self.vlm = VLM.from_smolvlm2(config.device)
        self.expert = Expert(self.mode).to(config.device)
        self.expert.load_state_dict(saved["weights"])
        self.reset()

    def reset(self):
        self.t, self.plan = 0, None

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        outputs, mask = vlm_outputs(self.vlm, self.pre.images(batch), *self.pre.tokens(batch))
        actions = generate(self.expert, outputs, mask, self.pre.state(batch), n_steps=self.n_steps)
        return self.pre.unnormalize_actions(actions)

    def select_action(self, batch):
        """One action per call; a new decision every n_exec actions."""
        rank = self.t % self.n_exec
        if rank == 0:
            self.plan = self.predict_action_chunk(batch)
        self.t += 1
        return self.plan[:, rank]


class Untouched:
    """LeRobot expects a pre- and a post-processor. Ours is inside the policy, so these change nothing."""

    def __call__(self, x):
        return x

    def reset(self):
        pass

    def get_steps(self, *args):
        return []


def make_our_policy(cfg, **kwargs):
    path, n_steps, n_exec = os.environ["VLA_EXPERT"], int(os.environ.get("VLA_STEPS", 10)), int(os.environ.get("VLA_EXEC", 1))
    policy = OurVLA(cfg, path, n_steps, n_exec)
    setting = {"expert": path, "mode": policy.mode, "steps": n_steps if policy.mode == "flow" else 1, "actions_per_decision": n_exec}
    setting_path = Path(os.path.expanduser(os.environ["VLA_OUT"])) / "our_vla.json"
    if setting_path.exists() and json.loads(setting_path.read_text()) != setting:
        raise ValueError(f"{setting_path} holds another setting: change VLA_OUT")
    setting_path.write_text(json.dumps(setting))
    logging.info(f"OUR VLA {setting}")
    return policy


if __name__ == "__main__":
    script = importlib.import_module(os.environ.get("VLA_SCRIPT", "eval_instructions"))
    script.make_policy = make_our_policy
    script.make_pre_post_processors = lambda **kwargs: (Untouched(), Untouched())
    script.init_logging()
    script.register_third_party_plugins()
    script.main()
