"""Latence d'une politique LeRobot sur LIBERO : lot de 1, échauffement, médiane et 95e centile.

Deux mesures, sur la même session :
  - inférence : une prédiction complète d'actions (préprocesseur exclu), répétée sur une vraie observation ;
  - boucle : temps entre deux décisions dans rollout() (simulation, rendu, prétraitement et inférence).
La politique est forcée à prédire à chaque pas (file d'actions vidée avant chaque mesure).

Usage (dans .venv) :
    python scripts/latency.py --policy.path=HuggingFaceVLA/smolvla_libero --policy.n_action_steps=1 \
        --env.type=libero --env.task=libero_spatial
Variables : VLA_LAT_OUT (fichier JSON de sortie, obligatoire), VLA_LAT_N (mesures, 100), VLA_LAT_WARMUP (10).
"""

import json
import logging
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.envs import close_envs, descriptor_features, make_env, make_env_pre_post_processors, validate_checkpoint
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import init_logging

CONTROL_MS = 50.0  # LIBERO : 20 Hz


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def stats(ms):
    a = np.asarray(ms, dtype=float)
    return {"n": len(a), "p50_ms": round(float(np.percentile(a, 50)), 1), "p95_ms": round(float(np.percentile(a, 95)), 1),
            "mean_ms": round(float(a.mean()), 1), "min_ms": round(float(a.min()), 1), "max_ms": round(float(a.max()), 1)}


def time_inference(policy, select, batch, n, warmup):
    """n prédictions complètes sur la même observation, après warmup prédictions non comptées."""
    out = []
    for i in range(warmup + n):
        policy.reset()  # file d'actions vide : chaque appel refait une prédiction
        sync()
        t = time.perf_counter()
        select(dict(batch))
        sync()
        if i >= warmup:
            out.append(1000 * (time.perf_counter() - t))
    policy.reset()
    return out


@parser.wrap()
def main(cfg: EvalPipelineConfig):
    out_path = Path(os.path.expanduser(os.environ["VLA_LAT_OUT"]))
    n = int(os.environ.get("VLA_LAT_N", 100))
    warmup = int(os.environ.get("VLA_LAT_WARMUP", 10))
    if cfg.policy.n_action_steps != 1:
        raise ValueError("Passer --policy.n_action_steps=1 : on mesure une prédiction par décision")

    device = get_safe_torch_device(cfg.policy.device, log=True)
    torch.backends.cudnn.benchmark = True
    set_seed(cfg.seed)
    cfg.env.task_ids = [0]
    env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
    envs = make_env(cfg.env, n_envs=1)
    try:
        env = envs[cfg.env.task][0]
        descriptor = getattr(env, "descriptor", None)
        if descriptor is not None:
            cfg.env.features = descriptor_features(descriptor)
            validate_checkpoint(descriptor, cfg.policy, cfg.rename_map, env_preprocessor=env_pre, env_postprocessor=env_post)
        policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=cfg.rename_map)
        policy.eval()
        pre, post = make_pre_post_processors(
            policy_cfg=cfg.policy, pretrained_path=cfg.policy.pretrained_path,
            pretrained_revision=cfg.policy.pretrained_revision,
            preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                                    "rename_observations_processor": {"rename_map": cfg.rename_map}})

        select, starts, first = policy.select_action, [], [None]

        def timed(batch, *a, **kw):
            if first[0] is None:
                first[0] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
            sync()
            starts.append(time.perf_counter())
            return select(batch, *a, **kw)

        policy.select_action = timed
        amp = torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext()
        with torch.no_grad(), amp:
            rollout(env=env, policy=policy, env_preprocessor=env_pre, env_postprocessor=env_post,
                    preprocessor=pre, postprocessor=post, seeds=[cfg.seed], max_episode_steps=warmup + 50)
            loop = [1000 * (b - a) for a, b in zip(starts[warmup:], starts[warmup + 1:])]
            with torch.inference_mode():
                infer = time_inference(policy, select, first[0], n, warmup)
    finally:
        close_envs(envs)

    inf, boucle = stats(infer), stats(loop)
    params = list(policy.parameters())
    dtypes = {}
    for p in params:
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + p.numel()
    res = {
        "policy": str(cfg.policy.pretrained_path), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "params_M": round(sum(p.numel() for p in params) / 1e6), "dtypes": dtypes,
        "use_amp": cfg.policy.use_amp, "chunk_size": cfg.policy.chunk_size, "batch": 1, "warmup": warmup,
        "inference": inf, "boucle": boucle,
        "actions_par_chunk_pour_20Hz": math.ceil(inf["p95_ms"] / CONTROL_MS),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    logging.info(f"LATENCE {res['policy']} : inférence p50 {inf['p50_ms']} ms, p95 {inf['p95_ms']} ms ; "
                 f"boucle p50 {boucle['p50_ms']} ms ; {res['gpu']}")


if __name__ == "__main__":
    init_logging()
    register_third_party_plugins()
    main()