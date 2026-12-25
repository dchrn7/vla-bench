"""Évaluation LIBERO / LIBERO-Plus regroupée en lots et reprenable.

Pourquoi : lerobot-eval fait une inférence par variante (lot de 1) et n'écrit ses résultats qu'à la fin.
Ici, B variantes différentes partagent un seul appel au modèle, et chaque épisode est écrit dans
episodes.jsonl dès qu'il se termine. Une relance saute les variantes déjà faites.

Tout le reste vient de LeRobot sans modification : configuration (mêmes options que lerobot-eval),
processeurs, chargement du modèle, boucle rollout(), règle de succès et graines (cfg.seed, comme
lerobot-eval avec --eval.n_episodes=1).

Usage (dans .venv-plus) :
    VLA_OUT=~/vla-bench/outputs/level1_smolvla_public_batched VLA_BATCH=16 \
    python scripts/eval_batched.py --policy.path=HuggingFaceVLA/smolvla_libero \
        --env.type=libero_plus --env.task=libero_spatial

Variables d'environnement :
    VLA_OUT     dossier de sortie (obligatoire) ; contient episodes.jsonl
    VLA_SUBSET  JSON du sous-ensemble (défaut : configs/spatial_subset.json du dépôt)
    VLA_BATCH   nombre de variantes par lot (défaut : 16)
    VLA_LIMIT   ne traiter que les N premières variantes restantes (tests)
    VLA_SMOKE   1 : test rapide représentatif, une variante par catégorie (à combiner avec
                --eval.max_episode_steps=20 et un VLA_OUT à part)
    VLA_CLEAN_INSTR  1 : remplace l'instruction par celle de la tâche de base LIBERO (sans le suffixe
                technique « table 13 », « view 0 0 100 … » que LIBERO-Plus tire du nom de fichier) ;
                la catégorie Language garde ses reformulations. Défaut 0 : comportement de LeRobot.
    VLA_VIDEOS  all (défaut) : une vidéo par épisode ; fail : échecs seulement ; none : aucune.
                Vidéos dans VLA_OUT/videos/<task_id>_<ok|fail>.mp4 (caméra principale, telle que vue
                par la politique, comme les vidéos de lerobot-eval).
"""

import json
import logging
import os
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium.vector.utils import batch_space

from lerobot.configs import parser
from lerobot.configs.eval import EvalPipelineConfig
from lerobot.envs import (
    close_envs,
    descriptor_features,
    make_env,
    make_env_pre_post_processors,
    validate_checkpoint,
)
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.device_utils import get_safe_torch_device
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.io_utils import write_video
from lerobot.utils.random_utils import set_seed
from lerobot.utils.utils import init_logging

REPO = Path(__file__).resolve().parents[1]


def _cat(items, sizes):
    """Concatène des résultats d'environnements (dict, tableau, tuple) le long de la dimension du lot."""
    first = items[0]
    if isinstance(first, dict):
        keys = list(dict.fromkeys(k for d in items for k in d))
        out = {}
        for k in keys:
            if all(k in d for d in items):
                out[k] = _cat([d[k] for d in items], sizes)
            else:  # métrique absente d'un environnement : zéro, comme LeRobot
                out[k] = np.concatenate(
                    [np.asarray(d[k]) if k in d else np.zeros(n, dtype=np.float32) for d, n in zip(items, sizes)]
                )
        return out
    if isinstance(first, np.ndarray):
        return np.concatenate(items)
    if isinstance(first, (tuple, list)):
        return tuple(x for it in items for x in it)
    return np.asarray(items)


class ConcatVectorEnv(gym.vector.VectorEnv):
    """Plusieurs LocalVectorEnv (une variante chacun) vus comme un seul environnement vectorisé.

    LocalVectorEnv n'a pas d'autoreset : un environnement fini garde sa dernière observation, ce qui
    rend la concaténation sûre pour rollout().
    """

    def __init__(self, envs, instructions=None, vision=None):
        self.envs = list(envs)
        # Ablation de la vision appliquée aux observations données à la politique (pas aux vidéos) :
        # None | "black" (toutes les caméras noires) | "freeze" (première image figée)
        # | "black_main" (caméra principale noire) | "black_wrist" (caméra du poignet noire)
        self.vision = vision
        self._first = None
        self.instructions = instructions  # par variante : instruction de remplacement, ou None pour garder la sienne
        self.sizes = [e.num_envs for e in self.envs]
        self.num_envs = sum(self.sizes)
        self.metadata = dict(self.envs[0].metadata)
        self.render_mode = "rgb_array"
        self.single_observation_space = self.envs[0].single_observation_space
        self.single_action_space = self.envs[0].single_action_space
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    def _split(self, values):
        out, i = [], 0
        for n in self.sizes:
            out.append(values[i : i + n])
            i += n
        return out

    def _ablate(self, obs, first=False):
        if self.vision is None:
            return obs
        keys = [k for k, v in obs.items() if isinstance(v, np.ndarray) and v.dtype == np.uint8 and v.ndim == 4]
        if not keys:
            raise ValueError("aucune image dans les observations : ablation de la vision impossible")
        if self.vision == "freeze":
            if first:
                self._first = {k: obs[k].copy() for k in keys}
            for k in keys:
                obs[k] = self._first[k].copy()
            return obs
        wrist = lambda k: k.endswith("image2") or "wrist" in k or "eye_in_hand" in k
        targets = {"black": keys, "black_main": [k for k in keys if not wrist(k)],
                   "black_wrist": [k for k in keys if wrist(k)]}[self.vision]
        if not targets:
            raise ValueError(f"ablation {self.vision} : aucune caméra visée parmi {keys}")
        for k in targets:
            obs[k] = np.zeros_like(obs[k])
        return obs

    def reset(self, *, seed=None, options=None):
        if isinstance(seed, int):
            seed = [seed + i for i in range(self.num_envs)]
        seeds = self._split(list(seed)) if seed is not None else [None] * len(self.envs)
        results = [e.reset(seed=s, options=options) for e, s in zip(self.envs, seeds)]
        obs = self._ablate(_cat([r[0] for r in results], self.sizes), first=True)
        return obs, _cat([r[1] for r in results], self.sizes)

    def step(self, actions):
        results = [e.step(a) for e, a in zip(self.envs, self._split(np.asarray(actions)))]
        obs, rew, term, trunc, info = zip(*results)
        return (
            self._ablate(_cat(list(obs), self.sizes)),
            np.concatenate(rew),
            np.concatenate(term),
            np.concatenate(trunc),
            _cat(list(info), self.sizes),
        )

    def call(self, name, *args, **kwargs):
        if name == "task_description" and self.instructions is not None:
            own = [x for e in self.envs for x in e.call(name)]
            return tuple(o if i is None else i for i, o in zip(self.instructions, own))
        values = tuple(x for e in self.envs for x in e.call(name, *args, **kwargs))
        if name == "_max_episode_steps" and len(set(values)) > 1:
            # rollout() lit la première valeur : on refuse un lot aux limites différentes.
            raise ValueError(f"Limites d'épisode différentes dans le lot : {sorted(set(values))}")
        return values

    def get_attr(self, name):
        return self.call(name)

    def close(self, **kwargs):
        for e in self.envs:
            e.close()


def _done_ids(path):
    if not path.exists():
        return set()
    with open(path) as f:
        return {json.loads(line)["task_id"] for line in f if line.strip()}


@parser.wrap()
def main(cfg: EvalPipelineConfig):
    out_dir = Path(os.path.expanduser(os.environ["VLA_OUT"]))
    subset_path = Path(os.path.expanduser(os.environ.get("VLA_SUBSET", REPO / "configs/spatial_subset.json")))
    batch = int(os.environ.get("VLA_BATCH", 16))
    limit = int(os.environ["VLA_LIMIT"]) if "VLA_LIMIT" in os.environ else None
    clean = os.environ.get("VLA_CLEAN_INSTR", "0") == "1"
    videos = os.environ.get("VLA_VIDEOS", "all")
    if videos not in ("all", "fail", "none"):
        raise ValueError("VLA_VIDEOS doit valoir all, fail ou none")
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = out_dir / "episodes.jsonl"

    subset = json.load(open(subset_path))
    base_names = json.load(open(subset_path.parent / "spatial_base.json")) if clean else None
    meta = {v["task_id"]: v for v in subset["variants"]}
    done = _done_ids(episodes_path)
    todo = [t for t in subset["task_ids"] if t not in done]
    if os.environ.get("VLA_SMOKE", "0") == "1":  # une variante par catégorie, pour toucher chaque code de perturbation
        seen, smoke = set(), []
        for t in todo:
            c = meta[t]["category"]
            if c not in seen:
                seen.add(c)
                smoke.append(t)
        todo = smoke
    if limit is not None:
        todo = todo[:limit]
    logging.info(f"{len(done)} variantes déjà faites, {len(todo)} à faire, lots de {batch}")
    if not todo:
        return

    device = get_safe_torch_device(cfg.policy.device, log=True)
    torch.backends.cudnn.benchmark = True
    set_seed(cfg.seed)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
    group = cfg.env.task
    policy = pre = post = None

    (out_dir / "run_config.json").write_text(
        json.dumps(
            {
                "policy": str(cfg.policy.pretrained_path),
                "env_type": cfg.env.type,
                "suite": group,
                "seed": cfg.seed,
                "batch": batch,
                "subset": str(subset_path),
                "use_amp": cfg.policy.use_amp,
                "videos": videos,
                "clean_instructions": clean,
            },
            indent=1,
        )
    )

    for w in range(0, len(todo), batch):
        ids = todo[w : w + batch]
        cfg.env.task_ids = ids
        envs = make_env(cfg.env, n_envs=1)
        try:
            subenvs = [envs[group][t] for t in ids]
            if policy is None:  # premier lot : vérification du checkpoint et chargement, comme lerobot-eval
                descriptor = getattr(subenvs[0], "descriptor", None)
                if descriptor is not None:
                    cfg.env.features = descriptor_features(descriptor)
                    validate_checkpoint(
                        descriptor, cfg.policy, cfg.rename_map, env_preprocessor=env_pre, env_postprocessor=env_post
                    )
                policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=cfg.rename_map)
                policy.eval()
                pre, post = make_pre_post_processors(
                    policy_cfg=cfg.policy,
                    pretrained_path=cfg.policy.pretrained_path,
                    pretrained_revision=cfg.policy.pretrained_revision,
                    preprocessor_overrides={
                        "device_processor": {"device": str(policy.config.device)},
                        "rename_observations_processor": {"rename_map": cfg.rename_map},
                    },
                )

            instructions = None
            if clean:
                instructions = [
                    None if meta[t]["category"] == "Language Instructions" else " ".join(base_names[meta[t]["base"]].split("_"))
                    for t in ids
                ]
                # None = catégorie Language : on garde la reformulation propre de la variante
            env = ConcatVectorEnv(subenvs, instructions)
            frames = []  # une entrée par pas : tuple d'une image par variante

            def record(e):
                frames.append(e.call("render"))

            seeds = [cfg.seed] * len(ids)  # lerobot-eval : graine cfg.seed pour le 1er épisode de chaque tâche
            t0 = time.time()
            amp = torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext()
            with torch.no_grad(), amp:
                data = rollout(
                    env=env,
                    policy=policy,
                    env_preprocessor=env_pre,
                    env_postprocessor=env_post,
                    preprocessor=pre,
                    postprocessor=post,
                    seeds=seeds,
                    max_episode_steps=cfg.eval.max_episode_steps,
                    render_callback=None if videos == "none" else record,
                )
            dt = time.time() - t0
            descriptions = list(env.call("task_description"))
            fps = env.metadata.get("render_fps", 20)
        finally:
            close_envs(envs)

        # Même règle que eval_policy : succès à n'importe quel pas jusqu'au premier « done » (+1).
        n_steps = data["done"].shape[1]
        done_idx = torch.argmax(data["done"].to(int), dim=1)
        mask = (torch.arange(n_steps)[None, :] <= (done_idx + 1)[:, None]).int()
        success = (data["success"] * mask).any(dim=1)

        writers = []
        if frames:
            vdir = out_dir / "videos"
            vdir.mkdir(exist_ok=True)
            for i, t in enumerate(ids):
                ok = bool(success[i])
                if videos == "fail" and ok:
                    continue
                clip = [step[i] for step in frames[: int(done_idx[i]) + 2]]  # + reset, + dernier pas
                th = threading.Thread(target=write_video, args=(str(vdir / f"{t}_{'ok' if ok else 'fail'}.mp4"), clip, fps))
                th.start()
                writers.append(th)

        with open(episodes_path, "a") as f:
            for i, t in enumerate(ids):
                m = meta.get(t, {})
                f.write(
                    json.dumps(
                        {
                            "task_id": t,
                            "category": m.get("category"),
                            "difficulty": m.get("difficulty"),
                            "base": m.get("base"),
                            "name": m.get("name"),
                            "instruction": descriptions[i],
                            "success": bool(success[i]),
                            "steps": int(done_idx[i]) + 1,
                            "seed": seeds[i],
                            "wave": w // batch,
                            "wave_s": round(dt, 1),
                            "wave_size": len(ids),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        for th in writers:
            th.join()
        frames = None
        n_done = len(_done_ids(episodes_path))
        logging.info(
            f"Lot {w // batch} : {int(success.sum())}/{len(ids)} réussis, {n_steps} pas en {dt:.0f} s "
            f"({len(ids) * n_steps / dt:.1f} pas-env/s) ; total {n_done}/{len(subset['task_ids'])}"
        )


if __name__ == "__main__":
    init_logging()
    register_third_party_plugins()
    main()