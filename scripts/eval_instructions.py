"""Évalue une politique LIBERO standard sous des instructions modifiées (niveau 2), des ablations de la
vision (champ « vision » d'une condition : black, freeze, black_main, black_wrist), et valide le niveau 0.

Chaque « condition » transforme l'instruction de chaque tâche de base (original, vide, préfixe, synonyme,
instruction d'une autre tâche…). Pour chaque condition, chaque tâche est jouée depuis les K premiers états
initiaux, dans des simulateurs neufs, en lots, avec la même boucle rollout() que lerobot-eval
(ConcatVectorEnv d'eval_batched.py). Un épisode = une ligne de episodes.jsonl ; relance = reprise.

La condition « original » avec K=10 reproduit le protocole de lerobot-eval (10 épisodes par tâche) : c'est la
validation du niveau 0 (77/100 attendu pour le checkpoint public).

Usage (dans .venv, LIBERO standard) :
    VLA_OUT=~/vla-bench/outputs/level2_smolvla_public VLA_K=3 VLA_BATCH=8 \
    python scripts/eval_instructions.py --policy.path=HuggingFaceVLA/smolvla_libero \
        --env.type=libero --env.task=libero_spatial

Variables d'environnement :
    VLA_OUT         dossier de sortie (obligatoire)
    VLA_CONDITIONS  JSON des conditions (défaut : configs/language_conditions.json)
    VLA_ONLY        noms de conditions à jouer, séparés par des virgules (défaut : toutes)
    VLA_K           états initiaux par tâche et par condition (défaut : 3 ; 10 pour la validation)
    VLA_BATCH       épisodes par lot (défaut : 8) ; un lot = une condition, plusieurs tâches x K
    VLA_VIDEOS      all | fail (défaut) | none
    VLA_DEBUG       1 : affiche les images (forme, moyenne, écart-type) et instructions reçues par la politique
                    aux deux premiers pas du run, pour vérifier les ablations ; avec VLA_DEBUG_SENS=1, compare
                    aussi l'action produite avec les vraies images et avec des images noires (même bruit)
"""

import json
import logging
import os
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_batched import ConcatVectorEnv  # noqa: E402

from lerobot.configs import parser  # noqa: E402
from lerobot.configs.eval import EvalPipelineConfig  # noqa: E402
from lerobot.envs import close_envs, descriptor_features, make_env, make_env_pre_post_processors, validate_checkpoint  # noqa: E402
from lerobot.policies import make_policy, make_pre_post_processors  # noqa: E402
from lerobot.scripts.lerobot_eval import rollout  # noqa: E402
from lerobot.utils.device_utils import get_safe_torch_device  # noqa: E402
from lerobot.utils.import_utils import register_third_party_plugins  # noqa: E402
from lerobot.utils.io_utils import write_video  # noqa: E402
from lerobot.utils.random_utils import set_seed  # noqa: E402
from lerobot.utils.utils import init_logging  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def build_instruction(cond, base_idx, base_instr):
    """Instruction de la tâche base_idx sous la condition cond (voir language_conditions.json)."""
    kind = cond["kind"]
    if kind == "original":
        return base_instr[base_idx]
    if kind == "empty":
        return ""
    if kind == "prefix":
        return cond["text"] + base_instr[base_idx]
    if kind == "suffix":
        return base_instr[base_idx] + cond["text"]
    if kind == "replace":
        new = base_instr[base_idx].replace(cond["old"], cond["new"])
        if new == base_instr[base_idx]:
            raise ValueError(f"« {cond['old']} » absent de l'instruction {base_idx} pour {cond['name']}")
        return new
    if kind == "other_task":  # instruction de la tâche (i + shift) mod n : une clé connue, mais la mauvaise
        return base_instr[(base_idx + cond.get("shift", 1)) % len(base_instr)]
    raise ValueError(f"type de condition inconnu : {kind}")


def done_keys(path):
    if not path.exists():
        return set()
    return {json.loads(line)["key"] for line in open(path) if line.strip()}


@parser.wrap()
def main(cfg: EvalPipelineConfig):
    out_dir = Path(os.path.expanduser(os.environ["VLA_OUT"]))
    cond_path = Path(os.path.expanduser(os.environ.get("VLA_CONDITIONS", REPO / "configs/language_conditions.json")))
    k = int(os.environ.get("VLA_K", 3))
    batch = int(os.environ.get("VLA_BATCH", 8))
    videos = os.environ.get("VLA_VIDEOS", "fail")
    only = os.environ.get("VLA_ONLY")
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = out_dir / "episodes.jsonl"

    base_names = json.load(open(REPO / "configs/spatial_base.json"))
    base_instr = [" ".join(n.split("_")) for n in base_names]
    conditions = json.load(open(cond_path))
    if only:
        wanted = set(only.split(","))
        conditions = [c for c in conditions if c["name"] in wanted]
    n_tasks = len(base_instr)
    per_wave = max(1, batch // k)  # tâches par lot ; chaque tâche apporte K simulateurs
    if per_wave * k > batch:
        logging.warning(f"VLA_K={k} > VLA_BATCH={batch} : lots de {k} épisodes")

    # Plan complet : (condition, groupe de tâches) ; chaque lot rejoue K états initiaux par tâche.
    waves = [(c, list(range(s, min(s + per_wave, n_tasks)))) for c in conditions for s in range(0, n_tasks, per_wave)]
    done = done_keys(episodes_path)
    key = lambda c, t, i: f"{c['name']}|{t}|{i}"
    todo = [(c, ts) for c, ts in waves if not all(key(c, t, i) in done for t in ts for i in range(k))]
    logging.info(f"{len(conditions)} conditions x {n_tasks} tâches x {k} états initiaux ; {len(todo)}/{len(waves)} lots à faire")
    if not todo:
        return

    (out_dir / "run_config.json").write_text(json.dumps(
        {"policy": str(cfg.policy.pretrained_path), "env_type": cfg.env.type, "suite": cfg.env.task,
         "seed": cfg.seed, "k": k, "batch": batch, "conditions": conditions}, indent=1))

    device = get_safe_torch_device(cfg.policy.device, log=True)
    torch.backends.cudnn.benchmark = True
    set_seed(cfg.seed)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
    group = cfg.env.task
    policy = pre = post = None

    for w, (cond, tasks) in enumerate(todo):
        cfg.env.task_ids = tasks
        envs = make_env(cfg.env, n_envs=k)  # K sous-environnements par tâche : états initiaux 0..K-1
        try:
            subenvs = [envs[group][t] for t in tasks]
            if policy is None:
                descriptor = getattr(subenvs[0], "descriptor", None)
                if descriptor is not None:
                    cfg.env.features = descriptor_features(descriptor)
                    validate_checkpoint(descriptor, cfg.policy, cfg.rename_map, env_preprocessor=env_pre, env_postprocessor=env_post)
                policy = make_policy(cfg=cfg.policy, env_cfg=cfg.env, rename_map=cfg.rename_map)
                policy.eval()
                if os.environ.get("VLA_DEBUG") == "1":  # vérifie ce que la politique reçoit vraiment
                    orig_select, calls = policy.select_action, [0]

                    logging.info(f"DEBUG image_features du checkpoint : {list(getattr(policy.config, 'image_features', {}))}")

                    def debug_select(batch, *a, **kw):
                        if calls[0] == 0 and os.environ.get("VLA_DEBUG_SENS") == "1":
                            # Sensibilité aux images : même lot, même bruit, images réelles contre images noires.
                            black = {k: (torch.zeros_like(v) if torch.is_tensor(v) and v.ndim == 4 else v) for k, v in batch.items()}
                            outs = []
                            for b in (batch, black):
                                policy.reset()
                                torch.manual_seed(0)
                                outs.append(orig_select(b, *a, **kw).float())
                            policy.reset()
                            d = (outs[0] - outs[1]).abs()
                            logging.info(f"DEBUG sensibilité : |action(images) - action(noir)| max={d.max():.4f} "
                                         f"moyenne={d.mean():.4f} ; |action| moyenne={outs[0].abs().mean():.4f}")
                        if calls[0] < 2:
                            for name, v in batch.items():
                                if torch.is_tensor(v) and v.ndim == 4:
                                    v = v.float()
                                    logging.info(f"DEBUG appel {calls[0]} {name} {tuple(v.shape)} moyenne={v.mean():.4f} "
                                                 f"écart-type={v.std():.4f} écart-type par épisode={[round(x, 4) for x in v.flatten(1).std(1).tolist()]}")
                                elif isinstance(v, (list, tuple)) and v and isinstance(v[0], str):
                                    logging.info(f"DEBUG appel {calls[0]} {name} = {list(v)[:2]}")
                        calls[0] += 1
                        return orig_select(batch, *a, **kw)

                    policy.select_action = debug_select
                pre, post = make_pre_post_processors(
                    policy_cfg=cfg.policy, pretrained_path=cfg.policy.pretrained_path,
                    pretrained_revision=cfg.policy.pretrained_revision,
                    preprocessor_overrides={"device_processor": {"device": str(policy.config.device)},
                                            "rename_observations_processor": {"rename_map": cfg.rename_map}})

            instr = [build_instruction(cond, t, base_instr) for t in tasks for _ in range(k)]
            env = ConcatVectorEnv(subenvs, instr, vision=cond.get("vision"))
            frames = []
            seeds = [cfg.seed + i for _ in tasks for i in range(k)]  # lerobot-eval : graine + rang de l'épisode
            t0 = time.time()
            amp = torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext()
            with torch.no_grad(), amp:
                data = rollout(env=env, policy=policy, env_preprocessor=env_pre, env_postprocessor=env_post,
                               preprocessor=pre, postprocessor=post, seeds=seeds,
                               max_episode_steps=cfg.eval.max_episode_steps,
                               render_callback=None if videos == "none" else (lambda e: frames.append(e.call("render"))))
            dt = time.time() - t0
            given = list(env.call("task_description"))
            fps = env.metadata.get("render_fps", 20)
        finally:
            close_envs(envs)

        n_steps = data["done"].shape[1]
        done_idx = torch.argmax(data["done"].to(int), dim=1)
        mask = (torch.arange(n_steps)[None, :] <= (done_idx + 1)[:, None]).int()
        success = (data["success"] * mask).any(dim=1)

        writers, j = [], 0
        with open(episodes_path, "a") as f:
            for t in tasks:
                for i in range(k):
                    ok = bool(success[j])
                    f.write(json.dumps({
                        "key": key(cond, t, i), "condition": cond["name"], "task_id": t, "init_state": i,
                        "base_instruction": base_instr[t], "instruction": given[j], "vision": cond.get("vision"), "success": ok,
                        "steps": int(done_idx[j]) + 1, "seed": seeds[j], "wave_s": round(dt, 1)},
                        ensure_ascii=False) + "\n")
                    if frames and (videos == "all" or not ok):
                        vdir = out_dir / "videos"
                        vdir.mkdir(exist_ok=True)
                        clip = [step[j] for step in frames[: int(done_idx[j]) + 2]]
                        path = vdir / f"{cond['name']}_t{t}_i{i}_{'ok' if ok else 'fail'}.mp4"
                        th = threading.Thread(target=write_video, args=(str(path), clip, fps))
                        th.start()
                        writers.append(th)
                    j += 1
        for th in writers:
            th.join()
        logging.info(f"Lot {w + 1}/{len(todo)} [{cond['name']}] tâches {tasks} : {int(success.sum())}/{len(success)} réussis "
                     f"en {dt:.0f} s ; total {len(done_keys(episodes_path))}")


if __name__ == "__main__":
    init_logging()
    register_third_party_plugins()
    main()