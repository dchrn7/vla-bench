"""Test de « l'autre bol » (hypothèse H0b) : la politique comprend-elle l'instruction, ou récite-t-elle la tâche ?

Chaque scène de LIBERO-Spatial contient deux bols noirs identiques. On garde la scène et on demande le deuxième
bol, avec une phrase déjà vue à l'entraînement dans une autre tâche. Le succès porte alors sur ce deuxième bol.
On note aussi quel bol le robot approche, soulève et pose.

Même protocole que eval_instructions.py : K premiers états initiaux de chaque tâche, simulateurs neufs, boucle
rollout() de LeRobot, un épisode = une ligne de episodes.jsonl, relance = reprise. Un résumé s'affiche à la fin.

Usage (dans .venv) :
    VLA_OUT=~/vla-bench/outputs/other_bowl_smolvla VLA_K=3 VLA_BATCH=12 \\
    python scripts/eval_other_bowl.py --policy.path=HuggingFaceVLA/smolvla_libero \\
        --env.type=libero --env.task=libero_spatial

Variables d'environnement :
    VLA_OUT     dossier de sortie (obligatoire)
    VLA_BOWL    other (défaut) : instruction et succès sur l'autre bol ; usual : tâche d'origine (contrôle du suivi)
    VLA_WORDING train (défaut) : phrase d'entraînement ; beside : « next to » -> « beside » et « on » -> « on top of » ;
                closest : « next to » -> « closest to » (tâches 0, 1, 2 et 8 seulement)
    VLA_TASKS   tâches à jouer, par exemple 0,1,2,8 (défaut : toutes)
    VLA_K       états initiaux par tâche (défaut : 3)
    VLA_BATCH   épisodes par lot (défaut : 9)
    VLA_VIDEOS  1 : enregistre une vidéo par épisode (défaut : 0)
"""

import collections
import json
import logging
import os
import sys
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

# Chaque scène de LIBERO-Spatial contient deux bols noirs identiques. Emplacement du
# bol demandé -> emplacement de l'autre bol (lu dans les fichiers BDDL) ; les deux sont des phrases d'entraînement.
OTHER_BOWL = {
    "between_the_plate_and_the_ramekin": "next_to_the_ramekin",
    "next_to_the_ramekin": "next_to_the_cookie_box",
    "from_table_center": "next_to_the_plate",
    "on_the_cookie_box": "on_the_wooden_cabinet",
    "in_the_top_drawer_of_the_wooden_cabinet": "on_the_wooden_cabinet",
    "on_the_ramekin": "on_the_cookie_box",
    "next_to_the_cookie_box": "on_the_stove",
    "on_the_stove": "on_the_wooden_cabinet",
    "next_to_the_plate": "next_to_the_ramekin",
    "on_the_wooden_cabinet": "on_the_stove",
}
USUAL, OTHER = "akita_black_bowl_1", "akita_black_bowl_2"


WORDINGS = {
    "train": {},
    "beside": {"next to ": "beside ", "on ": "on top of "},
    "closest": {"next to ": "closest to "},
}


def other_bowl_instruction(instruction, wording="train"):
    """« pick up the black bowl X and place it on the plate » -> la même phrase avec l'emplacement de l'autre bol."""
    head, tail = "pick up the black bowl ", " and place it on the plate"
    if not (instruction.startswith(head) and instruction.endswith(tail)):
        raise ValueError(f"instruction inattendue : {instruction}")
    place = instruction[len(head) : -len(tail)].replace(" ", "_")
    other = OTHER_BOWL[place].replace("_", " ")
    if wording != "train":
        old = next((w for w in WORDINGS[wording] if other.startswith(w)), None)
        if old is None:
            raise ValueError(f"formulation {wording} non définie pour « {other} »")
        other = WORDINGS[wording][old] + other[len(old) :]
    return head + other + tail


class BowlTracker:
    """Suit les deux bols à chaque pas ; avec swap_goal, le succès porte sur l'autre bol.

    Appelé par rollout() après reset() puis après chaque pas (render_callback). Mesures par épisode :
      approached : premier bol dont la pince passe à moins de 8 cm (le plus proche des deux à cet instant) ;
      lifted     : premier bol soulevé d'au moins 3 cm ;
      placed     : bols vus posés sur l'assiette.
    """

    NEAR, LIFT = 0.08, 0.03

    def __init__(self, subenvs, swap_goal):
        self.subenvs, self.swap_goal, self.state = subenvs, swap_goal, None

    def __call__(self, _env=None):
        sims = [e._env.env for sub in self.subenvs for e in sub._envs]
        first = self.state is None
        if first:
            self.state = [{"approached": None, "lifted": None, "placed": []} for _ in sims]
            self._z0 = [{b: self._pos(s, b)[2] for b in (USUAL, OTHER)} for s in sims]
        for s, st, z0 in zip(sims, self.state, self._z0):
            if first and self.swap_goal:
                goal = [[OTHER if x == USUAL else x for x in g] for g in s.parsed_problem["goal_state"]]
                if goal == s.parsed_problem["goal_state"]:
                    raise ValueError(f"but inattendu : {goal}")
                s.parsed_problem["goal_state"] = goal
            grip = s.sim.data.site_xpos[s.robots[0].eef_site_id]
            dist = {b: float(((self._pos(s, b) - grip) ** 2).sum() ** 0.5) for b in (USUAL, OTHER)}
            near = min(dist, key=dist.get)
            if st["approached"] is None and dist[near] < self.NEAR:
                st["approached"] = near
            for b in (USUAL, OTHER):
                if st["lifted"] is None and self._pos(s, b)[2] - z0[b] > self.LIFT:
                    st["lifted"] = b
                if b not in st["placed"] and s._eval_predicate(["on", b, "plate_1"]):
                    st["placed"].append(b)

    @staticmethod
    def _pos(s, name):
        return s.sim.data.body_xpos[s.obj_body_id[name]]

    def result(self, j):
        name = {USUAL: "habituel", OTHER: "autre", None: None}
        st = self.state[j]
        return {"approached": name[st["approached"]], "lifted": name[st["lifted"]], "placed": [name[b] for b in st["placed"]]}

def load_rows(path):
    return [json.loads(line) for line in open(path) if line.strip()] if path.exists() else []


def summary(rows):
    n = len(rows)
    lines = [f"RÉSUMÉ : {sum(r['success'] for r in rows)}/{n} réussis"]
    for label, k in (("approché en premier", "approached"), ("soulevé en premier", "lifted")):
        c = collections.Counter(r[k] or "aucun" for r in rows)
        lines.append(f"  {label:<20} autre {c['autre']:>2} | habituel {c['habituel']:>2} | aucun {c['aucun']:>2}")
    c = collections.Counter(b for r in rows for b in r["placed"])
    lines.append(f"  {'posé sur l’assiette':<20} autre {c['autre']:>2} | habituel {c['habituel']:>2}")
    by_task = collections.Counter(r["task_id"] for r in rows if r["success"])
    lines.append(f"  réussis par tâche    {dict((t, by_task[t]) for t in sorted({r['task_id'] for r in rows}))}")
    mark = {"autre": "A", "habituel": "H", None: "-"}
    lines.append("  par épisode (A = bol demandé, H = habituel, - = aucun, * = réussi)")
    for t in sorted({r["task_id"] for r in rows}):
        v = sorted((r for r in rows if r["task_id"] == t), key=lambda r: r["init_state"])
        seq = " ".join(mark[r["approached"]] + ("*" if r["success"] else " ") for r in v)
        lines.append(f"    {t:<3}{seq}  {v[0]['instruction']}")
    return "\n".join(lines)


@parser.wrap()
def main(cfg: EvalPipelineConfig):
    out_dir = Path(os.path.expanduser(os.environ["VLA_OUT"]))
    bowl = os.environ.get("VLA_BOWL", "other")
    wording = os.environ.get("VLA_WORDING", "train")
    k = int(os.environ.get("VLA_K", 3))
    per_wave = max(1, int(os.environ.get("VLA_BATCH", 9)) // k)  # tâches par lot
    videos = os.environ.get("VLA_VIDEOS", "0") == "1"
    if bowl not in ("other", "usual"):
        raise ValueError("VLA_BOWL doit valoir other ou usual")
    if wording not in WORDINGS or (bowl == "usual" and wording != "train"):
        raise ValueError("VLA_WORDING doit valoir train, beside ou closest, et train avec VLA_BOWL=usual")
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = out_dir / "episodes.jsonl"

    base_instr = [" ".join(n.split("_")) for n in json.load(open(REPO / "configs/spatial_base.json"))]
    tasks_all = [int(t) for t in os.environ.get("VLA_TASKS", "").split(",") if t] or list(range(len(base_instr)))
    instr = {t: other_bowl_instruction(base_instr[t], wording) if bowl == "other" else base_instr[t] for t in tasks_all}
    name = bowl if wording == "train" else f"{bowl}-{wording}"  # préfixe des clés et des vidéos
    done = {r["key"] for r in load_rows(episodes_path)}
    waves = [tasks_all[s : s + per_wave] for s in range(0, len(tasks_all), per_wave)]
    todo = [ts for ts in waves if not all(f"{name}|{t}|{i}" in done for t in ts for i in range(k))]
    logging.info(f"bol {name} : {len(instr)} tâches x {k} états initiaux ; {len(todo)}/{len(waves)} lots à faire")

    device = get_safe_torch_device(cfg.policy.device, log=True)
    torch.backends.cudnn.benchmark = True
    set_seed(cfg.seed)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=cfg.env, policy_cfg=cfg.policy)
    policy = pre = post = None

    for w, tasks in enumerate(todo):
        cfg.env.task_ids = tasks
        envs = make_env(cfg.env, n_envs=k)  # K simulateurs par tâche : états initiaux 0..K-1
        try:
            subenvs = [envs[cfg.env.task][t] for t in tasks]
            if policy is None:
                descriptor = getattr(subenvs[0], "descriptor", None)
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

            env = ConcatVectorEnv(subenvs, [instr[t] for t in tasks for _ in range(k)])
            track, frames = BowlTracker(subenvs, swap_goal=bowl == "other"), []

            def on_step(e):  # appelé par rollout() après reset() puis après chaque pas
                track(e)
                if videos:
                    frames.append(e.call("render"))

            seeds = [cfg.seed + i for _ in tasks for i in range(k)]  # comme eval_instructions.py
            t0 = time.time()
            amp = torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext()
            with torch.no_grad(), amp:
                data = rollout(env=env, policy=policy, env_preprocessor=env_pre, env_postprocessor=env_post,
                               preprocessor=pre, postprocessor=post, seeds=seeds,
                               max_episode_steps=cfg.eval.max_episode_steps, render_callback=on_step)
            dt = time.time() - t0
            given = list(env.call("task_description"))
            fps = env.metadata.get("render_fps", 20)
        finally:
            close_envs(envs)

        # Même règle de succès que lerobot-eval : un succès avant la fin de l'épisode.
        done_idx = torch.argmax(data["done"].to(int), dim=1)
        mask = (torch.arange(data["done"].shape[1])[None, :] <= (done_idx + 1)[:, None]).int()
        success = (data["success"] * mask).any(dim=1)

        with open(episodes_path, "a") as f:
            for j, (t, i) in enumerate((t, i) for t in tasks for i in range(k)):
                ok = bool(success[j])
                f.write(json.dumps({
                    "key": f"{name}|{t}|{i}", "bowl": bowl, "wording": wording, "task_id": t, "init_state": i,
                    "base_instruction": base_instr[t], "instruction": given[j], "success": ok, **track.result(j),
                    "steps": int(done_idx[j]) + 1, "seed": seeds[j], "wave_s": round(dt, 1)}, ensure_ascii=False) + "\n")
                if videos:
                    (out_dir / "videos").mkdir(exist_ok=True)
                    clip = [step[j] for step in frames[: int(done_idx[j]) + 2]]
                    write_video(str(out_dir / "videos" / f"{name}_t{t}_i{i}_{'ok' if ok else 'fail'}.mp4"), clip, fps)
        logging.info(f"Lot {w + 1}/{len(todo)} tâches {tasks} : {int(success.sum())}/{len(success)} réussis en {dt:.0f} s")

    text = summary(load_rows(episodes_path))
    (out_dir / "resume.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    init_logging()
    register_third_party_plugins()
    main()