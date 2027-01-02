"""Passe les démonstrations une seule fois dans le VLM gelé et enregistre ses sorties.

Le VLM ne change jamais : inutile de le recalculer à chaque passage. Entraîner l'expert devient rapide.
Usage : python precompute.py <pretrained_model de SmolVLA> <dossier de sortie> [--un_sur 2] [--max 0]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts.lerobot_train import _preprocess_dataset_batch
from models.vlm_features import etat_robot, sorties_vlm

N_TOKENS = 152  # 2 images x 64 + 24 pour la phrase

a = argparse.ArgumentParser()
a.add_argument("modele")
a.add_argument("sortie", type=Path)
a.add_argument("--un_sur", type=int, default=2, help="garde une image sur ... (deux images voisines se ressemblent)")
a.add_argument("--max", type=int, default=0, help="nombre maximal d'images, pour un essai")
a.add_argument("--batch", type=int, default=64)
a = a.parse_args()

cfg = TrainPipelineConfig.from_pretrained(a.modele)  # mêmes démonstrations et mêmes réglages que SmolVLA
donnees = make_dataset(cfg)
policy = SmolVLAPolicy.from_pretrained(a.modele).eval()
pre, _ = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=a.modele)
indices = list(range(0, len(donnees), a.un_sur))
if a.max:
    indices = indices[:: max(1, len(indices) // a.max)][: a.max]
n = len(indices)
a.sortie.mkdir(parents=True, exist_ok=True)
formes = {"vlm": ((n, N_TOKENS, 960), np.float16), "masque": ((n, N_TOKENS), np.bool_), "etat": ((n, 8), np.float32),
          "actions": ((n, 50, 7), np.float32), "valide": ((n, 50), np.bool_), "episode": ((n,), np.int64), "tache": ((n,), np.int64)}
f = {k: np.lib.format.open_memmap(a.sortie / f"{k}.npy", mode="w+", dtype=d, shape=s) for k, (s, d) in formes.items()}
lots = torch.utils.data.DataLoader(torch.utils.data.Subset(donnees, indices), batch_size=a.batch, num_workers=6)
debut = 0
for lot in lots:
    fin = debut + len(lot["episode_index"])
    f["episode"][debut:fin], f["tache"][debut:fin] = lot["episode_index"].reshape(-1), lot["task_index"].reshape(-1)
    f["valide"][debut:fin] = ~lot["pad.time.action"].bool()
    lot = _preprocess_dataset_batch(lot, donnees.meta.camera_keys, cfg.rename_map, pre)
    v, m = sorties_vlm(policy, lot)
    assert v.shape[1] <= N_TOKENS, f"phrase trop longue : {v.shape[1]} tokens"
    f["vlm"][debut:fin] = 0
    f["masque"][debut:fin] = False
    f["vlm"][debut:fin, : v.shape[1]] = v.half().cpu().numpy()
    f["masque"][debut:fin, : v.shape[1]] = m.cpu().numpy()
    f["etat"][debut:fin] = etat_robot(lot).cpu().numpy()
    f["actions"][debut:fin] = lot["action"].float().cpu().numpy()
    if debut // 6400 != fin // 6400 or fin == n:
        print(f"PRÉCALCUL {fin}/{n}", flush=True)
    debut = fin
assert debut == n and np.isfinite(f["vlm"][:: max(1, n // 200)]).all(), "sorties incomplètes ou infinies"
for x in f.values():
    x.flush()
(a.sortie / "fini.json").write_text(json.dumps({"n": n, "un_sur": a.un_sur, "modele": a.modele}))
print(f"PRÉCALCUL TERMINÉ : {n} images, {sum(x.nbytes for x in f.values()) / 1e9:.1f} Go", flush=True)
