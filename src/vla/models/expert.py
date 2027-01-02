"""L'expert d'action : transforme ce que le VLM a compris en 50 actions.

    sorties du VLM [B, N, 960] ──(K, V)──┐
    état du robot  [B, 8]  ──┐           │
    instant t      [B, 1]  ──┤ condition │
                             ▼           ▼
    x_t [B, 50, 7] → 6 × Bloc( attention entre actions → attention vers le VLM → MLP ) → [B, 50, 7]

Deux modes, avec le même réseau :
    regression : pas de bruit, pas de temps, l'expert sort directement les actions en un appel
    flow       : conventions de SmolVLA, bruit à t = 1, actions à t = 0, l'expert sort une vitesse
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def encoder_temps(t, dim):
    """FOURNI. Transforme t [B, 1] en vecteur [B, dim] : des sinus et cosinus de plusieurs périodes."""
    freq = torch.exp(torch.linspace(math.log(2 * math.pi / 4.0), math.log(2 * math.pi / 4e-3), dim // 2, device=t.device))
    return torch.cat((torch.sin(t * freq), torch.cos(t * freq)), dim=-1)


class Attention(nn.Module):
    """Attention à plusieurs têtes. Q vient de x ; K et V viennent de `source` (x lui-même, ou le VLM)."""

    def __init__(self, dim, dim_source, n_tetes):
        super().__init__()
        self.n_tetes, self.dim_tete = n_tetes, dim // n_tetes
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim_source, dim)
        self.v_proj = nn.Linear(dim_source, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, source, masque=None):
        """x [B, T, dim], source [B, N, dim_source], masque [B, N] (True = à regarder) → [B, T, dim]"""
        # À TOI 1 : comme LMAttention, sans RoPE ni cache
        #   q vient de x, k et v viennent de source ; découper en têtes : [B, n_tetes, T ou N, dim_tete]
        #   masque [B, N] → [B, 1, 1, N], puis F.scaled_dot_product_attention(..., attn_mask=masque)
        #   recoller les têtes, puis out_proj
        B,T,dim = x.size()
        B,N,dim_source = source.size()
        q = self.q_proj(x).view(B,T,self.n_tetes,self.dim_tete).transpose(1,2)
        k = self.k_proj(source).view(B,N,self.n_tetes,self.dim_tete).transpose(1,2)
        v = self.v_proj(source).view(B,N,self.n_tetes,self.dim_tete).transpose(1,2)
        if masque is not None: 
            masque = masque.view(B,1,1,N)
        scores = F.scaled_dot_product_attention(q,k,v,attn_mask = masque)
        scores = scores.transpose(1,2).contiguous().view(B,T,dim)
        scores = self.out_proj(scores)
        return scores


class Bloc(nn.Module):
    def __init__(self, dim, dim_vlm, n_tetes):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.self_attn = Attention(dim, dim, n_tetes)
        self.cross_attn = Attention(dim, dim_vlm, n_tetes)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, vlm, masque):
        """Trois sous-couches résiduelles : entre actions, vers le VLM, puis le MLP."""
        # À TOI 2 : x = x + sous_couche(norme(x)), trois fois
        #   self_attn : les actions se regardent entre elles (pas de masque)
        #   cross_attn : les actions regardent le VLM (avec le masque)
        #   mlp
        y = self.norm1(x)
        x = x + self.self_attn(y,y,masque=None)
        x = x + self.cross_attn(self.norm2(x),vlm,masque)
        x = x + self.mlp(self.norm3(x))
        return x


class Expert(nn.Module):
    def __init__(self, mode, dim=512, n_blocs=6, n_tetes=8, dim_vlm=960, dim_etat=8, dim_action=7, horizon=50):
        super().__init__()
        assert mode in ("regression", "flow")
        self.mode, self.dim, self.horizon, self.dim_action = mode, dim, horizon, dim_action
        self.norme_vlm = nn.LayerNorm(dim_vlm)
        self.position = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)  # dit à chaque action son rang, de 0 à 49
        self.entree_etat = nn.Linear(dim_etat, dim)
        self.entree_action = nn.Linear(dim_action, dim)
        self.entree_temps = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocs = nn.ModuleList([Bloc(dim, dim_vlm, n_tetes) for _ in range(n_blocs)])
        self.norme = nn.LayerNorm(dim)
        self.sortie = nn.Linear(dim, dim_action)

    def forward(self, vlm, masque, etat, x_t=None, t=None):
        """vlm [B, N, 960], masque [B, N], etat [B, 8], x_t [B, 50, 7], t [B, 1] → [B, 50, 7]

        En régression, x_t et t valent None : l'entrée, c'est seulement la position et l'état.
        """
        # À TOI 3
        #   départ : self.position + l'état projeté ([B, dim] → [B, 1, dim] pour l'ajouter aux 50 actions)
        #   en flow seulement : ajouter x_t projeté, et le temps (encoder_temps, puis entree_temps)
        #   normaliser vlm, passer dans les blocs, puis norme et sortie
        B,N,dim_vlm = vlm.size()
        x = self.position + self.entree_etat(etat).view(B,1,self.dim)
        if self.mode == "flow" : #flow
            x = self.entree_action(x_t) + x 
            x = self.entree_temps(encoder_temps(t, self.dim))[:, None] + x 
        vlm_norml = self.norme_vlm(vlm)
        for b in self.blocs:
           x = b(x,vlm_norml,masque=masque)
        x = self.sortie(self.norme(x))
        return x 



def tirer_t(n, device):
    """FOURNI. Le tirage de SmolVLA : Beta(1,5 ; 1), plus souvent près du bruit."""
    return torch.distributions.Beta(1.5, 1.0).sample((n, 1)).to(device) * 0.999 + 0.001


def calcul_loss(expert, vlm, masque, etat, actions, valide):
    """actions [B, 50, 7] ; valide [B, 50] : False pour les actions après la fin de la démonstration."""
    # À TOI 4 : erreur au carré, de forme [B, 50, 7], sans faire la moyenne
    #   régression : l'expert contre les actions
    #   flow : comme ton notebook 02 (eps, t, mélange, vitesse, cible). t [B, 1] → t[:, None] pour multiplier les actions
    if expert.mode == "regression":
        erreur = (expert(vlm, masque, etat) - actions) ** 2
    else:
        eps, t = torch.randn_like(actions), tirer_t(len(actions), actions.device)
        x_t = t[:, None] * eps + (1 - t[:, None]) * actions
        erreur = (expert(vlm, masque, etat, x_t, t) - (eps - actions)) ** 2
    return erreur[valide].mean()


@torch.no_grad()
def generer(expert, vlm, masque, etat, n_pas=10):
    """Rend 50 actions [B, 50, 7]. En flow : n_pas pas d'Euler, de t = 1 (bruit) à t = 0."""
    # À TOI 5
    #   régression : un seul appel
    #   flow : comme generer dans ton notebook 02, en partant d'un bruit [B, 50, 7]
    if expert.mode == "regression":
        return expert(vlm, masque, etat)
    else: 
        x = torch.randn(len(etat), expert.horizon, expert.dim_action, device=etat.device)
        dt = - 1 / n_pas
        for i in range(n_pas):
            t = torch.full((len(x), 1), 1 - i / n_pas, device=x.device)
            x = x + dt*expert(vlm,masque, etat, x,t)
        return x