"""Action expert: turns what the VLM understood into 50 actions.

    VLM outputs  [B, N, 960] ───(K, V)───┐
    robot state  [B, 8]  ──┐             │
    time t       [B, 1]  ──┤ condition   │
                           ▼             ▼
    x_t [B, 50, 7] → 6 × Block( self-attention → cross-attention to the VLM → MLP ) → [B, 50, 7]

Two modes, same network:
    regression : no noise, no time; the expert outputs the actions directly, in one call
    flow       : noise at t = 1, actions at t = 0; the expert outputs a velocity
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def encode_time(t, dim):
    """Turn t [B, 1] into a vector [B, dim]: sines and cosines with several periods."""
    freq = torch.exp(torch.linspace(math.log(2 * math.pi / 4.0), math.log(2 * math.pi / 4e-3), dim // 2, device=t.device))
    return torch.cat((torch.sin(t * freq), torch.cos(t * freq)), dim=-1)


class Attention(nn.Module):
    """Multi-head attention. Q comes from x; K and V come from `source` (x itself, or the VLM)."""

    def __init__(self, dim, source_dim, n_heads):
        super().__init__()
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(source_dim, dim)
        self.v_proj = nn.Linear(source_dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x, source, mask=None):
        """x [B, T, dim], source [B, N, source_dim], mask [B, N] (True = attend) → [B, T, dim]"""
        B, T, dim = x.size()
        N = source.size(1)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(source).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(source).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
        if mask is not None:
            mask = mask.view(B, 1, 1, N)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(B, T, dim)
        return self.out_proj(out)


class Block(nn.Module):
    """Three pre-norm residual sub-layers: between actions, towards the VLM, then the MLP."""

    def __init__(self, dim, vlm_dim, n_heads):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.self_attn = Attention(dim, dim, n_heads)
        self.cross_attn = Attention(dim, vlm_dim, n_heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, vlm, mask):
        y = self.norm1(x)
        x = x + self.self_attn(y, y)
        x = x + self.cross_attn(self.norm2(x), vlm, mask)
        x = x + self.mlp(self.norm3(x))
        return x


class Expert(nn.Module):
    def __init__(self, mode, dim=512, n_blocks=6, n_heads=8, vlm_dim=960, state_dim=8, action_dim=7, horizon=50):
        super().__init__()
        assert mode in ("regression", "flow")
        self.mode, self.dim, self.horizon, self.action_dim = mode, dim, horizon, action_dim
        self.vlm_norm = nn.LayerNorm(vlm_dim)
        self.position = nn.Parameter(torch.randn(1, horizon, dim) * 0.02)  # tells each action its rank, 0 to 49
        self.state_in = nn.Linear(state_dim, dim)
        self.action_in = nn.Linear(action_dim, dim)
        self.time_in = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList([Block(dim, vlm_dim, n_heads) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(dim)
        self.action_out = nn.Linear(dim, action_dim)

    def forward(self, vlm, mask, state, x_t=None, t=None):
        """vlm [B, N, 960], mask [B, N], state [B, 8], x_t [B, 50, 7], t [B, 1] → [B, 50, 7]

        In regression mode x_t and t are None: the only inputs are the position and the state.
        """
        x = self.position + self.state_in(state)[:, None]
        if self.mode == "flow":
            x = x + self.action_in(x_t)
            x = x + self.time_in(encode_time(t, self.dim))[:, None]
        vlm = self.vlm_norm(vlm)
        for block in self.blocks:
            x = block(x, vlm, mask)
        return self.action_out(self.norm(x))


def sample_t(n, device):
    """Time sampling: Beta(1.5, 1), more often close to the noise."""
    return torch.distributions.Beta(1.5, 1.0).sample((n, 1)).to(device) * 0.999 + 0.001


def compute_loss(expert, vlm, mask, state, actions, valid):
    """actions [B, 50, 7]; valid [B, 50]: False for actions past the end of the demonstration."""
    if expert.mode == "regression":
        error = (expert(vlm, mask, state) - actions) ** 2
    else:
        eps, t = torch.randn_like(actions), sample_t(len(actions), actions.device)
        x_t = t[:, None] * eps + (1 - t[:, None]) * actions
        error = (expert(vlm, mask, state, x_t, t) - (eps - actions)) ** 2
    return error[valid].mean()


@torch.no_grad()
def generate(expert, vlm, mask, state, n_steps=10):
    """Return 50 actions [B, 50, 7]. In flow mode: n_steps Euler steps, from t = 1 (noise) to t = 0."""
    if expert.mode == "regression":
        return expert(vlm, mask, state)
    x = torch.randn(len(state), expert.horizon, expert.action_dim, device=state.device)
    dt = -1 / n_steps
    for i in range(n_steps):
        t = torch.full((len(x), 1), 1 - i / n_steps, device=x.device)
        x = x + dt * expert(vlm, mask, state, x, t)
    return x
