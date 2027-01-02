"""Check expert.py piece by piece. Usage: python tests/check_expert.py"""
import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import expert as ex  # noqa: E402

torch.manual_seed(0)
B, N = 4, 20
vlm, state = torch.randn(B, N, 960), torch.randn(B, 8)
mask = torch.ones(B, N, dtype=torch.bool)
mask[:, 15:] = False
tiny = dict(dim=64, n_blocks=2, n_heads=4)


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def attention():
    a = ex.Attention(64, 960, 4)
    x = torch.randn(B, 50, 64)
    q, k, v = (p.view(B, -1, 4, 16).transpose(1, 2) for p in (a.q_proj(x), a.k_proj(vlm), a.v_proj(vlm)))
    weights = (q @ k.transpose(-2, -1) / 4).masked_fill(~mask[:, None, None], -torch.inf).softmax(-1)
    expected = a.out_proj((weights @ v).transpose(1, 2).reshape(B, 50, 64))
    check(torch.allclose(a(x, vlm, mask), expected, atol=1e-5), "wrong values: where do Q, K and V come from? is the mask used?")
    check(a(x, vlm).shape == (B, 50, 64), "must also work without a mask")


def block():
    b = ex.Block(64, 960, 4)
    x = torch.randn(B, 50, 64)
    h = b.norm1(x)
    h = x + b.self_attn(h, h)
    h = h + b.cross_attn(b.norm2(h), vlm, mask)
    check(torch.allclose(b(x, vlm, mask), h + b.mlp(b.norm3(h)), atol=1e-5), "expected order: self_attn, cross_attn, mlp, pre-norm residual")


def expert():
    for mode in ("regression", "flow"):
        e = ex.Expert(mode, **tiny)
        extra = (torch.randn(B, 50, 7), torch.rand(B, 1)) if mode == "flow" else ()
        y = e(vlm, mask, state, *extra)
        check(y.shape == (B, 50, 7), f"{mode}: wrong output shape {tuple(y.shape)}")
        check(not torch.allclose(y, e(vlm + torch.randn_like(vlm), mask, state, *extra)), f"{mode}: ignores the VLM")
        check(not torch.allclose(y, e(vlm, mask, state + 1, *extra)), f"{mode}: ignores the robot state")
        check(not torch.allclose(y[:, 0], y[:, 1]), f"{mode}: all actions are identical (position forgotten?)")
        if extra:
            check(not torch.allclose(y, e(vlm, mask, state, extra[0] + 1, extra[1])), "flow: ignores x_t")
            check(not torch.allclose(y, e(vlm, mask, state, extra[0], extra[1] / 2)), "flow: ignores the time")


class Oracle:
    """A fake expert whose right answer is known: go to `goal`."""
    horizon, action_dim = 50, 7

    def __init__(self, mode, goal):
        self.mode, self.goal, self.times = mode, goal, []

    def __call__(self, vlm, mask, state, x_t=None, t=None):
        if self.mode == "regression":
            return self.goal
        self.times.append(t.reshape(-1)[0].item())
        return (x_t - self.goal) / t[:, :, None]


class Constant(Oracle):
    """A velocity of 1 everywhere: every point must move back by exactly 1."""

    def __call__(self, vlm, mask, state, x_t=None, t=None):
        self.times.append(x_t.clone())
        return torch.ones_like(x_t)


def loss():
    goal, valid = torch.randn(B, 50, 7), torch.ones(B, 50, dtype=torch.bool)
    for mode in ("regression", "flow"):
        for _ in range(5):
            value = ex.compute_loss(Oracle(mode, goal), vlm, mask, state, goal, valid)
            check(value.ndim == 0 and value < 1e-4, f"{mode}: the loss of a perfect expert should be 0: mix or target?")


def generation():
    goal = torch.randn(B, 50, 7)
    check(torch.allclose(ex.generate(Oracle("regression", goal), vlm, mask, state), goal), "regression: return the expert's output")
    o = Oracle("flow", goal)
    y = ex.generate(o, vlm, mask, state, n_steps=10)
    check(len(o.times) == 10, f"{len(o.times)} calls instead of 10")
    check(abs(o.times[0] - 1) < 1e-5 and abs(o.times[-1] - 0.1) < 1e-5, "time must go from 1 to 0.1")
    check(torch.allclose(y, goal, atol=1e-3), "wrong arrival: sign of dt?")
    c = Constant("flow", goal)
    y = ex.generate(c, vlm, mask, state, n_steps=10)
    check(torch.allclose(y, c.times[0] - 1, atol=1e-4), "the whole path must add up to 1: multiplying by t instead of dt?")


def learning():
    data, valid = torch.randn(B, 50, 7).cumsum(1) / 7, torch.ones(B, 50, dtype=torch.bool)
    for mode in ("regression", "flow"):
        e = ex.Expert(mode, **tiny)
        opt = torch.optim.Adam(e.parameters(), 2e-3)
        for _ in range(400):
            value = ex.compute_loss(e, vlm, mask, state, data, valid)
            opt.zero_grad()
            value.backward()
            opt.step()
        error = (ex.generate(e, vlm, mask, state) - data).pow(2).mean().item()
        print(f"     {mode:<11} action error {error:.3f} (0 = perfect, {data.pow(2).mean():.2f} = nothing learned)")
        check(error < 0.1, f"{mode}: cannot memorise 4 examples")


for name, test in (("1. Attention", attention), ("2. Block", block), ("3. Expert.forward", expert), ("4. compute_loss", loss),
                   ("5. generate", generation), ("6. Memorise 4 examples", learning)):
    try:
        test()
        print(f"{name:<24} OK")
    except Exception as err:
        lines = [f.lineno for f in traceback.extract_tb(err.__traceback__) if Path(f.filename).name == "expert.py"]
        print(f"{name:<24} ERROR{f' line {lines[-1]}' if lines else ''}: {type(err).__name__} {str(err)[:160]}")
        sys.exit("Fix this error, then run again.")
print("ALL GOOD")
