"""Deterministic CPU comparisons with matched starts and shot draws."""

from copy import deepcopy

import numpy as np
import torch

from .arena import PLANES, Arena
from .rivals import Rivals
from .starts import MERGE

LABELS = "WLBCTGF"


def outcome(info, trunc):
    k = info["killed"]
    code = torch.full_like(trunc, 6, dtype=torch.long)
    for i, mask in (
        (4, trunc),
        (5, info["dead"].any(1)),
        (0, k[:, 1]),
        (1, k[:, 0]),
        (2, k.all(1)),
        (3, info["coll"]),
    ):
        code = torch.where(mask, i, code)
    return code


NEAR, BEHIND, AIMED, HOLD, WINDOW, KEEP, REST = 150.0, -0.5, 0.8660254, 5, 80, 3, 5


def chased(P, F):
    """Return a mask for aircraft with a pursuer on their tail."""
    d = P.flip(1) - P
    r = d.norm(dim=-1).clamp_min(1.0)
    own = (d * F).sum(-1) / r
    return (r < NEAR) & (own < BEHIND) & (own.flip(1) > AIMED)


class Swap:
    """Count reversals held for three ticks within eight seconds of a sustained chase."""

    def __init__(self, n, device="cpu"):
        z = torch.zeros(n, 2, dtype=torch.long, device=device)
        self.held, self.kept, self.left, self.rest = z.clone(), z.clone(), z.clone(), z.clone()

    def update(self, P, F, alive=None):
        me = chased(P, F)
        if alive is not None:
            me = me & alive[:, None]
        he = me.flip(1)

        watching = self.left > 0
        self.kept = torch.where(watching & he, self.kept + 1, torch.zeros_like(self.kept))
        done = watching & (self.kept >= KEEP)
        self.left = torch.where(done, torch.zeros_like(self.left), (self.left - 1).clamp_min(0))
        over = watching & (self.left == 0)
        idle = ~watching & (self.rest == 0)
        self.held = torch.where(idle & me, self.held + 1, torch.zeros_like(self.held))
        begun = idle & (self.held >= HOLD)
        self.left = torch.where(begun, torch.full_like(self.left, WINDOW), self.left)
        self.held = torch.where(begun, torch.zeros_like(self.held), self.held)
        self.kept = torch.where(done | begun, torch.zeros_like(self.kept), self.kept)
        self.rest = torch.where(
            over, torch.full_like(self.rest, REST), (self.rest - 1).clamp_min(0)
        )
        return begun, done


def _play(world, pilots, rival, seed):
    n = world.B
    draws = torch.Generator().manual_seed(seed + 5000000)
    rules = Rivals(world.plane[:, 1], torch.arange(n) + seed)
    result = torch.full((n,), -1)
    swaps = Swap(n)
    totals = torch.zeros(n, dtype=torch.long)
    for _ in range(world.limit):
        obs = world.view()
        if not torch.isfinite(obs).all():
            raise FloatingPointError("Nonfinite exam observation")
        own = torch.cat(
            [net(block) for net, block in zip(pilots, obs[:, 0].chunk(len(pilots)), strict=True)]
        )
        other = rules(obs[:, 1])
        for name, net in rival.items():
            rows = world.plane[:, 1] == PLANES.index(name)
            other[rows] = net(obs[rows, 1])
        noise = torch.rand(2, 2, n, 2, generator=draws)
        _, done, tr, info = world.step(torch.stack((own, other), 1), noise)
        live = result < 0
        alive = (world.hp > 0).all(1) & ~info["coll"] & ~info["dead"].any(1)
        _, swapped = swaps.update(world.P, world.M[..., 1], live & alive)
        totals += swapped[:, 0]
        result = torch.where(live & (done | tr), outcome(info, tr), result)
        if (result >= 0).all():
            break
    if (result < 0).any():
        raise RuntimeError("Incomplete exam")
    return "".join(LABELS[i] for i in result.tolist()), int(totals.sum())


def _stats(old, new):
    rng = np.random.default_rng(76319)
    stats = {}
    for code in ("W", "C"):
        diff = np.array([int(b == code) - int(a == code) for a, b in zip(old, new, strict=True)])
        n = len(diff)
        draws = rng.multinomial(n, np.bincount(diff + 1, minlength=3) / n, size=20000)
        low, high = np.quantile((draws[:, 2] - draws[:, 0]) / n, [0.025, 0.975])
        stats[code] = dict(
            old=old.count(code),
            new=new.count(code),
            gain=float(diff.mean()),
            interval=(float(low), float(high)),
        )
    return stats


@torch.inference_mode()
def paired_exam(
    old, new, *, plane="hydra", per_rival=4, seconds=180.0, seed=13, start="merge", rivals=None
):
    """Compare two policies on each aircraft. Gains and paired 95% intervals are fractions."""
    if per_rival < 1:
        raise ValueError("At least one fight per rival is required")
    role = ("merge", "chased", "chasing").index(start)
    foe = torch.arange(6).repeat_interleave(per_rival)
    pairs = torch.stack((torch.full_like(foe, PLANES.index(plane)), foe), 1)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        world = Arena(pairs, seconds, starts=MERGE, roles=torch.full_like(foe, role))
        world.model = torch.arange(len(foe)) % per_rival % 4
        frozen = {name: deepcopy(net).cpu().eval() for name, net in (rivals or {}).items()}

        def trial(net):
            # Each copy starts with identical lag buffers, contact sizes and model choices.
            e = deepcopy(world)
            policy = deepcopy(net).cpu().eval()
            return _play(e, [policy], frozen, seed)

        before, old_swaps = trial(old)
        after, new_swaps = trial(new)
    return dict(
        old=before,
        new=after,
        swaps=(old_swaps, new_swaps),
        all=_stats(before, after),
        by_rival={
            name: _stats(before[i : i + per_rival], after[i : i + per_rival])
            for i, name in zip(range(0, len(foe), per_rival), PLANES)
        },
    )


@torch.inference_mode()
def round_robin(pilots, *, per_pair=4, seconds=180.0, seed=13):
    """Return all 36 ordered match-ups for a mapping of aircraft names to policies."""
    if per_pair < 1:
        raise ValueError("At least one fight per pairing is required")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        nets = {k: deepcopy(pilots[k]).cpu().eval() for k in PLANES}
        pair = torch.cartesian_prod(torch.arange(6), torch.arange(6)).repeat_interleave(per_pair, 0)
        e = Arena(pair, seconds, starts=MERGE)
        seq, _ = _play(e, list(nets.values()), nets, seed)
        return {
            (a, b): seq[i : i + per_pair]
            for i, (a, b) in zip(
                range(0, len(seq), per_pair), ((a, b) for a in PLANES for b in PLANES)
            )
        }
