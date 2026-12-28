"""PPO against fixed rivals and a rotating pool of older policies."""

import math
import os
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from uuid import uuid4

import torch
from torch.nn import functional as F

from .arena import PLANES, Arena
from .policy import Pilot, log_probability
from .rivals import Rivals

GAMMA = 0.995


@dataclass(frozen=True)
class Settings:
    plane: str = "hydra"
    batch: int = 16
    steps: int = 24
    seconds: float = 180.0
    seed: int = 7
    schedule: int = 1000
    rotate_every: int = 48

    def __post_init__(self):
        if (
            self.plane not in PLANES
            or self.batch < 8
            or min(self.steps, self.schedule, self.rotate_every) < 1
        ):
            raise ValueError("Choose a fleet aircraft, at least 8 fights and positive step counts")


def roster(config):
    """Allocate six fixed opponents, a scripted group and a rotating opponent."""
    kind = PLANES.index(config.plane)
    weights = (384, 384, 640, 640, 640, 640, 128, 640)
    quota = [config.batch * w / sum(weights) for w in weights]
    sizes = [max(1, int(q)) for q in quota]
    while sum(sizes) < config.batch:
        sizes[max(range(8), key=lambda j: quota[j] - sizes[j])] += 1
    while sum(sizes) > config.batch:
        sizes[max((j for j in range(8) if sizes[j] > 1), key=lambda j: sizes[j] - quota[j])] -= 1
    fixed = sum(sizes[:6])
    past = fixed + sizes[6]
    foes = torch.repeat_interleave(torch.tensor([0, 1, 2, 3, 4, 5, 0, kind]), torch.tensor(sizes))
    foes[fixed:past] = torch.tensor([1, 0, 3, 0, 1])[torch.arange(sizes[6]) % 5]
    # Groups of four cycle through all flight models. Only the scripted group skips chases.
    x = ((torch.arange(config.batch) // 4 + 0.5) * 0.6180339887498949) % 1
    roles = (x < 0.42).long() + (x < 0.13).long()
    roles[fixed:past] = 0
    return torch.stack((torch.full_like(foes, kind), foes), 1), roles, sizes[:6], past


def batches(n, size, device):
    return torch.randperm(n, device=device).tensor_split(math.ceil(n / size))


def advantage(reward, end, value, last):
    adv = torch.zeros_like(last)
    parts = []
    for r, x, v in zip(reversed(reward), reversed(end), reversed(value)):
        adv = r - v + GAMMA * (~x) * (last + 0.95 * adv)
        parts.append(adv)
        last = v
    return torch.stack(parts[::-1])


def guard(loss, kl):
    if not math.isfinite(loss) or not math.isfinite(kl) or kl > 0.30:
        raise FloatingPointError(f"Unstable PPO update (loss {loss:.5g}, KL {kl:.5g})")


class Trainer:
    rate, curious = 1e-4, 0.0015

    def __init__(self, config=Settings(), device="cpu", *, origin=None, rivals=None):
        self.config = config
        self.device = torch.device(device)
        torch.manual_seed(config.seed)
        self.net = (
            (Pilot() if origin is None else deepcopy(origin))
            .to(device)
            .requires_grad_(True)
            .train()
        )
        self.opt = torch.optim.Adam(self.net.parameters(), lr=self.rate, eps=1e-5, foreach=False)
        self.past = deepcopy(self.net).eval().requires_grad_(False)
        self.pool = []
        self.it = 0
        pair, roles, sizes, self.past_start = roster(config)
        self.blocks = {}
        offset = 0
        for name, size in zip(PLANES, sizes, strict=True):
            self.blocks[name] = slice(offset, offset + size)
            offset += size
        self.e = Arena(pair.to(device), config.seconds, training=True, roles=roles)
        self.scripts = Rivals(
            self.e.plane[:, 1], torch.arange(config.batch, device=device) + config.seed
        )
        self.rivals = {}
        for name, net in (rivals or {}).items():
            PLANES.index(name)
            self.rivals[name] = deepcopy(net).to(device).eval().requires_grad_(False)

    def play(self, x):
        a, lp = self.net.sample(x[:, 0])
        b = self.scripts(x[:, 1])
        for name, rival in self.rivals.items():
            block = self.blocks[name]
            b[block] = rival(x[block, 1])
        b[self.past_start :] = self.past(x[self.past_start :, 1])
        controls = torch.stack((self.net.controls(a), b), 1)
        return a, lp, self.net.value(x[:, 0]), self.e.step(controls)

    @torch.no_grad()
    def sample(self):
        obs, acts, logp, rewards, ends, values, alive = [], [], [], [], [], [], []
        e, net = self.e, self.net
        for _ in range(self.config.steps):
            x = e.view()
            o = x[:, 0]
            live = (e.hp > 0).all(1)
            a, lp, v, (r, d, tr, info) = self.play(x)
            pay = r[:, 0] - (e.ram - 1.5) * info["dead"][:, 0]
            end = d | tr
            timeout, reset = torch.stack((tr.any(), end.any())).tolist()
            if timeout:
                pay += GAMMA * net.value(e.view()[:, 0]) * tr
            for dest, item in zip(
                (obs, acts, logp, rewards, ends, values, alive), (o, a, lp, pay, end, v, live)
            ):
                dest.append(item)
            if reset:
                e.reset(end)
                self.scripts.reset(end)
        last = net.value(e.view()[:, 0])
        adv = advantage(rewards, ends, values, last)
        returns = adv + torch.stack(values)
        # Once either pilot is down the escape manoeuvre is automatic.
        mask = torch.stack(alive)
        if not mask.any():
            return None
        a = adv[mask]
        a = (a - a.mean()) / (a.std(correction=0) + 1e-6)
        return (
            torch.stack(obs)[mask],
            torch.stack(acts)[mask],
            torch.stack(logp)[mask],
            a,
            returns[mask],
        )

    def update(self):
        data = self.sample()
        if data is None:
            raise FloatingPointError("No trainable decisions in rollout")
        obs, actions, old, adv, returns = data
        for group in self.opt.param_groups:
            group["lr"] = self.rate * (1 - 0.7 * min(1.0, self.it / self.config.schedule))
        for _ in range(3):
            running, count = 0.0, 0
            for idx in batches(len(obs), 24576, self.device):
                logits = self.net.logits(obs[idx])
                lp = log_probability(logits, actions[idx])
                entropy = sum(-(local.exp() * local).sum(-1) for local in logits).mean()
                log_ratio = lp - old[idx]
                ratio = log_ratio.exp()
                kl = (ratio - 1 - log_ratio).mean().item()
                objective = torch.minimum(ratio * adv[idx], ratio.clamp(0.8, 1.2) * adv[idx])
                vl = F.smooth_l1_loss(self.net.value(obs[idx]), returns[idx])
                loss = -objective.mean() + 0.5 * vl - self.curious * entropy
                loss_value = loss.item()
                guard(loss_value, kl)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 0.5, error_if_nonfinite=True)
                self.opt.step()
                running += kl * len(idx)
                count += len(idx)
                if running / count > 0.03:
                    break
            if running / count > 0.03:
                break
        if not torch.stack([p.isfinite().all() for p in self.net.parameters()]).all():
            raise FloatingPointError("Nonfinite pilot parameters")
        self.it += 1

        if self.it % self.config.rotate_every == 0:
            self.pool = (self.pool + [deepcopy(self.net.state_dict())])[-8:]
            self.past.load_state_dict(self.pool[torch.randint(len(self.pool), ()).item()])
        return dict(
            update=self.it,
            loss=loss_value,
            kl=running / count,
            entropy=entropy.item(),
            decisions=len(obs),
        )

    def save(self, path):
        """Atomically save at an update boundary. Rebuild fitted models on load."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = dict(
            version=1,
            config=asdict(self.config),
            it=self.it,
            net=self.net.state_dict(),
            opt=self.opt.state_dict(),
            past=self.past.state_dict(),
            pool=self.pool,
            rivals={k: v.state_dict() for k, v in self.rivals.items()},
            world=self.e.state_dict(),
            tick=self.scripts.tick,
            history=self.scripts.history,
            cpu=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        )
        tmp = path.with_name("." + path.name + "." + uuid4().hex)
        try:
            with tmp.open("xb") as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def resume(cls, path, device="cpu"):
        state = torch.load(path, map_location=device, weights_only=True)
        if state["version"] != 1:
            raise ValueError("Unsupported training checkpoint")
        rivals = {}
        for key, weights in state["rivals"].items():
            rivals[key] = Pilot()
            rivals[key].load_state_dict(weights)
        trainer = cls(Settings(**state["config"]), device, rivals=rivals)
        trainer.net.load_state_dict(state["net"])
        trainer.opt.load_state_dict(state["opt"])
        trainer.past.load_state_dict(state["past"])
        trainer.it, trainer.pool = state["it"], state["pool"]
        trainer.e.load_state_dict(state["world"])
        trainer.scripts.tick, trainer.scripts.history = state["tick"], state["history"]
        torch.set_rng_state(state["cpu"].cpu())
        if trainer.device.type == "cuda" and state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"].cpu(), trainer.device)
        return trainer
