"""Projected gun hits and swept contact between two aircraft."""

import json
import math

import torch

from evo.resources import ASSETS

from .flight import DT, tb, unit

TOUGH = (1.0, 1.0, 1.95, 3.67, 1.8, 1.8)


def calibration(e):
    params = json.loads((ASSETS / "guns.json").read_bytes())
    recovery = e.P.new_tensor(
        [
            [0.210262, 1.424936, 1.949254, 1.949254, 1.0],
            [0.103452, 1.054202, 1.457432, 1.457432, 1.0],
            [0.708997, 1.436891, 2.050717, 2.050717, 1.0],
        ]
    )

    gun = {"recovery": recovery[e.plane // 2]}
    target = e.plane.flip(1)
    for name in ("rate", "spread", "sweep"):
        gun[name] = e.P.new_tensor(params[name])[e.plane]
    gun["crossing"] = params["crossing"]
    gun["range_m"], gun["cosine"] = params["range_m"], math.cos(math.radians(params["angle_deg"]))
    gun["lookback"] = params["lookback"]
    gun["elevation"] = e.P.new_tensor(params["tilt"])[e.plane, None]
    gun["scale2"] = e.P.new_tensor(params["size"])[target].square()
    # The policies observe the original health scale. Convert lost hull points only at impact.
    conversion = e.P.new_tensor(TOUGH)[target] / e.P.new_tensor(params["resistance"])[target]
    gun["full"] = e.P.new_tensor(params["dose"])[e.plane // 2] * conversion

    gun["falloff"] = (e.plane >= 4) * (1 - params["far"] / params["dose"][2])
    return gun


def features(e, distance, gun):
    line = e.P.flip(1) - e.P
    age = gun["lookback"]
    past = e.hist["P"][age]
    prior = past.flip(1) - past
    r = prior.norm(dim=-1)
    ready = ((prior * e.hist["M"][age, ..., 1]).sum(-1) > gun["cosine"] * r) & (r < gun["range_m"])
    last = e.hist["P"][1]
    dv = (line - last.flip(1) + last) / 0.05
    close = -(dv * line).sum(-1) / distance.clamp_min(1.0)
    cross = (dv.square().sum(-1) - close.square()).clamp_min(0.0).sqrt()
    return ~ready, (cross.clamp_max(100) - 30) / 50


def probability(e, distance):
    """Project the target at impact onto the plane normal to the launch direction."""
    gun = e.guns
    sweep, cross = features(e, distance, gun)
    factor = (gun["sweep"] * sweep + gun["crossing"] * cross).exp()
    lag = (distance / (2200 * DT)).clamp(max=4)
    lo = lag.long().clamp_max(3)

    def launch(history):
        view = (1, e.B, 2) + (1,) * (history.ndim - 3)
        index = lo.view(view).expand(1, *history.shape[1:])
        return torch.lerp(
            history.gather(0, index), history.gather(0, index + 1), (lag - lo).view(view)
        )[0]

    d = e.P.flip(1) - launch(e.hist["P"])
    m = launch(e.hist["M"])
    forward = unit(m[..., 1])
    right = unit(torch.linalg.cross(forward, m[..., 2]))
    aim = unit(forward + gun["elevation"] * torch.linalg.cross(right, forward))
    up = torch.linalg.cross(right, aim)
    x, y = (d * right).sum(-1), (d * up).sum(-1)
    target = e.M.flip(1)
    rx, _, rz = tb(target, right).unbind(-1)
    ux, _, uz = tb(target, up).unbind(-1)

    l2 = gun["scale2"]
    sx, sz = -0.51813989 * l2, -0.94953427 * l2
    a = l2 + sx * rx.square() + sz * rz.square()
    b = l2 + sx * ux.square() + sz * uz.square()
    c = sx * rx * ux + sz * rz * uz
    base = a * b - c * c
    r2 = d.square().sum(-1)
    n = r2 * gun["spread"].square()
    a, b = a + n, b + n
    det = (a * b - c * c).clamp_min(1e-6)
    density = torch.exp(-0.5 * (b * x * x - 2 * c * x * y + a * y * y) / det)
    mult = gun["recovery"].gather(2, e.hit_age[..., None])[..., 0]
    chance = DT * (gun["rate"] * factor) * mult * (base.clamp_min(0) / det).sqrt() * density
    return chance.clamp_max(1.0) * ((d * aim).sum(-1) > 0) * (r2 < 220**2)


def damage(e, distance, noise, target):
    # Shells already in flight can arrive after the shooter goes down.
    pending = (e.loss_age < 4) & (distance > e.loss_age * (2200 * DT))
    shot = ((e.hp > 0) | pending) & target & (noise[0] < probability(e, distance))
    dose = e.guns["full"] * (1 - e.guns["falloff"] * ((distance - 100) / 20).clamp(0, 1))
    e.hit_age = torch.where(shot, 0, (e.hit_age + 1).clamp_max(4))
    return shot * dose * torch.where(e.plane < 4, 0.75 + 0.5 * noise[1], 1.0)


RADII = (3.85, 3.76, 4.34, 4.52, 1.79, 4.10)
ASPECT = 0.75
FRACTIONS = (0.0415, 0.475)


def impact(e):
    old = e.hist["P"][1]
    p = old[:, 1] - old[:, 0]
    delta = (e.P[:, 1] - e.P[:, 0]) - p
    up = e.M[..., 2]

    def project(x):
        z = (x[:, None] * up).sum(-1)
        return torch.cat((x, z * ((ASPECT**-2 - 1) / 2) ** 0.5), 1)

    a, d = project(p), project(delta)
    t = (-(a * d).sum(1) / d.square().sum(1).clamp_min(1.0e-12)).clamp(0, 1)
    hit = (a + t[:, None] * d).square().sum(1) < (e.contact_size * e.contact_scale).square()
    v = e.hist["V"][1]
    inward = ((v[:, 0] - v[:, 1]) * p).sum(1) / p.norm(dim=1).clamp_min(1.0e-6)
    return hit, torch.where(inward >= 10, FRACTIONS[1], FRACTIONS[0])
