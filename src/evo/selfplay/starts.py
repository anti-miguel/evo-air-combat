"""Generate head-on passes, varied orientations and tail chases."""

import math

import torch

from .flight import DT, direction, frame, unit

MERGE = (0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
MIXED = (1 / 30,) * 5 + (5 / 6,)


def place_flights(world, i):
    n = len(i)

    def r(a, b, *sh):
        return a + (b - a) * torch.rand(n, *sh, device=world.device)

    pi = math.pi
    k = torch.multinomial(world.starts, n, replacement=True)
    z = r(500, 1500)
    az = r(0, 2 * pi)
    c = torch.stack([torch.zeros(n, device=world.device)] * 2 + [z], -1)
    fwd = direction(az, 0 * az)
    side = direction(az + pi / 2, 0 * az)
    up = torch.tensor([0.0, 0.0, 1.0], device=world.device).expand(n, 3)
    P = torch.stack([c, c], 1)
    az2 = torch.stack([az, az + pi], 1)
    el = r(-0.15, 0.15, 2)
    bank = r(-1.4, 1.4, 2)
    sp = r(50, 75, 2)

    def place(kind, offset):
        mask = (k == kind)[:, None]
        P[:, 1] = torch.where(mask, c + offset, P[:, 1])
        return mask

    gap = r(20, 120)
    place(0, side * gap[:, None] + up * r(-50, 50)[:, None] - fwd * r(0, 90)[:, None])
    q = place(1, side * (gap * 0.8)[:, None] + up * r(-50, 50)[:, None] + fwd * r(-40, 40)[:, None])
    az2 = torch.where(q, az[:, None] + r(-0.8, 0.8, 2), az2)
    el = torch.where(q, r(-0.2, 1.1, 2), el)
    bank = torch.where(q, r(-pi, pi, 2), bank)
    sp = torch.where(q, r(24, 58, 2), sp)
    q = place(2, fwd * r(50, 220)[:, None] + up * r(-40, 40)[:, None] + side * r(-50, 50)[:, None])
    az2 = torch.where(q, az[:, None] + r(-0.5, 0.5, 2), az2)
    el = torch.where(q, r(-0.4, 0.7, 2), el)
    sp = torch.where(q, r(35, 70, 2), sp)
    place(3, fwd * r(300, 1000)[:, None] + side * r(-60, 60)[:, None] + up * r(-40, 40)[:, None])
    q = place(4, direction(r(0, 2 * pi), r(-1.2, 1.2)) * r(40, 300)[:, None])
    az2 = torch.where(q, r(0, 2 * pi, 2), az2)
    el = torch.where(q, r(-0.7, 1.2, 2), el)
    bank = torch.where(q, r(-pi, pi, 2), bank)
    sp = torch.where(q, r(25, 75, 2), sp)

    q = (k == 5)[:, None]
    az2 = torch.where(q, torch.stack([az, az + pi], 1) + r(-0.05, 0.05, 2), az2)
    el = torch.where(q, r(-0.04, 0.04, 2), el)
    bank = torch.where(q, r(-0.12, 0.12, 2), bank)
    P[:, 1] = torch.where(
        q,
        c - side * r(35.0, 38.0)[:, None] - fwd * r(0, 15)[:, None] + up * r(-6, 6)[:, None],
        P[:, 1],
    )
    sw = (torch.rand(n, device=world.device) < 0.5)[:, None]
    P = torch.where(sw[..., None], P.flip(1), P)
    az2, el, bank, sp = (torch.where(sw, x.flip(1), x) for x in (az2, el, bank, sp))
    sp = torch.where((k == 5)[:, None], 63.0 + r(-4, 4, 2), sp)
    F = direction(az2, el)
    R = unit(torch.linalg.cross(F, up[:, None].expand(n, 2, 3)))
    U = torch.linalg.cross(R, F)
    U = U * torch.cos(bank)[..., None] + R * torch.sin(bank)[..., None]
    world.P[i], world.M[i] = P, frame(F, U)
    world.V[i] = (F - 0.08 * world.M[i][..., 2]) * sp[..., None]
    world.W[i] = 0
    world.gone[i] = 0
    world.t[i] = 0
    world.kind[i] = k
    thr = (torch.rand(n, 2, device=world.device) < 0.5).float()
    thr = torch.where((k == 5)[:, None], torch.ones_like(thr), thr)
    world.C[i] = 0
    world.C[i, :, 3] = thr
    world.C1[i] = world.C[i]

    world.airframe[i], world.airframe1[i] = world.C[i], world.C1[i]
    # The physical brake retains pressure from the approach.
    rows = i[k == 5]
    plane = world.plane[rows]
    throttle = world.C.new_tensor([-0.767, -0.597, -0.8, -0.594, -0.753, 0.131])[plane]
    pressure = torch.stack((throttle, (-throttle).clamp_min(0)), -1)
    world.airframe[rows, :, 3:] = world.airframe1[rows, :, 3:] = pressure
    centre = world.C.new_tensor([65.1, 64.0, 65.4, 64.0, 65.0, 59.1])[plane]
    world.V[rows] = (centre + sp[k == 5] - 63.0)[..., None] * F[k == 5]


NEAR, FASTER, SPEED, CONE, AIM = (40.0, 150.0), (0.0, 25.0), (30.0, 75.0), 40.0, 8.0


def chase(e, rows, seat=0, rng=None, near=NEAR, faster=FASTER, speed=SPEED, cone=CONE, aim=AIM):
    """Put the specified seat in front, with a faster pursuer aiming at it."""
    dev, n = e.P.device, len(rows)
    if not n:
        return
    seat = torch.as_tensor(seat, device=dev).expand(n)
    mask = torch.zeros(e.B, dtype=torch.bool, device=dev)
    mask[rows] = True

    def u(lo, hi, *sh):
        return lo + (hi - lo) * torch.rand(n, *sh, device=dev, generator=rng)

    def tilt(axis, most):
        side = unit(torch.linalg.cross(axis, unit(torch.randn(n, 3, device=dev, generator=rng))))
        a = u(0, math.radians(most))[:, None]
        return axis * torch.cos(a) + side * torch.sin(a)

    def upright(f, bank):
        up = f.new_tensor([0.0, 0.0, 1.0]).expand_as(f)
        r = unit(torch.linalg.cross(f, up))
        top = torch.linalg.cross(r, f)
        return frame(f, top * torch.cos(bank)[:, None] + r * torch.sin(bank)[:, None])

    az, el, bank = u(0, 2 * math.pi), u(-0.6, 0.6), u(-math.pi, math.pi)
    f = torch.stack(
        (torch.sin(az) * torch.cos(el), torch.cos(az) * torch.cos(el), torch.sin(el)), -1
    )
    p = torch.stack((0 * az, 0 * az, u(500, 1500)), -1)
    back = tilt(-f, cone)
    gap = u(*near)
    g = tilt(-back, aim)
    v = u(*speed)
    w = (v + u(*faster)).clamp(max=105.0)
    P = torch.stack((p, p + back * gap[:, None]), 1)
    M = torch.stack((upright(f, bank), upright(g, bank + u(-0.6, 0.6))), 1)
    V = torch.stack((v[:, None] * f, w[:, None] * g), 1)
    order = torch.stack((seat, 1 - seat), 1)  # order[k, s] = 0 where seat s is the chased one
    k = torch.arange(n, device=dev)[:, None]
    e.P[rows], e.M[rows], e.V[rows] = P[k, order], M[k, order], V[k, order]
    e.W[rows] = 0
    e.kind[rows] = 2
    e.bend_remaining[rows] = 0
    for x in (e.C, e.C1, e.airframe, e.airframe1):
        x[rows] = 0
        x[rows, :, 3] = 0.5
    e.reset_history(mask)
    back_in_time = torch.arange(5, device=dev, dtype=e.P.dtype)[:, None, None, None] * DT
    e.hist["P"][:, rows] = e.P[rows][None] - back_in_time * e.V[rows][None]
