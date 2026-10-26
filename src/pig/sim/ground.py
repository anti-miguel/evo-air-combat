"""011 A1 ground rules and A1b/A1c emergency controls for the simulator."""

import math
import torch
from pig.sim.flight import body_axis, atan2, norm


def surface(state):
    height = state.p_m[..., 2]
    vz = state.v_mps[..., 2]
    ahead = torch.minimum(height + vz, height + 2.5 * vz)
    clear = torch.minimum(height, ahead)
    degrees = torch.where(clear >= 20, -((clear - 20) / 4).clamp(0, 60), 37 * (20 - clear) / 20)
    sinking = (height < 250) & (height / (-vz).clamp_min(0.1) < 3.0)
    degrees = torch.where(sinking, degrees.clamp_min(10), degrees)
    return torch.deg2rad(degrees).sin(), ahead


def limit_direction(state, direction, floor):
    horizontal = direction[..., :2]
    length = horizontal.square().sum(-1).sqrt()
    forward = body_axis(state.q_WB, 0)[..., :2]
    fallback = forward / (forward.square().sum(-1).sqrt() + 1e-9)[..., None]
    horizontal = torch.where(
        (length < 1e-3)[..., None], fallback, horizontal / length.clamp_min(1e-12)[..., None]
    )
    limited = torch.cat(
        [horizontal * (1 - floor.square()).clamp_min(0).sqrt()[..., None], floor[..., None]], -1
    )
    return torch.where(
        ((floor > -0.86) & (direction[..., 2] < floor))[..., None], limited, direction
    )


def guard_trigger(state, student=False):
    height = state.p_m[..., 2]
    vz = state.v_mps[..., 2]
    f = body_axis(state.q_WB, 0)
    if student:
        return (
            ((height / (-vz).clamp_min(1e-12) < 6) & (height < 600))
            | ((height < 120) & (f[..., 2] < 0))
            | (height < 60)
        )
    ahead = torch.minimum(height + vz, height + 2.5 * vz)
    return (height < 15) | ((height / (-vz).clamp_min(0.1) < 1.2) & (height < 200)) | (ahead < 12)


def top_rudder(bank):
    active = (bank.abs() >= math.radians(60)) & (bank.abs() <= math.radians(120))
    return torch.where(active, -torch.sign(bank), 0.0)


def pullout(state):
    f = body_axis(state.q_WB, 0)
    right = -body_axis(state.q_WB, 1)
    up = body_axis(state.q_WB, 2)
    bank = atan2(-right[..., 2], up[..., 2])
    target = bank.clamp(-math.pi / 4, math.pi / 4)
    target = torch.where(bank.abs() > math.radians(135), torch.sign(bank) * math.pi / 4, target)
    speed = norm(state.v_mps)
    down = f[..., 2] < -0.1
    yaw = top_rudder(bank)
    roll = torch.where(yaw != 0, 0.0, ((target - bank) / math.radians(30)).clamp(-1, 1))
    sticks = torch.stack([yaw, torch.ones_like(bank), roll], -1)
    throttle = torch.where(down & (speed > 55), -torch.ones_like(bank), torch.ones_like(bank))
    gear = (down & (speed > 80)).to(bank.dtype)
    return sticks, throttle, gear


def apply_guard(state, sticks, throttle, gear, student=False):
    danger = guard_trigger(state, student)
    safe, thr, down = pullout(state)
    return (
        torch.where(danger[..., None], safe, sticks),
        torch.where(danger, thr, throttle),
        torch.where(danger, down, gear),
    )


def dive_brake(state, throttle, floor):
    fz = body_axis(state.q_WB, 0)[..., 2]
    return torch.where(
        (floor > -0.86) & (fz < floor + 0.05) & (fz < -0.25) & (norm(state.v_mps) > 65),
        -1.0,
        throttle,
    )
