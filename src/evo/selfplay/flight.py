"""Flight dynamics at 20 Hz. Body axes are right, forward and up (columns of M)."""

import numpy as np
import torch

from evo.resources import ASSETS

DT = 0.05


def expm(w):
    a = w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = w / a
    sine, c = torch.sin(a), 1 - torch.cos(a)
    x, y, z = k.unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).reshape(*w.shape[:-1], 3, 3)
    return torch.eye(3, device=w.device) + sine[..., None] * K + c[..., None] * (K @ K)


def advance(P, V, M, y):
    Vn = V + (M @ (y[..., :3] * 10)[..., None])[..., 0] * DT
    return P + (V + Vn) * 0.5 * DT, Vn, M @ expm(y[..., 3:] * DT), y[..., 3:]


def unit(a):
    return a / a.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def tb(M, v):
    return (M.transpose(-1, -2) @ v[..., None])[..., 0]


def frame(F, U):
    F = unit(F)
    U = unit(U - (U * F).sum(-1, keepdim=True) * F)
    return torch.stack([torch.linalg.cross(F, U), F, U], -1)


def direction(az, el):
    return torch.stack(
        [torch.sin(az) * torch.cos(el), torch.cos(az) * torch.cos(el), torch.sin(el)], -1
    )


def load_ensemble(device):
    """Four independent fits share a batch dimension, including their biases."""
    with np.load(ASSETS / "flight_ensemble.npz", allow_pickle=False) as data:
        return {key: torch.as_tensor(data[key], device=device) for key in data.files}


def predict(net, x):
    # Fully lowered nozzles on the Hydra and Raiju force the brake on.
    down = ((x[..., 25] > 0.97) & (x[..., 27] + x[..., 28] > 0.5))[..., None]
    x = x.clone()
    x[..., 9] = 0
    x[..., 14:25:5] = torch.where(down, 1.0, x[..., 14:25:5])
    v = x[..., :3]
    speed = v.norm(dim=-1, keepdim=True)
    inputs = torch.cat((x, speed, speed * speed, v * speed), -1)
    y = (inputs - net["mu"]) / net["sd"]
    for i in range(4):
        y = torch.baddbmm(net[f"b.{i}"], y, net[f"w.{i}"])
        if i < 3:
            y = torch.nn.functional.silu(y)
    y = y * net["ysd"] + net["ymu"]
    return torch.cat((y[..., :3], y[..., 3:] + x[..., 3:6]), -1)
