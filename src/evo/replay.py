"""Replay recorded controls against the frozen learned dynamics."""

import json

import numpy as np
import torch

from evo.learning.plant_training import quat_batch
from evo.models.plant import LearnedLazerPlant
from evo.resources import ASSETS
from evo.sim.flight import TensorState, body_axis


def initial_state(data, rows=slice(None), device="cpu"):
    def tensor(key):
        return torch.as_tensor(data[key][rows].copy(), dtype=torch.float64, device=device)

    return TensorState(
        tensor("p0"),
        tensor("v0"),
        torch.as_tensor(quat_batch(data["M0"][rows]), dtype=torch.float64, device=device),
        tensor("w0") * torch.tensor([1, 1, -1], device=device),
        torch.as_tensor(data["sticks"][rows, 0, 3].copy(), device=device),
        torch.zeros(len(data["p0"][rows]), dtype=torch.bool, device=device),
        tensor("gear"),
    )


@torch.no_grad()
def replay_report(path=None, device="cpu"):
    plant = LearnedLazerPlant(device=device, fixed_health=False)
    with np.load(path or ASSETS / "replay_check.npz", allow_pickle=False) as data:
        state = initial_state(data, device=device)
        counts = torch.as_tensor(data["steps"], device=device)
        for tick in range(int(counts.max())):
            active = tick < counts
            before = state.copy()
            interval = torch.as_tensor(data["dts"][:, tick], device=device)
            plant.step(
                state,
                torch.as_tensor(data["sticks"][:, tick], device=device),
                dt_s=torch.where(active, interval, 1 / 60),
                health=torch.as_tensor(data["health"], device=device),
            )
            for name, value in vars(state).items():
                mask = active.reshape(active.shape + (1,) * (value.ndim - 1))
                value.copy_(torch.where(mask, value, getattr(before, name)))
        position = state.p_m.cpu().numpy()
        nose = body_axis(state.q_WB, 0).cpu().numpy()
        # atan2 avoids spurious angles from acos near identical unit vectors.
        angle = np.rad2deg(
            np.arctan2(
                np.linalg.norm(np.cross(nose, data["expected_nose"]), axis=1),
                (nose * data["expected_nose"]).sum(1),
            )
        )
        return {
            "replays": len(counts),
            "port_max_position_m": float(
                np.linalg.norm(position - data["expected_p"], axis=1).max()
            ),
            "port_max_nose_deg": float(angle.max()),
            "sample_mean_position_error_m": float(
                np.linalg.norm(position - data["truth_p"], axis=1).mean()
            ),
        }


def sample_starts():
    rows = json.loads((ASSETS / "starts.json").read_text())
    return {
        int(seed): {**row, "state": {k: np.array(v) for k, v in row["state"].items()}}
        for seed, row in rows.items()
    }
