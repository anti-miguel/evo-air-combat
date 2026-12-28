"""Frozen residual predictor, with or without recorded opponent controls."""

import numpy as np
import torch

from evo.learning.predictor_training import Net
from evo.models.predictor import FEATURE_VERSION, features
from evo.resources import ASSETS


class TrajectoryPredictor:
    def __init__(self, path=None, use_controls=False):
        name = "predictor_stick.pt" if use_controls else "predictor_no_stick.pt"
        payload = torch.load(path or ASSETS / name, map_location="cpu", weights_only=True)
        if payload["feature_version"] != FEATURE_VERSION:
            raise ValueError("Unsupported predictor feature version")
        self.model = Net(payload["n_in"])
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval().requires_grad_(False)
        self.mu, self.sd, self.ys = (payload[k] for k in ("mu", "sd", "ys"))
        self.no_stick = payload["no_stick"]

    @torch.no_grad()
    def predict(self, current, back):
        x, base, frame, _ = features(current, back, self.no_stick)
        x = (torch.as_tensor(x) - self.mu) / self.sd
        residual = self.model(x.float()) * self.ys
        displacement = np.asarray(base) + residual.numpy()
        return np.asarray(current["q"]) + displacement.reshape(2, 3) @ frame
