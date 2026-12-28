"""Frozen 012 Lazer network; integration follows train_plant.roll_learned."""

from pathlib import Path
import torch
from torch import nn
from evo.sim.flight import (
    TensorState,
    GtaState,
    GtaLazerSpec,
    State,
    body_axis,
    multiply,
    axis_angle,
    unit,
    norm,
)


FEATURES = [
    "vF/60",
    "vR/60",
    "vU/60",
    "speed/60",
    "wF",
    "wR",
    "wU",
    "gF",
    "gR",
    "gU",
    "z/1000",
    "yaw",
    "pitch",
    "roll",
    "throttle",
    "gear_down",
    "health/1000",
    "dt*60",
]


def features(state, controls, dt_s, health=None, gear_position=None):
    frame = torch.stack(
        [body_axis(state.q_WB, 0), -body_axis(state.q_WB, 1), body_axis(state.q_WB, 2)], -2
    )
    velocity = (frame * state.v_mps[..., None, :]).sum(-1)
    rates = torch.stack(
        [state.rates_radps[..., 0], state.rates_radps[..., 1], -state.rates_radps[..., 2]], -1
    )
    shape = state.throttle.shape
    dt = (
        dt_s.to(dtype=velocity.dtype, device=velocity.device)
        if isinstance(dt_s, torch.Tensor)
        else torch.full_like(state.throttle, dt_s)
    )
    dt = torch.broadcast_to(dt, shape)
    hp = (
        torch.full_like(state.throttle, 1000.0)
        if health is None
        else torch.broadcast_to(
            torch.as_tensor(health, dtype=velocity.dtype, device=velocity.device), shape
        )
    )
    gear = state.gear_position if gear_position is None else gear_position
    return torch.cat(
        [
            velocity / 60,
            norm(state.v_mps)[..., None] / 60,
            rates,
            frame[..., 2],
            state.p_m[..., 2:3] / 1000,
            controls[..., :4],
            gear[..., None],
            hp[..., None] / 1000,
            dt[..., None] * 60,
        ],
        -1,
    )


class PlantNetwork(nn.Module):
    def __init__(self, state_dict):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(18, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 6),
        )
        for name in ["mu", "sd", "ym", "ys"]:
            self.register_buffer(name, torch.empty_like(state_dict[name]))
        self.load_state_dict(state_dict)

    def forward(self, x):
        return self.net((x - self.mu) / self.sd) * self.ys + self.ym


class LearnedLazerPlant:
    def __init__(
        self,
        path=None,
        dt_s=1 / 60,
        spec=None,
        device="cpu",
        fixed_health=True,
        altitude_input_bounds_m=None,
    ):
        if path is None:
            path = Path(__file__).resolve().parents[1] / "assets/plant.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["features"] != FEATURES:
            raise ValueError("012 feature order mismatch")
        self.model = PlantNetwork(payload["state_dict"]).to(device).eval().requires_grad_(False)
        self.dt_s = dt_s
        self.spec = spec or GtaLazerSpec()
        self.fixed_health = bool(fixed_health)
        self.altitude_input_bounds_m = altitude_input_bounds_m

    @torch.no_grad()
    def step(self, state, controls, dt_s=None, validate=True, health=None):
        numpy_state = isinstance(state, State)
        work = TensorState.from_numpy(state, self.model.mu.device) if numpy_state else state
        u = torch.as_tensor(controls, dtype=work.v_mps.dtype, device=work.v_mps.device)
        if u.shape[:-1] != work.rates_radps.shape[:-1] or u.shape[-1] not in (4, 5):
            raise ValueError("Require GTA controls (...,4 or 5)")
        if numpy_state and not isinstance(state, GtaState) and u.shape[-1] == 5:
            raise ValueError("Gear control requires GtaState or TensorState")
        interval = self.dt_s if dt_s is None else dt_s
        dt = (
            interval.to(dtype=u.dtype, device=u.device)
            if isinstance(interval, torch.Tensor)
            else torch.full_like(work.throttle, interval)
        )
        dt = torch.broadcast_to(dt, work.throttle.shape)
        if validate and (
            not torch.isfinite(u).all() or not torch.isfinite(dt).all() or not (dt > 0).all()
        ):
            raise ValueError("Require finite controls and positive frame times")
        if u.shape[-1] == 5:
            change = (u[..., 4] >= 0.5).to(u.dtype) - work.gear_position
            rate = torch.where(
                change >= 0, torch.ones_like(change), torch.full_like(change, 1 / 1.27)
            )
            work.gear_position[:] = work.gear_position + torch.sign(change) * torch.minimum(
                change.abs(), rate * dt
            )
        inputs = features(work, u, dt, None if self.fixed_health else health)
        if self.altitude_input_bounds_m is not None:
            low, high = self.altitude_input_bounds_m
            inputs[..., 10] = inputs[..., 10].clamp(low / 1000, high / 1000)
        prediction = self.model(inputs.to(torch.float32)).to(work.v_mps.dtype)
        frame = torch.stack(
            [body_axis(work.q_WB, 0), -body_axis(work.q_WB, 1), body_axis(work.q_WB, 2)], -2
        )
        acceleration = (frame * prediction[..., :3, None]).sum(-2)
        old_velocity = work.v_mps.clone()
        old_height = work.p_m[..., 2].clone()
        work.v_mps[:] = old_velocity + acceleration * dt[..., None]
        # M has the reflected F,R,U basis; its left rotation is this local FLU quaternion increment.
        local = torch.stack([prediction[..., 3], -prediction[..., 4], prediction[..., 5]], -1)
        work.q_WB[:] = unit(multiply(work.q_WB, axis_angle(local * dt[..., None])))
        work.p_m[:] = work.p_m + 0.5 * (old_velocity + work.v_mps) * dt[..., None]
        work.rates_radps[:] = torch.stack(
            [prediction[..., 3], prediction[..., 4], -prediction[..., 5]], -1
        )
        work.throttle[:] = u[..., 3]
        work.crashed[:] = work.crashed | (old_height <= 0) | (work.p_m[..., 2] <= 0)
        result = dict(
            total=acceleration,
            body_acceleration=prediction[..., :3],
            next_body_rate=prediction[..., 3:],
        )
        if numpy_state:
            exported = work.numpy()
            for name in vars(state):
                getattr(state, name)[:] = getattr(exported, name)
            return {name: value.cpu().numpy() for name, value in result.items()}
        return result
