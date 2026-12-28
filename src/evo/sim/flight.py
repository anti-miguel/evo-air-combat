"""Separate, empirical GTA flight model; legacy plant arithmetic is untouched."""

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch
from evo.sim.core.dynamics import State


@dataclass(frozen=True)
class GtaLazerSpec:
    V_c_mps: float = 75.0
    n_max: float = 7.4
    g_mps2: float = 9.80665

    @property
    def R_c_m(self):
        return self.V_c_mps**2 / (self.g_mps2 * np.sqrt(self.n_max**2 - 1))

    @property
    def T_c_s(self):
        return self.R_c_m / self.V_c_mps

    @classmethod
    def preset(cls, name="gta_lazer"):
        if name != "gta_lazer":
            raise ValueError(name)
        return cls()


def dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def atan2(y, x):
    # Torch CPU scalar/vector atan2 differ by an ulp; clone arithmetic must agree.
    if y.device.type == "cpu":
        return torch.from_numpy(np.arctan2(y.detach().numpy(), x.detach().numpy()))
    return torch.atan2(y, x)


def norm(a):
    squared = dot(a[..., :3], a[..., :3])
    if a.shape[-1] == 4:
        squared = squared + a[..., 3] * a[..., 3]
    return squared.sqrt()


def unit(a):
    return a / norm(a)[..., None].clamp_min(1e-12)


def rotate(q, v):
    t = 2 * torch.linalg.cross(q[..., 1:], v, dim=-1)
    return v + q[..., :1] * t + torch.linalg.cross(q[..., 1:], t, dim=-1)


def inverse_rotate(q, v):
    return rotate(torch.cat([q[..., :1], -q[..., 1:]], -1), v)


def body_axis(q, axis):
    w, x, y, z = q.unbind(-1)
    if axis == 0:
        return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], -1)
    if axis == 1:
        return torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], -1)
    return torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)


def multiply(a, b):
    return torch.cat(
        [
            (a[..., :1] * b[..., :1] - dot(a[..., 1:], b[..., 1:])[..., None]),
            a[..., :1] * b[..., 1:]
            + b[..., :1] * a[..., 1:]
            + torch.linalg.cross(a[..., 1:], b[..., 1:], dim=-1),
        ],
        -1,
    )


def axis_angle(v):
    half = norm(v)[..., None] / 2
    return torch.cat([half.cos(), v * 0.5 * torch.sinc(half / torch.pi)], -1)


@dataclass
class GtaState(State):
    gear_position: np.ndarray = None

    def __post_init__(self):
        if self.gear_position is None:
            self.gear_position = np.zeros_like(self.throttle)

    def copy(self):
        return GtaState(*(v.copy() for v in vars(self).values()))


@dataclass
class TensorState:
    p_m: torch.Tensor
    v_mps: torch.Tensor
    q_WB: torch.Tensor
    rates_radps: torch.Tensor
    throttle: torch.Tensor
    crashed: torch.Tensor
    gear_position: torch.Tensor = None

    def __post_init__(self):
        if self.gear_position is None:
            self.gear_position = torch.zeros_like(self.throttle)

    @classmethod
    def from_numpy(cls, state, device="cpu"):
        return cls(
            *(
                torch.as_tensor(getattr(state, name).copy(), device=device)
                for name in vars(State.level(1))
            ),
            torch.as_tensor(
                getattr(state, "gear_position", np.zeros_like(state.throttle)).copy(), device=device
            ),
        )

    def copy(self):
        return TensorState(*(value.clone() for value in vars(self).values()))

    def numpy(self):
        return GtaState(*(value.detach().cpu().numpy().copy() for value in vars(self).values()))


DEFAULT_COEFFICIENTS = dict(
    roll_torque=0.08,
    roll_damping=1.4,
    roll_release=1.7,
    roll_speed_damping=0.0,
    roll_quadratic=0.1,
    roll_gyro=0.0,
    pitch_gyro=0.0,
    yaw_gyro=0.0,
    pitch_torque=0.2,
    pitch_damping=0.5,
    pitch_restore=100.0,
    pitch_tail_m=2.0,
    yaw_torque=0.006,
    yaw_damping=2.5,
    yaw_restore=0.1,
    yaw_tail_m=2.0,
    crossflow_gain=0.03,
    roll_flow_m=8.0,
    yaw_flow_m=30.0,
    pitch_bias=-0.04,
    pitch_restore_speed_power=3.0,
    yaw_restore_speed_power=2.0,
    form_lift=0.0015,
    attack_lift=0.15,
    attack_dive=0.18,
    side_force=0.02,
    drag=0.00015,
    induced_drag=0.00003,
    cruise_thrust=5.0,
    extra_thrust=11.0,
    airbrake=1.0,
)


class GtaLazerPlant:
    def __init__(self, coefficients=None, dt_s=1 / 60, spec=None, gear_coefficients=None):
        self.coefficients = dict(DEFAULT_COEFFICIENTS if coefficients is None else coefficients)
        self.gear_coefficients = (
            dict(drag=0.0, attack_drag=0.0, lift_multiplier=1.0)
            if gear_coefficients is None
            else gear_coefficients
        )
        self.dt_s = dt_s
        self.spec = spec or GtaLazerSpec()
        if (
            set(self.coefficients) != set(DEFAULT_COEFFICIENTS)
            or not np.isfinite(list(self.coefficients.values())).all()
        ):
            raise ValueError("Require finite, complete GTA coefficients")

    @classmethod
    def fitted(cls, path, **kwargs):
        gear_path = Path(path).with_name("gear-coefficients.json")
        if "gear_coefficients" not in kwargs and gear_path.exists():
            kwargs["gear_coefficients"] = json.loads(gear_path.read_text())["coefficients"]
        return cls(json.loads(Path(path).read_text())["coefficients"], **kwargs)

    def level_trim(self, speed):
        c = self.coefficients
        speed = np.asarray(speed, dtype=float)
        lo = np.full_like(speed, -0.5)
        hi = np.full_like(speed, 0.5)
        for _ in range(60):
            alpha = (lo + hi) / 2
            gain = np.where(alpha >= 0, c["attack_lift"], c["attack_dive"])
            lift = speed**2 * (c["form_lift"] + gain * np.sin(alpha))
            vertical = lift + c["drag"] * speed**2 * np.tan(alpha) - self.spec.g_mps2
            hi = np.where(vertical > 0, alpha, hi)
            lo = np.where(vertical <= 0, alpha, lo)
        alpha = (lo + hi) / 2
        falloff = np.maximum(0, 1 - 0.00012 * (speed * np.cos(alpha)) ** 2)
        cruise = c["cruise_thrust"] * falloff * np.cos(alpha)
        resistance = c["drag"] * speed**2
        positive = (
            resistance / np.maximum(falloff * np.cos(alpha), 1e-12) - c["cruise_thrust"]
        ) / c["extra_thrust"]
        brake = (cruise - resistance) / (cruise + c["airbrake"])
        throttle = np.where(resistance >= cruise, positive, -brake)
        pitch = (
            c["pitch_restore"]
            * alpha
            * np.abs(alpha)
            * (speed * np.cos(alpha) / 75) ** c["pitch_restore_speed_power"]
            / (c["pitch_torque"] * speed * np.cos(alpha))
        )
        return alpha, pitch, throttle

    def angular_acceleration(self, state, u):
        c = self.coefficients
        vb = inverse_rotate(state.q_WB, state.v_mps)
        forward = vb[..., 0].abs().clamp_min(1.0)
        p, q, r = state.rates_radps.unbind(-1)
        alpha_tail = atan2(-vb[..., 2] + c["pitch_tail_m"] * q, forward)
        beta_tail = atan2(vb[..., 1] + c["yaw_tail_m"] * r, forward)
        crossflow = (c["roll_flow_m"] * p / forward) ** 2 + (c["yaw_flow_m"] * r / forward) ** 2
        pitch_restoring = (
            alpha_tail
            * alpha_tail.abs()
            * (forward / 75) ** c["pitch_restore_speed_power"]
            / (1 + c["crossflow_gain"] * crossflow)
        )
        yaw_restoring = beta_tail * (forward / 75) ** c["yaw_restore_speed_power"]
        return torch.stack(
            [
                c["roll_torque"] * u[..., 2] * forward
                - (
                    c["roll_damping"]
                    + c["roll_speed_damping"] * forward / 75
                    + c["roll_release"] * (1 - u[..., 2].abs())
                )
                * p
                - c["roll_quadratic"] * p * p.abs()
                + c["roll_gyro"] * q * r,
                c["pitch_torque"] * u[..., 1] * forward
                - c["pitch_damping"] * q
                - c["pitch_restore"] * pitch_restoring
                + c["pitch_bias"]
                + c["pitch_gyro"] * p * r,
                c["yaw_torque"] * u[..., 0] * forward
                - c["yaw_damping"] * r
                - c["yaw_restore"] * yaw_restoring
                + c["yaw_gyro"] * p * q,
            ],
            -1,
        )

    def forces(self, state, u):
        c = self.coefficients
        s = self.spec
        v = state.v_mps
        speed = norm(v)
        direction = v / speed[..., None].clamp_min(1e-12)
        q = state.q_WB
        nose = body_axis(q, 0)
        left = body_axis(q, 1)
        up = body_axis(q, 2)
        vb = inverse_rotate(q, v)
        alpha = atan2(-vb[..., 2], vb[..., 0])
        beta = atan2(vb[..., 1], vb[..., 0])
        lift_direction = unit(torch.linalg.cross(direction, left, dim=-1))
        lift_gain = c["form_lift"] * (
            1
            - state.gear_position
            * (
                1
                - self.gear_coefficients.get(
                    "form_lift_multiplier", self.gear_coefficients["lift_multiplier"]
                )
            )
        )
        lift_gain = lift_gain + torch.where(
            alpha >= 0, c["attack_lift"], c["attack_dive"]
        ) * alpha.sin() * (
            1 - state.gear_position * (1 - self.gear_coefficients["lift_multiplier"])
        )
        lift_magnitude = speed.square() * lift_gain
        side_direction = unit(left - dot(left, direction)[..., None] * direction)
        side = -c["side_force"] * speed.square()[..., None] * beta[..., None] * side_direction
        signed_throttle = u[..., 3]
        engine = c["cruise_thrust"] * (1 + signed_throttle.clamp_max(0)) + c[
            "extra_thrust"
        ] * signed_throttle.clamp_min(0)
        thrust = nose * (engine * (1 - 0.00012 * vb[..., 0].square())).clamp_min(0)[..., None]
        gear_angle = 0.01 * (alpha.sin().abs() / 0.1).pow(
            self.gear_coefficients.get("attack_power", 2.0)
        )
        gear_drag = (
            self.gear_coefficients["drag"]
            * speed
            * (
                1
                - self.gear_coefficients.get("throttle_relief", 0.0) * signed_throttle.clamp_min(0)
            )
        )
        gear_drag = (
            gear_drag + self.gear_coefficients.get("attack_drag", 0.0) * speed.square() * gear_angle
        )
        drag = (
            -(
                c["drag"] * speed.square()
                + state.gear_position * gear_drag
                + c["induced_drag"] * lift_magnitude.square() / speed.square().clamp_min(1.0)
                + c["airbrake"] * (-signed_throttle).clamp_min(0)
            )[..., None]
            * direction
        )
        other = side + thrust + drag
        projection = dot(lift_direction, up).clamp_min(1e-6)
        upper = (s.n_max * s.g_mps2 - dot(other, up)) / projection
        lower = (-s.n_max * s.g_mps2 - dot(other, up)) / projection
        lift_magnitude = torch.maximum(lower, torch.minimum(upper, lift_magnitude))
        aero = other + lift_magnitude[..., None] * lift_direction
        gravity = torch.zeros_like(v)
        gravity[..., 2] = -s.g_mps2
        return dict(
            total=aero + gravity,
            aero=aero,
            alpha_rad=alpha,
            beta_rad=beta,
            load_factor=dot(aero, up) / s.g_mps2,
        )

    def step(self, state, controls, dt_s=None, validate=True):
        numpy_state = isinstance(state, State)
        work = TensorState.from_numpy(state) if numpy_state else state
        u = torch.as_tensor(controls, dtype=work.v_mps.dtype, device=work.v_mps.device)
        if u.shape[:-1] != work.rates_radps.shape[:-1] or u.shape[-1] not in (4, 5):
            raise ValueError("Require GTA controls (...,4 or 5)")
        if numpy_state and not isinstance(state, GtaState) and u.shape[-1] == 5:
            raise ValueError("Gear control requires GtaState or TensorState")
        if validate and not torch.isfinite(u).all():
            raise ValueError("Require finite signed GTA controls")
        u = u.clamp(-1, 1)
        dt = self.dt_s if dt_s is None else dt_s
        dtv = dt[..., None] if isinstance(dt, torch.Tensor) and dt.ndim else dt
        if u.shape[-1] == 5:
            demand = (u[..., 4] >= 0.5).to(u.dtype)
            change = demand - work.gear_position
            rate = torch.where(
                change >= 0, torch.ones_like(change), torch.full_like(change, 1 / 1.27)
            )
            work.gear_position[:] = work.gear_position + torch.sign(change) * torch.minimum(
                change.abs(), rate * dt
            )
        work.throttle[:] = u[..., 3]
        work.rates_radps[:] = work.rates_radps + self.angular_acceleration(work, u) * dtv
        p, q, r = work.rates_radps.unbind(-1)
        flu = torch.stack([p, -q, -r], -1)
        work.q_WB[:] = unit(multiply(work.q_WB, axis_angle(flu * dtv)))
        f = self.forces(work, u)
        speed = norm(work.v_mps)
        direction = work.v_mps / speed[..., None].clamp_min(1e-12)
        parallel = dot(f["total"], direction)
        perpendicular = f["total"] - parallel[..., None] * direction
        length = norm(perpendicular)
        new_speed = speed + parallel * dt
        angle = length * dt / new_speed.clamp_min(1e-12)
        turned = angle.cos()[..., None] * direction + angle.sin()[
            ..., None
        ] * perpendicular / length[..., None].clamp_min(1e-12)
        work.v_mps[:] = torch.where(
            ((speed > 1e-6) & (new_speed > 0))[..., None],
            new_speed[..., None] * turned,
            work.v_mps + f["total"] * dtv,
        )
        old_height = work.p_m[..., 2].clone()
        work.p_m[:] = work.p_m + work.v_mps * dtv
        work.crashed[:] = work.crashed | (old_height <= 0) | (work.p_m[..., 2] <= 0)
        if numpy_state:
            result = work.numpy()
            for name in vars(state):
                getattr(state, name)[:] = getattr(result, name)
            return {name: value.detach().cpu().numpy() for name, value in f.items()}
        return f
