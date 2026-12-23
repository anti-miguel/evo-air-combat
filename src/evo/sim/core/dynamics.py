from dataclasses import dataclass
import numpy as np
from .frames import (
    norm,
    unit,
    dot,
    cross,
    body_axis,
    inverse_rotate,
    axis_angle,
    multiply,
    pilot_to_flu,
)


@dataclass
class State:
    p_m: np.ndarray
    v_mps: np.ndarray
    q_WB: np.ndarray
    rates_radps: np.ndarray
    throttle: np.ndarray
    crashed: np.ndarray

    @classmethod
    def level(cls, n, speed_mps=150.0, altitude_m=6000.0):
        p = np.zeros((n, 3))
        p[:, 2] = altitude_m
        v = np.zeros((n, 3))
        v[:, 0] = speed_mps
        q = np.zeros((n, 4))
        q[:, 0] = 1
        return cls(p, v, q, np.zeros((n, 3)), np.zeros(n), np.zeros(n, dtype=bool))

    def copy(self):
        return State(*(v.copy() for v in vars(self).values()))


@dataclass
class Forces:
    lift_mps2: np.ndarray
    side_mps2: np.ndarray
    drag_mps2: np.ndarray
    thrust_mps2: np.ndarray
    total_mps2: np.ndarray
    alpha_rad: np.ndarray
    beta_rad: np.ndarray

    @property
    def aero_mps2(self):
        return self.lift_mps2 + self.side_mps2 + self.drag_mps2 + self.thrust_mps2


def lift_coefficient(alpha_rad, spec):
    absolute = np.abs(alpha_rad)
    decay = np.maximum(
        1 - (absolute - spec.alpha_s_rad) / spec.delta_alpha_s_rad, spec.c_fp * np.sin(2 * absolute)
    )
    return np.where(
        absolute <= spec.alpha_s_rad,
        alpha_rad / spec.alpha_s_rad,
        np.where(
            absolute <= np.pi / 2, np.sign(alpha_rad) * decay, spec.c_fp * np.sin(2 * alpha_rad)
        ),
    )


def forces(
    state, spec, drag=True, thrust=True, velocity=None, attitude=None, speed=None, direction=None
):
    v = state.v_mps if velocity is None else velocity
    q = state.q_WB if attitude is None else attitude
    speed = norm(v) if speed is None else speed
    vhat = v / np.maximum(speed[:, None], 1e-15) if direction is None else direction
    vb = inverse_rotate(q, v)
    alpha = np.arctan2(-vb[:, 2], vb[:, 0])
    beta = np.arcsin(np.clip(vb[:, 1] / np.maximum(speed, 1e-15), -1, 1))
    nose = body_axis(q, 0)
    left = body_axis(q, 1)
    cl = lift_coefficient(alpha, spec)
    magnitude = spec.K_L * speed**2 * cl
    magnitude = np.clip(magnitude, spec.n_min * spec.g_mps2, spec.n_max * spec.g_mps2)
    lift = magnitude[:, None] * unit(cross(vhat, left))
    side_direction = unit(vb[:, :1] * left - vb[:, 1:2] * nose)
    side_direction *= np.where(vb[:, 0] >= 0, 1.0, -1.0)[:, None]
    side = (-np.sign(beta) * spec.K_Y * speed**2 * np.clip(np.abs(beta) / spec.beta_s_rad, 0, 1))[
        :, None
    ] * side_direction
    lift = np.where((speed >= spec.V_eps_mps)[:, None], lift, 0)
    side = np.where((speed >= spec.V_eps_mps)[:, None], side, 0)
    sin2 = np.maximum(0, 1 - np.clip(dot(vhat, nose), -1, 1) ** 2)
    drag_gain = (
        spec.K_D0
        + spec.K_Di * cl**2
        + spec.K_Dalpha * np.maximum(0, sin2 - np.sin(spec.alpha_s_rad) ** 2)
    )
    a_drag = -vhat * (speed**2 * drag_gain)[:, None] if drag else np.zeros_like(v)
    a_thrust = nose * (spec.a_T_max_mps2 * state.throttle)[:, None] if thrust else np.zeros_like(v)
    gravity = np.zeros_like(v)
    gravity[:, 2] = -spec.g_mps2
    return Forces(
        lift, side, a_drag, a_thrust, lift + side + a_drag + a_thrust + gravity, alpha, beta
    )


class Plant:
    def __init__(self, spec, dt_s=1 / 60, drag=True, thrust=True):
        spec.validate_dt(dt_s)
        self.spec, self.dt_s, self.drag, self.thrust = spec, float(dt_s), drag, thrust

    def step(self, state, controls):
        s, dt = self.spec, self.dt_s
        u = np.asarray(controls, dtype=np.float64)
        if u.shape != (len(state.p_m), 4) or not np.isfinite(u).all():
            raise ValueError("Controls must be finite (N,4)")
        u = np.clip(u, [-1, -1, -1, 0], [1, 1, 1, 1])
        speed = norm(state.v_mps)
        direction = state.v_mps / np.maximum(speed[:, None], 1e-15)
        eta = np.clip((speed / s.V_s_mps) ** 2, s.eta_min, 1)
        eta = np.where(s.low_speed_authority, eta, 1)
        envelope = eta[:, None] * s.rate_max_radps
        state.rates_radps += dt * (u[:, :3] * envelope - state.rates_radps) / s.rate_tau_s
        state.rates_radps[:] = np.clip(state.rates_radps, -envelope, envelope)
        state.throttle += dt * (u[:, 3] - state.throttle) / s.tau_T_s
        state.q_WB[:] = unit(multiply(state.q_WB, axis_angle(pilot_to_flu(state.rates_radps) * dt)))
        f = forces(state, s, self.drag, self.thrust, speed=speed, direction=direction)
        parallel = dot(f.total_mps2, direction)
        perpendicular = f.total_mps2 - parallel[:, None] * direction
        new_speed = speed + parallel * dt
        perpendicular_norm = norm(perpendicular)
        angle = perpendicular_norm * dt / np.maximum(new_speed, 1e-15)
        rotated = np.cos(angle)[:, None] * direction + np.sin(angle)[:, None] * (
            perpendicular / np.maximum(perpendicular_norm[:, None], 1e-15)
        )
        new_v = new_speed[:, None] * rotated
        state.v_mps[:] = np.where(
            ((speed >= s.V_eps_mps) & (new_speed > 0))[:, None],
            new_v,
            state.v_mps + f.total_mps2 * dt,
        )
        old_h = state.p_m[:, 2].copy()
        state.p_m += state.v_mps * dt
        state.crashed |= (old_h <= 0) | (state.p_m[:, 2] <= 0)
        return f
