"""Observable-only 009 pilot and its frozen physical normalisation."""

from dataclasses import dataclass
import torch
from torch import nn
from pig.resources import ASSETS
from pig.sim.flight import GtaLazerSpec, body_axis, inverse_rotate, norm


@dataclass(frozen=True)
class PilotSnapshot:
    position_m: torch.Tensor
    velocity_mps: torch.Tensor
    quaternion_WB: torch.Tensor
    body_rates_radps: torch.Tensor
    throttle: torch.Tensor
    gear_position: torch.Tensor
    health: torch.Tensor
    previous_own_action: torch.Tensor


def pilot_snapshot(state, health, previous_own_action):
    return PilotSnapshot(
        state.p_m.clone(),
        state.v_mps.clone(),
        state.q_WB.clone(),
        state.rates_radps.clone(),
        state.throttle.clone(),
        state.gear_position.clone(),
        health.clone(),
        previous_own_action.clone(),
    )


FEATURE_GROUPS = [
    ("own_body_velocity", 3),
    ("own_quaternion_WB", 4),
    ("own_body_rates", 3),
    ("own_throttle_gear_health_altitude_clearance", 5),
    ("relative_position_velocity_body", 6),
    ("opponent_forward_up_body", 6),
    ("opponent_speed_gear_health", 3),
    ("opponent_velocity_history_body", 18),
    ("history_valid", 6),
    ("previous_own_action", 6),
]


class PilotObservation:
    def __init__(self):
        self.velocities = None
        self.valid = None

    def observe(self, snapshot):
        velocity = snapshot.velocity_mps[:, 1]
        if self.velocities is None:
            self.velocities = velocity[:, None].expand(-1, 6, -1).clone()
            self.valid = torch.zeros(velocity.shape[0], 6, dtype=torch.bool, device=velocity.device)
            self.valid[:, -1] = True
        else:
            self.velocities = torch.cat([self.velocities[:, 1:], velocity[:, None]], 1)
            self.valid = torch.cat([self.valid[:, 1:], torch.ones_like(self.valid[:, :1])], 1)

    def build(self, snapshot):
        if self.velocities is None:
            raise RuntimeError("Observe the current snapshot before building inputs")
        spec = GtaLazerSpec()
        vc = spec.V_c_mps
        rc = spec.R_c_m
        tc = spec.T_c_s
        q = snapshot.quaternion_WB[:, 0]
        q = torch.where(q[:, :1] < 0, -q, q)
        p = snapshot.position_m
        v = snapshot.velocity_mps

        def body(vector):
            return inverse_rotate(q, vector)

        enemy = snapshot.quaternion_WB[:, 1]
        relative = torch.cat([body(p[:, 1] - p[:, 0]) / rc, body(v[:, 1] - v[:, 0]) / vc], -1)
        attitude = torch.cat([body(body_axis(enemy, 0)), body(body_axis(enemy, 2))], -1)
        own = torch.stack(
            [
                snapshot.throttle[:, 0],
                snapshot.gear_position[:, 0],
                snapshot.health[:, 0] / 1000,
                p[:, 0, 2] / rc,
                p[:, 0, 2] / rc,
            ],
            -1,
        )
        other = torch.stack(
            [norm(v[:, 1]) / vc, snapshot.gear_position[:, 1], snapshot.health[:, 1] / 1000], -1
        )
        history = inverse_rotate(q[:, None].expand(-1, 6, -1), self.velocities) / vc
        result = torch.cat(
            [
                body(v[:, 0]) / vc,
                q,
                snapshot.body_rates_radps[:, 0] * tc,
                own,
                relative,
                attitude,
                other,
                history.flatten(1),
                self.valid.to(q.dtype),
                snapshot.previous_own_action,
            ],
            -1,
        )
        if result.shape[1] != 60 or not torch.isfinite(result).all():
            raise ValueError("Invalid observable pilot input")
        return result.to(torch.float32)


def load_student(path=None, device="cpu"):
    """Load the fixed experiment-010 final pilot; its combat result was negative."""
    model = StudentPilot().to(device)
    model.load_state_dict(
        torch.load(path or ASSETS / "student_010.pt", map_location=device, weights_only=True)
    )
    return model.eval().requires_grad_(False)


class StudentPilot(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(60, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 6)
        )

    def forward(self, observation):
        raw = self.network(observation)
        return torch.cat([raw[:, :5].tanh(), raw[:, 5:].sigmoid()], -1)

    @torch.no_grad()
    def act(self, observation):
        command = self(observation)
        command[:, 5] = (command[:, 5] >= 0.5).to(command.dtype)
        return command.to(torch.float64)


def observation_spec():
    spec = GtaLazerSpec()
    return dict(
        version="pig.pilot.observable.v1",
        width=60,
        groups=FEATURE_GROUPS,
        normalisation=dict(
            velocity_mps=spec.V_c_mps,
            position_m=spec.R_c_m,
            angular_rate_radps=1 / spec.T_c_s,
            health=1000,
            attitude="unit quaternion; own scalar nonnegative",
            other="dimensionless controls, gear and history-valid bits",
        ),
        history="Six observed world velocities, oldest to newest, 0.1 s spacing; pad first value with invalid bits",
        surface="Existing flat z=0; altitude equals surface clearance",
        action="T2 direction3, pull fraction encoded [-1,1], throttle [-1,1], gear threshold0.5; 5Hz",
        architecture="60 -> 128 ReLU -> 128 ReLU -> 6; tanh first5, sigmoid gear",
    )
