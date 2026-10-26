"""Automatic GTA weapon rules, independent of controller identity."""

from dataclasses import dataclass
import math
import torch
from pig.sim.flight import dot, norm, unit, rotate, inverse_rotate, atan2, body_axis


def cannon_damage_rate(distance):
    middle = torch.where(
        distance < 120, 1 - 0.7 * (distance - 100) / 20, torch.full_like(distance, 0.3)
    )
    falloff = torch.where(distance <= 100, 1.0, middle)
    return 113 * torch.where(distance <= 180, falloff, 0.0)


def cannon_event_parameters(distance):
    fraction = ((distance - 100) / 50).clamp(0, 1)
    small = 15 + (4.5 - 15) * fraction
    p_big = 0.6 + (0.03 - 0.6) * fraction
    return torch.where(distance <= 180, small, 0.0), torch.where(distance <= 180, p_big, 0.0)


def lock_envelope(relative_body):
    azimuth = atan2(-relative_body[..., 1], relative_body[..., 0])
    elevation = atan2(
        relative_body[..., 2], torch.sqrt(relative_body[..., 0] ** 2 + relative_body[..., 1] ** 2)
    )
    limit = math.radians(30)
    return (
        (azimuth.abs() <= limit + 1e-12)
        & (elevation.abs() <= limit + 1e-12)
        & (norm(relative_body) <= 450 + 1e-12)
    )


def swept_hit(old_relative, new_relative, radius=5.0):
    change = new_relative - old_relative
    fraction = (-dot(old_relative, change) / dot(change, change).clamp_min(1e-12)).clamp(0, 1)
    return norm(old_relative + fraction[..., None] * change) <= radius


def cannon_intersection(relative, direction, target_orientation, axes_m=(5.0, 5.0, 5.0)):
    along = dot(relative, direction)
    if tuple(axes_m) == (5.0, 5.0, 5.0):
        return (along >= 0) & (norm(relative - along[..., None] * direction) <= 5)
    lateral, vertical, longitudinal = axes_m
    scale = torch.empty_like(relative)
    scale[..., 0].fill_(longitudinal)
    scale[..., 1].fill_(lateral)
    scale[..., 2].fill_(vertical)
    origin = inverse_rotate(target_orientation, -relative) / scale
    ray = inverse_rotate(target_orientation, direction) / scale
    closest = (-dot(origin, ray) / dot(ray, ray).clamp_min(1e-12)).clamp_min(0)
    return dot(origin + closest[..., None] * ray, origin + closest[..., None] * ray) <= 1


@dataclass
class WeaponState:
    health: torch.Tensor
    lock_s: torch.Tensor
    reload_at_s: torch.Tensor
    cripple_at_s: torch.Tensor
    death_cause: torch.Tensor
    cannon_damage: torch.Tensor
    cannon_events: torch.Tensor
    cannon_big_events: torch.Tensor
    missile_hits: torch.Tensor
    missile_position: torch.Tensor
    missile_direction: torch.Tensor
    missile_speed: torch.Tensor
    missile_age: torch.Tensor
    missile_active: torch.Tensor
    capacity_error: torch.Tensor

    @classmethod
    def create(cls, n, device="cpu"):
        def zeros(shape):
            return torch.zeros(shape, dtype=torch.float64, device=device)

        shape = (n, 2)
        missiles = (n, 2, 6)
        return cls(
            torch.full(shape, 1000.0, dtype=torch.float64, device=device),
            zeros(shape),
            zeros(shape),
            torch.full(shape, float("inf"), dtype=torch.float64, device=device),
            torch.zeros(shape, dtype=torch.int64, device=device),
            zeros(shape),
            torch.zeros(shape, dtype=torch.int64, device=device),
            torch.zeros(shape, dtype=torch.int64, device=device),
            torch.zeros(shape, dtype=torch.int64, device=device),
            zeros(missiles + (3,)),
            zeros(missiles + (3,)),
            zeros(missiles),
            zeros(missiles),
            torch.zeros(missiles, dtype=torch.bool, device=device),
            torch.zeros(n, dtype=torch.bool, device=device),
        )

    def copy(self):
        return WeaponState(*(v.clone() for v in vars(self).values()))


class GtaWeapons:
    def __init__(
        self,
        n,
        device="cpu",
        turn_speed_tau_s=2.0835842028156475,
        missiles_enabled=True,
        cannon_axes_m=(5.0, 5.0, 5.0),
        cannon_model="continuous",
    ):
        if not math.isfinite(turn_speed_tau_s) or turn_speed_tau_s <= 0:
            raise ValueError("Positive fitted missile time constant required")
        self.state = WeaponState.create(n, device)
        self.turn_speed_tau_s = turn_speed_tau_s
        self.missiles_enabled = missiles_enabled
        if cannon_model not in ["continuous", "discrete"]:
            raise ValueError("Unknown cannon damage model")
        self.cannon_model = cannon_model
        self.cannon_axes_m = tuple(float(x) for x in cannon_axes_m)
        if len(self.cannon_axes_m) != 3 or not all(
            math.isfinite(x) and x > 0 for x in self.cannon_axes_m
        ):
            raise ValueError(
                "Positive finite lateral, vertical and longitudinal cannon semi-axes required"
            )
        self.basis = torch.eye(3, dtype=torch.float64, device=device)

    def cap_throttle(self, controls):
        result = controls.clone()
        crippled = torch.isfinite(self.state.cripple_at_s)
        result[..., 3] = torch.where(crippled, result[..., 3].clamp_max(0.3), result[..., 3])
        return result

    def tick(
        self,
        aircraft,
        time_s,
        dt_s,
        dispersion_uniform,
        previous_positions=None,
        firing_allowed=True,
        event_uniform=None,
    ):
        w = self.state
        device = aircraft.p_m.device
        n = len(aircraft.p_m)
        clock = torch.as_tensor(time_s, dtype=torch.float64, device=device).expand(n)
        previous_health = w.health.clone()
        alive = w.health > 0
        expired = (clock[:, None] + 1e-12 >= w.cripple_at_s) & alive
        w.health = torch.where(expired, 0.0, w.health)
        w.death_cause = torch.where(expired, 2, w.death_cause)
        previous_positions = (
            aircraft.p_m - aircraft.v_mps * dt_s
            if previous_positions is None
            else previous_positions
        )
        self.advance_missiles(aircraft, clock, dt_s, previous_positions)
        alive = w.health > 0
        relative = aircraft.p_m.flip(1) - aircraft.p_m
        body = inverse_rotate(aircraft.q_WB, relative)
        in_envelope = lock_envelope(body) & alive
        w.lock_s = torch.where(in_envelope, w.lock_s + dt_s, 0.0)
        locked = in_envelope & (w.lock_s + 1e-12 >= 1.0)
        fire = (
            locked
            & (clock[:, None] + 1e-12 >= w.reload_at_s)
            & self.missiles_enabled
            & firing_allowed
        )
        free = ~w.missile_active
        w.capacity_error = w.capacity_error | (fire & ~free.any(-1)).any(-1)
        slot = free.to(torch.int64).argmax(-1)
        spawn = (torch.arange(6, device=device) == slot[..., None]) & fire[..., None]
        nose = body_axis(aircraft.q_WB, 0)
        w.missile_position = torch.where(
            spawn[..., None], aircraft.p_m[:, :, None, :], w.missile_position
        )
        w.missile_direction = torch.where(
            spawn[..., None], nose[:, :, None, :], w.missile_direction
        )
        w.missile_speed = torch.where(spawn, 122.0, w.missile_speed)
        w.missile_age = torch.where(spawn, 0.0, w.missile_age)
        w.missile_active = w.missile_active | spawn
        w.reload_at_s = torch.where(fire, clock[:, None] + 2.0, w.reload_at_s)
        random = torch.as_tensor(dispersion_uniform, dtype=torch.float64, device=device)
        if random.shape != (n, 2, 2):
            raise ValueError("Require two deterministic uniform dispersion draws per shooter")
        angle = math.radians(0.2) * random[..., 0].sqrt()
        phase = 2 * math.pi * random[..., 1]
        dispersed = torch.stack(
            [angle.cos(), angle.sin() * phase.cos(), angle.sin() * phase.sin()], -1
        )
        direction = rotate(aircraft.q_WB, dispersed)
        hits = (
            cannon_intersection(relative, direction, aircraft.q_WB.flip(1), self.cannon_axes_m)
            & alive
            & firing_allowed
        )
        distance = norm(relative)
        if self.cannon_model == "discrete":
            events = torch.as_tensor(event_uniform, dtype=torch.float64, device=device)
            if events.shape != (n, 2, 2):
                raise ValueError("Require timing and magnitude draws per shooter")
            small, p_big = cannon_event_parameters(distance)
            fired_event = hits & (distance <= 180) & (events[..., 0] < 7.5 * dt_s)
            big = fired_event & (events[..., 1] < p_big)
            damage = torch.where(big, 650.0, small) * fired_event
            w.cannon_events = w.cannon_events + fired_event.flip(1).to(torch.int64)
            w.cannon_big_events = w.cannon_big_events + big.flip(1).to(torch.int64)
        else:
            damage = cannon_damage_rate(distance) * hits * dt_s
        received = damage.flip(1)
        w.cannon_damage = w.cannon_damage + received
        after = (w.health - received).clamp_min(0)
        killed = (w.health > 0) & (after <= 0)
        w.health = after
        w.death_cause = torch.where(killed, 1, w.death_cause)
        return dict(
            locked=locked,
            fired=fire,
            cannon_hits=hits,
            cannon_damage=received,
            killed=(previous_health > 0) & (w.health <= 0),
            health=w.health.clone(),
        )

    def advance_missiles(self, aircraft, clock, dt_s, previous_positions):
        w = self.state
        active = w.missile_active
        target = aircraft.p_m.flip(1)[:, :, None, :]
        desired = unit(target - w.missile_position)
        current = w.missile_direction
        cosine = dot(current, desired).clamp(-1, 1)
        error = cosine.acos()
        homing = active & (w.missile_age + 1e-12 >= 1.0)
        turn = torch.where(
            homing, torch.minimum(error, torch.full_like(error, math.pi / 2 * dt_s)), 0.0
        )
        perpendicular = desired - cosine[..., None] * current
        fallback = self.basis[current.abs().argmin(-1)]
        fallback = unit(fallback - dot(fallback, current)[..., None] * current)
        perpendicular = torch.where(
            (norm(perpendicular) < 1e-12)[..., None], fallback, unit(perpendicular)
        )
        direction = unit(turn.cos()[..., None] * current + turn.sin()[..., None] * perpendicular)
        goal = 122.0 - 42.0 * (turn / (math.pi / 2 * dt_s)).clamp(0, 1)
        speed = w.missile_speed + (goal - w.missile_speed) * (
            1 - math.exp(-dt_s / self.turn_speed_tau_s)
        )
        speed = torch.where(active, speed, w.missile_speed)
        next_position = w.missile_position + direction * speed[..., None] * dt_s
        old_target = previous_positions.flip(1)[:, :, None, :]
        hit = (
            active
            & swept_hit(w.missile_position - old_target, next_position - target)
            & (w.missile_age < 10.0)
        )
        struck = hit.any(-1).flip(1) & (w.health > 0)
        first = struck & ~torch.isfinite(w.cripple_at_s)
        w.cripple_at_s = torch.where(first, clock[:, None] + 4.0, w.cripple_at_s)
        w.health = torch.where(struck, w.health.clamp_max(250.0), w.health)
        w.missile_hits = w.missile_hits + struck.to(torch.int64)
        w.missile_position = torch.where(active[..., None], next_position, w.missile_position)
        w.missile_direction = torch.where(active[..., None], direction, w.missile_direction)
        w.missile_speed = speed
        w.missile_age = torch.where(active, w.missile_age + dt_s, w.missile_age)
        w.missile_active = active & ~hit & (w.missile_age + 1e-12 < 10.0)
