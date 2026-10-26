"""Stock-Lazer merge duel with automatic weapons and two action interfaces."""

import copy
from functools import lru_cache
import hashlib
import json
import math
import numpy as np
import torch
from gymnasium import spaces
from pig.resources import ASSETS
from pig.sim.core.frames import axis_angle as numpy_axis_angle, multiply as numpy_multiply
from pig.sim.flight import (
    GtaLazerPlant,
    State,
    TensorState,
    body_axis,
    inverse_rotate,
    dot,
    norm,
    unit,
)
from pig.sim.llc import GtaTacticalSteering
from pig.sim.weapons import GtaWeapons
from pig.sim.scripted import DGta
from pig.sim.scripted_v2 import DGta2


BASELINES = ["D-B1", "D-BRK", "D-LAG", "D-T", "D-GTA", "D-GTA2"]
EVENTS = [
    "running",
    "cannon",
    "missile",
    "crash",
    "oob",
    "mutual_collision",
    "timeout",
    "simultaneous_death",
]


def segment_distance(a0, a1, b0, b1):
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    aa = dot(u, u)
    bb = dot(u, v)
    cc = dot(v, v)
    dd = dot(u, w)
    ee = dot(v, w)

    def point(p, start, vector, squared):
        t = (dot(p - start, vector) / squared.clamp_min(1e-30)).clamp(0, 1)
        return norm(p - start - t[..., None] * vector)

    distance = torch.minimum(
        torch.minimum(point(a0, b0, v, cc), point(a1, b0, v, cc)),
        torch.minimum(point(b0, a0, u, aa), point(b1, a0, u, aa)),
    )
    denominator = aa * cc - bb * bb
    interior = denominator > 1e-12 * aa * cc
    safe = torch.where(interior, denominator, torch.ones_like(denominator))
    s = (bb * ee - cc * dd) / safe
    t = (aa * ee - bb * dd) / safe
    inside = interior & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    return torch.where(
        inside, torch.minimum(distance, norm(w + s[..., None] * u - t[..., None] * v)), distance
    )


def merge_start(seed):
    path = ASSETS / "flight-coefficients.json"
    return _merge_start(int(seed), hashlib.sha256(path.read_bytes()).hexdigest())


@lru_cache(maxsize=1024)
def _merge_start(seed, coefficients_sha256):
    plant = GtaLazerPlant.fitted(ASSETS / "flight-coefficients.json")
    spec = plant.spec
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 80080])))
    radius = spec.R_c_m
    heading = rng.uniform(-np.pi, np.pi)
    rejected = 0
    while True:
        distance = rng.uniform(12, 20) * radius
        offset = rng.uniform(0.1, 0.4) * radius * rng.choice([-1, 1])
        height_delta = rng.uniform(-0.1, 0.1) * radius
        if np.hypot(offset, height_delta) > 15:
            break
        rejected += 1
    forward = np.array([np.cos(heading), np.sin(heading), 0.0])
    lateral = np.array([-forward[1], forward[0], 0.0])
    separation = forward * np.sqrt(distance**2 - offset**2 - height_delta**2) + lateral * offset
    separation[2] = height_delta
    altitude = rng.uniform(8 * radius + abs(height_delta) / 2, 25 * radius - abs(height_delta) / 2)
    state = State.level(2, spec.V_c_mps, altitude)
    state.p_m[:] = np.array([-separation / 2, separation / 2]) + [0, 0, altitude]
    state.v_mps[:] = np.array([forward, -forward]) * spec.V_c_mps
    alpha, pitch, throttle = plant.level_trim(spec.V_c_mps)
    for i, yaw in enumerate([heading, heading + np.pi]):
        state.q_WB[i] = numpy_multiply(
            numpy_axis_angle(np.array([0.0, 0.0, yaw])),
            numpy_axis_angle(np.array([0.0, -float(alpha), 0.0])),
        )
    state.throttle[:] = throttle
    controls = np.array([[0.0, pitch, 0.0, throttle, 0.0]] * 2, dtype=float)
    entry = {name: value.copy() for name, value in vars(state).items()}
    minimum = distance
    ticks = 0
    work = TensorState.from_numpy(state)
    command = torch.tensor(controls)
    while True:
        previous = work.p_m.clone()
        plant.step(work, command, validate=False)
        ticks += 1
        passed = segment_distance(previous[0:1], work.p_m[0:1], previous[1:2], work.p_m[1:2]).item()
        minimum = min(minimum, passed)
        if minimum <= 15 or work.crashed.any():
            raise RuntimeError("Invalid scripted GTA approach; do not assign an outcome")
        relative = work.p_m[1] - work.p_m[0]
        if dot(relative, work.v_mps[1] - work.v_mps[0]).item() >= 0:
            break
        if ticks > 60 * 130:
            raise RuntimeError("GTA approach watchdog")
    final = work.numpy()
    return dict(
        seed=seed,
        entry=entry,
        state={name: value.copy() for name, value in vars(final).items()},
        controls=controls,
        range_m=distance,
        lateral_offset_m=offset,
        height_delta_m=height_delta,
        radius_m=radius,
        merge_time_s=ticks / 60,
        minimum_pass_m=minimum,
        rejected_draws=rejected,
        coefficients_sha256=coefficients_sha256,
    )


def dispersion_table(seeds, mirrors, max_ticks, device):
    values = np.empty((len(seeds), max_ticks + 1, 2, 2))
    for i, (seed, mirror) in enumerate(zip(seeds, mirrors)):
        for side in [0, 1]:
            rng = np.random.Generator(
                np.random.PCG64(np.random.SeedSequence([int(seed), side ^ int(mirror), 80081]))
            )
            values[i, :, side] = rng.random((max_ticks + 1, 2))
    return torch.as_tensor(values, dtype=torch.float64, device=device)


class GtaDuelEnv:
    dt_s = 1 / 60
    decision_s = 0.1
    substeps = 6
    tensor_fields = [
        "physics_ticks",
        "decision_index",
        "done",
        "score",
        "opponent_score",
        "event",
        "minimum_separation_m",
        "hold_s",
        "maximum_hold_s",
        "locked_time_s",
        "last_applied",
        "tactical_direction",
        "tactical_g",
        "tactical_throttle",
        "tactical_gear",
        "stick_hold",
        "previous_action",
        "target_previous_action",
        "own_code",
        "target_code",
        "game_index",
        "firing_allowed",
    ]

    def __init__(
        self,
        seeds,
        mirrors=None,
        opponents=None,
        agent_arm="S",
        target_arm="T2",
        own_controller=None,
        device="cpu",
        starts=None,
        record=False,
        hold_fire_until_pass=False,
        cannon_axes_m=(5.0, 5.0, 5.0),
        cannon_model="discrete",
        crippled_health=0.0,
        collision_distance_m=15.0,
        student_safety=False,
        ground_rules=False,
        plant="gta_lazer",
        plant_model_path=None,
        plant_fixed_health=True,
        student_ground_rules=False,
        plant_altitude_bounds_m=None,
    ):
        if agent_arm not in ["S", "T2"] or target_arm not in ["S", "T2"]:
            raise ValueError("Unknown GTA action arm")
        if not math.isfinite(crippled_health) or not 0 <= crippled_health < 1000:
            raise ValueError("Invalid terminal health threshold")
        self.crippled_health = float(crippled_health)
        if not math.isfinite(collision_distance_m) or collision_distance_m <= 0:
            raise ValueError("Invalid collision distance")
        self.collision_distance_m = float(collision_distance_m)
        self.student_safety = bool(student_safety)
        self.ground_rules = bool(ground_rules)
        self.student_ground_rules = bool(student_ground_rules)
        self.seeds = np.asarray(seeds, dtype=np.int64)
        self.num_envs = len(self.seeds)
        self.mirrors = (
            np.zeros(self.num_envs, dtype=int)
            if mirrors is None
            else np.asarray(mirrors, dtype=int)
        )
        if self.mirrors.shape != self.seeds.shape:
            raise ValueError("One mirror flag per seed")
        self.device = torch.device(device)
        self.agent_arm = agent_arm
        self.target_arm = target_arm
        self.record = record
        self.plant_name = plant
        if plant == "gta_lazer":
            self.plant = GtaLazerPlant.fitted(ASSETS / "flight-coefficients.json")
        elif plant == "learned_lazer":
            from pig.models.plant import LearnedLazerPlant

            self.plant = LearnedLazerPlant(
                plant_model_path,
                device=self.device,
                fixed_health=plant_fixed_health,
                altitude_input_bounds_m=plant_altitude_bounds_m,
            )
        else:
            raise ValueError("Unknown GTA plant: " + str(plant))
        self.spec = self.plant.spec
        self.max_time_s = max(130.0, 60 * self.spec.T_c_s)
        n = self.num_envs
        entries = [
            merge_start(int(seed)) if starts is None else starts[int(seed)] for seed in self.seeds
        ]
        arrays = {
            name: np.stack(
                [
                    entry["state"][name][:: -1 if mirror else 1].copy()
                    for entry, mirror in zip(entries, self.mirrors)
                ]
            )
            for name in vars(State.level(2))
        }
        self.state = TensorState.from_numpy(State(**arrays), self.device)
        self.start_metadata = entries
        self.llc = GtaTacticalSteering(self.plant, n, self.device)
        self.llc.reset(self.state)
        self.dgta = DGta(n, self.device)
        tau = json.loads((ASSETS / "missile-fit.json").read_text())["turn_speed_tau_s"]
        self.weapons = GtaWeapons(
            n,
            self.device,
            tau,
            missiles_enabled=False,
            cannon_axes_m=cannon_axes_m,
            cannon_model=cannon_model,
        )
        self.firing_allowed = torch.full(
            (n,), not hold_fire_until_pass, dtype=torch.bool, device=self.device
        )

        def floating(shape):
            return torch.zeros(shape, dtype=torch.float64, device=self.device)

        def integer(shape):
            return torch.zeros(shape, dtype=torch.int64, device=self.device)

        self.physics_ticks = integer(n)
        self.decision_index = integer(n)
        self.done = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.score = floating(n)
        self.opponent_score = floating(n)
        self.event = integer(n)
        self.minimum_separation_m = torch.tensor(
            [e["minimum_pass_m"] for e in entries], dtype=torch.float64, device=self.device
        )
        self.hold_s = floating((n, 2))
        self.maximum_hold_s = floating((n, 2))
        self.locked_time_s = floating((n, 2))
        self.last_applied = floating((n, 2, 5))
        self.stick_hold = floating((n, 2, 5))
        self.tactical_direction = unit(self.state.v_mps)
        self.tactical_g = torch.ones((n, 2), dtype=torch.float64, device=self.device)
        self.tactical_throttle = self.state.throttle.clone()
        self.tactical_gear = floating((n, 2))
        trim_controls = np.stack(
            [
                entry["controls"][:: -1 if mirror else 1]
                for entry, mirror in zip(entries, self.mirrors)
            ]
        )
        self.last_applied.copy_(
            torch.tensor(trim_controls, dtype=torch.float64, device=self.device)
        )
        self.stick_hold.copy_(self.last_applied)
        width = 5 if agent_arm == "S" else 6
        target_width = 5 if target_arm == "S" else 6
        self.previous_action = floating((n, width))
        self.target_previous_action = floating((n, target_width))
        for side, arm, previous in [
            (0, agent_arm, self.previous_action),
            (1, target_arm, self.target_previous_action),
        ]:
            if arm == "S":
                previous.copy_(self.last_applied[:, side])
            else:
                previous[:, 0] = 1
                previous[:, 3] = 1
                previous[:, 4] = self.state.throttle[:, side]
        names = ["D-B1"] * n if opponents is None else list(opponents)
        self.has_dgta = "D-GTA" in names or own_controller == "D-GTA"
        self.has_dgta2 = "D-GTA2" in names or own_controller == "D-GTA2"
        if self.has_dgta2:
            self.dgta2 = DGta2(n, self.device)
            if not hold_fire_until_pass:
                self.dgta2.fighting.fill_(True)
                relative = self.state.p_m.flip(1) - self.state.p_m
                side = torch.where(
                    dot(unit(relative), -body_axis(self.state.q_WB, 1)) >= 0, 1.0, -1.0
                )
                self.dgta2.pass_side.copy_(side)
                self.dgta2.break_side.copy_(side)
        self.target_code = torch.tensor(
            [BASELINES.index(name) for name in names], dtype=torch.int64, device=self.device
        )
        self.own_code = torch.full(
            (n,),
            -1 if own_controller is None else BASELINES.index(own_controller),
            dtype=torch.int64,
            device=self.device,
        )
        self.game_index = torch.arange(n, device=self.device)
        self.noise = dispersion_table(
            self.seeds, self.mirrors, math.ceil(self.max_time_s / self.dt_s) + 300, self.device
        )
        low = np.full(width, -1.0)
        low[-1] = 0.0
        self.action_space = spaces.Box(low, np.ones(width), dtype=np.float64)
        self._graph = None
        self._bindings = None
        self._graph_decision = False
        self.last_physics = []
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(self.observe().shape[1],), dtype=np.float64
        )

    @property
    def time_s(self):
        return self.physics_ticks.to(torch.float64) * self.dt_s

    def scripted(self, side, force_pursuit=False):
        own = self.state.p_m[:, side]
        other = self.state.p_m[:, 1 - side]
        velocity = unit(self.state.v_mps[:, side])
        enemy_velocity = unit(self.state.v_mps[:, 1 - side])
        displacement = other - own
        distance = norm(displacement)
        los = unit(displacement)
        code = (
            torch.zeros_like(self.target_code)
            if force_pursuit
            else (self.own_code if side == 0 else self.target_code)
        )
        canopy = body_axis(self.state.q_WB[:, side], 2)
        fallback = unit(canopy - dot(canopy, los)[..., None] * los)
        cosine = dot(velocity, los)
        breaking = unit(
            -torch.where((cosine >= 0)[..., None], 1.0, -1.0) * (velocity - cosine[..., None] * los)
        )
        breaking = torch.where((norm(breaking) < 1e-12)[..., None], fallback, breaking)
        threatened = (
            dot(body_axis(self.state.q_WB[:, 1 - side], 0), -los) >= math.cos(math.radians(60))
        ) & (distance < 4 * self.spec.R_c_m)
        direction = torch.where(((code == 1) & threatened)[..., None], breaking, los)
        direction = torch.where(
            (code == 2)[..., None], unit(displacement - self.spec.R_c_m * enemy_velocity), direction
        )
        closing = dot(los, self.state.v_mps[:, side] - self.state.v_mps[:, 1 - side])
        brake = (code == 3) & (distance < 300) & (closing > 20)
        throttle = torch.where(brake, -torch.ones_like(distance), torch.ones_like(distance))
        return direction, torch.ones_like(distance), throttle

    def _encode(self, side, direction, g, throttle):
        velocity = unit(self.state.v_mps[:, side])
        up = body_axis(self.state.q_WB[:, side], 2)
        z = unit(up - dot(up, velocity)[..., None] * velocity)
        y = torch.linalg.cross(z, velocity, dim=-1)
        return torch.stack(
            [
                dot(direction, velocity),
                dot(direction, y),
                dot(direction, z),
                2 * g - 1,
                throttle,
                torch.zeros_like(g),
            ],
            -1,
        )

    def pursuit_command(self, block_s=0.2):
        direction, g, throttle = self.scripted(0, True)
        if self.agent_arm == "T2":
            return self._encode(0, direction, g, throttle)
        directions = self.tactical_direction.clone()
        gs = self.tactical_g.clone()
        th = self.tactical_throttle.clone()
        directions[:, 0] = direction
        gs[:, 0] = g
        th[:, 0] = throttle
        mask = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        mask[:, 0] = ~self.done
        sticks = self.llc.track(self.state, directions, gs, th, block_s, mask)[:, 0]
        return torch.cat(
            [sticks, torch.zeros((self.num_envs, 1), dtype=torch.float64, device=self.device)], -1
        )

    def _decision(self, actions, validate=True):
        n = self.num_envs
        active = ~self.done
        td, tg, tt = self.scripted(1)
        ad, ag, at = self.scripted(0)
        directions = torch.stack([ad, td], 1)
        fractions = torch.stack([ag, tg], 1)
        throttles = torch.stack([at, tt], 1)
        scripted_sticks = None
        s_mask = torch.zeros((n, 2), dtype=torch.bool, device=self.device)
        if self.agent_arm == "S":
            s_mask[:, 0] = (self.own_code >= 0) & active
        if self.target_arm == "S":
            s_mask[:, 1] = active
        if self.agent_arm == "S" or self.target_arm == "S":
            scripted_sticks = self.llc.track(
                self.state, directions, fractions, throttles, self.decision_s, s_mask
            )
            scripted_sticks = torch.cat(
                [scripted_sticks, torch.zeros((n, 2, 1), dtype=torch.float64, device=self.device)],
                -1,
            )
        if actions is None:
            if ((self.own_code < 0) & active).any():
                raise ValueError("External agent commands required")
            requested = (
                scripted_sticks[:, 0] if self.agent_arm == "S" else self._encode(0, ad, ag, at)
            )
        else:
            requested = torch.as_tensor(actions, dtype=torch.float64, device=self.device)
            if requested.shape != self.previous_action.shape or (
                validate and not torch.isfinite(requested).all()
            ):
                raise ValueError("Invalid GTA action batch")
            requested = requested.clamp(-1, 1)
            requested[..., -1] = requested[..., -1].clamp(0, 1)
        if self.agent_arm == "S":
            self.stick_hold[:, 0] = requested
        else:
            both = torch.zeros((n, 2, 6), dtype=torch.float64, device=self.device)
            both[:, 0] = requested
            both[:, 1] = self._encode(1, td, tg, tt)
            self.tactical_gear[:, 0] = requested[..., -1]
            decoded = self.llc.decode(self.state, both)
            directions[:, 0] = decoded[0][:, 0]
            fractions[:, 0] = decoded[1][:, 0]
            throttles[:, 0] = decoded[2][:, 0]
        if self.target_arm == "S":
            self.stick_hold[:, 1] = scripted_sticks[:, 1]
            target_requested = scripted_sticks[:, 1]
        else:
            target_requested = self._encode(1, td, tg, tt)
        self.tactical_direction.copy_(directions)
        self.tactical_g.copy_(fractions)
        self.tactical_throttle.copy_(throttles)
        self.previous_action.copy_(torch.where(active[:, None], requested, self.previous_action))
        self.target_previous_action.copy_(
            torch.where(active[:, None], target_requested, self.target_previous_action)
        )
        return active

    def _snapshot_objects(self):
        objects = [self, self.state, self.weapons.state, self.llc, self.dgta]
        return objects + [self.dgta2] if self.has_dgta2 else objects

    def _mutable(self):
        for obj in self._snapshot_objects():
            names = (
                self.tensor_fields
                if obj is self
                else [name for name, value in vars(obj).items() if isinstance(value, torch.Tensor)]
            )
            for name in names:
                yield obj, name, getattr(obj, name)

    def _physics(self):
        active = ~self.done
        saved = [(obj, name, value.clone()) for obj, name, value in self._mutable()]
        old_position = self.state.p_m.clone()
        track_mask = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        if self.agent_arm == "T2":
            track_mask[:, 0] = active
        if self.target_arm == "T2":
            track_mask[:, 1] = active
        controls = self.stick_hold.clone()
        if self.agent_arm == "T2" or self.target_arm == "T2":
            baseline = torch.stack(
                [
                    (self.own_code >= 0) & (self.own_code < 4),
                    (self.target_code >= 0) & (self.target_code < 4),
                ],
                -1,
            )
            safety = torch.zeros_like(track_mask)
            if self.student_safety:
                safety[:, 0] = track_mask[:, 0]
            tracked = self.llc.track(
                self.state,
                self.tactical_direction,
                self.tactical_g,
                self.tactical_throttle,
                self.dt_s,
                track_mask,
                baseline & track_mask,
                **dict(
                    ({"student_safety_mask": safety} if self.student_safety else {}),
                    **({"ground_rules": True} if self.ground_rules else {}),
                    **({"student_ground_rules": True} if self.student_ground_rules else {}),
                ),
            )
            tracked = torch.cat([tracked, self.tactical_gear[..., None]], -1)
            if self.ground_rules:
                from pig.sim import ground

                for mask, student in [(baseline & track_mask, False), (safety, True)]:
                    danger = ground.guard_trigger(self.state, student) & mask
                    tracked[..., -1] = torch.where(
                        danger, ground.pullout(self.state)[2], tracked[..., -1]
                    )
            elif self.student_ground_rules:
                from pig.sim import ground

                danger = ground.guard_trigger(self.state, True) & safety
                tracked[..., -1] = torch.where(
                    danger, ground.pullout(self.state)[2], tracked[..., -1]
                )
            controls = torch.where(track_mask[..., None], tracked, controls)
        if self.has_dgta:
            dgta_mask = (
                torch.stack([self.own_code == 4, self.target_code == 4], -1) & active[:, None]
            )
            dgta_controls = self.dgta.step(
                self.state,
                self.time_s,
                self.dt_s,
                dgta_mask,
                **({"ground_rules": True} if self.ground_rules else {}),
            )
            controls = torch.where(dgta_mask[..., None], dgta_controls, controls)
        if self.has_dgta2:
            dgta2_mask = (
                torch.stack([self.own_code == 5, self.target_code == 5], -1) & active[:, None]
            )
            v2_controls = self.dgta2.step(
                self.state,
                self.time_s,
                self.dt_s,
                dgta2_mask,
                **({"ground_rules": True} if self.ground_rules else {}),
            )
            controls = torch.where(dgta2_mask[..., None], v2_controls, controls)
        controls = self.weapons.cap_throttle(controls)
        self.last_applied = controls
        if self.plant_name == "learned_lazer":
            self.plant.step(self.state, controls, validate=False, health=self.weapons.state.health)
        else:
            self.plant.step(self.state, controls, validate=False)
        self.physics_ticks = self.physics_ticks + active.to(torch.int64)
        ground = self.state.crashed
        oob = (self.state.p_m[..., :2].abs() > 80 * self.spec.R_c_m).any(-1)
        collision = (
            segment_distance(
                old_position[:, 0], self.state.p_m[:, 0], old_position[:, 1], self.state.p_m[:, 1]
            )
            <= self.collision_distance_m
        )
        self.minimum_separation_m = torch.minimum(
            self.minimum_separation_m,
            segment_distance(
                old_position[:, 0], self.state.p_m[:, 0], old_position[:, 1], self.state.p_m[:, 1]
            ),
        )
        failed = ground
        w = self.weapons.state
        w.health = torch.where(failed, 0.0, w.health)
        w.death_cause = torch.where(ground, 3, w.death_cause)
        noise = self.noise[
            self.game_index, self.physics_ticks.clamp_max(int(self.noise.shape[1]) - 1)
        ]
        relative = self.state.p_m[:, 1] - self.state.p_m[:, 0]
        previous_relative = old_position[:, 1] - old_position[:, 0]
        self.firing_allowed = self.firing_allowed | (
            dot(relative, relative) > dot(previous_relative, previous_relative)
        )
        event_noise = self.noise[
            self.game_index, (self.physics_ticks + 1).clamp_max(int(self.noise.shape[1]) - 1)
        ]
        firing = self.firing_allowed[:, None]
        if self.has_dgta2:
            firing = firing & torch.where(dgta2_mask, self.dgta2.gun_allowed, True)
        weapon_info = self.weapons.tick(
            self.state,
            self.time_s,
            self.dt_s,
            noise,
            old_position,
            firing,
            event_uniform=event_noise,
        )
        self.locked_time_s = self.locked_time_s + weapon_info["locked"] * self.dt_s
        self._update_hold()
        dead = w.health <= self.crippled_health
        if self.crippled_health > 0:
            w.death_cause = torch.where(dead & ~ground & (w.death_cause == 0), 1, w.death_cause)
        oob_draw = oob.any(-1)
        terminal = failed.any(-1) | dead.any(-1) | collision | oob_draw
        score = dead[:, 1].to(torch.float64) - dead[:, 0].to(torch.float64)
        score = torch.where(collision, -1.0, score)
        other = torch.where(collision, -1.0, -score)
        victim_cause = torch.where(score > 0, w.death_cause[:, 1], w.death_cause[:, 0])
        event = torch.where(dead.all(-1), 7, victim_cause)
        event = torch.where(failed.any(-1), torch.where(ground.any(-1), 3, 4), event)
        event = torch.where(collision, 5, event)
        score = torch.where(oob_draw, 0.0, score)
        other = torch.where(oob_draw, 0.0, other)
        event = torch.where(oob_draw, 4, event)
        self.score = torch.where(terminal, score, self.score)
        self.opponent_score = torch.where(terminal, other, self.opponent_score)
        self.event = torch.where(terminal, event, self.event)
        self.done = self.done | terminal
        timeout = ~self.done & (self.time_s + 1e-12 >= self.max_time_s)
        self.event = torch.where(timeout, 6, self.event)
        self.done = self.done | timeout
        for obj, name, old in saved:
            value = getattr(obj, name)
            mask = active.reshape((self.num_envs,) + (1,) * (value.ndim - 1))
            setattr(obj, name, torch.where(mask, value, old))

    def _update_hold(self):
        relative = self.state.p_m.flip(1) - self.state.p_m
        distance = norm(relative)
        los = unit(relative)
        ata = dot(body_axis(self.state.q_WB, 0), los)
        aspect = dot(unit(self.state.v_mps.flip(1)), los)
        zone = (
            (distance >= 0.3 * self.spec.R_c_m)
            & (distance <= 2 * self.spec.R_c_m)
            & (ata >= math.cos(math.radians(20)))
            & (aspect >= 0.5)
        )
        self.hold_s = torch.where(
            zone, (self.hold_s + self.dt_s).clamp_max(2 * self.spec.T_c_s), 0.0
        )
        self.maximum_hold_s = torch.maximum(self.maximum_hold_s, self.hold_s)

    def phi(self):
        relative = self.state.p_m.flip(1) - self.state.p_m
        distance = norm(relative)
        los = unit(relative)
        ata = dot(body_axis(self.state.q_WB, 0), los).clamp(-1, 1).acos()
        aspect = dot(unit(self.state.v_mps.flip(1)), los).clamp(-1, 1).acos()
        potential = 0.5 * (
            0.3 * (1 - ata / math.pi)
            + 0.2 * (1 - aspect / math.pi)
            + 0.2 * torch.exp(-(((distance - self.spec.R_c_m) / (1.5 * self.spec.R_c_m)) ** 2))
            + 0.3 * self.hold_s / (2 * self.spec.T_c_s)
        )
        return potential[:, 0] - potential[:, 1]

    def _physics_block(self):
        self.last_physics = []
        for _ in range(self.substeps):
            self._physics()
            if self.record:
                self.last_physics.append(self.frame())
        if self._bindings is not None:
            for obj, name, buffer in self._bindings:
                current = getattr(obj, name)
                if current is not buffer:
                    buffer.copy_(current)
                    setattr(obj, name, buffer)

    def enable_cuda_graph(self, include_decision=False):
        if self.device.type != "cuda":
            raise ValueError("CUDA graph requires CUDA backend")
        if self._graph is not None:
            return
        self._graph_decision = include_decision
        self._graph_command = self.previous_action.clone()
        self._bindings = list(self._mutable())
        before = [v.clone() for _, _, v in self._bindings]
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))

        def restore():
            for (obj, name, buffer), value in zip(self._bindings, before):
                buffer.copy_(value)
                setattr(obj, name, buffer)

        def advance():
            if include_decision:
                active = self._decision(self._graph_command, False)
            self._physics_block()
            if include_decision:
                self.decision_index.add_(active.to(torch.int64))

        with torch.cuda.stream(stream):
            for _ in range(2):
                advance()
                restore()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            advance()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        restore()
        self._graph = graph
        self._graph_frames = self.last_physics

    def validate(self):
        if self.weapons.state.capacity_error.any():
            raise RuntimeError("Missile slot capacity error; reject this run")
        checks = []
        for obj, name, value in self._mutable():
            if value.is_floating_point():
                checks.append(
                    (~torch.isnan(value) & (value >= 0)).all()
                    if obj is self.weapons.state and name == "cripple_at_s"
                    else torch.isfinite(value).all()
                )
        if not torch.stack(checks).all():
            raise RuntimeError("Nonfinite GTA state; reject this run")

    def step(self, actions=None, validate=True, outputs=True):
        old_phi = self.phi() if outputs else None
        if self._graph_decision:
            if actions is None:
                raise ValueError("Decision graph needs explicit commands")
            requested = torch.as_tensor(actions, dtype=torch.float64, device=self.device)
            if requested.shape != self.previous_action.shape or (
                validate and not torch.isfinite(requested).all()
            ):
                raise ValueError("Invalid GTA action batch")
            self._graph_command.copy_(requested)
            active = ~self.done
        else:
            active = self._decision(actions, validate)
        if self._graph is None:
            self._physics_block()
        else:
            # Command preparation may rebind a field; graph inputs keep their pointers.
            for obj, name, buffer in self._bindings:
                current = getattr(obj, name)
                if current is not buffer:
                    buffer.copy_(current)
                    setattr(obj, name, buffer)
            self._graph.replay()
            self.last_physics = self._graph_frames
        if not self._graph_decision:
            self.decision_index = self.decision_index + active.to(torch.int64)
        if validate:
            self.validate()
        if not outputs:
            return
        terminated = self.done & (self.event != 6)
        truncated = self.done & (self.event == 6)
        reward = torch.where(
            active, self.score + (0.997 * torch.where(terminated, 0.0, self.phi()) - old_phi), 0.0
        )
        return self.observe(), reward, terminated, truncated, self.info()

    def observe(self):
        s = self.state
        q = s.q_WB[:, 0]
        relative = s.p_m[:, 1] - s.p_m[:, 0]
        gravity_body = torch.stack([body_axis(q, i)[:, 2] for i in range(3)], -1)
        w = self.weapons.state
        now = self.time_s[:, None]
        cripple = torch.where(
            torch.isfinite(w.cripple_at_s),
            (w.cripple_at_s - now).clamp_min(0) / 4,
            torch.ones_like(w.cripple_at_s),
        )
        missile_p = w.missile_position.reshape(self.num_envs, 12, 3) - s.p_m[:, 0, None, :]
        missile_v = (w.missile_direction * w.missile_speed[..., None]).reshape(
            self.num_envs, 12, 3
        ) - s.v_mps[:, 0, None, :]
        missile_q = q[:, None, :].expand(-1, 12, -1)
        enabled = w.missile_active.reshape(self.num_envs, 12)
        missiles = (
            torch.cat(
                [
                    enabled[..., None],
                    inverse_rotate(missile_q, missile_p) / self.spec.R_c_m,
                    inverse_rotate(missile_q, missile_v) / self.spec.V_c_mps,
                    w.missile_age.reshape(self.num_envs, 12, 1) / 10,
                ],
                -1,
            )
            * enabled[..., None]
        )
        return torch.cat(
            [
                inverse_rotate(q, s.v_mps[:, 0]) / self.spec.V_c_mps,
                s.rates_radps[:, 0] * self.spec.T_c_s,
                gravity_body,
                s.p_m[:, 0, 2:3] / self.spec.R_c_m,
                self.time_s[:, None] / self.max_time_s,
                inverse_rotate(q, relative) / self.spec.R_c_m,
                inverse_rotate(q, s.v_mps[:, 1] - s.v_mps[:, 0]) / self.spec.V_c_mps,
                inverse_rotate(q, body_axis(s.q_WB[:, 1], 0)),
                inverse_rotate(q, body_axis(s.q_WB[:, 1], 2)),
                w.health / 1000,
                w.lock_s.clamp_max(1),
                (w.reload_at_s - now).clamp_min(0) / 2,
                cripple,
                s.gear_position,
                self.previous_action,
                self.llc.commit_s[:, :1] / 0.5,
                self.llc.turn_side[:, :1],
                self.llc.break_side[:, :1],
                self.llc.last_roll[:, :1],
                missiles.flatten(1),
            ],
            -1,
        )

    def info(self):
        return dict(
            score=self.score.clone(),
            opponent_score=self.opponent_score.clone(),
            event=self.event.clone(),
            time_s=self.time_s,
            health=self.weapons.state.health.clone(),
            minimum_separation_m=self.minimum_separation_m.clone(),
            hold_s=self.maximum_hold_s.clone(),
            locked_time_s=self.locked_time_s.clone(),
        )

    def frame(self):
        result = {name: getattr(self.state, name).clone() for name in vars(self.state)}
        result.update(
            time_s=self.time_s,
            health=self.weapons.state.health.clone(),
            lock_s=self.weapons.state.lock_s.clone(),
            cannon_events=self.weapons.state.cannon_events.clone(),
            cannon_big_events=self.weapons.state.cannon_big_events.clone(),
            missile_position=self.weapons.state.missile_position.clone(),
            missile_active=self.weapons.state.missile_active.clone(),
            controls=self.last_applied.clone(),
            fighting=self.dgta.fighting.clone(),
            firing_allowed=self.firing_allowed.clone(),
        )
        if self.has_dgta2:
            mask = torch.stack([self.own_code == 5, self.target_code == 5], -1)
            result["fighting"] = torch.where(mask, self.dgta2.fighting, result["fighting"])
            for name in ["gun_allowed", "omega", "floor_sin", "remerge_side", "fight_started_s"]:
                result["v2_" + name] = getattr(self.dgta2, name).clone()
        return result

    def clone(self, repeats=1):
        other = copy.copy(self)
        other.num_envs = self.num_envs * repeats
        other.state = TensorState(
            *(value.repeat_interleave(repeats, 0).clone() for value in vars(self.state).values())
        )
        other.weapons = GtaWeapons(
            other.num_envs,
            self.device,
            self.weapons.turn_speed_tau_s,
            self.weapons.missiles_enabled,
            self.weapons.cannon_axes_m,
            self.weapons.cannon_model,
        )
        other.llc = GtaTacticalSteering(self.plant, other.num_envs, self.device)
        other.dgta = DGta(other.num_envs, self.device)
        objects = [
            (self.weapons.state, other.weapons.state),
            (self.llc, other.llc),
            (self.dgta, other.dgta),
        ]
        if self.has_dgta2:
            other.dgta2 = DGta2(other.num_envs, self.device)
            objects.append((self.dgta2, other.dgta2))
        for source, destination in objects:
            for name, value in vars(source).items():
                if isinstance(value, torch.Tensor):
                    setattr(destination, name, value.repeat_interleave(repeats, 0).clone())
        for name in self.tensor_fields:
            setattr(other, name, getattr(self, name).repeat_interleave(repeats, 0).clone())
        other.seeds = np.repeat(self.seeds, repeats)
        other.mirrors = np.repeat(self.mirrors, repeats)
        other._graph = None
        other._bindings = None
        other._graph_decision = False
        other.record = False
        other.last_physics = []
        return other

    def copy_from(self, source, repeats=1):
        if self.num_envs != source.num_envs * repeats:
            raise ValueError("Clone row count mismatch")
        for (target_obj, name, _), (source_obj, source_name, value) in zip(
            self._mutable(), source._mutable()
        ):
            if name != source_name:
                raise RuntimeError("Incomplete GTA clone mapping")
            getattr(target_obj, name).copy_(value.repeat_interleave(repeats, 0))
