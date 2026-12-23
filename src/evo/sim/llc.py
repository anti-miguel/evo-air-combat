"""GTA tracker with bank deadband, turn-side memory and a bounded bank target."""

import math
import torch
from evo.sim.flight import dot, norm, unit, body_axis, inverse_rotate, atan2
from evo.sim.scripted import DGta


class GtaLLCv2:
    bank_slew_radps = math.pi

    def __init__(self, plant, n, device="cpu"):
        self.plant = plant
        self.up_target = torch.zeros((n, 2, 3), dtype=torch.float64, device=device)
        self.turn_side = torch.ones((n, 2), dtype=torch.float64, device=device)
        self.switch_count = torch.zeros((n, 2), dtype=torch.int64, device=device)

    def reset(self, state):
        self.up_target = body_axis(state.q_WB, 2)
        self.turn_side.fill_(1)
        self.switch_count.zero_()

    def choose_turn(self, phi, astern):
        opposite = phi * self.turn_side < 0
        alternate = phi + 2 * math.pi * self.turn_side
        advantage = alternate.abs() - phi.abs()
        switch = astern & opposite & (advantage > math.radians(20) + 1e-12)
        self.switch_count = self.switch_count + switch.to(torch.int64)
        shortest_side = torch.where(phi >= 0, 1.0, -1.0)
        self.turn_side = torch.where(switch | ~astern, shortest_side, self.turn_side)
        return torch.where(astern & opposite & ~switch, alternate, phi)

    def decode(self, state, command):
        raw = command[..., :3]
        straight = torch.zeros_like(raw)
        straight[..., 0] = 1
        local = torch.where((norm(raw) >= 0.1)[..., None], unit(raw), straight)
        velocity = unit(state.v_mps)
        up = body_axis(state.q_WB, 2)
        projected = up - dot(up, velocity)[..., None] * velocity
        fallback = body_axis(state.q_WB, 0)
        z = unit(
            torch.where(
                (norm(projected) < 1e-12)[..., None],
                fallback - dot(fallback, velocity)[..., None] * velocity,
                projected,
            )
        )
        y = torch.linalg.cross(z, velocity, dim=-1)
        desired = unit(local[..., :1] * velocity + local[..., 1:2] * y + local[..., 2:3] * z)
        return desired, (command[..., 3] + 1) / 2, command[..., 4]

    def track(self, state, direction, g_fraction, throttle, dt_s=1 / 60, update_mask=None):
        old_up, old_side, old_count = self.up_target, self.turn_side, self.switch_count
        c = self.plant.coefficients
        spec = self.plant.spec
        speed = norm(state.v_mps).clamp_min(1.0)
        velocity = unit(state.v_mps)
        up = body_axis(state.q_WB, 2)
        canopy = unit(up - dot(up, velocity)[..., None] * velocity)
        cosine = dot(velocity, direction).clamp(-1, 1)
        error = cosine.acos()
        deadband = error <= math.radians(8)
        astern = error > math.radians(150)
        lateral = direction - cosine[..., None] * velocity
        lateral = unit(torch.where((norm(lateral) < 1e-12)[..., None], canopy, lateral))
        omega = torch.minimum(
            error / (0.2 * spec.T_c_s), g_fraction * spec.n_max * spec.g_mps2 / speed
        )
        gravity = torch.zeros_like(direction)
        gravity[..., 2] = -spec.g_mps2
        perpendicular_gravity = gravity - dot(gravity, velocity)[..., None] * velocity
        wanted = speed[..., None] * omega[..., None] * lateral - perpendicular_gravity
        target_up = unit(wanted)
        previous = unit(self.up_target - dot(self.up_target, velocity)[..., None] * velocity)
        previous = torch.where((norm(previous) < 1e-12)[..., None], canopy, previous)
        bank_change = atan2(
            dot(velocity, torch.linalg.cross(previous, target_up, dim=-1)), dot(previous, target_up)
        )
        bank_change = self.choose_turn(bank_change, astern)
        change = bank_change.clamp(-self.bank_slew_radps * dt_s, self.bank_slew_radps * dt_s)
        slewed = change.cos()[..., None] * previous + change.sin()[..., None] * torch.linalg.cross(
            velocity, previous, dim=-1
        )
        self.up_target = torch.where(deadband[..., None], canopy, unit(slewed))
        bank_error = atan2(
            dot(velocity, torch.linalg.cross(canopy, self.up_target, dim=-1)),
            dot(canopy, self.up_target),
        )
        p_desired = torch.where(deadband, 0.0, bank_error / (0.35 * spec.T_c_s))
        vb = inverse_rotate(state.q_WB, state.v_mps)
        alpha = atan2(-vb[..., 2], vb[..., 0])
        beta = atan2(vb[..., 1], vb[..., 0])
        lift_desired = dot(wanted, up).clamp(-spec.n_max * spec.g_mps2, spec.n_max * spec.g_mps2)
        normalized = lift_desired / speed.square() - c["form_lift"]
        lift_gain = torch.where(normalized >= 0, c["attack_lift"], c["attack_dive"])
        alpha_desired = (normalized / lift_gain).clamp(-1, 1).asin()
        zero = torch.zeros(
            state.rates_radps.shape[:-1] + (4,), dtype=direction.dtype, device=direction.device
        )
        zero[..., 3] = throttle
        measured = self.plant.forces(state, zero)
        normal_acceleration = dot(measured["total"], canopy)
        q_desired = normal_acceleration / speed + (alpha_desired - alpha) / (0.15 * spec.T_c_s)
        body_target = inverse_rotate(state.q_WB, direction)
        yaw_error = atan2(-body_target[..., 1], body_target[..., 0])
        r_desired = -beta / (0.2 * spec.T_c_s) + torch.where(
            deadband, yaw_error / (0.4 * spec.T_c_s), 0.0
        )
        desired_rates = torch.stack([p_desired, q_desired, r_desired], -1)
        baseline = self.plant.angular_acceleration(state, zero)
        forward = vb[..., 0].abs().clamp_min(1.0)
        demand = (desired_rates - state.rates_radps) / dt_s - baseline
        sticks = torch.stack(
            [
                demand[..., 0] / (forward * c["roll_torque"]),
                demand[..., 1] / (forward * c["pitch_torque"]),
                demand[..., 2] / (forward * c["yaw_torque"]),
            ],
            -1,
        ).clamp(-1, 1)
        # Extra no-input roll damping makes its inverse piecewise linear.
        p = state.rates_radps[..., 0]
        torque = c["roll_torque"] * forward
        release = c["roll_release"] * p
        plus = (demand[..., 0] / (torque + release).clamp_min(1e-12)).clamp(0, 1)
        minus = (
            demand[..., 0]
            / torch.where(
                (torque - release).abs() < 1e-12, torch.full_like(torque, 1e-12), torque - release
            )
        ).clamp(-1, 0)
        candidates = torch.stack(
            [torch.zeros_like(p), plus, minus, torch.ones_like(p), -torch.ones_like(p)], -1
        )
        predicted = (
            baseline[..., 0, None]
            + torque[..., None] * candidates
            + release[..., None] * candidates.abs()
        )
        chosen = (predicted - demand[..., 0, None] - baseline[..., 0, None]).abs().argmin(-1)
        sticks[..., 0] = torch.gather(candidates, -1, chosen[..., None])[..., 0]
        result = torch.stack(
            [sticks[..., 2], sticks[..., 1], sticks[..., 0], throttle.clamp(-1, 1)], -1
        )
        if update_mask is not None:
            self.up_target = torch.where(update_mask[..., None], self.up_target, old_up)
            self.turn_side = torch.where(update_mask, self.turn_side, old_side)
            self.switch_count = torch.where(update_mask, self.switch_count, old_count)
        return result


class GtaTacticalSteering(DGta):
    """Amendment D1: native D-GTA steering, with tactical pull and throttle."""

    decode = GtaLLCv2.decode

    def __init__(self, plant, n, device="cpu"):
        self.plant = plant
        for name in [
            "commit_s",
            "turn_side",
            "break_side",
            "last_roll",
            "remerge_side",
            "student_remerge_side",
        ]:
            setattr(self, name, torch.zeros((n, 2), dtype=torch.float64, device=device))

    def reset(self, state):
        for name in [
            "commit_s",
            "turn_side",
            "break_side",
            "last_roll",
            "remerge_side",
            "student_remerge_side",
        ]:
            getattr(self, name).zero_()

    def student_offset(self, state, direction):
        relative = state.p_m.flip(1) - state.p_m
        los = unit(relative)
        velocity = state.v_mps
        dv = velocity.flip(1) - velocity
        dvv = dot(dv, dv)
        tc = torch.where(dvv > 1, -dot(relative, dv) / dvv.clamp_min(1e-12), -1.0)
        miss = norm(relative + dv * tc[..., None])
        f = body_axis(state.q_WB, 0)
        right = -body_axis(state.q_WB, 1)
        nose = (dot(los, f) > math.cos(math.radians(45))) & (
            -dot(los, f.flip(1)) > math.cos(math.radians(45))
        )
        self.student_remerge_side = torch.where(tc <= 0, 0.0, self.student_remerge_side)
        trigger = (tc > 0) & (tc < 2) & nose & (miss < 25)
        side = torch.where(dot(los, right) >= 0, 1.0, -1.0)
        self.student_remerge_side = torch.where(
            trigger & (self.student_remerge_side == 0), side, self.student_remerge_side
        )
        horizontal = relative.clone()
        horizontal[..., 2] = 0.0
        horizontal = unit(horizontal)
        rh = torch.stack([horizontal[..., 1], -horizontal[..., 0], torch.zeros_like(tc)], -1)
        offset = unit(relative - self.student_remerge_side[..., None] * 35 * rh)
        return torch.where(
            ((self.student_remerge_side != 0) & (tc > 0))[..., None], offset, direction
        )

    def track(
        self,
        state,
        direction,
        g_fraction,
        throttle,
        dt_s=1 / 60,
        update_mask=None,
        survival_mask=None,
        student_safety_mask=None,
        ground_rules=False,
        student_ground_rules=False,
    ):
        old = {
            name: getattr(self, name).clone()
            for name in [
                "commit_s",
                "turn_side",
                "break_side",
                "last_roll",
                "remerge_side",
                "student_remerge_side",
            ]
        }
        if ground_rules or student_ground_rules:
            top_guard = torch.zeros_like(throttle, dtype=torch.bool)
        if student_safety_mask is not None:
            offset = self.student_offset(state, direction)
            direction = torch.where(student_safety_mask[..., None], offset, direction)
            self.student_remerge_side = torch.where(
                student_safety_mask, self.student_remerge_side, old["student_remerge_side"]
            )
        if survival_mask is not None:
            offset = self.remerge_direction(state, direction)
            direction = torch.where(survival_mask[..., None], offset, direction)
            self.remerge_side = torch.where(survival_mask, self.remerge_side, old["remerge_side"])
        if ground_rules and survival_mask is not None:
            from evo.sim import ground

            floor = torch.where(survival_mask, ground.surface(state)[0], -1.0)
            sticks = self.steer(state, direction, dt_s, floor)
        else:
            sticks = self.steer(state, direction, dt_s)
        sticks[..., 1] *= g_fraction.clamp(0, 1)
        if survival_mask is not None or student_safety_mask is not None:
            guard_mask = torch.zeros_like(throttle, dtype=torch.bool)
            if survival_mask is not None:
                guard_mask = guard_mask | survival_mask
            if student_safety_mask is not None:
                guard_mask = guard_mask | student_safety_mask
            guarded, guard_throttle = self.ground_guard(state, sticks.clone(), throttle)
            if ground_rules or student_ground_rules:
                from evo.sim import ground

                if ground_rules:
                    guarded = sticks.clone()
                    guard_throttle = throttle.clone()
                for mask, student in [(survival_mask, False), (student_safety_mask, True)]:
                    if mask is not None and (ground_rules or student):
                        safe, thr, _ = ground.apply_guard(
                            state, sticks, throttle, torch.zeros_like(throttle), student
                        )
                        guarded = torch.where(mask[..., None], safe, guarded)
                        guard_throttle = torch.where(mask, thr, guard_throttle)
                        top_guard = top_guard | (
                            mask & ground.guard_trigger(state, student) & (safe[..., 0] != 0)
                        )
            sticks = torch.where(guard_mask[..., None], guarded, sticks)
            throttle = torch.where(guard_mask, guard_throttle, throttle)
        sticks[..., 2] = self.last_roll + (sticks[..., 2] - self.last_roll).clamp(
            -20 * dt_s, 20 * dt_s
        )
        if ground_rules or student_ground_rules:
            sticks[..., 2] = torch.where(top_guard, 0.0, sticks[..., 2])
        self.last_roll = sticks[..., 2].clone()
        if update_mask is not None:
            for name, value in old.items():
                setattr(self, name, torch.where(update_mask, getattr(self, name), value))
        return torch.cat([sticks, throttle.clamp(-1, 1)[..., None]], -1)
