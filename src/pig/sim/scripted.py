"""Amendment A2's plant-rate scripted GTA pilot."""

import math
import torch
from pig.sim.flight import body_axis, dot, norm, unit, atan2
from pig.sim import ground


def signed(x):
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


class DGta:
    def __init__(self, n, device="cpu"):
        def zero():
            return torch.zeros((n, 2), dtype=torch.float64, device=device)

        self.pass_side = zero()
        self.break_side = zero()
        self.turn_side = zero()
        self.commit_s = zero()
        self.last_roll = zero()
        self.defensive_until_s = zero()
        self.gear_demand = zero()
        self.remerge_side = zero()
        self.last_defensive_s = zero() - 1e9
        self.fighting = torch.zeros((n, 2), dtype=torch.bool, device=device)

    def steer(self, state, direction, dt_s, floor=None):
        if floor is not None:
            floored = (floor > -0.86) & (direction[..., 2] < floor)
            direction = ground.limit_direction(state, direction, floor)
        f = body_axis(state.q_WB, 0)
        r = -body_axis(state.q_WB, 1)
        up = body_axis(state.q_WB, 2)
        dr = dot(direction, r)
        du = dot(direction, up)
        error = dot(f, direction).clamp(-1, 1).acos()
        bank = atan2(-r[..., 2], up[..., 2])
        phi = atan2(dr, du)
        normal = (error >= math.radians(4)) & (error <= math.radians(150))
        candidate = signed(phi)
        opposing = (
            normal
            & (candidate != self.turn_side)
            & (self.turn_side != 0)
            & (phi.abs() > math.radians(10))
        )
        self.commit_s = torch.where(opposing, self.commit_s + dt_s, 0.0)
        holding = opposing & (self.commit_s < 0.5 - 1e-12)
        if floor is not None:
            holding = holding & ~((f[..., 2] < floor) & (bank.abs() > math.pi / 2))
        self.turn_side = torch.where(
            normal & ((self.turn_side == 0) | (opposing & ~holding)), candidate, self.turn_side
        )
        roll = (phi / math.radians(25)).clamp(-1, 1)
        pitch = torch.where(
            phi.abs() < math.radians(60),
            1.0,
            torch.where(
                phi.abs() < math.radians(120),
                torch.full_like(error, 0.4),
                torch.full_like(error, 0.15),
            ),
        ) * torch.minimum(torch.ones_like(error), error / math.radians(8))
        yaw = torch.where(
            (phi.abs() < math.radians(45)) & (error > math.radians(15)),
            self.turn_side,
            torch.where(
                error < math.radians(30), (0.6 * dr / math.sin(math.radians(15))).clamp(-1, 1), 0.0
            ),
        )
        roll = torch.where(holding, 0.0, roll)
        pitch = torch.where(holding, 1.0, pitch)
        yaw = torch.where(holding, self.turn_side, yaw)
        breaking = error > math.radians(150)
        initial = torch.where(bank.abs() > math.radians(30), signed(bank), signed(dr))
        self.break_side = torch.where(
            breaking, torch.where(self.break_side == 0, initial, self.break_side), 0.0
        )
        target = (
            math.radians(75)
            if floor is None
            else torch.where(
                f[..., 2] < floor,
                torch.full_like(bank, math.radians(45)),
                torch.full_like(bank, math.radians(75)),
            )
        )
        bank_error = self.break_side * target - bank
        ready = bank_error.abs() < math.radians(35)
        roll = torch.where(breaking, (bank_error / math.radians(40)).clamp(-1, 1), roll)
        pitch = torch.where(
            breaking, torch.where(ready, torch.ones_like(error), torch.full_like(error, 0.3)), pitch
        )
        yaw = torch.where(breaking, torch.where(ready, self.break_side, 0.0), yaw)
        small = error < math.radians(4)
        yaw = torch.where(small, (dr / math.sin(math.radians(4))).clamp(-1, 1), yaw)
        if floor is not None:
            top = ground.top_rudder(bank)
            yaw = torch.where(floored & (f[..., 2] < floor + 0.05) & (top != 0), top, yaw)
        return torch.stack(
            [
                yaw,
                torch.where(small, (du / math.sin(math.radians(4))).clamp(-1, 1), pitch),
                torch.where(small, 0.0, roll),
            ],
            -1,
        )

    def remerge_direction(self, state, direction, fighting=True):
        relative = state.p_m.flip(1) - state.p_m
        distance = norm(relative)
        los = unit(relative)
        right = -body_axis(state.q_WB, 1)
        ata = dot(los, body_axis(state.q_WB, 0)).clamp(-1, 1).acos()
        opp_ata = dot(body_axis(state.q_WB.flip(1), 0), -los).clamp(-1, 1).acos()
        closing = dot(los, state.v_mps - state.v_mps.flip(1))
        dv = state.v_mps.flip(1) - state.v_mps
        t_closest = -dot(relative, dv) / dot(dv, dv).clamp_min(1e-12)
        miss_distance = torch.where(
            t_closest >= 0, norm(relative + t_closest[..., None] * dv), distance
        )
        finished = (closing < 0) | (ata > math.radians(60)) | (opp_ata > math.radians(60))
        self.remerge_side = torch.where(finished, 0.0, self.remerge_side)
        remerge = (
            fighting
            & (self.remerge_side == 0)
            & (ata < math.radians(45))
            & (opp_ata < math.radians(45))
            & (closing > 30)
            & (distance < 400)
            & (miss_distance < 40)
        )
        self.remerge_side = torch.where(remerge, signed(dot(los, right)), self.remerge_side)
        perpendicular = torch.stack([los[..., 1], -los[..., 0], torch.zeros_like(distance)], -1)
        horizontal_right = right.clone()
        horizontal_right[..., 2] = 0.0
        perpendicular = torch.where(
            (norm(perpendicular) > 0)[..., None], unit(perpendicular), unit(horizontal_right)
        )
        perpendicular = perpendicular * signed(dot(perpendicular, right))[..., None]
        offset_direction = unit(relative + 60 * self.remerge_side[..., None] * perpendicular)
        return torch.where((self.remerge_side != 0)[..., None], offset_direction, direction)

    def ground_guard(self, state, controls, throttle):
        f = body_axis(state.q_WB, 0)
        right = -body_axis(state.q_WB, 1)
        up = body_axis(state.q_WB, 2)
        bank = atan2(-right[..., 2], up[..., 2])
        sink = (-state.v_mps[..., 2]).clamp_min(1e-12)
        height = state.p_m[..., 2]
        guard = (
            ((height / sink < 6) & (height < 600))
            | ((height < 120) & (f[..., 2] < 0))
            | (height < 60)
        )
        controls[..., 2] = torch.where(
            guard, (-bank / math.radians(30)).clamp(-1, 1), controls[..., 2]
        )
        controls[..., 1] = torch.where(guard, 1.0, controls[..., 1])
        throttle = torch.where(guard, 1.0, throttle)
        return controls, throttle

    def step(self, state, now_s, dt_s, mask=None, ground_rules=False):
        old = {name: value.clone() for name, value in vars(self).items()}
        relative = state.p_m.flip(1) - state.p_m
        distance = norm(relative)
        los = unit(relative)
        velocity = state.v_mps
        enemy_velocity = velocity.flip(1)
        speed = norm(velocity)
        other_speed = speed.flip(1)
        f = body_axis(state.q_WB, 0)
        right = -body_axis(state.q_WB, 1)
        up = body_axis(state.q_WB, 2)
        ahead = dot(los, f)
        ata = ahead.clamp(-1, 1).acos()
        opp_ata = dot(body_axis(state.q_WB.flip(1), 0), -los).clamp(-1, 1).acos()
        closing = dot(los, velocity - enemy_velocity)
        enemy_velocity - velocity
        self.pass_side = torch.where(self.pass_side == 0, signed(dot(los, right)), self.pass_side)
        start = (~self.fighting) & (closing < 0)
        self.fighting = self.fighting | start
        self.break_side = torch.where(start, self.pass_side, self.break_side)
        lead = torch.where(distance > 450, ((distance - 450) / 500).clamp_max(0.6), 0.0)
        direction = unit(relative + enemy_velocity * lead[..., None])
        direction = self.remerge_direction(state, direction, self.fighting)
        steering_before = {
            name: getattr(self, name).clone() for name in ["break_side", "turn_side", "commit_s"]
        }
        floor = ground.surface(state)[0] if ground_rules else None
        controls = self.steer(state, direction, dt_s, **({"floor": floor} if ground_rules else {}))
        bank = atan2(-right[..., 2], up[..., 2])
        now = now_s[:, None]
        trigger = (
            (opp_ata < math.radians(15))
            & (distance < 300)
            & (closing > 15)
            & (ahead < 0)
            & (now - self.last_defensive_s >= 8)
        )
        active = now < self.defensive_until_s
        trigger = trigger & ~active
        self.defensive_until_s = torch.where(trigger, now + 2.5, self.defensive_until_s)
        self.last_defensive_s = torch.where(trigger, now, self.last_defensive_s)
        defensive = active | trigger
        escape = (ahead > -0.2) & ((closing < -5) | ((other_speed > speed + 8) & (distance > 250)))
        turning = (ata > math.radians(30)) & (distance < 350)
        overshoot = (ahead > 0.8) & (distance < 350) & (closing > 20)
        braking = (ahead > 0.8) & (distance < 400) & (closing > 8)
        matching = (ahead > 0.8) & (distance < 300)
        turn_throttle = torch.where(speed < 48, 1.0, ((57 - speed) / 6).clamp(-1, 1))
        throttle = torch.where(
            defensive,
            -1.0,
            torch.where(
                escape,
                1.0,
                torch.where(
                    turning,
                    turn_throttle,
                    torch.where(
                        overshoot | braking,
                        -1.0,
                        torch.where(matching, ((other_speed - speed) / 8).clamp(-1, 1), 1.0),
                    ),
                ),
            ),
        )
        down = defensive | (~escape & torch.where(turning, speed > 82, overshoot))
        retain = (ahead > 0.8) & (closing > 3) & (distance < 500)
        gear = torch.where(down, 1.0, torch.where(retain, self.gear_demand, 0.0))
        self.gear_demand = gear
        # The approach branch is also usable before a frozen post-merge reset.
        pass_point = relative + 80 * self.pass_side[..., None] * right
        pass_point[..., 2] = relative[..., 2]
        steering_memory = {
            name: getattr(self, name).clone() for name in ["break_side", "turn_side", "commit_s"]
        }
        for name, value in steering_before.items():
            setattr(self, name, value)
        approach = self.steer(
            state, unit(pass_point), dt_s, **({"floor": floor} if ground_rules else {})
        )
        for name, value in steering_memory.items():
            setattr(self, name, torch.where(self.fighting, value, getattr(self, name)))
        approach[..., 2] = torch.where(
            distance < 350, (-bank / math.radians(30)).clamp(-1, 1), approach[..., 2]
        )
        approach[..., 1] = torch.where(distance < 350, torch.zeros_like(bank), approach[..., 1])
        approach[..., 0] = torch.where(distance < 350, torch.zeros_like(bank), approach[..., 0])
        controls = torch.where(self.fighting[..., None], controls, approach)
        if ground_rules:
            controls, throttle, gear = ground.apply_guard(state, controls, throttle, gear)
            self.gear_demand = torch.where(ground.guard_trigger(state), gear, self.gear_demand)
            top_guard = ground.guard_trigger(state) & (controls[..., 0] != 0)
        else:
            controls, throttle = self.ground_guard(state, controls, throttle)
        controls[..., 2] = self.last_roll + (controls[..., 2] - self.last_roll).clamp(
            -20 * dt_s, 20 * dt_s
        )
        if ground_rules:
            controls[..., 2] = torch.where(top_guard, 0.0, controls[..., 2])
        self.last_roll = controls[..., 2].clone()
        result = torch.cat([controls, throttle[..., None], gear[..., None]], -1)
        if mask is not None:
            for name, value in old.items():
                setattr(self, name, torch.where(mask, getattr(self, name), value))
        return result
