"""D-GTA2 scripted opponent, on the simulator's flat surface."""

import math
import torch

from pig.sim.flight import body_axis, dot, norm, unit, atan2
from pig.sim.scripted import DGta, signed
from pig.sim import ground


class DGta2(DGta):
    def __init__(self, n, device="cpu"):
        super().__init__(n, device)

        def z():
            return torch.zeros((n, 2), dtype=torch.float64, device=device)

        self.omega = torch.zeros((n, 2, 3), dtype=torch.float64, device=device)
        self.previous_velocity = self.omega.clone()
        self.previous_valid = torch.zeros((n, 2), dtype=torch.bool, device=device)
        self.fight_started_s = z()
        self.last_distance = z()
        self.distance_valid = self.previous_valid.clone()
        self.floor_sin = z() - math.sin(math.radians(60))
        self.terrain_clear = z() + 1e9
        self.last_surface_s = z() - 1e9
        self.fire_until_s = z() - 1e9
        self.gun_allowed = self.previous_valid.clone()

    def track_turn(self, velocity, dt_s, reset=None):
        vv = dot(velocity, velocity)
        raw = (
            torch.linalg.cross(self.previous_velocity, velocity, dim=-1)
            / (vv.clamp_min(1e-12) * dt_s)[..., None]
        )
        estimate = self.omega + (raw - self.omega) * min(1.0, dt_s / 0.3)
        estimate = (
            estimate * (math.radians(57) / norm(estimate).clamp_min(1e-12)).clamp_max(1)[..., None]
        )
        valid = self.previous_valid & (vv > 25) & (dt_s > 1e-4)
        self.omega = torch.where(valid[..., None], estimate, self.omega)
        self.previous_velocity = velocity.clone()
        self.previous_valid = torch.ones_like(valid)
        if reset is not None:
            self.omega = torch.where(reset[..., None], 0.0, self.omega)
            self.previous_valid = self.previous_valid & ~reset

    def arc_point(self, position, velocity, tau):
        rate = norm(self.omega)
        safe = rate.clamp_min(1e-12)
        axis = self.omega / safe[..., None]
        a = (rate * tau).sin() / safe
        b = (1 - (rate * tau).cos()) / safe
        curved = (
            position
            + velocity * a[..., None]
            + torch.linalg.cross(axis, velocity, dim=-1) * b[..., None]
        )
        return torch.where((rate < 1e-3)[..., None], position + velocity * tau[..., None], curved)

    def aim_direction(self, state):
        p = state.p_m
        q = p.flip(1)
        v = state.v_mps
        vq = v.flip(1)
        relative = q - p
        distance = norm(relative)
        los = unit(relative)
        f = body_axis(state.q_WB, 0)
        right = -body_axis(state.q_WB, 1)
        cap = ((distance - 150) / 300).clamp(0, 1) * 2
        speed = norm(v).clamp_min(30)
        tau = torch.minimum(distance / speed, cap)
        for _ in range(4):
            tau = torch.minimum(norm(self.arc_point(q, vq, tau) - p) / speed, cap)
        aim = self.arc_point(q, vq, tau)
        snap = (distance <= 180) & (dot(los, f) >= math.cos(math.radians(25)))
        aim = torch.where(snap[..., None], q, aim)
        dv = vq - v
        dvv = dot(dv, dv)
        tc = torch.where(dvv > 1, -dot(relative, dv) / dvv.clamp_min(1e-12), -1.0)
        miss = norm(relative + dv * tc[..., None])
        nose = (dot(los, f) > math.cos(math.radians(45))) & (
            -dot(los, f.flip(1)) > math.cos(math.radians(45))
        )
        self.remerge_side = torch.where(tc <= 0, 0.0, self.remerge_side)
        trigger = self.fighting & (tc > 0) & (tc < 2) & nose & (miss < 25)
        self.remerge_side = torch.where(
            trigger & (self.remerge_side == 0), signed(dot(los, right)), self.remerge_side
        )
        horizontal = relative.clone()
        horizontal[..., 2] = 0.0
        horizontal = unit(horizontal)
        rh = torch.stack([horizontal[..., 1], -horizontal[..., 0], torch.zeros_like(distance)], -1)
        offset = q - self.remerge_side[..., None] * 35 * rh
        aim = torch.where(
            (self.fighting & (self.remerge_side != 0) & (tc > 0))[..., None], offset, aim
        )
        return unit(aim - p)

    def update_surface(self, state, now_s, ground_rules=False):
        if ground_rules:
            self.floor_sin, self.terrain_clear = ground.surface(state)
            self.last_surface_s = (
                now_s.to(self.floor_sin)[:, None].expand_as(self.floor_sin).clone()
            )
            return
        height = state.p_m[..., 2]
        vz = state.v_mps[..., 2]
        now = now_s.to(self.floor_sin)[:, None]
        update = now - self.last_surface_s >= 0.1 - 1e-12
        clear = torch.minimum(height + vz, height + 2.5 * vz)
        self.terrain_clear = torch.where(update, clear, self.terrain_clear)
        self.last_surface_s = torch.where(update, now, self.last_surface_s)
        clearance = torch.minimum(height, self.terrain_clear)
        degrees = torch.where(
            clearance >= 20, -((clearance - 20) / 4).clamp(0, 60), 37 * (20 - clearance) / 20
        )
        danger = (height < 250) & (height / (-vz).clamp_min(0.1) < 3)
        degrees = torch.where(danger, degrees.clamp_min(10), degrees)
        self.floor_sin = torch.deg2rad(degrees).sin()

    def pursuit_floor(self, state, direction):
        relative = state.p_m.flip(1) - state.p_m
        f = body_axis(state.q_WB, 0)
        eligible = (
            (dot(unit(relative), f) < 0.8)
            & (relative[..., 2] > -60)
            & (dot(direction, f) > math.cos(math.radians(150)))
        )
        return torch.where(
            eligible, self.floor_sin.clamp_min(math.sin(math.radians(-10))), self.floor_sin
        )

    def limit_direction(self, state, direction, floor):
        horizontal = direction[..., :2]
        length = horizontal.square().sum(-1).sqrt()
        forward = body_axis(state.q_WB, 0)[..., :2]
        fallback = forward / (forward.square().sum(-1).sqrt() + 1e-9)[..., None]
        horizontal = torch.where(
            (length < 1e-3)[..., None], fallback, horizontal / length.clamp_min(1e-12)[..., None]
        )
        limited = torch.cat(
            [horizontal * (1 - floor.square()).clamp_min(0).sqrt()[..., None], floor[..., None]], -1
        )
        return torch.where(
            ((floor > -0.86) & (direction[..., 2] < floor))[..., None], limited, direction
        )

    def steer(self, state, direction, dt_s, floor_sin=None, boost=True, ground_rules=False):
        floor = self.floor_sin if floor_sin is None else floor_sin
        if ground_rules:
            floored = (floor > -0.86) & (direction[..., 2] < floor)
        direction = self.limit_direction(state, direction, floor)
        f = body_axis(state.q_WB, 0)
        r = -body_axis(state.q_WB, 1)
        up = body_axis(state.q_WB, 2)
        dr = dot(direction, r)
        du = dot(direction, up)
        error = dot(direction, f).clamp(-1, 1).acos()
        bank = atan2(-r[..., 2], up[..., 2])
        phi = atan2(dr, du)
        dead = math.radians(4 if boost else 8)
        normal = (error >= dead) & (error <= math.radians(150))
        breaking = error > math.radians(150)
        want = signed(phi)
        opposing = (
            normal
            & (self.turn_side != 0)
            & (want != self.turn_side)
            & (phi.abs() > math.radians(10))
        )
        timer = torch.where(opposing, self.commit_s + dt_s, 0.0)
        switch = opposing & (timer >= 0.5 - 1e-12)
        holding = opposing & ~switch
        self.turn_side = torch.where(
            normal & ((self.turn_side == 0) | switch), want, self.turn_side
        )
        self.commit_s = torch.where(normal, torch.where(switch, 0.0, timer), self.commit_s)
        holding = holding & ~((f[..., 2] < floor) & (bank.abs() > math.pi / 2))
        roll = (phi / math.radians(25)).clamp(-1, 1)
        pitch = torch.where(
            phi.abs() < math.radians(60),
            torch.ones_like(error),
            torch.where(
                phi.abs() < math.radians(120),
                torch.full_like(error, 0.4),
                torch.full_like(error, 0.15),
            ),
        ) * torch.minimum(torch.ones_like(error), error / math.radians(8))
        if not boost:
            pitch = pitch * 0.6
        yaw = torch.where(
            (phi.abs() < math.radians(45)) & (error > math.radians(15)) & boost,
            self.turn_side,
            torch.where(
                error < math.radians(30), (0.6 * dr / math.sin(math.radians(15))).clamp(-1, 1), 0.0
            ),
        )
        initial = torch.where(
            bank.abs() > math.radians(30),
            signed(bank),
            signed((direction[..., :2] * r[..., :2]).sum(-1)),
        )
        self.break_side = torch.where(
            breaking, torch.where(self.break_side == 0, initial, self.break_side), 0.0
        )
        target = (
            torch.where(
                f[..., 2] < floor,
                torch.full_like(bank, math.radians(45)),
                torch.full_like(bank, math.radians(75)),
            )
            * self.break_side
        )
        berr = target - bank
        berr = torch.where(
            berr > math.pi,
            berr - 2 * math.pi,
            torch.where(berr < -math.pi, berr + 2 * math.pi, berr),
        )
        ready = berr.abs() < math.radians(35)
        roll = torch.where(breaking, (berr / math.radians(40)).clamp(-1, 1), roll)
        pitch = torch.where(
            breaking, torch.where(ready, torch.ones_like(error), torch.full_like(error, 0.3)), pitch
        )
        yaw = torch.where(breaking, torch.where(ready & boost, self.break_side, 0.0), yaw)
        small = error < dead
        roll = torch.where(small, 0.0, roll)
        pitch = torch.where(small, (du / math.sin(dead)).clamp(-1, 1), pitch)
        yaw = torch.where(small, (dr / math.sin(dead)).clamp(-1, 1), yaw)
        step = 20 * max(dt_s, 0.001)
        roll = self.last_roll + (roll - self.last_roll).clamp(-step, step)
        roll = torch.where(holding, 0.0, roll)
        pitch = torch.where(holding, 1.0, pitch)
        yaw = torch.where(holding, self.turn_side if boost else torch.zeros_like(yaw), yaw)
        if ground_rules:
            top = ground.top_rudder(bank)
            yaw = torch.where(floored & (f[..., 2] < floor + 0.05) & (top != 0), top, yaw)
        self.last_roll = roll.clone()
        return torch.stack([yaw, pitch, roll], -1)

    def throttle_gear(self, state, now_s):
        relative = state.p_m.flip(1) - state.p_m
        distance = norm(relative)
        los = unit(relative)
        f = body_axis(state.q_WB, 0)
        ahead = dot(los, f)
        speed = norm(state.v_mps)
        other = speed.flip(1)
        closing = dot(los, state.v_mps - state.v_mps.flip(1))
        now = now_s.to(self.fight_started_s)[:, None]
        opp_ata = (-dot(los, f.flip(1))).clamp(-1, 1).acos()
        active = now < self.defensive_until_s
        trigger = (
            ~active
            & (opp_ata < math.radians(15))
            & (distance < 300)
            & (closing > 15)
            & (ahead < 0)
            & (now - self.last_defensive_s >= 8)
        )
        self.defensive_until_s = torch.where(trigger, now + 2.5, self.defensive_until_s)
        self.last_defensive_s = torch.where(trigger, now, self.last_defensive_s)
        defensive = active | trigger
        escape = (ahead > -0.2) & ((closing < -5) | ((other > speed + 8) & (distance > 250)))
        turning = (ahead < math.cos(math.radians(30))) & (distance < 350)
        overshoot = (ahead > 0.8) & (distance < 200) & (closing > 25)
        braking = (ahead > 0.8) & (distance < 160) & (closing > 10)
        closing_to_guns = (ahead > 0.8) & (distance >= 120) & (distance < 300)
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
                        torch.where(
                            closing_to_guns,
                            ((other + 10 - speed) / 8).clamp(-1, 1),
                            torch.where(matching, ((other - speed) / 8).clamp(-1, 1), 1.0),
                        ),
                    ),
                ),
            ),
        )
        gear = defensive | (
            ~escape
            & torch.where(turning, (speed > 82) & (now - self.fight_started_s >= 4), overshoot)
        )
        climb = f[..., 2] > 0.35
        throttle = torch.where(climb, 1.0, throttle)
        gear = gear & ~climb
        retain = (ahead > 0.8) & (closing > 3) & (distance < 500)
        self.gear_demand = torch.where(gear, 1.0, torch.where(retain, self.gear_demand, 0.0))
        return throttle, self.gear_demand.clone()

    def gun_gate(self, state, now_s):
        relative = state.p_m.flip(1) - state.p_m
        distance = norm(relative)
        ahead = dot(unit(relative), body_axis(state.q_WB, 0))
        now = now_s.to(self.fire_until_s)[:, None]
        trigger = self.fighting & (distance <= 180) & (ahead >= math.cos(math.radians(10)))
        self.fire_until_s = torch.where(trigger, now + 0.6, self.fire_until_s)
        self.gun_allowed = self.fighting & (distance <= 180) & (now + 1e-12 < self.fire_until_s)
        return self.gun_allowed

    def step(self, state, now_s, dt_s, mask=None, ground_rules=False):
        old = {name: value.clone() for name, value in vars(self).items()}
        relative = state.p_m.flip(1) - state.p_m
        distance = norm(relative)
        right = -body_axis(state.q_WB, 1)
        f = body_axis(state.q_WB, 0)
        up = body_axis(state.q_WB, 2)
        fighting = self.fighting.clone()
        now = now_s.to(self.fight_started_s)[:, None]
        self.pass_side = torch.where(
            self.pass_side == 0, signed(dot(unit(relative), right)), self.pass_side
        )
        start = (
            ~fighting
            & self.distance_valid
            & (distance > self.last_distance + 0.05)
            & (distance < 600)
        )
        self.update_surface(state, now_s, ground_rules)
        self.track_turn(state.v_mps.flip(1), dt_s)
        for name in ["omega", "previous_velocity", "previous_valid"]:
            active = fighting.reshape(fighting.shape + (1,) * (getattr(self, name).ndim - 2))
            setattr(self, name, torch.where(active, getattr(self, name), old[name]))
        direction = self.aim_direction(state)
        throttle, gear = self.throttle_gear(state, now_s)
        if ground_rules:
            throttle = ground.dive_brake(state, throttle, self.floor_sin)
        for name in ["defensive_until_s", "last_defensive_s", "gear_demand"]:
            setattr(self, name, torch.where(fighting, getattr(self, name), old[name]))
        horizontal = relative.clone()
        horizontal[..., 2] = 0.0
        horizontal = unit(horizontal)
        rh = torch.stack([horizontal[..., 1], -horizontal[..., 0], torch.zeros_like(distance)], -1)
        approach = unit(relative - 80 * self.pass_side[..., None] * rh)
        level = f.clone()
        level[..., 2] = 0.0
        level = unit(level)
        approach = torch.where((distance <= 350)[..., None], level, approach)
        # The controller uses the wide deadband only during approach.
        before = {
            k: getattr(self, k).clone()
            for k in ["break_side", "turn_side", "commit_s", "last_roll"]
        }
        controls = self.steer(
            state, direction, dt_s, self.pursuit_floor(state, direction), True, ground_rules
        )
        after = {k: getattr(self, k).clone() for k in before}
        for k, v in before.items():
            setattr(self, k, v)
        approach_controls = self.steer(state, approach, dt_s, self.floor_sin, False, ground_rules)
        for k, v in after.items():
            setattr(self, k, torch.where(fighting, v, getattr(self, k)))
        controls = torch.where(fighting[..., None], controls, approach_controls)
        throttle = torch.where(fighting, throttle, 1.0)
        gear = torch.where(fighting, gear, old["gear_demand"])
        height = state.p_m[..., 2]
        sink = (-state.v_mps[..., 2]).clamp_min(0.1)
        danger = (
            (height < 15) | ((height / sink < 1.2) & (height < 200)) | (self.terrain_clear < 12)
        )
        bank = atan2(-right[..., 2], up[..., 2])
        emergency = torch.stack(
            [
                torch.zeros_like(height),
                torch.ones_like(height),
                (-bank / math.radians(30)).clamp(-1, 1),
            ],
            -1,
        )
        controls = torch.where(danger[..., None], emergency, controls)
        throttle = torch.where(danger, 1.0, throttle)
        if ground_rules:
            # A1b/A1c change the response while preserving the emergency trigger.
            safe, thr, down = ground.pullout(state)
            controls = torch.where(danger[..., None], safe, controls)
            throttle = torch.where(danger, thr, throttle)
            gear = torch.where(danger, down, gear)
            self.gear_demand = torch.where(danger, gear, self.gear_demand)
        self.gun_gate(state, now_s)
        self.fighting = fighting | start
        self.fight_started_s = torch.where(start, now, self.fight_started_s)
        self.break_side = torch.where(start, self.pass_side, self.break_side)
        self.turn_side = torch.where(start, 0.0, self.turn_side)
        self.commit_s = torch.where(start, 0.0, self.commit_s)
        self.omega = torch.where(start[..., None], 0.0, self.omega)
        self.previous_valid = self.previous_valid & ~start
        self.last_distance = distance
        self.distance_valid = torch.ones_like(start)
        result = torch.cat([controls, throttle[..., None], gear[..., None]], -1)
        if mask is not None:
            for name, value in old.items():
                eligible = mask.reshape(mask.shape + (1,) * (value.ndim - mask.ndim))
                setattr(self, name, torch.where(eligible, getattr(self, name), value))
        return result
