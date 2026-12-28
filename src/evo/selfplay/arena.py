"""Batched cannon duels. Each decision advances two 50 ms physics steps."""

import torch

from . import combat
from .flight import DT, advance, frame, load_ensemble, predict, tb
from .starts import MIXED, chase, place_flights

PLANES = ("lazer", "hydra", "raiju", "b11", "pyro", "starling")
BEND = 150.0
TANK = 25.0
DOORS = ("door_open", "door_order", "door_nozzle", "door_goal")


class Arena:
    """One aircraft pair per row. P and V are world coordinates, M maps body to world."""

    ram = 9.0
    fear = 1.25
    shape = 0.3
    after = 12
    trade = 1.5

    def __init__(self, plane, seconds=180.0, *, training=False, starts=MIXED, roles=None):
        plane = torch.as_tensor(plane, dtype=torch.long)
        if (
            plane.ndim != 2
            or plane.shape[1] != 2
            or not len(plane)
            or ((plane < 0) | (plane >= 6)).any()
        ):
            raise ValueError("Expected pairs of aircraft indices from 0 to 5")
        if not seconds >= 0.1:
            raise ValueError("A fight needs at least one decision")
        self.device = plane.device
        self.escape = torch.tensor([1.0, 0.0, 1.0, 1.0], device=self.device)
        self.plane = plane
        self.training = training
        self.B = B = len(plane)
        self.model = torch.arange(B, device=self.device) % 4
        self.roles = (
            torch.zeros_like(plane[:, 0])
            if roles is None
            else torch.as_tensor(roles, device=self.device)
        )
        self.limit = round(seconds * 10)
        if len(starts) != 6 or min(starts) < 0 or not sum(starts) > 0:
            raise ValueError("Provide six nonnegative start weights with a positive sum")
        if self.roles.shape != (B,) or not ((self.roles >= 0) & (self.roles <= 2)).all():
            raise ValueError("Expected one role per fight (0 mixed, 1 chased, 2 chasing)")
        self.starts = torch.as_tensor(starts, dtype=torch.float32, device=self.device)
        self.net = load_ensemble(self.device)

        def z(*a):
            return torch.zeros(B, 2, *a, device=self.device)

        self.P, self.V, self.M, self.W, self.hp, self.C, self.C1 = (
            z(3),
            z(3),
            z(3, 3),
            z(3),
            z(),
            z(5),
            z(5),
        )
        self.t = torch.zeros(B, device=self.device)
        self.gone = z()
        self.kind = torch.zeros(B, dtype=torch.long, device=self.device)
        self.hist = {
            k: torch.zeros(5, *getattr(self, k).shape, device=self.device)
            for k in ("P", "V", "M", "W")
        }
        self.ended = torch.zeros(B, dtype=torch.bool, device=self.device)
        self.met = torch.zeros_like(self.ended)
        self.hot = torch.nn.functional.one_hot(plane, 6).float()
        self.life = 1000 * self.P.new_tensor(combat.TOUGH)[plane]
        self.sw = self.P.new_tensor([0, 1, 1, 0, 0, 1])[plane]
        self.star = plane == 5
        self.fill = self.P.new_tensor(
            [1.0, 0.95, 0.89, 0.83, 0.70, 0.61, 0.44, 0.28, 0.12] + [0.1] * 20
        )
        self.motion_limit = self.P.new_tensor([12.0, 12.0, 12.0, 8.0, 8.0, 8.0])
        self.N, self.fuel, self.bend_remaining, self.course = z(), z(), z(), z(3)
        self.hist["N"] = z().repeat(5, 1, 1)
        self.airframe, self.airframe1 = z(5), z(5)
        for key in DOORS:
            setattr(self, key, z())
        self.door_closing, self.door_opening = (
            torch.zeros_like(self.star),
            torch.zeros_like(self.star),
        )
        self.guns = combat.calibration(self)
        self.reward_tilt = self.P.new_tensor(
            [-0.00203891, -0.00203891, 0.04040833, -0.01081589, 0.01768512, 0.01768512]
        )[plane, None]
        self.hit_age, self.loss_age = torch.full_like(plane, 4), torch.full_like(plane, 4)
        self.contact_size = self.P.new_tensor(combat.RADII)[plane].sum(1)
        self.contact_scale = torch.ones_like(self.t)
        self.nozzle_mix = z() + 0.5
        self.sight_mix = z()
        self.aim_scale = z()[:, :1]
        self.rate_sigma = self.P.new_tensor([0.03161157, 0.01546664, 0.01534012])
        self.reset(torch.ones_like(self.ended))

    def state_dict(self):
        """Return mutable fight state. Aircraft assignments and fitted data stay fixed."""
        fields = (
            "P",
            "V",
            "M",
            "W",
            "C",
            "C1",
            "hp",
            "t",
            "gone",
            "kind",
            "hist",
            "ended",
            "met",
            "N",
            "fuel",
            "bend_remaining",
            "course",
            "airframe",
            "airframe1",
            *DOORS,
            "door_closing",
            "door_opening",
            "hit_age",
            "loss_age",
            "contact_scale",
            "nozzle_mix",
            "sight_mix",
            "aim_scale",
        )
        return {key: getattr(self, key) for key in fields}

    def load_state_dict(self, state):
        for key in self.state_dict():
            setattr(self, key, state[key])

    def reset(self, m):
        """Replace only the selected fights, preserving in-flight history elsewhere."""
        i = m.nonzero().flatten()
        if not len(i):
            return
        self.ended[i] = self.met[i] = False
        place_flights(self, i)
        self.hit_age[m] = self.loss_age[m] = 4
        self.hp[m] = self.life[m]
        self.N[m] = 0
        self.fuel[m] = 1 - 0.9 * torch.rand_like(self.fuel[m]) * (
            torch.rand_like(self.fuel[m]) < 0.5
        )
        self.course[m] = 0
        far = ((self.kind[m] == 3) | (self.kind[m] == 5))[:, None]
        self.bend_remaining[m] = (
            (self.plane[m] == 2) & (far | (torch.rand_like(self.N[m]) < 0.5))
        ).float()
        for key in DOORS:
            getattr(self, key)[m] = 0
        self.door_closing[m] = self.door_opening[m] = False
        self.contact_scale[m] = torch.empty_like(self.t[m]).uniform_(0.9, 1.1)
        if self.training:
            self.sight_mix[m] = torch.rand_like(self.N[m]) * 0.4
            self.nozzle_mix[m] = torch.rand_like(self.N[m]) * 0.6
            self.aim_scale[m] = torch.rand_like(self.aim_scale[m])
        self.reset_history(m)
        rows = (m & (self.roles > 0)).nonzero().flatten()
        chase(self, rows, (self.roles[rows] == 2).long())

    def reset_history(self, mask):
        for name, history in self.hist.items():
            state = getattr(self, name)
            rows = mask.view(1, self.B, *([1] * (state.ndim - 1)))
            self.hist[name] = torch.where(rows, state.unsqueeze(0), history)

    def seen(self):
        def mix(key, w):
            return torch.lerp(self.hist[key][1], self.hist[key][2], w).flip(1)

        w = self.sight_mix[..., None]
        m = mix("M", w[..., None])
        return dict(
            P=self.P.flip(1), V=self.V.flip(1), M=frame(m[..., 1], m[..., 2]), W=mix("W", w)
        )

    def passed(self):
        d = self.P[:, 1] - self.P[:, 0]
        self.met = (
            (self.met & (self.t > 0))
            | ((self.kind != 3) & (self.kind != 5))
            | (
                (d.norm(dim=-1) < 300)
                & (((self.V[:, 1] - self.V[:, 0]) * d).sum(-1) > 0)
                & (self.t > 0)
            )
        )
        return self.met

    def obs(self):
        q = self.seen()
        M = self.M
        d = q["P"] - self.P
        rng = d.norm(dim=-1, keepdim=True).clamp_min(1.0)
        local = tb(M, d) / rng
        agl = self.P[..., 2:3]
        qM = M.transpose(-1, -2) @ q["M"]
        back = tb(q["M"], -d) / rng
        qv = tb(M, q["V"])
        ov = tb(M, self.V)
        qw = (qM @ q["W"][..., None])[..., 0]

        def miss(c):
            return torch.exp(-rng * (1 - c.clamp(0, 1) ** 2).clamp_min(0).sqrt() / 8) * (c > 0)

        o = torch.cat(
            [
                ov / 60,
                self.W / 2,
                M[..., 2, :],
                (agl / 300).clamp(0, 1),
                agl / 1000,
                self.V.norm(dim=-1, keepdim=True) / 60,
                self.C,
                self.C1[..., :4],
                local,
                torch.log(rng / 100),
                (rng / 100).clamp(0, 3),
                torch.exp(-rng / 60),
                (qv - ov) / 60,
                qv / 60,
                qM[..., :, 1],
                qM[..., :, 2],
                back,
                qw / 2,
                q["V"].norm(dim=-1, keepdim=True) / 60,
                q["P"][..., 2:3] / 1000,
                miss(local[..., 1:2]),
                miss(back[..., 1:2]),
                self.hp[..., None] / 1000,
                self.hp.flip(1)[..., None] / 1000,
                ((qv - ov) * local).sum(-1, keepdim=True) / 60,
                (local * qM[..., :, 2]).sum(-1, keepdim=True),
            ],
            -1,
        )
        return o.clamp(-5, 5)

    def shown(self, f):
        return torch.where(
            self.star, torch.where(self.N > 0.5, 0.5 + 0.5 * f, 0.5 * f - 0.5), self.N
        )

    def view(self):
        self.bend()
        nozzle = torch.lerp(self.hist["N"][1], self.hist["N"][2], self.nozzle_mix)
        rival = torch.where(self.star, -0.25, nozzle).flip(1)
        obs = self.obs()
        fresh = (self.t == 0) & (self.kind == 5)
        obs[fresh, :, 3:6] = obs[fresh, :, 42:45] = 0.0
        return torch.cat(
            [
                obs,
                torch.where(self.bend_remaining > 0, -self.bend_remaining, self.shown(self.fuel))[
                    ..., None
                ],
                rival[..., None],
                self.hot,
                self.hot.flip(1),
            ],
            -1,
        )

    def bend(self):
        """Unlock the Raiju nozzle after turning 150 degrees from the merge course."""
        met = self.passed()[:, None]
        f = self.V / self.V.norm(dim=-1, keepdim=True).clamp_min(1.0)
        fresh = met & (self.bend_remaining > 0) & (self.course.abs().sum(-1) == 0)
        self.course = torch.where(fresh[..., None], f, self.course)
        turned = torch.rad2deg(torch.arccos((f * self.course).sum(-1).clamp(-1, 1)))
        left = (1 - turned / BEND).clamp(0, 1)
        self.bend_remaining = torch.where(
            met & (self.bend_remaining > 0),
            torch.minimum(self.bend_remaining, left),
            self.bend_remaining,
        )

    def lift_doors(self, want):
        """Where the Raiju's nozzle is allowed to be after this step."""
        new = want != self.door_order
        shut = self.door_goal < 0.001  # ordered shut, perhaps still closing
        closing = torch.where(new, ~shut, self.door_closing)
        opening = torch.where(new, shut, self.door_opening)
        nozzle = torch.where(new & shut, want, self.door_nozzle)
        goal = torch.where(new & ~shut, want, self.door_goal)
        N = self.N + (nozzle - self.N).clamp(-DT, DT)
        door = self.door_open + (goal - self.door_open).clamp(-DT, DT)
        go = closing & (goal < nozzle) & (door < 0.001)
        nozzle = torch.where(go, 0.0, nozzle)
        up = opening & (goal < nozzle) & (N > 0.99)
        self.door_order, self.door_open, self.door_nozzle, self.door_goal = (
            want.clone(),
            door,
            nozzle,
            torch.where(up, 1.0, goal),
        )
        self.door_closing, self.door_opening = closing & ~go, opening & ~up
        return N

    def fly(self, request):
        self.bend()
        free = request * (self.bend_remaining <= 0)
        lit = ~self.star | (self.N > 0.5) | (self.fuel >= 0.9999)
        asked = free * lit
        want = torch.where(self.plane == 2, self.lift_doors(asked), asked)
        # Brake pressure changes faster in the airframe than in the pilot observation.
        old = self.airframe[..., 4]
        brake = old + ((-self.C[..., 3]).clamp_min(0) - old).clamp(-5 * DT, 5 * DT)
        current = torch.cat((self.C[..., :4], brake[..., None]), -1)
        controls = torch.cat((current, self.airframe, self.airframe1), -1).reshape(-1, 15)
        self.airframe1, self.airframe = self.airframe, current
        turn = self.N + (want - self.N).clamp(-DT, DT)
        on = self.star & (want > 0) & (self.fuel > 0.001)
        v = self.V.norm(dim=-1)
        self.fuel = torch.where(
            on,
            self.fuel - DT / TANK,
            self.fuel + DT / TANK * self.fill[(v / 5 - 2).clamp(0, 28).long()],
        ).clamp(0, 1)
        turn = torch.where(self.star, on.float(), turn)

        nozzle = torch.where(self.star, turn, self.N)
        self.N = turn
        body = (self.M.transpose(-1, -2) @ self.V[..., None])[..., 0] / 60
        x = torch.cat(
            (
                body,
                self.W,
                -self.M[..., 2, :],
                self.P[..., 2:3] / 1000,
                controls.view(self.B, 2, 15),
                nozzle[..., None],
                self.hot,
            ),
            -1,
        )
        y = predict(self.net, x.view(-1, 32).expand(4, -1, -1))
        if self.training:
            noise = torch.randn_like(self.V[:, 1]).clamp(-2, 2)
            y[:, 1::2, 3:] += noise * self.aim_scale * self.rate_sigma
        return y

    def potential(self):
        d = self.P.flip(1) - self.P
        r = d.norm(dim=-1).clamp_min(1.0)
        a = (self.M[..., 1] * d).sum(-1) / r
        phi = 0.8 * (a - a.flip(1)) / 2 * torch.exp(-r / 350)
        return phi * (self.hp > 0).all(1, keepdim=True)

    @torch.no_grad()
    def step(self, act, noise=None):
        """Apply [pitch, roll, yaw, throttle, switch] and return rewards, done, timeout, info."""
        if act.shape != (self.B, 2, 5):
            raise ValueError("Expected five controls per seat per fight")
        self.bend()
        request = act[..., 4] * self.sw * (self.hp > 0).all(1, keepdim=True)
        act = act[..., :4]
        rew = torch.zeros(self.B, 2, device=self.device) - 0.002
        was = self.hp <= 0
        act = act * (~was)[..., None]
        escape = (was.flip(1) & ~was)[..., None]
        act = torch.where(escape, self.escape, act)
        act = torch.cat(
            [
                act[..., :1],
                act[..., 1:2].clamp(-(1 - 0.5 * act[..., :1].abs()), 1 - 0.5 * act[..., :1].abs()),
                act[..., 2:],
            ],
            -1,
        )
        phi0 = self.potential()
        hp0 = self.hp.clone()
        hit_by = torch.zeros_like(self.hp)
        dead = torch.zeros(self.B, 2, dtype=torch.bool, device=self.device)
        coll = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        wild = 0
        wreck = torch.zeros_like(was)
        rows = torch.arange(self.B * 2, device=self.device)

        own = self.model.repeat_interleave(2)
        brake_step = 3.0 * DT
        limit = self.motion_limit
        for tick in range(2):
            self.C1 = self.C
            br = self.C1[..., 4]
            br = br + ((-act[..., 3]).clamp_min(0) - br).clamp(-brake_step, brake_step)
            self.C = torch.cat([act, br[..., None]], -1)

            y = self.fly(request)
            wild = wild + y[..., 3:].std(0).mean(-1).view(self.B, 2)
            y = y[own, rows].view(self.B, 2, 6).clamp(-limit, limit)
            self.P, self.V, M, self.W = advance(self.P, self.V, self.M, y)
            self.M = frame(M[..., 1], M[..., 2])
            v = self.V.norm(dim=-1, keepdim=True)
            self.V = self.V * (v.clamp(max=110) / v.clamp_min(1e-3))
            for k in self.hist:
                self.hist[k] = torch.cat([getattr(self, k)[None], self.hist[k][:-1]])

            d_line = self.P.flip(1) - self.P
            r = d_line.norm(dim=-1).clamp_min(1.0)
            u = torch.rand(2, self.B, 2, device=self.device) if noise is None else noise[tick]
            active = ~(dead.any(1) | coll)
            target = active[:, None] & (self.hp.flip(1) > 0) & self.passed()[:, None]
            flying = self.hp > 0
            dmg = combat.damage(self, r, u, target)
            self.hp = (self.hp - dmg.flip(1)).clamp_min(0)
            hit_by += dmg.flip(1)
            separation = (self.P[:, 0] - self.P[:, 1]).norm(dim=-1)

            hit, dose = combat.impact(self)
            ground = self.P[..., 2] < 6
            hit &= active
            alive = (self.hp > 0) & active[:, None]
            coll |= hit & alive.all(1)
            loss = (hit & alive.all(1)) * dose
            self.hp = (self.hp - loss[:, None] * self.life).clamp_min(0)
            survivor = alive & ~alive.flip(1)

            lazer = self.plane == 0
            contact = survivor & ((separation < 5.0)[:, None] | (hit[:, None] & lazer))
            if tick == 1:
                pulse = survivor & lazer & (self.gone.flip(1) == 2) & (separation <= 12.0)[:, None]
                self.hp = (self.hp - 825.0 * pulse).clamp_min(0)
                wreck |= pulse
            wreck |= contact
            self.hp = self.hp.masked_fill(contact, 0.0)
            dead |= ground & alive & ~coll[:, None] & (self.hp > 0)
            self.loss_age = torch.where(
                flying & (self.hp <= 0), 1, (self.loss_age + 1).clamp_max(4)
            )
        self.t += 1
        killed = self.hp <= 0
        d = (self.P[:, 0] - self.P[:, 1]).norm(dim=-1)
        far = (d > 1600) & ~dead.any(1)

        self.gone += killed
        lost = killed | (dead & killed.any(1, keepdim=True))
        both = lost.all(1)
        limit = self.t >= self.limit
        done = (
            both
            | (self.gone > self.after).any(1)
            | dead.any(1)
            | coll
            | far
            | (limit & killed.any(1))
        )
        trunc = limit & ~done
        new = killed & ~was
        damage = (hp0 - self.hp) / 1000
        rew *= ~was

        credit = torch.where(wreck, hit_by / 1000, damage)
        rew += credit.flip(1) - self.fear * damage + 1.5 * (new & ~wreck).flip(1) - self.fear * new
        rew -= self.trade * both[:, None]
        rew -= 1.5 * dead + self.ram * coll[:, None] + 0.6 * far[:, None] * (~was)
        rew += 0.3 * (dead.flip(1) & ~dead & ~killed)

        # Reward aim uses the original sight angle, separate from the fitted gun elevation.
        c = (
            torch.nn.functional.normalize(
                self.M[..., 1] + self.reward_tilt * self.M[..., 2], dim=-1
            )
            * d_line
        ).sum(-1) / r
        miss = r * (1 - c.clamp(0, 1) ** 2).clamp_min(0).sqrt()
        aim = (
            (~lost.any(1, keepdim=True))
            * (c > 0)
            * torch.exp(-miss / 12)
            * ((220 - r) / 60).clamp(0, 1)
        )
        shaping = self.shape * (
            0.03 * aim
            - 0.04 * self.fear * aim.flip(1)
            - 0.006 * ((d - 200) / 200).clamp(0, 1)[:, None]
        )
        low = (120 - self.P[..., 2]).clamp_min(0) / 120
        high = (self.P[..., 2] - 2100).clamp_min(0) / 300
        shaping -= 0.02 * low + 0.05 * 6 * high + 0.01 * (wild / 2 - 0.25).clamp(0, 2)
        rew += shaping * (~lost)
        rew += torch.where(done[:, None], -phi0, 0.995 * self.potential() - phi0)
        self.hp = self.hp.masked_fill(lost, 0.0)
        self.gone += lost & ~killed
        killed = lost

        rew -= 0.003 * (~killed.any(1, keepdim=True))
        rew.masked_fill_(coll[:, None], -self.ram)
        rew.masked_fill_(self.ended[:, None], 0.0)
        self.ended |= done | trunc
        info = dict(killed=killed, dead=dead, coll=coll, far=far, dmg=hit_by, wild=wild / 2, rng=d)
        return rew, done, trunc, info
