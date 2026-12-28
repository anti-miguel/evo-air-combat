"""Delayed pursuit and braking rules for the fixed opponents."""

import math

import torch


class Rivals:
    """One deterministic controller per row, with a two- or three-tick reaction delay."""

    def __init__(self, plane, seed):
        self.plane = plane
        self.seed = seed
        self.history = torch.zeros(3, len(plane), 67, device=plane.device)
        self.tick = torch.zeros_like(plane)
        self.speed = self.history.new_tensor([59, 55, 55, 50, 57, 48])[plane]

    def reset(self, mask):
        self.history[:, mask] = 0
        self.tick[mask] = 0

    def __call__(self, obs):
        delay = 2 + self.seed % 2
        o = torch.where((delay == 2)[:, None], self.history[1], self.history[2])
        self.history = torch.cat((obs[None], self.history[:2]))
        t = self.tick - delay
        self.tick += 1
        phase = ((self.seed * 137 + (t // 4) * 109) % 360) * (math.pi / 180)

        def coarse(value, unit):
            return torch.floor(value / unit + 0.5) * unit

        x, y, z = coarse(o[:, 21:24], 0.05).unbind(-1)
        x = x + math.radians(3) * phase.cos()
        z = z + math.radians(3) * phase.sin()
        distance = coarse(o[:, 25] * 100, 10).clamp_min(30)
        brake = self.seed % 5 >= 2
        lead = torch.where(brake, torch.where(self.plane == 3, 0.4, 0.25), 0.1)
        x = x + coarse(o[:, 27] * 60, 5) * lead / distance
        z = z + coarse(o[:, 29] * 60, 5) * lead / distance
        spin = coarse(o[:, 4] * 2, 0.1)
        phi = torch.atan2(x, z)
        pitch = torch.where(
            y > 0.85,
            4 * (z - 0.04 * (self.plane == 2)) - 0.22 * coarse(2 * o[:, 3], 0.1),
            torch.where(phi.abs() < 1.58, 1.0, 0.25),
        )
        roll = torch.where(y > 0.85, 2.2 * x - 0.35 * spin, 1.4 * phi - 0.4 * spin)
        speed = coarse(o[:, 11] * 60, 5)
        throttle = torch.where(
            (distance >= 190) | (speed < self.speed - 3),
            1.0,
            torch.where(speed > self.speed + 3, -1.0, 0.25),
        )
        early = brake & (t < torch.where(self.plane == 3, 24, 20))
        throttle = torch.where(early, -1.0, throttle)
        hover = brake & ((self.plane == 1) | (self.plane == 2)) & (early | (speed <= 30))
        cmd = torch.stack((pitch, roll, 3 * x, throttle), 1)
        bank = torch.atan2(-coarse(o[:, 6], 0.05), coarse(o[:, 8], 0.05))
        recover = (coarse(o[:, 10] * 1000, 10) < 100) & (coarse(o[:, 7], 0.05) < -0.1)
        level = torch.stack(
            (torch.where(bank.abs() < 1, 1.0, 0.15), -bank, 0 * x, torch.ones_like(x)), 1
        )
        cmd = torch.where(recover[:, None], level, cmd)
        strength = 0.96 - 0.07 * (1 + torch.sin(phase * 3 + 0.4)) / 2
        cmd = coarse(cmd.clamp(-1, 1), 0.05) * strength[:, None]
        return torch.cat((cmd, (hover & ~recover)[:, None]), 1) * (t >= 0)[:, None]
