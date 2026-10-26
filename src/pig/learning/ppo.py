"""011 mixed-action PPO with the unchanged observable StudentPilot actor."""

import math
import torch
from torch import nn
from torch.distributions import Normal, Bernoulli, kl_divergence
from pig.learning.student import StudentPilot, pilot_snapshot


class PilotPPO(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = StudentPilot()
        self.log_std = nn.Parameter(torch.full((5,), -1.6))
        self.critic = nn.Sequential(
            nn.Linear(95, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1)
        )

    def distributions(self, observation):
        raw = self.actor.network(observation)
        return Normal(raw[:, :5], self.log_std.exp()), Bernoulli(logits=raw[:, 5])

    @staticmethod
    def log_prob(normal, gear, z, g):
        jacobian = 2 * (math.log(2) - z - nn.functional.softplus(-2 * z))
        return (normal.log_prob(z) - jacobian).sum(-1) + gear.log_prob(g)

    def sample(self, observation):
        normal, gear = self.distributions(observation)
        z = normal.sample()
        g = gear.sample()
        action = torch.cat([z.tanh(), g[:, None]], -1).to(torch.float64)
        return action, z, g, self.log_prob(normal, gear, z, g)

    def assess(self, observation, z, g):
        normal, gear = self.distributions(observation)
        logp = self.log_prob(normal, gear, z, g)
        fresh = normal.rsample()
        jacobian = 2 * (math.log(2) - fresh - nn.functional.softplus(-2 * fresh))
        entropy = -(normal.log_prob(fresh) - jacobian).sum(-1) + gear.entropy()
        return logp, entropy

    def deterministic(self, observation):
        return self.actor.act(observation)

    def value(self, privileged):
        return self.critic(privileged).squeeze(-1)

    def kl_to(self, observation, reference):
        normal, gear = self.distributions(observation)
        raw = reference.network(observation)
        old = Normal(raw[:, :5], torch.full_like(raw[:, :5], math.exp(-1.6)))
        return kl_divergence(normal, old).sum(-1) + kl_divergence(gear, Bernoulli(logits=raw[:, 5]))


def snapshot(env):
    return pilot_snapshot(env.state, env.weapons.state.health, env.previous_action)


def privileged_observation(env, observable):
    s = env.state
    spec = env.spec
    values = [
        s.p_m / spec.R_c_m,
        s.v_mps / spec.V_c_mps,
        s.q_WB,
        s.rates_radps * spec.T_c_s,
        s.throttle[..., None],
        s.crashed[..., None],
        s.gear_position[..., None],
        env.weapons.state.health[..., None] / 1000,
    ]
    extra = torch.cat(values, -1).flatten(1)
    result = torch.cat([observable, extra, env.time_s[:, None] / env.max_time_s], -1).to(
        torch.float32
    )
    if result.shape[-1] != 95 or not torch.isfinite(result).all():
        raise ValueError("Invalid privileged critic state")
    return result


def reward_components(before, after, command, previous, done, score):
    damage = ((before[:, 1] - after[:, 1]) - (before[:, 0] - after[:, 0])) / 1000
    terminal = torch.where(done, score, 0.0)
    chatter = -0.01 * ((command[:, :5] - previous[:, :5]) ** 2).sum(-1)
    return dict(damage=damage, terminal=terminal, chatter=chatter)


@torch.no_grad()
def transition(env, builder, command, frames=None):
    before = env.weapons.state.health.clone()
    previous = env.previous_action.clone()
    for _ in range(2):
        env.step(command, outputs=False)
        builder.observe(snapshot(env))
        if frames is not None:
            frames.extend(
                {k: v.cpu().numpy().copy() for k, v in frame.items()} for frame in env.last_physics
            )
    parts = reward_components(
        before, env.weapons.state.health, command, previous, env.done, env.score
    )
    return sum(parts.values()).to(torch.float32), parts


def advantages(rewards, values, next_values, done, timeout, gamma=0.995, lam=0.95):
    result = torch.empty_like(rewards)
    last = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        bootstrap = (~done[t]) | timeout[t]
        delta = rewards[t] + gamma * next_values[t] * bootstrap - values[t]
        last = delta + gamma * lam * (~done[t]) * last
        result[t] = last
    return result, result + values


def anchor_loss(actor, observations, labels):
    actual = actor(observations)
    return nn.functional.mse_loss(
        actual[:, :5], labels[:, :5]
    ) + nn.functional.binary_cross_entropy(actual[:, 5], labels[:, 5])


def anchor_weight(charged_s):
    return max(0.0, 1.0 - charged_s / 21600.0)


def ppo_loss(policy, obs, priv, z, gear, old_logp, adv, returns, anchor_x, anchor_y, weight):
    logp, entropy = policy.assess(obs, z, gear)
    ratio = (logp - old_logp).exp()
    pg = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
    vf = ((policy.value(priv) - returns) ** 2).mean()
    bc = anchor_loss(policy.actor, anchor_x, anchor_y)
    loss = pg + 0.5 * vf - 0.001 * entropy.mean() + weight * bc
    return loss, dict(
        policy=float(pg.detach()),
        value=float(vf.detach()),
        entropy=float(entropy.mean().detach()),
        anchor=float(bc.detach()),
        approx_kl=float(((ratio - 1) - (logp - old_logp)).mean().detach()),
    )
