"""Fixed experiment-007 CEM structure on the complete GTA duel state."""

import math
import numpy as np
import torch


class GtaOracle:
    population = 64
    iterations = 4
    elites = 8
    initial_std = 0.5
    minimum_std = 1e-6

    def __init__(self, env, use_graph=True, decision_graph=True):
        self.horizon = max(1, math.floor(4 * env.spec.T_c_s / env.decision_s + 0.5))
        self.block_decisions = 4
        self.blocks = (self.horizon + self.block_decisions - 1) // self.block_decisions
        self.width = env.previous_action.shape[-1]
        self.candidates = env.clone(self.population)
        self.seed_env = env.clone()
        self.previous_plan = None
        self.last = None
        if use_graph and env.device.type == "cuda":
            self.candidates.enable_cuda_graph(include_decision=decision_graph)
            self.seed_env.enable_cuda_graph(include_decision=decision_graph)

    def rollout_score(self, env, sequences):
        chatter = torch.zeros(env.num_envs, dtype=torch.float64, device=env.device)
        previous = env.previous_action.clone()
        for command in sequences.unbind(1):
            active = ~env.done
            chatter = chatter + active * ((command - previous) ** 2).sum(-1)
            env.step(command, validate=False, outputs=False)
            previous = torch.where(active[:, None], command, previous)
        env.validate()
        damage_difference = env.weapons.state.health[:, 0] - env.weapons.state.health[:, 1]
        ongoing = env.phi() + 0.002 * damage_difference
        loss = (
            env.done
            & (env.event != 4)
            & ((env.score < 0) | (env.weapons.state.health[:, 0] <= env.crippled_health))
        )
        result = torch.where(loss, -10.0, torch.where(env.done & (env.score > 0), 10.0, ongoing))
        return result - 0.01 * chatter

    def act(self, env):
        n = env.num_envs
        horizon = self.horizon
        width = self.width
        self.seed_env.copy_from(env)
        pursuit = []
        held = None
        for t in range(horizon):
            if t % self.block_decisions == 0:
                held = self.seed_env.pursuit_command()
            self.seed_env.step(held, validate=False, outputs=False)
            pursuit.append(held.clone())
        pursuit = torch.stack(pursuit, 1).cpu().numpy()
        if self.previous_plan is None:
            mean = pursuit[:, :: self.block_decisions].copy()
        else:
            mean = np.concatenate([self.previous_plan[:, 1:], self.previous_plan[:, -1:]], axis=1)[
                :, :: self.block_decisions
            ].copy()
        std = np.full_like(mean, self.initial_std)
        decisions = env.decision_index.cpu().numpy()
        generators = [
            np.random.Generator(
                np.random.PCG64(
                    np.random.SeedSequence([int(seed), int(mirror), int(decision), 8008])
                )
            )
            for seed, mirror, decision in zip(env.seeds, env.mirrors, decisions)
        ]
        best_score = np.full(n, -np.inf)
        best = np.empty((n, horizon, width))
        history = []
        for iteration in range(self.iterations):
            samples = np.stack(
                [
                    rng.normal(mean[i], std[i], (self.population, self.blocks, width))
                    for i, rng in enumerate(generators)
                ]
            )
            samples = np.clip(samples, -1, 1)
            samples[..., -1] = (samples[..., -1] >= 0.5).astype(float)
            samples[:, 0] = pursuit[:, :: self.block_decisions]
            sequences = np.repeat(samples, self.block_decisions, axis=2)[:, :, :horizon]
            self.candidates.copy_from(env, self.population)
            values = self.rollout_score(
                self.candidates,
                torch.as_tensor(
                    sequences.reshape(n * self.population, horizon, width),
                    dtype=torch.float64,
                    device=env.device,
                ),
            )
            scores = values.reshape(n, self.population).cpu().numpy()
            if not np.isfinite(scores).all():
                raise RuntimeError("Nonfinite GTA oracle score")
            order = np.argsort(-scores, axis=1, kind="stable")
            row = np.arange(n)
            index = order[:, 0]
            improve = scores[row, index] > best_score
            best_score = np.where(improve, scores[row, index], best_score)
            best = np.where(improve[:, None, None], sequences[row, index], best)
            selected = samples[row[:, None], order[:, : self.elites]]
            mean = selected.mean(1)
            std = np.maximum(selected.std(1), self.minimum_std)
            history.append(
                dict(
                    iteration=iteration,
                    best=scores[row, index].tolist(),
                    pure=scores[:, 0].tolist(),
                )
            )
        self.previous_plan = best.copy()
        self.last = dict(
            horizon_decisions=horizon,
            blocks=self.blocks,
            best_score=best_score.tolist(),
            iterations=history,
        )
        return torch.as_tensor(best[:, 0], dtype=torch.float64, device=env.device)
