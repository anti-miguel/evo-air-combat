import numpy as np
import pytest
import torch
from torch.distributions import TanhTransform, TransformedDistribution

from evo.demo import planner_step
from evo.learning.gates import crash_exploit_stop, mechanism_gate
from evo.learning.imitation import fit, gather
from evo.learning.ppo import PilotPPO, advantages, anchor_weight, ppo_loss, reward_components
from evo.learning.predictor_training import grouped_predictions
from evo.learning.student import StudentPilot
from evo.planning.cem import GtaOracle
from evo.replay import sample_starts
from evo.sim.duel import GtaDuelEnv


def test_tanh_density_critic_isolation_and_finite_ppo_update():
    torch.manual_seed(901011)
    policy = PilotPPO()
    obs = torch.linspace(-1, 1, 600).reshape(10, 60)
    normal, gear = policy.distributions(obs)
    z, g = normal.mean.detach() + 0.13, (torch.arange(10) % 2).float()
    expected = TransformedDistribution(normal, [TanhTransform(cache_size=1)]).log_prob(
        z.tanh()
    ).sum(-1) + gear.log_prob(g)
    torch.testing.assert_close(policy.log_prob(normal, gear, z, g), expected, atol=2e-5, rtol=2e-5)
    action = policy.deterministic(obs)
    with torch.no_grad():
        for parameter in policy.critic.parameters():
            parameter.add_(1)
    assert torch.equal(action, policy.deterministic(obs))
    _, z, g, logp = policy.sample(obs)
    loss, _ = ppo_loss(
        policy,
        obs,
        torch.zeros(10, 95),
        z.detach(),
        g.detach(),
        logp.detach(),
        torch.ones(10),
        torch.zeros(10),
        obs,
        action.float(),
        1.0,
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters())
    optimizer.step()


def test_timeout_bootstrap_stops_at_episode_boundary():
    reward = torch.zeros(2, 2)
    done = torch.tensor([[True, True], [False, False]])
    timeout = torch.tensor([[False, True], [False, False]])
    adv, returns = advantages(reward, reward, torch.full_like(reward, 10), done, timeout)
    assert adv[0, 0] == 0 and adv[0, 1] == pytest.approx(9.95)
    assert torch.equal(adv, returns)
    assert anchor_weight(0) == 1 and anchor_weight(21600) == anchor_weight(86400) == 0


def test_damage_collision_and_chatter_rewards():
    before = torch.full((2, 2), 1000.0)
    after = torch.tensor([[1000.0, 400.0], [400.0, 1000.0]])
    action = torch.ones(2, 6)
    parts = reward_components(
        before,
        after,
        action,
        torch.zeros_like(action),
        torch.ones(2, dtype=torch.bool),
        torch.tensor([1.0, -1.0]),
    )
    torch.testing.assert_close(parts["damage"], torch.tensor([0.6, -0.6]))
    torch.testing.assert_close(parts["chatter"], torch.full((2,), -0.05))
    both = reward_components(
        before, before, action, action, torch.ones(2, dtype=torch.bool), -torch.ones(2)
    )
    assert both["terminal"].eq(-1).all()


def test_mechanism_gates_reject_exploits_and_preserve_boundary():
    assert not mechanism_gate(60, 100, 0, 200, 0.1)["passed"]
    assert not mechanism_gate(0, 100, 101, 200, 0.1)["passed"]
    assert not mechanism_gate(0, 200, 0, 200, 0.377929)["passed"]
    assert mechanism_gate(0, 200, 0, 200, 0.123936)["passed"]
    assert mechanism_gate(50, 100, 100, 200, 0.25)["passed"]
    assert crash_exploit_stop(475, 0.6, 0.7)
    assert not crash_exploit_stop(200, 0.6, 0.7)


def test_small_cem_command_executes_on_cpu():
    assert planner_step()["finite"]


def test_dagger_labels_visited_states_and_fit_holds_out_whole_episode():
    starts = sample_starts()
    env = GtaDuelEnv(
        [next(iter(starts))], starts=starts, agent_arm="T2", target_arm="T2", student_safety=True
    )
    plain = env.clone()
    plain.student_safety = False
    teacher = GtaOracle(plain, use_graph=False)
    teacher.horizon, teacher.blocks, teacher.iterations = 2, 1, 1
    model = StudentPilot()
    chunk = gather(env, teacher, model, beta=0, max_decisions=2)
    assert chunk["observation"].shape == (2, 60) and not chunk["completed"]
    held_out = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in chunk.items()}
    held_out["seed"][:] = 9
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    curves = fit(model, optimizer, [chunk, held_out], epochs=1)
    assert np.isfinite(curves[0]["training_loss"]) and curves[0]["held_out_loss"] is not None


def test_predictor_grouped_cross_validation_keeps_fights_disjoint(monkeypatch):
    from evo.learning import predictor_training as training

    groups = np.repeat(np.arange(4), 8)
    x = np.c_[groups, np.zeros((32, 46))]
    seen = []

    def fit_spy(inputs, targets, seed, epochs):
        seen.append(set(inputs[:, 0]))
        return None

    def predict_spy(model, inputs):
        assert not (set(inputs[:, 0]) & seen[-1])
        return np.zeros((len(inputs), 6))

    monkeypatch.setattr(training, "fit", fit_spy)
    monkeypatch.setattr(training, "predict", predict_spy)
    output = grouped_predictions(x, np.zeros((32, 6)), np.ones((32, 6)), groups, folds=2)
    assert np.array_equal(output, np.ones((32, 6)))
