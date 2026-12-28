import math
import numpy as np
import pytest
import torch
from evo.sim.flight import State, TensorState
from evo.sim.duel import GtaDuelEnv
from evo.sim.scripted import DGta


def aircraft():
    state = TensorState.from_numpy(State.level(2, 75.0, 1000.0))
    for name, value in vars(state).items():
        setattr(state, name, value.reshape((1, 2) + value.shape[1:]))
    return state


def test_dgta_small_error_and_break_inputs():
    state = aircraft()
    pilot = DGta(1)
    a = math.radians(2)
    direction = torch.tensor([[[math.cos(a), -math.sin(a), 0.0]] * 2], dtype=torch.float64)
    control = pilot.steer(state, direction, 1 / 60)
    assert (control[..., 2] == 0).all() and (control[..., 1] == 0).all()
    torch.testing.assert_close(
        control[..., 0],
        torch.full((1, 2), math.sin(a) / math.sin(math.radians(4)), dtype=torch.float64),
    )
    back = torch.tensor([[[-1.0, 0.0, 0.0]] * 2], dtype=torch.float64)
    pilot.break_side.fill_(-1)
    control = pilot.steer(state, back, 1 / 60)
    assert (
        (control[..., 2] == -1).all()
        and (control[..., 1] == 0.3).all()
        and (control[..., 0] == 0).all()
    )


def test_dgta_commit_duration_and_roll_slew():
    state = aircraft()
    pilot = DGta(1)
    pilot.turn_side.fill_(1)
    direction = torch.tensor([[[0.0, 1.0, 1.0]] * 2], dtype=torch.float64)
    direction /= torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    for _ in range(29):
        controls = pilot.steer(state, direction, 1 / 60)
        assert (
            (controls[..., 2] == 0).all()
            and (controls[..., 1] == 1).all()
            and (controls[..., 0] == 1).all()
        )
    controls = pilot.steer(state, direction, 1 / 60)
    assert (pilot.turn_side == -1).all() and (controls[..., 2] < 0).all()
    state.p_m[:, 0, 0] = 0
    state.p_m[:, 1, 0] = -100
    pilot = DGta(1)
    pilot.fighting.fill_(True)
    output = pilot.step(state, torch.zeros(1), 1 / 60)
    assert (output[..., 2].abs() <= 20 / 60 + 1e-12).all()


def test_dgta_defensive_timer_cooldown_and_ground_override():
    state = aircraft()
    state.p_m[:, 0, 0] = 0
    state.p_m[:, 1, 0] = -100
    state.v_mps[:, 0, 0] = 50
    state.v_mps[:, 1, 0] = 85
    pilot = DGta(1)
    pilot.fighting.fill_(True)
    out = pilot.step(state, torch.zeros(1), 1 / 60)
    assert out[0, 0, 3] == -1 and out[0, 0, 4] == 1
    assert pilot.defensive_until_s[0, 0] == 2.5
    out = pilot.step(state, torch.tensor([2.49]), 1 / 60)
    assert out[0, 0, 3] == -1 and pilot.last_defensive_s[0, 0] == 0
    pilot.step(state, torch.tensor([2.5]), 1 / 60)
    assert pilot.defensive_until_s[0, 0] == 2.5
    pilot.step(state, torch.tensor([8.0]), 1 / 60)
    assert pilot.defensive_until_s[0, 0] == 10.5
    state.p_m[..., 2] = 50
    out = pilot.step(state, torch.tensor([8.1]), 1 / 60)
    assert (out[..., 1] == 1).all() and (out[..., 3] == 1).all()


@pytest.mark.parametrize("arm", ["S", "T2"])
def test_gta_clone_copies_gear_weapons_and_script_memory_bit_exact(arm):
    torch.set_num_threads(1)
    source = GtaDuelEnv([980008], opponents=["D-GTA"], agent_arm=arm)
    command = (
        np.array([[0.1, 0.4, -0.2, -0.8, 1.0]])
        if arm == "S"
        else np.array([[1.0, 0.1, -0.2, 1.0, -0.8, 1.0]])
    )
    for _ in range(3):
        source.step(command)
    clone = source.clone(8)
    for _ in range(5):
        source.step(command)
        clone.step(np.repeat(command, 8, axis=0))
    for (_, name, value), (_, other_name, other) in zip(source._mutable(), clone._mutable()):
        assert name == other_name
        assert torch.equal(value.repeat_interleave(8, 0), other), name
    assert torch.equal(source.noise, clone.noise)
    clone.copy_from(source, 8)
    assert source.observe().shape == source.observation_space.shape[:0] + (
        1,
        source.observation_space.shape[0],
    )


def test_t2_final_channel_commands_gear_under_d1():
    source = GtaDuelEnv([980008], agent_arm="T2")
    other = source.clone()
    a = np.array([[1.0, 0.1, -0.2, 1.0, -0.8, -1.0]])
    b = a.copy()
    b[:, 5] = 1
    source.step(a)
    other.step(b)
    assert (source.state.gear_position == 0).all()
    assert other.state.gear_position[0, 0] > 0 and other.state.gear_position[0, 1] == 0
    assert not torch.equal(source.state.p_m, other.state.p_m)


def test_gta_oracle_terminal_and_damage_score_contract():
    from evo.planning.cem import GtaOracle

    env = GtaDuelEnv([980008] * 4)
    env.done[:3] = True
    env.score[:3] = torch.tensor([1.0, -1.0, 0.0], dtype=torch.float64)
    env.weapons.state.health[0, 1] = 0
    env.weapons.state.health[1, 0] = 0
    env.weapons.state.health[2] = 0
    env.weapons.state.health[3] = torch.tensor([800.0, 650.0], dtype=torch.float64)
    expected = env.phi()[3] + 0.002 * 150
    oracle = GtaOracle.__new__(GtaOracle)
    scores = oracle.rollout_score(env, torch.empty((4, 0, 5), dtype=torch.float64))
    torch.testing.assert_close(scores[:3], torch.tensor([10.0, -10.0, -10.0], dtype=torch.float64))
    assert scores[3] == expected


def test_all_scripted_pilots_fire_identically_given_identical_geometry():
    names = ["D-B1", "D-BRK", "D-LAG", "D-T", "D-GTA"]
    env = GtaDuelEnv([980008] * len(names), opponents=names)
    env.state.p_m[:, 0] = torch.tensor([0.0, 0.0, 1000.0])
    env.state.p_m[:, 1] = torch.tensor([150.0, 0.0, 1000.0])
    env.state.v_mps.zero_()
    env.state.q_WB.zero_()
    env.state.q_WB[..., 0] = 1
    env.state.rates_radps.zero_()
    env.llc.reset(env.state)
    env.plant.step = lambda *args, **kwargs: None
    commands = np.zeros((len(names), 5))
    for _ in range(11):
        env.step(commands)
    for name, value in vars(env.weapons.state).items():
        assert torch.equal(value, value[:1].expand_as(value)), name
    assert not env.weapons.state.missile_active.any()
    assert not env.weapons.missiles_enabled
    assert (env.weapons.state.cannon_damage[:, 1] > 0).all()


def test_a3_both_cannons_wait_for_opening_then_stay_enabled():
    env = GtaDuelEnv([980008], hold_fire_until_pass=True)
    env.noise.zero_()
    env.state.p_m[:, 0] = torch.tensor([0.0, 0.0, 1000.0])
    env.state.p_m[:, 1] = torch.tensor([50.0, 0.0, 1000.0])
    env.state.v_mps.zero_()
    env.state.q_WB.zero_()
    env.state.q_WB[..., 0] = 1
    env.state.q_WB[:, 1] = torch.tensor([0.0, 0.0, 0.0, 1.0])
    env.state.rates_radps.zero_()
    env.llc.reset(env.state)
    env.dgta.fighting.fill_(True)
    movement = [-1.0]

    def move(*args, **kwargs):
        env.state.p_m[:, 1, 0] += movement[0]

    env.plant.step = move
    env._physics()
    assert not env.firing_allowed.any()
    assert (env.weapons.state.cannon_damage == 0).all()
    movement[0] = 1.0
    env._physics()
    assert env.firing_allowed.all()
    torch.testing.assert_close(
        env.weapons.state.cannon_damage, torch.full((1, 2), 650.0, dtype=torch.float64)
    )
    movement[0] = -1.0
    env._physics()
    assert env.firing_allowed.all() and (env.weapons.state.cannon_damage > 650).all()
    clone = env.clone(3)
    assert clone.firing_allowed.all() and not clone.weapons.missiles_enabled


def test_part_e_cannon_is_enabled_immediately_after_reset():
    env = GtaDuelEnv([980008])
    assert env.firing_allowed.all() and not env.weapons.missiles_enabled
