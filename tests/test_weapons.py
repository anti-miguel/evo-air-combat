import math
import numpy as np
import pytest
import torch
from evo.sim.flight import State, TensorState, dot
from evo.sim.weapons import GtaWeapons, cannon_damage_rate, lock_envelope


def aircraft(distance=250.0, target_faces_shooter=True):
    flat = State.level(2, 0.0, 1000.0)
    flat.p_m[1, 0] = distance
    if target_faces_shooter:
        flat.q_WB[1] = [0, 0, 0, 1]
    state = TensorState.from_numpy(flat)
    for name, value in vars(state).items():
        setattr(state, name, value.reshape((1, 2) + value.shape[1:]))
    return state


def tick(weapons, state, time, dt=1 / 60):
    return weapons.tick(state, time, dt, torch.full((1, 2, 2), 0.5, dtype=torch.float64))


@pytest.mark.parametrize(
    "distance,expected",
    [
        (50, 113),
        (100, 113),
        (110, 73.45),
        (120, 33.9),
        (150, 33.9),
        (180, 33.9),
        (180.1, 0),
        (200, 0),
    ],
)
def test_gta_cannon_range_bands(distance, expected):
    actual = cannon_damage_rate(torch.tensor([distance], dtype=torch.float64))
    assert actual.item() == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "azimuth,elevation,distance,allowed",
    [
        (30, 30, 450, True),
        (30.01, 0, 400, False),
        (0, 30.01, 400, False),
        (-30, -30, 450, True),
        (0, 0, 450.01, False),
        (180, 0, 100, False),
    ],
)
def test_gta_lock_edges(azimuth, elevation, distance, allowed):
    az, el = np.deg2rad([azimuth, elevation])
    relative = torch.tensor(
        [
            [
                distance * np.cos(az) * np.cos(el),
                -distance * np.sin(az) * np.cos(el),
                distance * np.sin(el),
            ]
        ],
        dtype=torch.float64,
    )
    assert lock_envelope(relative).item() == allowed


def test_gta_lock_timing_reload_and_loss():
    weapons = GtaWeapons(1)
    state = aircraft()
    assert not tick(weapons, state, 0.5, 0.5)["locked"].any()
    result = tick(weapons, state, 1.0, 0.5)
    assert result["locked"].all() and result["fired"].all()
    assert not tick(weapons, state, 1.5, 0.5)["fired"].any()
    state.p_m[0, 1, 0] = 451
    assert not tick(weapons, state, 1.6, 0.1)["locked"][0, 0]
    assert weapons.state.lock_s[0, 0] == 0
    state.p_m[0, 1, 0] = 250
    assert not tick(weapons, state, 2.1, 0.5)["locked"][0, 0]
    assert tick(weapons, state, 2.6, 0.5)["locked"][0, 0]
    assert not tick(weapons, state, 2.9, 0.3)["fired"][0, 0]
    assert tick(weapons, state, 3.0, 0.1)["fired"][0, 0]


def test_gta_cannon_is_controller_independent_and_accumulates():
    records = []
    for controller in ["O-MPC", "D-B1", "D-BRK", "D-LAG", "D-T", "Arm-S", "Arm-T2"]:
        weapons = GtaWeapons(1)
        state = aircraft(50)
        result = tick(weapons, state, 1.0, 1.0)
        assert result["cannon_hits"].all()
        assert torch.equal(weapons.state.health, torch.full((1, 2), 887.0, dtype=torch.float64))
        records.append(weapons.state.copy())
    for record in records[1:]:
        for name, value in vars(records[0]).items():
            assert torch.equal(value, getattr(record, name))


def test_cannon_only_preserves_damage_and_never_launches_or_cripples():
    state = aircraft(50)
    cannon = GtaWeapons(1, missiles_enabled=False)
    original = GtaWeapons(1)
    for i in range(120):
        result = tick(cannon, state, (i + 1) / 60)
        tick(original, state, (i + 1) / 60)
        assert not result["fired"].any() and not cannon.state.missile_active.any()
        assert (
            not cannon.state.missile_hits.any()
            and not torch.isfinite(cannon.state.cripple_at_s).any()
        )
    torch.testing.assert_close(
        cannon.state.cannon_damage, torch.full((1, 2), 226.0, dtype=torch.float64)
    )
    assert torch.equal(cannon.state.cannon_damage, original.state.cannon_damage)


def test_gta_straight_chase_measured_closing_time_and_cripple():
    weapons = GtaWeapons(1)
    state = aircraft(250, False)
    state.v_mps[:, :, 0] = 85
    fired_at = None
    hit_at = None
    for i in range(720):
        state.p_m = state.p_m + state.v_mps / 60
        t = (i + 1) / 60
        result = tick(weapons, state, t)
        if fired_at is None and result["fired"][0, 0]:
            fired_at = t
        if hit_at is None and weapons.state.missile_hits[0, 1] > 0:
            hit_at = t
            assert weapons.state.health[0, 1] == 250
            assert 6.5 <= hit_at - fired_at <= 7.5
        if hit_at is not None and t >= hit_at + 4:
            assert weapons.state.health[0, 1] == 0 and weapons.state.death_cause[0, 1] == 2
            assert weapons.state.cripple_at_s[0, 1] == pytest.approx(hit_at + 4)
            break
    else:
        raise AssertionError("Straight-chase target was not hit and killed")


def test_gta_cripple_throttle_and_exact_deadline():
    weapons = GtaWeapons(1)
    state = aircraft(1000)
    weapons.state.health[0, 1] = 250
    weapons.state.cripple_at_s[0, 1] = 4
    commands = torch.tensor([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]], dtype=torch.float64)
    assert weapons.cap_throttle(commands)[0, 1, 3] == 0.3
    commands[0, 1, 3] = -1
    assert weapons.cap_throttle(commands)[0, 1, 3] == -1
    tick(weapons, state, 4 - 1 / 60)
    assert weapons.state.health[0, 1] == 250
    tick(weapons, state, 4.0)
    assert weapons.state.health[0, 1] == 0


def test_gta_missile_straight_delay_turn_cap_speed_and_lifetime():
    weapons = GtaWeapons(1)
    state = aircraft(1000)
    state.p_m[0, 1, :2] = torch.tensor([0.0, 1000.0])
    w = weapons.state
    w.missile_active[0, 0, 0] = True
    w.missile_position[0, 0, 0] = state.p_m[0, 0]
    w.missile_direction[0, 0, 0] = torch.tensor([1.0, 0.0, 0.0])
    w.missile_speed[0, 0, 0] = 122
    for i in range(600):
        before = w.missile_direction[0, 0, 0].clone()
        weapons.advance_missiles(state, torch.tensor([(i + 1) / 60]), 1 / 60, state.p_m)
        after = w.missile_direction[0, 0, 0]
        angle = math.acos(float(dot(before, after).clamp(-1, 1)))
        if i < 60:
            assert angle < 1e-7 and w.missile_speed[0, 0, 0] == 122
        assert angle <= math.pi / 2 / 60 + 1e-10
        assert 80 <= w.missile_speed[0, 0, 0] <= 122
    assert not w.missile_active[0, 0, 0]
