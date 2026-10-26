from pig.resources import ASSETS
import numpy as np
import pytest
import torch
from pig.sim.flight import GtaLazerPlant, State, TensorState
from pig.sim.core.frames import body_axis


COEFFICIENTS = ASSETS / "flight-coefficients.json"


@pytest.fixture
def plant():
    torch.set_num_threads(1)
    return GtaLazerPlant.fitted(COEFFICIENTS)


def response(plant, speed, command, seconds=2.0):
    state = State.level(1, speed, 1000.0)
    rates = []
    loads = []
    for _ in range(round(seconds * 60)):
        result = plant.step(state, np.array([command]))
        rates.append(np.rad2deg(state.rates_radps[0]))
        loads.append(result["load_factor"][0])
    return state, np.asarray(rates), np.asarray(loads)


@pytest.mark.parametrize("speed", [60.0, 85.0])
@pytest.mark.parametrize(
    "pitch,low,high",
    [(1.0, 43 * 0.9, 49 * 1.1), (0.25, 24 * 0.85, 30 * 1.15), (0.75, 37 * 0.85, 43 * 1.15)],
)
def test_gta_pitch_acceptance(plant, speed, pitch, low, high):
    _, rates, loads = response(plant, speed, [0, pitch, 0, 1])
    assert low <= rates[len(rates) // 2 :, 1].mean() <= high
    assert np.abs(loads).max() <= 7.4 + 1e-12


@pytest.mark.parametrize("speed,target", [(60.0, 256.0), (85.0, 278.0)])
def test_gta_roll_acceptance(plant, speed, target):
    state, rates, _ = response(plant, speed, [0, 0, 1, 1])
    steady = rates[60:, 0].mean()
    assert target * 0.9 <= steady <= target * 1.1
    rise = np.flatnonzero(rates[:, 0] >= 0.63 * steady)[0] / 60
    assert 0.57 * 0.7 <= rise <= 0.72 * 1.3
    release = []
    for _ in range(120):
        plant.step(state, np.array([[0, 0, 0, 1]]))
        release.append(np.rad2deg(state.rates_radps[0, 0]))
    crossing = np.flatnonzero(np.abs(release) < 0.1 * steady)[0] / 60
    assert 0.68 * 0.7 <= crossing <= 0.86 * 1.3


@pytest.mark.parametrize("speed", [60.0, 85.0])
@pytest.mark.parametrize(
    "command,axis,low,high",
    [
        ([1, 0, 0, 1], 2, 9.5 * 0.85, 9.5 * 1.15),
        ([0, 1, 1, 1], 1, 53 * 0.85, 67 * 1.15),
        ([1, 1, 0, 1], 1, 54 * 0.85, 56 * 1.15),
    ],
)
def test_gta_coupled_acceptance(plant, speed, command, axis, low, high):
    _, rates, loads = response(plant, speed, command)
    assert low <= rates[len(rates) // 2 :, axis].mean() <= high
    assert np.abs(loads).max() <= 7.4 + 1e-12


def test_gta_governor_and_airbrake_acceptance(plant):
    c = plant.coefficients
    full = c["cruise_thrust"] + c["extra_thrust"]
    b = 0.00012 * full + c["drag"]
    equilibrium = np.sqrt(full / b)
    assert 88 * 0.95 <= equilibrium <= 88 * 1.05
    assert 2.8 * 0.7 <= 1 / (2 * b * equilibrium) <= 2.8 * 1.3
    cruise = np.sqrt(c["cruise_thrust"] / (0.00012 * c["cruise_thrust"] + c["drag"]))
    assert 82 * 0.95 <= cruise <= 82 * 1.05
    assert 1.7 * 0.7 <= c["drag"] * 85**2 + c["airbrake"] <= 2.0 * 1.3
    for speed, throttle in [(cruise, 0.0), (equilibrium, 1.0)]:
        state = State.level(2, speed, 1000.0)
        state.v_mps[:, 0] = [speed - 1, speed + 1]
        u = torch.tensor([[0.0, 0.0, 0.0, throttle]] * 2, dtype=torch.float64)
        f = plant.forces(TensorState.from_numpy(state), u)
        assert f["total"][0, 0] > 0 and f["total"][1, 0] < 0


def test_gta_level_flight_below_39(plant):
    speed = 38.0
    alpha, pitch, throttle = plant.level_trim(speed)
    assert abs(pitch) <= 1 and abs(throttle) <= 1
    state = State.level(1, speed, 1000.0)
    state.q_WB[0] = [np.cos(alpha / 2), 0, -np.sin(alpha / 2), 0]
    for _ in range(300):
        plant.step(state, np.array([[0, pitch, 0, throttle]]))
    assert abs(state.p_m[0, 2] - 1000) < 0.5
    assert np.linalg.norm(state.v_mps[0]) < 39


def test_gta_sustained_turn_acceptance(plant):
    state = State.level(1, 75.0, 1000.0)
    velocities = []
    for i in range(480):
        up = body_axis(state.q_WB, 2)[0]
        left = body_axis(state.q_WB, 1)[0]
        bank = np.arctan2(left[2], up[2])
        roll = np.clip((np.deg2rad(75) - bank) / np.deg2rad(30), -1, 1)
        plant.step(state, np.array([[0, 0 if i < 60 else 1, roll, 1]]))
        velocities.append(state.v_mps[0].copy())
    velocity = np.asarray(velocities)
    heading = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
    turning = np.abs(np.gradient(heading, 1 / 60))
    speed = np.linalg.norm(velocity, axis=1)
    assert 53 * 0.9 <= np.median(np.rad2deg(turning[120:])) <= 55 * 1.1
    assert 76 * 0.9 <= np.median(speed[120:] / turning[120:]) <= 82 * 1.1


def test_gta_tensor_batch_and_repeated_state_identity(plant):
    one = State.level(1, 75.0, 1000.0)
    batch = State.level(8, 75.0, 1000.0)
    control = np.array([[0.2, 0.4, 0.1, -0.8]])
    for _ in range(60):
        plant.step(one, control)
        plant.step(batch, np.repeat(control, 8, axis=0))
    for name, value in vars(one).items():
        np.testing.assert_array_equal(np.repeat(value, 8, axis=0), getattr(batch, name))
    repeated = State.level(1, 75.0, 1000.0)
    for _ in range(60):
        plant.step(repeated, control)
    for name, value in vars(one).items():
        np.testing.assert_array_equal(value, getattr(repeated, name))


def test_gear_position_timings_and_binary_threshold(plant):
    state = TensorState.from_numpy(State.level(2, 75.0, 1000.0))
    control = torch.zeros((2, 5), dtype=torch.float64)
    control[..., 4] = 1
    for _ in range(30):
        plant.step(state, control)
    torch.testing.assert_close(
        state.gear_position, torch.full_like(state.gear_position, 0.5), atol=1e-12, rtol=0
    )
    for _ in range(30):
        plant.step(state, control)
    torch.testing.assert_close(
        state.gear_position, torch.ones_like(state.gear_position), atol=1e-12, rtol=0
    )
    control[..., 4] = 0.49
    for _ in range(76):
        plant.step(state, control)
    assert (state.gear_position > 0).all()
    plant.step(state, control)
    assert (state.gear_position == 0).all()
