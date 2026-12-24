import numpy as np
import pytest
import torch

from evo.learning.plant_training import features_np, train
from evo.models.plant import LearnedLazerPlant, features
from evo.models.predictor import History, const_turn
from evo.models.trajectory import TrajectoryPredictor
from evo.replay import initial_state, replay_report
from evo.resources import ASSETS


def test_all_300_replay_endpoints_and_stored_network_vector():
    result = replay_report()
    assert result["replays"] == 300
    assert result["port_max_position_m"] < 0.01
    assert result["port_max_nose_deg"] < 0.01
    payload = torch.load(ASSETS / "plant.pt", weights_only=True)
    actual = LearnedLazerPlant().model(payload["test_input"])
    # Rounding differs between CPUs, so allow for the size of each output as well.
    torch.testing.assert_close(actual, payload["test_output"], rtol=1e-5, atol=1e-5)


def test_feature_frames_raw_sticks_fixed_health_and_altitude_clamp():
    with np.load(ASSETS / "replay_check.npz") as data:
        state = initial_state(data, slice(0, 8))
        controls = torch.as_tensor(data["sticks"][:8, 0].copy())
        dt = torch.as_tensor(data["dts"][:8, 0])
        expected = features_np(
            data["v0"][:8],
            data["M0"][:8],
            data["w0"][:8],
            data["p0"][:8, 2],
            controls.numpy(),
            data["gear"][:8],
            data["health"][:8],
            dt.numpy(),
        )
        np.testing.assert_allclose(features(state, controls, dt).numpy(), expected, atol=1e-10)
        controls[:, 1] = -1.472
        plant = LearnedLazerPlant(altitude_input_bounds_m=(190.2183, 1605.3551))
        observed = []
        hook = plant.model.register_forward_pre_hook(
            lambda _, args: observed.append(args[0].clone())
        )
        state.p_m[:, 2] = 2000
        plant.step(state, controls, health=torch.full((8,), 450.0))
        hook.remove()
        assert observed[0][:, 12].eq(torch.tensor(-1.472)).all()
        assert observed[0][:, 16].eq(1).all()
        torch.testing.assert_close(observed[0][:, 10], torch.full((8,), 1.6053551))
        assert (state.p_m[:, 2] > 1900).all()


def test_learned_batch_matches_single_steps_and_rejects_bad_dt():
    plant = LearnedLazerPlant()
    with np.load(ASSETS / "replay_check.npz") as data:
        batch = initial_state(data, slice(0, 8))
        singles = [initial_state(data, slice(i, i + 1)) for i in range(8)]
        controls = torch.as_tensor(data["sticks"][:8, 0])
        plant.step(batch, controls)
        for i, state in enumerate(singles):
            plant.step(state, controls[i : i + 1])
        for name, actual in vars(batch).items():
            expected = torch.cat([getattr(state, name) for state in singles])
            torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)
        with pytest.raises(ValueError, match="frame times"):
            plant.step(batch, controls, dt_s=-0.1)


def record(t):
    return dict(
        t=t,
        q=[60 * t, 0, 1000],
        v=[60, 0, 0],
        F=[1, 0, 0],
        U=[0, 0, 1],
        P=[200, 0, 1000],
        PV=[60, 0, 0],
        PF=[1, 0, 0],
        stick=[0, 0, 0, 1],
        your_hp=1000,
        evo_hp=1000,
        your_gear=0,
    )


def test_predictor_history_is_causal_and_control_free_export_ignores_sticks():
    history = History()
    for t in np.arange(0, 1.01, 0.1):
        history.add(record(t))
    assert history.ready()
    back = history.back_from(1.0)
    assert back(0.25)["t"] <= 0.75 + 1e-9
    model = TrajectoryPredictor()
    current = history.recs[-1]
    first = model.predict(current, back)
    for row in history.recs:
        row["stick"] = [1, -1, 1, -1]
    np.testing.assert_array_equal(first, model.predict(current, back))
    assert first.shape == (2, 3) and np.isfinite(first).all()
    assert np.isfinite(TrajectoryPredictor(use_controls=True).predict(current, back)).all()
    np.testing.assert_allclose(const_turn([60, 0, 0], [0, 0, 0], 2), [120, 0, 0])
    history.add(record(0))
    assert not history.ready()


def test_plant_training_runs_a_cpu_update():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(40, 18))
    y = rng.normal(size=(40, 6))
    model = train(x, y, epochs=1)
    assert torch.isfinite(model(torch.as_tensor(x, dtype=torch.float32))).all()
    with pytest.raises(ValueError):
        train(x[:2], y[:2], epochs=1)
