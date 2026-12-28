import ast
from dataclasses import fields, replace
import inspect
from types import SimpleNamespace
import torch
import json
from evo.resources import ASSETS
from evo.learning.student import load_student
from evo.learning.student import (
    PilotSnapshot,
    PilotObservation,
    StudentPilot,
    observation_spec,
    pilot_snapshot,
)


def snapshot():
    q = torch.zeros(2, 2, 4, dtype=torch.float64)
    q[..., 0] = 1
    z = torch.zeros(2, 2, dtype=torch.float64)
    return PilotSnapshot(
        torch.zeros(2, 2, 3, dtype=torch.float64),
        torch.ones(2, 2, 3, dtype=torch.float64),
        q,
        torch.zeros(2, 2, 3, dtype=torch.float64),
        z,
        z,
        z + 1000,
        torch.zeros(2, 6, dtype=torch.float64),
    )


def test_observation_source_allowlist_and_forbidden_state_independence():
    allowed = {
        "position_m",
        "velocity_mps",
        "quaternion_WB",
        "body_rates_radps",
        "throttle",
        "gear_position",
        "health",
        "previous_own_action",
    }
    assert {f.name for f in fields(PilotSnapshot)} == allowed
    tree = ast.parse(inspect.getsource(PilotObservation))
    reads = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "snapshot"
    }
    assert reads == allowed
    forbidden = {"env", "oracle", "controller", "noise", "future", "policy", "seed"}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not (names & forbidden)
    s = snapshot()
    builder = PilotObservation()
    builder.observe(s)
    before = builder.build(s)
    state = SimpleNamespace(
        p_m=s.position_m,
        v_mps=s.velocity_mps,
        q_WB=s.quaternion_WB,
        rates_radps=s.body_rates_radps,
        throttle=s.throttle,
        gear_position=s.gear_position,
        **{key: object() for key in forbidden},
    )
    for key in forbidden:
        setattr(state, key, torch.randn(7))
    assert torch.equal(
        before, builder.build(pilot_snapshot(state, s.health, s.previous_own_action))
    )
    snapshot_tree = ast.parse(inspect.getsource(pilot_snapshot))
    assert {
        node.attr
        for node in ast.walk(snapshot_tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "state"
    } == {"p_m", "v_mps", "q_WB", "rates_radps", "throttle", "gear_position"}
    enemy_rates = s.body_rates_radps.clone()
    enemy_rates[:, 1] = 999
    assert torch.equal(before, builder.build(replace(s, body_rates_radps=enemy_rates)))


def test_observation_history_is_past_only_and_outputs_are_bounded():
    torch.manual_seed(901009)
    s = snapshot()
    builder = PilotObservation()
    builder.observe(s)
    first = builder.build(s)
    assert first.shape == (2, 60) and first.dtype == torch.float32
    assert builder.valid.sum() == 2
    for tick in range(1, 6):
        velocity = s.velocity_mps.clone()
        velocity[:, 1] *= tick + 1
        builder.observe(replace(s, velocity_mps=velocity))
    assert builder.valid.all() and torch.equal(builder.velocities[:, 0], s.velocity_mps[:, 1])
    action = StudentPilot().act(builder.build(s))
    assert action.shape == (2, 6) and (action[:, :5].abs() <= 1).all()
    assert ((action[:, 5] == 0) | (action[:, 5] == 1)).all()
    assert sum(n for _, n in observation_spec()["groups"]) == 60


def test_cuda_student_repeat_export_and_finite_gradients(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    assert torch.cuda.is_available()
    torch.manual_seed(901009)
    cpu = StudentPilot()
    gpu = StudentPilot().cuda()
    gpu.load_state_dict(cpu.state_dict())
    values = torch.arange(120, dtype=torch.float32).reshape(2, 60) / 120
    first = gpu(values.cuda())
    second = gpu(values.cuda())
    assert torch.equal(first, second)
    torch.testing.assert_close(first.cpu(), cpu(values), atol=1e-6, rtol=1e-6)
    assert torch.equal(gpu.act(values.cuda())[:, 5].cpu(), cpu.act(values)[:, 5])
    first.sum().backward()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in gpu.parameters()
    )


def test_final_pilot_export_vector_reproduces_on_cpu():
    vector = json.loads((ASSETS / "student_010_vector.json").read_text())
    model = load_student()
    values = torch.tensor(vector["input"], dtype=torch.float32)
    # The last decimals vary between CPUs, so compare with a small tolerance.
    expected = torch.tensor(vector["continuous_output"])
    torch.testing.assert_close(model(values), expected, atol=1e-6, rtol=1e-6)
    command = torch.tensor(vector["command"], dtype=torch.float64)
    torch.testing.assert_close(model.act(values), command, atol=1e-6, rtol=1e-6)
