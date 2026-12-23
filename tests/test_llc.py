from evo.resources import ASSETS
import math
import torch
from evo.sim.flight import GtaLazerPlant, TensorState, State, dot
from evo.sim.llc import GtaLLCv2


def fixture():
    plant = GtaLazerPlant.fitted(ASSETS / "flight-coefficients.json")
    state = TensorState.from_numpy(State.level(2, 75.0, 1000.0))
    for name, value in vars(state).items():
        setattr(state, name, value.reshape((1, 2) + value.shape[1:]))
    llc = GtaLLCv2(plant, 1)
    llc.reset(state)
    return plant, state, llc


def test_gta_llc_deadband_does_not_roll_for_small_direction_error():
    _, state, llc = fixture()
    angle = math.radians(7)
    direction = torch.tensor([[[math.cos(angle), math.sin(angle), 0.0]] * 2], dtype=torch.float64)
    command = llc.track(state, direction, torch.ones((1, 2)), torch.full((1, 2), -1.0))
    assert torch.equal(command[..., 2], torch.zeros((1, 2), dtype=torch.float64))
    assert (command[..., :2].abs() <= 1).all() and (command[..., 3] == -1).all()


def test_gta_llc_astern_hysteresis_exact_switch_margin():
    _, state, llc = fixture()
    astern = torch.ones((1, 2), dtype=torch.bool)
    phi = torch.tensor([[-math.radians(179), -math.radians(170)]], dtype=torch.float64)
    chosen = llc.choose_turn(phi, astern)
    assert (chosen > 0).all() and (llc.turn_side == 1).all() and (llc.switch_count == 0).all()
    chosen = llc.choose_turn(torch.full((1, 2), -math.radians(169), dtype=torch.float64), astern)
    assert (chosen < 0).all() and (llc.turn_side == -1).all() and (llc.switch_count == 1).all()


def test_gta_llc_bank_target_slew_bound():
    _, state, llc = fixture()
    previous = llc.up_target.clone()
    direction = torch.tensor([[[-0.99, 0.0, -0.1]] * 2], dtype=torch.float64)
    direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    llc.track(state, direction, torch.ones((1, 2)), torch.ones((1, 2)))
    change = dot(previous, llc.up_target).clamp(-1, 1).acos()
    assert (change <= math.pi / 60 + 1e-12).all() and (change > 0).all()


def test_gta_tactical_signed_throttle_and_reserved_field():
    _, state, llc = fixture()
    command = torch.tensor([[[1.0, 0.0, 0.0, 1.0, -1.0, 1.0]] * 2], dtype=torch.float64)
    direction, g, throttle = llc.decode(state, command)
    command[..., 5] = -1
    second = llc.decode(state, command)
    assert all(torch.equal(a, b) for a, b in zip((direction, g, throttle), second))
    assert (throttle == -1).all() and (g == 1).all()


def test_gta_llc_repeated_tracking_identity():
    _, state, a = fixture()
    _, other, b = fixture()
    direction = torch.tensor([[[-0.99, 0.1, 0.1]] * 2], dtype=torch.float64)
    direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    for _ in range(120):
        left = a.track(state, direction, torch.ones((1, 2)), torch.ones((1, 2)))
        right = b.track(other, direction, torch.ones((1, 2)), torch.ones((1, 2)))
        assert torch.equal(left, right) and torch.equal(a.up_target, b.up_target)
