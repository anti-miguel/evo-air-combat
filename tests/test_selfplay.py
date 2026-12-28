import math
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from evo.selfplay import PLANES, Arena, Pilot, Settings, Trainer, paired_exam, round_robin
from evo.selfplay.combat import damage
from evo.selfplay.exam import chased
from evo.selfplay.starts import MERGE


def test_six_aircraft_step_history_switches_and_partial_reset():
    torch.manual_seed(7)
    ids = torch.arange(6)
    arena = Arena(torch.stack((ids, ids.flip(0)), 1), seconds=0.2, starts=MERGE)
    before = arena.P.clone()
    arena.fuel[5, 0] = 1.0
    arena.fuel[0, 1] = 0.5
    assert arena.view().shape == (6, 2, 67)
    action = torch.zeros(6, 2, 5)
    action[..., 4] = 1
    reward, done, timeout, _ = arena.step(action)
    assert reward.shape == (6, 2) and torch.isfinite(reward).all()
    assert not (done | timeout).any()
    assert not torch.equal(before, arena.P)
    assert torch.equal(arena.hist["P"][2], before)
    torch.testing.assert_close(arena.N[:, 0], torch.tensor([0.0, 0.1, 0.0, 0.0, 0.0, 1.0]))
    assert arena.N[0, 1] == 0 and arena.fuel[5, 0] < 1
    axes = arena.M.transpose(-2, -1) @ arena.M
    torch.testing.assert_close(axes, torch.eye(3).expand_as(axes))
    _, _, timeout, _ = arena.step(action)
    assert timeout.all()
    history = arena.hist["P"].clone()
    arena.reset(ids % 2 == 0)
    assert torch.equal(arena.hist["P"][:, 1::2], history[:, 1::2])
    assert torch.equal(arena.t, torch.tensor([0.0, 2.0, 0.0, 2.0, 0.0, 2.0]))


def test_generated_chases_and_calibrated_damage():
    arena = Arena([[0, 1], [4, 2]], roles=torch.tensor([1, 2]))
    assert torch.equal(
        chased(arena.P, arena.M[..., 1]), torch.tensor([[True, False], [False, True]])
    )
    arena.P[:] = torch.tensor([[0.0, 0.0, 800.0], [0.0, 80.0, 800.0]])
    arena.M[:] = torch.eye(3)
    arena.reset_history(torch.ones(2, dtype=torch.bool))
    noise = torch.zeros(2, 2, 2)
    noise[1] = 0.5
    hits = damage(arena, torch.full((2, 2), 80.0), noise, torch.ones(2, 2, dtype=torch.bool))
    torch.testing.assert_close(hits, torch.tensor([[713.5, 0.0], [62.0 * 1.95 / 2, 0.0]]))


def test_ppo_fixed_rivals_and_exact_continuation():
    torch.manual_seed(2)
    rival = Pilot()
    trainer = Trainer(
        Settings(batch=12, steps=4, seconds=0.6, rotate_every=1), rivals={"pyro": rival}
    )
    initial = deepcopy(trainer.net.pi.state_dict())
    first = trainer.update()
    assert math.isfinite(first["loss"]) and first["decisions"] > 0
    assert any(not torch.equal(v, initial[k]) for k, v in trainer.net.pi.state_dict().items())
    with NamedTemporaryFile(delete=False) as file:
        checkpoint = Path(file.name)
    try:
        trainer.save(checkpoint)
        expected = [trainer.update(), trainer.update()]
        resumed = Trainer.resume(checkpoint)
        assert resumed.it == 1
        assert [resumed.update(), resumed.update()] == expected
    finally:
        checkpoint.unlink(missing_ok=True)
    for a, b in [
        (trainer.net, resumed.net),
        (trainer.past, resumed.past),
        (trainer.opt, resumed.opt),
        (rival, resumed.rivals["pyro"]),
    ]:
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(trainer.e.hist, resumed.e.hist, rtol=0, atol=0)
    assert torch.equal(trainer.scripts.history, resumed.scripts.history)


def test_paired_exam_reuses_draws_and_preserves_rng():
    torch.manual_seed(31)
    pilot = Pilot()
    before = torch.get_rng_state()
    kwargs = dict(per_rival=2, seconds=1.6, start="chased", seed=21)
    result = paired_exam(pilot, pilot, **kwargs)
    assert torch.equal(before, torch.get_rng_state())
    assert result["old"] == result["new"] and len(result["old"]) == 12
    assert set(result["old"]) != {"T"}
    assert result["all"]["W"]["interval"] == (0.0, 0.0)
    assert paired_exam(pilot, pilot, **kwargs) == result
    assert len(round_robin(dict.fromkeys(PLANES, pilot), per_pair=1, seconds=0.1)) == 36
