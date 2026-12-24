# EVO - learning an air-combat pilot

I built an offline simulator of jet flight in GTA V to see whether a pilot could learn to fight by copying a planner. The planner knew the opponent's rules. The student had to work from what it could observe. That gap turned out to be hard to close.

[Flight replays](docs/fight-viewer/index.html) show six selected wins by the planner. To watch locally, double-click `docs/fight-viewer/index.html` in the downloaded repository. The clips can't tell us the learned pilot's win rate.

## Where will the aircraft be in two seconds?

A recurrent network (GRU) forecast a human pilot's position with a median 3D error of **9.58 m**, compared with **22.83 m** for the best of eight baselines. The test covered 2,102 overlapping starts in **31 held-out fights** by **one pilot** against one fixed opponent.

The strongest baseline on these fights used a hand-fitted flight model and held the pilot's current controls constant. The GRU corrected that model using recent telemetry from both aircraft and the pilot's past and current controls. **No method saw future controls.** The network had more information than the baseline, so the comparison measures the combined effect of the inputs and the model.

![Median error across 2,102 overlapping starts, with 95% intervals from whole fights](docs/figures/forecast_2s.png)

The protocol and model were fixed before scoring these fights. The recordings had already been used for simulator checks and an audit. This retrospective test says little about another pilot. [See the method, all eight baselines and uncertainty](docs/results.md#two-second-forecast).

**Correction.** I withdrew the earlier two-second comparison, including the result without pilot controls. I couldn't verify either result from matched forecasts and recorded positions. The figures above come from a separate study.

## Run on CPU

From the repository root, use Python 3.11 or newer with NumPy, PyTorch, Gymnasium and pytest. [The project file](pyproject.toml) lists the versions. With those dependencies installed, you can run directly from the source tree.

In PowerShell, set the source directory for this session.

```powershell
$env:PYTHONPATH = "$PWD/src"
```

On macOS or Linux, use `export PYTHONPATH="$PWD/src"`. Then run these commands in the same terminal.

```sh
python -B scripts/check_forecast.py
python -B -m pytest -q -p no:cacheprovider
python -B -m evo.demo --planner
```

The first command recomputes the forecast scores and intervals from saved errors. The demo checks 300 lab replay endpoints against a frozen reference and takes one short planning step. Look for `"replays": 300` and `"finite": true`. The [CPU notebook](notebooks/cpu_demo.ipynb) walks through the checks. [Release checks](docs/verification.md) include setup from an empty environment and commands to redraw the figures.

## What happened when the pilot flew?

- **Imitation.** With its safety layer on, the student recorded 30 wins, 34 draws and 136 losses against a scripted opponent. The [experiment log](EXPERIMENTS.md#010--four-dagger-rounds-plus-safety) gives the comparison with behaviour cloning.
- **Reinforcement learning.** The validation score rose, but at the last check all 27 wins came from the opponent crashing. [Training stopped automatically](EXPERIMENTS.md#011--ppo-fine-tuning-and-win-mechanisms).
- **Limits.** The simulator failed a [separate check against human duels](docs/experiment-023.md). A better position forecast has yet to show that the student fights better.

The repository includes the [simulator](src/evo/sim), [planner](src/evo/planning), [learning code](src/evo/learning) and [experiment history](docs/HISTORY.md). The [public data](docs/data.md) support numerical checks. The full recordings and the forecast GRU weights are unavailable here.

## How it was built

I defined the goals, collected the in-game data and reviewed the results. I used two AI coding agents. **Claude** helped with research design and review, and **Codex** helped with implementation. The [experiment record](EXPERIMENTS.md) includes the failed tests and the decisions they changed.
