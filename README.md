# PIG — learning an air-combat pilot

PIG (Programmed Intelligence) is a personal machine-learning research project for air combat in GTA V. The question is whether a pilot can learn useful combat behaviour from a planner when the flight dynamics, observations, and scoring rules are imperfect.

The strongest result so far is the flight model. A neural dynamics model trained on **560,202 recorded frames** predicts real flight more accurately than the original hand-fitted plant. The planner can exploit that model to win a fixed simulator matchup. Learning to reproduce the planner remains an open problem: imitation falls short, and PPO repeatedly discovers ways to exploit the task.

This repository contains the offline simulator, planning and learning code, small model exports (including the final imitation pilot), a replay sample, and the record of experiments 001–023 (code and reports for 001–012; written records for 013–023). It runs independently of the game.

## Results

| Question | Measured result | Scope |
|---|---|---|
| Does learned dynamics improve replay accuracy? | **2.05 m vs 5.38 m** median position error; **6.54° vs 10.59°** median nose error | 1 s open-loop replay, 6,470 real-fight windows |
| Does it generalise to held-out lab flights? | **1.07 m vs 2.54 m** median position error | 3,986 windows from 39 held-out files |
| Does it reproduce combat turn rates? | p90 **66.4 vs 67.0°/s** at 40–60 m/s; **64.8 vs 64.7°/s** at 60–80 m/s | Learned simulator vs recorded review of 14 game fights |
| Can the opponent predictor beat constant turn? | **11.74 m vs 33.92 m** median error at 2 s | Five folds grouped by fight, 90 fights; recorded controls included |
| What if opponent controls are unavailable? | **13.9 m** median error at 2 s | Same step-1 cohort, controls removed |
| Can the privileged planner win? | **200/200 cannon wins**, Wilson 95% interval **[98.12%, 100%]** | Learned plant, 100 starts and both mirrors, fixed scripted opponent |
| Does the imitation pilot match the teacher? | **30 wins / 34 draws / 136 losses**; net **−0.530** | Experiment 010, hand-fitted plant, student safety enabled |

![Median one-second replay errors, learned versus hand-fitted dynamics](docs/figures/plant_errors.png)

The learned model also has a worse real-fight nose-error tail: p90 **17.95° vs 15.42°**. Better median accuracy does not mean every trajectory improves. [Methods and result provenance](docs/results.md) define the cohorts and distinguish historical measurements from checks rerun in this release.

![Turn-rate comparison across speed bands, including the sparsely sampled high-speed band](docs/figures/turn_rates.png)

![Predictor error at one and two seconds, with and without recorded controls](docs/figures/predictor_horizon.png)

The predictor's initial report contains **90 fights**, rather than the earlier 87-fight description. A later 91-fight export reports **10.76 m vs 30.16 m** at 2 s with controls, and **12.86 m** without them. These are separate cohorts. The table above retains the initial report's numbers; the included predictor weights belong to the later export.

## Architecture

```mermaid
flowchart LR
    T[Recorded telemetry] --> F[Learned flight dynamics]
    T --> R[Residual trajectory predictor]
    F --> S[Vectorised headless simulator]
    H[Hand-fitted dynamics] --> S
    S --> C[CEM planner / O-MPC]
    C --> D[BC and DAgger labels]
    D --> P[Observable pilot: 60 inputs]
    P --> G[Student safety layer]
    G --> S
    P --> U[PPO experiments]
    S --> V[Privileged critic: 95 inputs]
    V --> U
    U --> M[Win-mechanism and exposure gates]
```

The simulator batches aircraft, weapons, controller memory, and termination rules in PyTorch. Physics runs at 60 Hz, the environment at 10 Hz, and the student at 5 Hz. CEM searches cloned states with 64 candidates, four iterations and eight elites. **The planner knows the opponent policy and full simulator state.** Its wins measure planning headroom in this simulator; they are not learned-pilot performance.

The student predicts tactical direction, pull, throttle, and a binary gear command. Its safety layer handles ground avoidance and close re-merges. DAgger labels states visited by a mixture of teacher and student actions. PPO uses a squashed Gaussian for continuous actions, a Bernoulli gear action, a privileged critic, and an imitation anchor. The trajectory predictor is a separate offline component; the published combat results do not establish a benefit from integrating it into the pilot.

## Run on CPU

Use Python 3.11 or newer in a virtual environment. Install a CPU build of PyTorch first:

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,plots,notebook]"
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m pig.demo --planner
```

The demo checks all **300 stored replay endpoints**, then runs one small CEM decision. Its shortened search is an API example, not a reproduction of the 200-game result. Tests default to CPU; CUDA tests require both a CUDA build and explicit `--run-gpu`.

Open [the CPU demo notebook](notebooks/cpu_demo.ipynb), or execute it without a notebook server:

```sh
python scripts/run_notebook.py
python scripts/plot_results.py
```

The notebook checks stored dynamics, compares predicted and recorded endpoints, and runs both predictor variants. It uses only bundled samples and finishes without training a combat policy. See [experiment commands](experiments/README.md) for fitting plant and predictor models to an explicitly supplied dataset.

## Research record

[Project history](docs/HISTORY.md) traces the first behaviour-cloning prototype, the move to simulator experiments, and the evidence behind the current research.

PPO initially achieved **0.03%** success on a pursuit suite solved **94.3%** of the time by pure pursuit. Later runs exposed ceiling traps, ground traps and timeout stalling. A high score was repeatedly a reason to inspect the win mechanism.

[EXPERIMENTS.md](EXPERIMENTS.md) records experiments 001–023, including failed gates, excluded cohorts, the teacher–student gap, the learned-plant DAgger run that was unfinished at the first release, and the failed calibration of the simulator against human duels (023). In experiment 011, training stopped after two consecutive validations exceeded the opponent-crash-win limit. Its selected validation score is not a final test result.

![DAgger fitting loss and fixed-cohort held-out agreement across four rounds](docs/figures/imitation_curves.png)

![PPO validation score and the opponent-crash mechanism that triggered stopping](docs/figures/ppo_mechanisms.png)

## Repository

```text
src/pig/sim/        Flight, weapons, scripted opponents, safety and batched duels
src/pig/planning/   Sampling-based privileged planner
src/pig/learning/   BC/DAgger, PPO, plant and predictor fitting
src/pig/models/     Dynamics and opponent-trajectory inference
src/pig/assets/     Small model exports, 300 replay cases, two starts
tests/             CPU regression and numerical contract checks
experiments/       Commands for offline fitting
reports/           Curated numeric results and provenance
docs/              Methods, data notes and regenerated figures
notebooks/         Executed CPU demonstration
```

## Data and limitations

Data collection used **telemetry recorded from the game through an in-game instrumentation script (not included)**. Only numerical replay cases and two starting states are redistributed. The full telemetry corpus and large training artifacts are excluded. [Data and model notes](docs/data.md) describe the sample, frame conventions, splits, and known recording defects.

The simulator has a flat ground plane and approximate weapons. Training data covers one aircraft and a restricted envelope. Model health is fixed at its training value for new runs; an optional altitude-input clamp limits extrapolation without moving the physical aircraft. Neither correction establishes realism outside the measured envelope. Overlapping replay windows are correlated. A small scripted-opponent suite does not establish robustness against human pilots or unseen opponents, and no learned-policy transfer to the game is demonstrated.

The full historical training corpus, early opponent assets, and original execution infrastructure are absent. The release reproduces local numerical contracts and plots from reported measurements; it does not regenerate every historical experiment from scratch.

## How it was built

The owner defined the goals, collected the in-game data, and reviewed the results. Development used AI coding agents: **Claude for research design and review, Codex for implementation**. This repository preserves those contributions alongside the negative results and the limits of the evidence.
