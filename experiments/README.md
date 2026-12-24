# Offline fitting commands

Install the package first. All commands default to CPU and require explicit input and output locations. The full telemetry corpus is not included. None of these short examples regenerates a historical combat result.

```sh
python experiments/train_plant.py --data-dir data/lab --output outputs/plant.pt --epochs 1
python experiments/train_predictor.py --data-dir data/fights --output outputs/predictor.pt --epochs 1
```

The plant command sorts input CSV files, shuffles with seed 0 and withholds whole files before fitting. It saves the original feature order and architecture. The internal fitting function uses an additional random-row validation subset. Increase epochs explicitly for a substantive run; the default of one is a CPU smoke run. The reported historical flight-model accuracy requires the original corpus and protocol.

The predictor command fits the earlier residual model over a constant-turn estimate. The [two-second GRU study](../docs/results.md#two-second-forecast) used a different model and dataset. This command builds causal inputs and residual targets with the inference feature code. It runs whole-fight outer cross-validation before fitting the final model on all samples, and writes the fold metrics separately. The default removes recorded opponent controls. `--use-controls` selects the privileged variant. The original export used 300 maximum epochs with early stopping; the command defaults to one for a bounded CPU check.

For imitation learning, `evo.learning.imitation.gather` labels states visited by the supplied teacher/student mixture at 5 Hz. Supply a `GtaDuelEnv` with explicit student safety, and construct `GtaOracle` from a clone with that safety disabled. `fit` aggregates chunks, retains the optimizer, and withholds whole episode seeds ending in 9. It exposes the original MSE-plus-gear-BCE loss. Label collection has an explicit decision cap and reports whether the episode chunk completed. A capped chunk is not a completed historical round. The regression test runs two decisions and one CPU fitting epoch.

PPO's mixed-action density, reward accounting, privileged critic, GAE with timeout bootstrapping, imitation anchor and clipped loss are in `evo.learning.ppo`. The CPU test runs a differentiable update. `evo.learning.gates` implements the recorded mechanism/exposure thresholds and consecutive crash-win stop condition. These are research components, not a replacement for the absent historical scheduling and recovery infrastructure.

The default full CEM search is expensive even for a single CPU game. `python -m evo.demo --planner` uses two search decisions and one iteration for an API demonstration. The historical results used the unmodified full search and explicit cohort protocols.
