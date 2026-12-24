# Release checks

## Set up a fresh environment

Use Python 3.11 or newer in a virtual environment. If you already have the dependencies, follow the [CPU instructions](../README.md#run-on-cpu) directly. Otherwise, from the repository root, install CPU PyTorch and the project with its optional development tools.

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,plots,notebook]"
```

The following commands use the same environment. You can also use the source path in the README with the dependencies already installed. The notebook runs in the current Python process and updates its saved output. The plotting script writes to `docs/figures/`.

```sh
python -B scripts/check_forecast.py
python -B -m pytest -q -p no:cacheprovider
python -B -m evo.demo --planner
python -B scripts/run_notebook.py
python -B scripts/plot_results.py
python -B -m ruff check .
python -B -m ruff format --check .
```

## What you can check locally

- **Forecast.** The [score check](../scripts/check_forecast.py) reads anonymous distances for nine methods. It recomputes the median, mean and 90th percentile across 2,102 starts and checks the paired 95% intervals by resampling 31 whole fights. The GRU scored 9.58 m against 22.83 m for the hand-fitted model holding current controls. See the [method](results.md#two-second-forecast) for why the inputs matter.
- **Flight replay.** For 300 lab windows, the CPU implementation must agree with the reference endpoints within 0.01 m and 0.01 degrees. These tolerances measure agreement between implementations. The sample mean error against recorded positions is a different quantity.
- **Planner.** The demo takes one step with a shortened search. The tests also check the student export, flight dynamics, weapons, observation history, training updates, stopping criteria and file hashes. The CUDA test skips by default.
- **Figures.** The [forecast](figures/forecast_2s.png) uses saved two-second results. The [flight replay](figures/plant_errors.png), [turn rates](figures/turn_rates.png), [imitation curves](figures/imitation_curves.png) and [PPO validations](figures/ppo_mechanisms.png) use historical records.

## What remains unverified

The public files do not provide the raw human recordings or the GRU checkpoint for new forecasts. The older constant-turn residual models only support separate [fitting examples](../experiments/README.md). The release checks do not repeat the historical training runs, full flight benchmarks or combat tournaments. The [replay viewer](fight-viewer/index.html) plays selected examples from the earlier planner experiments.
