# Release checks

Checked locally on Windows with Python 3.13.2, CPU PyTorch 2.12.1, NumPy 2.2.4, Gymnasium 1.4.0, pytest 9.0.2, Ruff 0.17.1 and Matplotlib 3.10.9.

| Check | Result |
|---|---|
| `python -m pytest -q` | **70 passed, 1 skipped in 28.10 s** |
| GPU use | None; CUDA check skipped unless explicitly requested |
| `python -m ruff check .` | Passed |
| `python -m ruff format --check .` | Passed |
| CPU notebook | All four code cells executed successfully |
| Figure generation | Five figures regenerated and visually inspected |
| Dynamics replay | 300/300 endpoints pass 0.01 m / 0.01° limits |
| Maximum replay-port position discrepancy | 9.1127e−13 m |
| Maximum replay-port nose discrepancy | 2.0097e−13 degrees |
| Stored plant vector | Passes 1e−5 absolute tolerance |
| Final imitation-pilot vector | Exact CPU agreement |
| Three repacked model exports | Parameter and normalisation values unchanged |
| Final imitation-pilot weights | Byte-identical to supplied export |
| Offline fitting commands | Both complete one CPU epoch on temporary synthetic CSV fixtures |
| Build | Wheel and source archive built successfully |
| Installed wheel | Replay and small planner demo pass outside the repository |
| Package data | Model exports, replay sample and integrity manifest present in wheel |
| Publication scan | No excluded-term, personal-identifier, email or drive-path matches |
| Binary metadata | Checkpoint string fields and replay-archive names also checked |
| Documentation links | All local Markdown targets exist |
| Git object integrity | No missing or corrupt objects |

The tests cover flight responses, weapons, gear, cloned-state identity, past-only observations, feature-frame conversion, raw controls, fixed-health and altitude-input contracts, grouped predictor splits, DAgger collection/fitting, mixed-action PPO gradients, timeout bootstrapping, reward accounting, mechanism gates, artifact hashes and the small CEM API path.

Only the destination repository was executed or modified. Source files were read and copied; the running source training job was not controlled or used for verification. No GPU workload was launched.

## What remains source-reported

The complete historical training runs, full replay cohorts, 200-game planner cohorts, and final combat tables were not rerun. The turn-rate game reference is a rounded recorded review of 14 fights; this release does not recompute it from raw telemetry. The predictor's source reports contain 90 and 91 fights, correcting the earlier 87-fight description. The learned-plant DAgger job was unfinished at the snapshot, so no eventual result is claimed.

The GitHub Actions configuration includes CPU jobs for Python 3.11 and 3.13 on Linux. Those remote jobs have not run locally; the observed checks above use Python 3.13 on Windows. The public data sample is sufficient for numerical contracts and demonstration, not for refitting the reported models or reproducing every historical experiment.
