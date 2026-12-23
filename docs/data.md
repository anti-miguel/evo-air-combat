# Data and model notes

Telemetry was recorded from the game through an in-game instrumentation script (not included).

## Full corpus, described but not redistributed

The flight-model export records 196 lab files, 39 held-out files, and 560,202 training frames. Consecutive usable frame pairs span 5–30 ms. Inputs include position, velocity, forward/up axes, control commands, gear, health and timestamps. File-level holdout avoids interleaving adjacent frames from the same flight across the outer train/test split. The fitting function also uses an internal 5% random-row validation subset for checkpoint selection. It is not a second independent flight-level test.

The later envelope inventory covers 697,184 usable feature rows across all 196 files, including held-out files. It defines 1st–99th percentile diagnostics; it is not the training-frame count and should not be described as a strict training-only envelope. The predictor has separate 90-fight and 91-fight reports. Raw telemetry, full trajectories, label aggregates and large checkpoints remain outside this release.

## Included sample

| Asset | Content | Purpose |
|---|---|---|
| `replay_check.npz` | 300 numerical starting states, controls, frame durations, expected model endpoints and recorded endpoints | Numerical reproduction and CPU demo |
| `starts.json` | Two recorded simulator starting states after the merge | Fast CPU examples without regenerating an approach |
| `student_010.pt` and `student_010_vector.json` | Fixed final experiment-010 pilot and stored test vector | Reproduce the unsuccessful imitation pilot |
| `plant.pt` | Frozen weights, normalisation, feature order and stored test vector | Flight-model inference |
| `predictor_stick.pt` | Residual predictor with recorded control features | Privileged feature variant |
| `predictor_no_stick.pt` | Predictor with control features zeroed | Default observable feature variant |

All files are under `src/evo/assets` and included in the installed package. The sample has numerical arrays and no player identity fields. No game assets are included. The experiment-010 pilot export is included as a negative-result artifact (15% wins in its main matchup); `evo.learning.student.load_student()` loads it on CPU. The weights and numerical telemetry sample were supplied as owner-controlled project artifacts for this public release; no third-party dataset is bundled.

The replay archive has arrays `p0`, `v0`, `M0`, `w0`, `gear`, `health`, `sticks`, `dts`, `steps`, `expected_p`, `expected_nose`, `expected_M`, `truth_p`, and `truth_nose`. A row contains at most 130 control intervals. Only the first `steps[row]` intervals are valid. Units are metres, metres per second, seconds and radians per second. It is a discontinuous set of windows, not a continuous recording or a representative accuracy benchmark.

`M` contains body axes as rows: forward, right, up, with right = forward × up. This reflected basis differs from the right-handed quaternion basis forward, left, up. The integrator explicitly maps the signs. World z is up; controls are yaw, pitch, roll, throttle. Quaternion fields use scalar-first order.

## Known defects and model bounds

Some lab recordings contain pitch commands below −1 due to a recording-script defect. The learned model's original replay contract retains these values; clipping them caused the first port gate to fail on 11/300 cases. The public replay test preserves the raw controls. New data collection should bound commands and record the applied command separately.

All training health inputs are 1000. New simulator use therefore fixes the model input to that value while damage, scoring and terminal rules still use actual health. `fixed_health=False` exists only to reproduce historical open-loop checks. The optional altitude-input clamp affects features only and does not move the physical aircraft. The simulator defaults to the historical hand-fitted plant; choose `plant="learned_lazer"` explicitly for the new model.

Weights were repacked so normalisation and test-vector arrays are tensors and can load with `weights_only=True`. Model parameter tensors are unchanged. The manifest contains both original and public artifact hashes. A hash change from repacking is not a new trained model.

## Working with your own data

Supply paths explicitly to the fitting commands in `experiments/README.md`. The lab reader expects the original numerical CSV column schema and splits on time discontinuities; it does not attempt to repair unknown schemas. The predictor reader accepts fight rows with opponent and own-aircraft state, validity flags and recorded controls. Its functions expose the schema in `models/predictor.py`. Neither command searches personal folders or imports game-side tooling.
