# Data and model notes

## Forecast scores

[forecast_errors.npz](../reports/forecast_errors.npz) contains an anonymous fight index (`fight`) and nine arrays of distances in metres. The same row identifies the same start across methods. `challenger` is the hand-fitted model with a GRU correction. `hand_hold` and `learned_hold` keep the current controls fixed. The other keys identify decaying controls, constant velocity, constant acceleration and two turn estimates. [forecast_2s.json](../reports/forecast_2s.json) gives the pooled summaries and whole-fight bootstrap results.

These files let you recompute the [two-second comparison](results.md#two-second-forecast) without distributing full human trajectories. They contain no GRU weights or raw controls. The [interactive replays](fight-viewer/index.html) show six separate simulated fights from experiments 007 and 008-D.

## Flight-model data

The experiment 012 lab corpus had 196 files. The outer split reserved 39 files for testing. The export calls its development count `training_frames`, but each of the 560,202 samples is a transition between usable frames, 5 to 30 ms apart. Weight updates used 532,192 transitions and validation used 28,010.

The trainer computed normalisation on the development pool before splitting off random rows. Neighbouring rows can share a telemetry frame, which weakens this validation check. The outer split separates files. It does not guarantee independent recording sessions.

The later simulator input limits used 697,184 transitions across all 196 files, including the held-out files. The full telemetry corpus, training labels and large checkpoints are outside this release.

## Packaged simulator sample

| Asset | Content | Purpose |
|---|---|---|
| `replay_check.npz` | 300 numerical starting states, controls, frame durations, expected model endpoints and recorded endpoints | Numerical reproduction and CPU demo |
| `starts.json` | Two recorded simulator starting states after the merge | Fast CPU examples without regenerating an approach |
| `student_010.pt` and `student_010_vector.json` | Fixed final experiment-010 pilot and stored test vector | Reproduce the unsuccessful imitation pilot |
| `plant.pt` | Frozen weights, normalisation, feature order and stored test vector | Flight-model inference |
| `predictor_stick.pt` | Earlier constant-turn residual model with recorded controls | Legacy inference example |
| `predictor_no_stick.pt` | Earlier residual model with control features zeroed | Legacy inference example |
| `flight_ensemble.npz` | Weights and normalisation for four six-aircraft flight networks | Self-play flight dynamics |
| `guns.json` | Fitted gun and target parameters | Self-play damage and hit probability |

The assets in this table are under `src/evo/assets` and included in the installed package. The sample has numerical arrays and no player identity fields. No game assets are included. The experiment-010 pilot export is included as a negative-result artifact (15% wins in its main matchup); `evo.learning.student.load_student()` loads it on CPU. The weights and numerical telemetry sample were supplied as owner-controlled project artifacts for this public release; no third-party dataset is bundled.

The replay archive has arrays `p0`, `v0`, `M0`, `w0`, `gear`, `health`, `sticks`, `dts`, `steps`, `expected_p`, `expected_nose`, `expected_M`, `truth_p`, and `truth_nose`. A row contains at most 130 control intervals. Only the first `steps[row]` intervals are valid. Units are metres, metres per second, seconds and radians per second. It is a discontinuous set of windows, not a continuous recording or a representative accuracy benchmark.

`M` contains body axes as rows: forward, right, up, with right = forward × up. This reflected basis differs from the right-handed quaternion basis forward, left, up. The integrator explicitly maps the signs. World z is up; controls are yaw, pitch, roll, throttle. Quaternion fields use scalar-first order.

## Known defects and model bounds

Some lab recordings contain pitch commands below −1 due to a recording-script defect. The learned model's original replay contract retains these values; clipping them caused the first port gate to fail on 11/300 cases. The public replay test preserves the raw controls. New data collection should bound commands and record the applied command separately.

All training health inputs are 1000. New simulator use therefore fixes the model input to that value while damage, scoring and terminal rules still use actual health. `fixed_health=False` exists only to reproduce historical open-loop checks. The optional altitude-input clamp affects features only and does not move the physical aircraft. The simulator defaults to the historical hand-fitted plant; choose `plant="learned_lazer"` explicitly for the new model.

Weights were repacked so normalisation and test-vector arrays are tensors and can load with `weights_only=True`. Model parameter tensors are unchanged. The manifest contains both original and public artifact hashes. A hash change from repacking is not a new trained model.

## Working with your own data

Supply paths explicitly to the fitting commands in `experiments/README.md`. The lab reader expects the original numerical CSV column schema and splits on time discontinuities; it does not attempt to repair unknown schemas. The earlier predictor reader accepts fight rows with opponent and own-aircraft state, validity flags and recorded controls. Its functions expose the schema in `models/predictor.py`. Neither command trains the GRU used in the forecast study.
