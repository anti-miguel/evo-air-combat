# Measurement guide

## Two-second forecast

**Correction.** I withdrew the original comparison with constant turn and its controls-removed row. The old summaries lacked matched forecasts and targets that would let me verify those results for a human pilot. Replaying a pilot's recorded future commands answers a different question.

### What the model knew

At each start, the hand-fitted flight model projected the aircraft forward with the current controls held constant. A gated recurrent unit (GRU) learned to correct that projection in the aircraft's own frame. It used about 1.2 seconds of recent motion, pilot controls and the opponent's relative position and motion. No forecast used future controls. The flight-model baselines used less history, and the kinematic baselines had no controls. The gain includes those differences in information.

### How the test was run

The study grouped whole fights into five folds for model selection on earlier recordings. It refitted the chosen model on the development data and froze the checkpoint, settings and scoring code before the final run. All methods used the same **2,102 overlapping starts from 31 held-out fights**. One human pilot faced one fixed opponent. The recordings had already informed a simulator calibration decision and an earlier audit. This was a retrospective test.

For each start, the score is the straight-line distance from the forecast to the recorded position interpolated at exactly two seconds. The table pools starts, so longer fights carry more weight. Starts needed three more seconds of usable flight for the study's longest horizon. This excludes endings and gaps. Most starts were in sustained turns.

| Forecast | Median 3D error (m) | 90th percentile (m) |
|---|---:|---:|
| Hand-fitted model + GRU | **9.58** | 23.44 |
| Hand-fitted model, current controls held | **22.83** | 50.36 |
| Learned flight model, controls decay | 23.04 | 61.62 |
| Learned flight model, current controls held | 23.56 | 63.48 |
| Hand-fitted model, controls decay | 26.57 | 46.86 |
| Constant turn, tuned window | 26.82 | 52.98 |
| Smoothed turn | 28.26 | 56.01 |
| Constant acceleration | 87.67 | 107.51 |
| Constant velocity | 104.30 | 118.82 |

The best of eight baselines **on the test fights** was the hand-fitted model holding the current controls. The difference between pooled medians was 13.25 m in favour of the correction. The baseline selected **on development data** was the learned flight model holding the controls. Its test median was 23.56 m.

### How much the result varied

The study resampled 31 whole fights with replacement 10,000 times, using the same draws for all methods. The corrected model's median had a 95% interval of 9.04 to 10.25 m. Choosing the best baseline again in each draw gave a 95% interval of **10.74 to 13.85 m** for the reduction. Keeping the hand-fitted baseline fixed gave 12.70 to 14.10 m. These intervals describe variation among this pilot's fights. They do not cover other pilots, opponents or training runs.

Run `python -B scripts/check_forecast.py` from the repository root to recompute the [scores and intervals](../reports/forecast_2s.json) from [per-start errors](../reports/forecast_errors.npz). The JSON reports corrected minus baseline, so a negative difference favours the correction. The public files omit the original telemetry and GRU checkpoint. The two older trajectory models in the package use a different architecture and cannot reproduce this study.

## Flight dynamics

`reports/plant_results.json` reproduces the final model specification. The 18 inputs encode body velocity, speed, previous angular rate, world up in body coordinates, altitude, four controls, gear, health, and frame duration. The network is 18 → 256 → 256 → 256 → 6 with SiLU activations. It predicts body acceleration and the next body angular rate. Inference is float32; position, velocity and attitude integration use float64.

The export's `training_frames` field counts 560,202 development transitions. Of these, 532,192 contributed to weight updates and 28,010 to validation. The outer split reserved 39 of 196 lab files. The [data notes](data.md) explain the overlap within development.

The historical fight replay used 6,470 roughly one-second windows with recorded 10 Hz controls held over six 1/60 s substeps. Lab tests used 3,986 windows with the exact recorded frame durations and controls. Position and nose-error summaries are **medians**, not means or RMSE. The nose p90 is reported separately. These are recorded results. The exact fight roster and individual errors were unavailable for a rerun.

| Cohort | Plant | Position median (m) | Nose median (degrees) | Nose p90 (degrees) |
|---|---|---:|---:|---:|
| Recorded fights | Learned | 2.0495 | 6.5447 | 17.9492 |
| Recorded fights | Hand-fitted | 5.3790 | 10.5942 | 15.4155 |
| Held-out lab | Learned | 1.0678 | 3.5262 | 10.7406 |
| Held-out lab | Hand-fitted | 2.5426 | 5.3234 | 12.6411 |

Earlier 0.1 s dynamics and frame-rate reports concern different models; their values must not replace these final-export results. The bundled replay check contains a sample of 300 windows, so its sample mean need not equal any full-cohort median.

Turn-rate p90 measures the change of velocity direction per physics interval, weighted by aircraft time. `reports/turn_rates.json` transcribes a recorded review table comparing 14 fresh game fights with simulator sanity runs. Its game values are rounded and have not been recomputed in this release. At 80–100 m/s the learned simulator has only **2.933 aircraft-seconds** of exposure; the discrepancy there should not be hidden by the strong 40–80 m/s agreement. These are different trajectories and control distributions, not paired model replay errors.

## Planning, learning, and claim gates

Experiment 012's planner knew the full simulator state and the scripted opponent's policy. It won by cannon fire in both mirror roles on 100 of 100 frozen starts. The 95% Wilson interval for winning both roles on a start was 96.3% to 100%. The [summary](../reports/planner_012.json) also gives a game-level interval that treats all 200 games separately. The [six replay clips](fight-viewer/index.html) are selected wins from earlier experiments with different rules.

The initial unclamped cohort also won 200/200, but **37.7929%** of aircraft time lay outside the full feature envelope, exceeding 25%. The amended cohort clamps only the altitude *input* to 190.2183–1605.3551 m, keeps physical positions and ground contact unchanged, and excludes altitude from the exposure gate. It passes with **12.3936%** outside the remaining 17-feature envelope. Physical altitude exposure remains **28.1584%**, descriptively. Do not pool the cohorts or call the amendment evidence that extrapolation was solved.

Experiment 010 used the hand-fitted plant and four completed DAgger rounds. Its final checkpoint was fixed before the 200-game test: 30/34/136 W/D/L against the scripted v2 opponent, net −0.530 with paired 95% interval [−0.620, −0.435]. The safety ablation recorded 51 own crashes without safety and zero with it, while 75 mutual collisions remained with safety. BC plus safety had net −0.470; these results do not establish a DAgger improvement.

The fitting figure uses saved epoch losses over the changing aggregate on the left and the **same inherited BC held-out group** on the right. Training loss includes control MSE and gear BCE; held-out direction error has units of degrees. They are different quantities, shown on separate axes. The modulo-10 episode split aligns with an opponent slot, limiting representativeness.

Experiment 011 stopped after 475 updates / 7,782,400 steps when opponent-crash wins exceeded 50% in two consecutive validations after update 200. Selection chose update 475 with validation net +0.190, compared with a −0.590 baseline. The curve file stores validations in nonchronological order; plotting sorts their explicit update values. No final held-out combat result was acquired after the stop.

## Provenance

[Report hashes](../reports/provenance.json) identify the source summaries and public extracts. The [asset manifest](../src/evo/assets/manifest.json) covers the packaged models and sample data. The historical simulator results come from saved records. See [release checks](verification.md) for what can be repeated locally.
