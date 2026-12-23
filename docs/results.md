# Measurement guide

All headline measurements below come from saved reports. The release checks model inference and replay reproduction on CPU; it does not rerun full training or the 200-game planner suite.

## Flight dynamics

`reports/plant_results.json` reproduces the final model specification. The 18 inputs encode body velocity, speed, previous angular rate, world up in body coordinates, altitude, four controls, gear, health, and frame duration. The network is 18 → 256 → 256 → 256 → 6 with SiLU activations. It predicts body acceleration and the next body angular rate. Inference is float32; position, velocity and attitude integration use float64.

The export records 560,202 training frames from a file-wise 80/20 split of 196 lab files; 39 files were held out. Real-fight tests use 6,470 one-second windows with recorded 10 Hz controls held over six 1/60 s substeps. Lab tests use 3,986 windows with the exact recorded frame durations and controls. Position and nose-error summaries are **medians**, not means or RMSE. The nose p90 is reported separately. The full-window sample count is not an independent-flight count.

| Cohort | Plant | Position median (m) | Nose median (degrees) | Nose p90 (degrees) |
|---|---|---:|---:|---:|
| Real fights | Learned | 2.0495 | 6.5447 | 17.9492 |
| Real fights | Hand-fitted | 5.3790 | 10.5942 | 15.4155 |
| Held-out lab | Learned | 1.0678 | 3.5262 | 10.7406 |
| Held-out lab | Hand-fitted | 2.5426 | 5.3234 | 12.6411 |

Earlier 0.1 s dynamics and frame-rate reports concern different models; their values must not replace these final-export results. The bundled replay check contains a sample of 300 windows, so its sample mean need not equal any full-cohort median.

Turn-rate p90 measures the change of velocity direction per physics interval, weighted by aircraft time. `reports/turn_rates.json` transcribes a recorded review table comparing 14 fresh game fights with simulator sanity runs. Its game values are rounded and have not been recomputed in this release. At 80–100 m/s the learned simulator has only **2.933 aircraft-seconds** of exposure; the discrepancy there should not be hidden by the strong 40–80 m/s agreement. These are different trajectories and control distributions, not paired model replay errors.

## Opponent trajectories

The predictor estimates residual displacement over a constant-turn baseline at 1 s and 2 s, in the current body frame. Features use current and past records; future positions appear only in supervised targets. Five-fold cross-validation assigns whole fights to folds. There is also an internal random-row early-stopping split inside each training fold; that split is not the outer generalisation test.

| Report | Fights / samples | Controls | Constant-turn median at 2 s | MLP median at 2 s |
|---|---|---|---:|---:|
| Step 1 | 90 / 12,705 | Included | 33.9212 m | 11.7404 m |
| Step 1 ablation | 90 / 12,705 | Removed | 33.9212 m | See exact JSON, about 13.9 m |
| Export check | 91 / 12,129 | Included | 30.1638 m | 10.7597 m |
| Export check | 91 / 12,129 | Removed | 30.1638 m | 12.8589 m |

The earlier 87-fight description does not match either saved report. The exports use causal history sampling shared with inference; their sampling grid differs from step 1. The final exported models are fitted on all available fights after the grouped check. Their accuracy cannot be estimated by scoring those same training records again. The sample notebook only exercises inference.

## Planning, learning, and claim gates

Experiment 012's accepted teacher cohort is 100 frozen starting states, each with both mirror roles. All 200 outcomes are cannon wins. Wilson 95% win-rate limits are 98.1155%–100%. A bootstrap over complete mirrored starts gives a degenerate [+1,+1] interval for net in this all-win sample; that is not population certainty.

The initial unclamped cohort also won 200/200, but **37.7929%** of aircraft time lay outside the full feature envelope, exceeding 25%. The amended cohort clamps only the altitude *input* to 190.2183–1605.3551 m, keeps physical positions and ground contact unchanged, and excludes altitude from the exposure gate. It passes with **12.3936%** outside the remaining 17-feature envelope. Physical altitude exposure remains **28.1584%**, descriptively. Do not pool the cohorts or call the amendment evidence that extrapolation was solved.

Experiment 010 used the hand-fitted plant and four completed DAgger rounds. Its final checkpoint was fixed before the 200-game test: 30/34/136 W/D/L against the scripted v2 opponent, net −0.530 with paired 95% interval [−0.620, −0.435]. The safety ablation recorded 51 own crashes without safety and zero with it, while 75 mutual collisions remained with safety. BC plus safety had net −0.470; these results do not establish a DAgger improvement.

The fitting figure uses saved epoch losses over the changing aggregate on the left and the **same inherited BC held-out group** on the right. Training loss includes control MSE and gear BCE; held-out direction error has units of degrees. They are different quantities, shown on separate axes. The modulo-10 episode split aligns with an opponent slot, limiting representativeness.

Experiment 011 stopped after 475 updates / 7,782,400 steps when opponent-crash wins exceeded 50% in two consecutive validations after update 200. Selection chose update 475 with validation net +0.190, compared with a −0.590 baseline. The curve file stores validations in nonchronological order; plotting sorts their explicit update values. No final held-out combat result was acquired after the stop.

## Provenance

`reports/provenance.json` records hashes of the source reports and the curated copies. `src/evo/assets/manifest.json` records asset hashes and numerical-export notes. Paths and personal identifiers are omitted. This is a curated public record, not an untouched copy of the private workspace. Curated JSON files retain the original numerical values; PPO records remove execution metadata and internal locations. The source snapshot's experiment 012 training was still in progress. Its eventual outcome is deliberately unclaimed here.
