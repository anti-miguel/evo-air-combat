# Experiment record: 001–012

The research question changed as evidence accumulated: first learn pursuit, then close a duel, then establish planning headroom, then imitate a privileged planner, and finally repair the dynamics model. Failed experiments are retained because they explain those changes.

This is an edited public reading of the original experiment log and selected reports. It retains the hypotheses, measured outcomes, exclusions and stopping decisions. It omits execution infrastructure and unavailable assets. Historical measurements are **source-reported**, not rerun by this release. Local numerical checks are listed separately in `docs/verification.md`.

[Project history](docs/HISTORY.md) connects this record to the earlier behaviour-cloning prototype and explains the changes in approach.

## 001 — Pursuit from scratch

**Hypothesis:** PPO with tactical actions and a low-level controller can outperform tuned pursuit on reversing and random targets.

**Protocol:** five seeds, 50 million valid agent steps each; 165,000 held-out test episodes across eight frozen suites. Compare with pure pursuit (B1) and tuned B3 on the same scenarios.

| Hard-suite success | Rate |
|---|---:|
| PPO | 0.03% |
| Tuned B3 | 89.1% |
| Pure pursuit | 94.3% |

The paired PPO-minus-B3 difference was −89.07 percentage points, 95% interval [−89.70, −88.48]. All ten reviewed failures timed out; nine never entered the range band. Six to sixty percent of their decisions reversed commanded direction by over 90°. These observations motivated pipeline and exploration diagnostics, rather than a larger training budget. No improvement claim passed.

## 002 — Diagnose before adding difficulty

**Question:** is the failure a frame mismatch, insufficient representation, broken reward, or unstable optimisation?

The diagnostics passed observation-only pursuit through the same training interface, fitted behaviour cloning, inspected saved policy actions, and audited shaping on successful baseline trajectories. The pipeline and reward were usable, and cloning could represent pursuit. An actor-only warm start then scored 99.5%, 0.7%, and 99.9% on the easy suite across three seeds: high variance, with a failed gate.

A cohort affected by checkpoint-loading RNG side effects was excluded before the accepted comparison. Specification fixes corrected an observation-width discrepancy and several inconsistent numerical acceptance criteria. The result narrowed the optimisation problem; it did not establish reliable PPO learning.

## 003 — A reactive-opponent difficulty ladder

**Hypothesis:** a controllable difficulty ladder can expose improvements hidden by an easy pursuit distribution.

Early ladder phases remained too easy. The desired 20–80% baseline-success band was empty, so the difficulty-discrimination gate failed. A later, separately declared five-seed training phase reached 91.32% deterministic success versus 86.70% for B1 on its fresh claim suite. The paired difference was +4.62 percentage points [0.93, 7.41], below the required +10 points. Own crashes also exceeded the baseline: mean 0.34% versus 0.05%.

**Conclusion:** no improvement under the declared joint performance and failure-rate criteria. Early opponent assets are outside this release; this entry preserves the result rather than claiming full reproducibility of that suite.

## 004 — Make exploration meaningful

**Hypothesis:** exploration around a useful actor, with a fitted critic and controlled policy updates, is more reliable than changing the action map alone.

The action-map-only arm failed. Behaviour-cloning warm start, initial standard deviation 0.2, critic pre-fit and a target-KL limit achieved at least 98.8% easy-suite success on every seed. On the hard suite the selected recipe reached 92.7%, between tuned B3 at 89.1% and pure pursuit at 94.3%.

**Conclusion:** the optimisation recipe repaired easy-suite reliability. It did not beat the strongest baseline on the hard distribution.

## 005 — Symmetric combat

**Hypothesis:** the repaired PPO recipe can learn a two-sided duel policy and survive an exploitability check.

Five stage-1 learners and two exploiters consumed 70,074,368 actual steps against 70 million requested. Across the declared study, 210,000 games in 133 pairings were audited. Stage 1 passed for **0/5** learners. All five lost to the pursuit duel baseline, with paired net intervals entirely below zero; two also exceeded the comparator failure rate.

Validation selected one learner for the separate exploitability check. Both trained exploiters obtained positive net against it, with intervals excluding zero. The conditional second training stage was skipped according to the protocol.

## 006 — Begin after a close, level merge

**Hypothesis:** a realistic starting geometry might make bilateral training learn useful combat instead of exploiting approach behaviour.

The accepted study used fresh runs after explicit exclusions and a reset-cache restart. Five learners and two exploiters each completed 10,010,624 steps. Excluded partial cohorts were not resumed or pooled. The complete study retained 545,000 games across its primary, validation, control and descriptive pairings.

All five learners failed the joint gate. Their nets versus the pursuit baseline were −0.0600, −0.0750, −0.0450, −0.0530 and −0.0815; all paired intervals excluded zero in the negative direction. Each passed the own-failure ceiling, showing that avoiding crashes alone was insufficient. One of two exploiters had a positive paired interval against the validation-selected learner.

## 007 — Is there planning headroom?

**Hypothesis:** a fixed CEM oracle can outperform the baselines, demonstrating an actionable strategy in the current simulator.

The primary matchup used 100 mirrored starts / 200 games. O-MPC scored 69 wins, 87 timeout draws and 44 losses, net +0.125 with paired 95% interval [+0.085, +0.170]. It had no own ground, out-of-bounds, or mutual-kill failures in this sample.

**Verdict: inconclusive.** The net was positive, but below the +0.20 headroom threshold; it also failed the declared no-headroom condition. The fixed search is not an optimal-strategy proof. No tuning or distillation followed this result.

## 008 — Fit the aircraft, add weapons, widen control

**Question:** how much of the combat gap comes from the simulator and control interface?

This stage fitted aircraft/gear dynamics, introduced weapons, compared tactical versus direct controls, and inspected flying quality. Several cohorts were superseded as the rules changed. Historical ceiling-trap wins remain failures of the task design; they are not evidence of flying skill. Cohorts were kept separate.

The final accepted continuation verified 1,900 games. Primary O-MPC versus pursuit net was +1.000 [1.000, 1.000], with 199 cannon wins and one opponent crash. Versus the first scripted game-style opponent it was +0.960 [0.935, 0.985], with 192 cannon wins and eight timeout draws. A direct-stick diagnostic produced 104 crash wins and 96 cannon wins, illustrating why score needs a mechanism breakdown.

Descriptive mirror flights still differed from recorded game flights in speed, range and airbrake use. One control-quality criterion failed historically; later acceptance used a separately measured steering criterion rather than relabelling that failure. Privileged opponent knowledge limits the planner-headroom conclusion.

## 009 — First observable pilot

**Hypothesis:** an observable 60-input MLP can imitate the exact-opponent teacher with supervised BC and DAgger.

The scripted opponent was revised and a health-400 terminal threshold introduced. Primary collision distance remained 15 m. The planner won 200/200, including 199 cannon wins and one crash win. The student completed only the BC stage within the acquisition budget; an incomplete correction round was excluded.

Against scripted v2, the fixed student scored **3/78/119 W/D/L**, net **−0.580 [−0.650, −0.505]**, identical to the BC-only control. No successful DAgger improvement can be inferred. The 10 m and 8 m collision-radius reruns were descriptive sensitivity checks, never pooled into the primary verdict. The episode-modulo holdout coincided with an opponent slot, a limitation retained in subsequent reports.

## 010 — Four DAgger rounds plus safety

**Hypothesis:** fresh corrections at student-visited states, plus a ground/re-merge safety layer, can close the teacher–student gap.

Starting from the saved BC weights and Adam state, training aggregated 300 inherited episodes and 400 new episodes. Four rounds used teacher-mixture probabilities 0.3, 0.1, 0, 0 and twenty epochs each. The final aggregate had 197,654 labelled states: 176,696 training and 20,958 held out. The last completed checkpoint was fixed before testing; total acquisition and fitting took 19,940.61 s.

| Controller vs scripted v2 | W / D / L | Net [paired 95% interval] | Own crashes |
|---|---|---|---:|
| Final student + safety | 30 / 34 / 136 | −0.530 [−0.620, −0.435] | 0 |
| Final student without safety | 27 / 12 / 161 | −0.670 [−0.765, −0.565] | 51 |
| BC + safety | 1 / 104 / 95 | −0.470 [−0.525, −0.415] | 0 |
| O-MPC teacher | 200 / 0 / 0 | +1.000 [+1.000, +1.000] | 0 |

The new collision distance was 10 m. Safety removed observed own ground crashes in the main student matchup, but 75 mutual collisions remained. BC's higher descriptive net prevents an improvement claim for DAgger. Saved per-epoch losses and fixed inherited-holdout agreement are retained in `reports/imitation_round_*.json`.

## 011 — PPO fine-tuning and win mechanisms

**Hypothesis:** PPO can improve the imitation actor without losing its useful behaviour.

An initial cohort exploited an incomplete opponent's ground avoidance and was superseded. The revised experiment kept different ground rules for scripted opponents and the student, a fresh critic, an imitation anchor, mixed continuous/binary actions and periodic validation. Ground traps and timeout stalling remained central failure modes.

The revised run completed **475 updates / 7,782,400 steps**. Selected validation net rose from **−0.590 to +0.190**. However, **13/16** wins at update 450 and **27/27** at update 475 came from opponent crashes. More than 50% crash wins in two consecutive validations after update 200 triggered the stop. At update 425, zero wins and 80 timeout endings illustrated a different route to improving net: avoid losing while rarely winning.

**Conclusion:** a better validation score did not establish better combat. No final test, export or resumed training followed the gate failure. The public curve shows score, crash-win share and timeout share together. It does not promote the selected validation checkpoint to a successful policy.

## 012 — Replace hand-fitted dynamics with a learned plant

**Hypothesis:** real telemetry can expose and reduce simulator model error before further policy learning.

The final network used 560,202 training frames. File-held-out and real-fight one-second replay medians improved substantially; full values and the worse real-fight attitude-error tail appear in `docs/results.md`.

The first port gate failed on **11/300** replay rows because the simulator clamped controls that the reference integrator had received raw. The original sample included pitch below −1. After a learned-plant-only correction, the CPU maximum endpoint errors were about **9.1e−13 m / 2.0e−13 degrees**, passing unchanged 0.01 m / 0.01° limits. Stored-vector and GPU numerical tolerances were tracked separately. A GPU capture allocation defect was also fixed in the source work. This release reruns the CPU checks only.

Fresh gunless game fights supported the turn-rate comparison. New runs fixed the untrained health feature at 1000. A full percentile envelope replaced the earlier 300-start proxy. The first 200-game teacher cohort won every game but failed the 25% envelope gate with 37.7929% outside exposure. Most came from altitude: some frozen starts already exceeded the measured bound.

An explicit amendment clamped only the altitude feature and excluded it from the gate, retaining physical altitude exposure descriptively. A **fresh**, unpooled 200-game cohort again produced all cannon wins and passed the remaining-feature gate at **12.3936%**. Physical altitude exposure was **28.1584%**. This is a protocol change with a known limitation, not an unchanged-gate success.

A subsequent throughput check failed exact full-plan equality across batch sizes even when current commands matched. Cached plans seed future searches, so matching the current command was insufficient. The source protocol was amended to require repeatability within a fixed batch size and report cross-batch differences descriptively. Batch 100 passed that check; forecast acquisition plus fitting fit the declared budget.

**Snapshot boundary:** learned-plant DAgger had launched and was still in progress when this public record was prepared. Partial round files do not establish a completed outcome. The release neither runs nor modifies that job, and makes no claim about its eventual result.

## What these failures changed

The record moved from reward tuning toward model fidelity, causal observations, privileged-teacher disclosure, explicit cohort boundaries, and mechanism gates. Ceiling traps, ground traps and timeout stalling are documented task failures. A model that predicts trajectories better is a useful result even while the learned combat pilot remains unsuccessful.
