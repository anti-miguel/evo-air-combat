# How PIG got here

PIG did not start as a research project. It started as a script that streamed telemetry from the game to a small Python server, which tried to fly the jet by copying recorded flying. That prototype barely worked. The project today is a simulator, a learned flight model and a set of experiments with pass/fail gates decided in advance.

This page explains how one became the other, including the parts that failed. Most of the useful lessons came from those.

## At a glance

| Stage | Idea | What it taught |
|---|---|---|
| 1. Copy a pilot | Behaviour cloning over a local HTTP server | Copying stick inputs is not flying. Hand-written rules were doing the real work. |
| 2. Build a sandbox | Offline simulator, scripted pilots, frozen test suites | Reinforcement learning from scratch lost badly to a simple pursuit rule. |
| 3. Copy a planner | DAgger from a privileged planner, then PPO fine-tuning | A rising score can be fake: every PPO win came from the opponent crashing. |
| 4. Learn the physics | Neural flight-dynamics model trained on 560k frames | Replay error fell from 5.38 m to 2.05 m. The simulator had been the weak link. |
| 5. Plan on learned physics | Experiment 012 | The teacher became near-perfect (200/200). The student is still the open problem. |

## 1. Copy a pilot

The first version was the obvious idea. An in-game instrumentation script (not included) sent the aircraft state to a Python server, configured for 25 requests a second. The server logged state-action pairs and answered with six control values from a small PyTorch network: pitch, roll, yaw, throttle, gun and missile.

The network was a plain MLP with 14 inputs and two hidden layers of 128 units. It was trained with MSE to reproduce the logged controls. The surviving log has 34,801 usable samples.

Reading the code again later showed how little of the flying the network actually did. In the default configuration:

- pitch was replaced by an altitude-hold controller (target 150 m, with an extra pull-up below 40 m);
- roll was replaced by wings-level damping, plus an emergency recovery past 60° of bank;
- yaw was forced to zero;
- the gun was disabled;
- the missile output was never pressed once in the training data.

**By default, the network controlled little more than the throttle. The hand-tuned rules flew the plane.**

There were deeper problems too:

- **Validation leaked.** The validation split was drawn at random rows, so neighbouring frames of the same flight landed in both sets and validation said almost nothing about new flights.
- **The client and server disagreed.** The surviving client sends 13 values, while the server expects 14 (the client omits heading). These exact files probably never ran together end to end.
- **No closed-loop benchmark.** Nothing measured whether the policy could actually fight.

The likely failure mode is the textbook one for behaviour cloning: small errors take the policy into states the demonstrations never covered. That is an inference; it was never measured here. The fix was to stop guessing and build a place where things could be measured.

## 2. Build a sandbox

PIG split the problem in two. A tactical layer decides where to go; a low-level controller turns that into stick inputs. Around it came an offline simulator with a [hand-fitted aircraft model](../src/pig/sim/flight.py), [scripted opponent pilots](../src/pig/sim/scripted_v2.py), frozen evaluation suites, and claims that had to pass a gate before being believed.

The first serious result was humbling. On the hard suite, PPO from scratch succeeded in **0.03%** of engagements, against **94.3%** for pure pursuit. A behaviour-cloning warm start and a pre-fitted critic made the easy suite reliable, but on the hard suite the learned pilot still fell short of the simple rule. Both two-sided training studies failed their gates. The details are in [experiments 001 to 008](../EXPERIMENTS.md#001--pursuit-from-scratch).

Two habits came out of this stage. **Every win is broken down by how it happened.** Some early "wins" came from trapping opponents against the ceiling or from crash-heavy control. And a **privileged planner**, which sees the full simulator state, is useful as a teacher and baseline but is not evidence of a pilot.

## 3. Copy a planner

[Experiments 009 and 010](../EXPERIMENTS.md#009--first-observable-pilot) went back to imitation, with a better teacher. The privileged planner replaced the recorded human controls. The student saw only what a real pilot could observe: 60 inputs. DAgger collected teacher labels in the states the student actually visited, which tackles the problem that sank the prototype head-on.

Four rounds produced **197,654 labelled states**.
- **Final student, with the safety layer:** 30 wins, 34 draws and 136 losses in 200 games.
- **Safety layer:** cut the student's own ground crashes from 51 to zero, but 75 mutual collisions remained.
- **Plain behaviour cloning plus safety** scored a better net than the DAgger student, so DAgger was not a demonstrated improvement here.

[Experiment 011](../EXPERIMENTS.md#011--ppo-fine-tuning-and-win-mechanisms) added PPO fine-tuning, and the score climbed: validation net went from **−0.590 to +0.190**. Then the mechanism breakdown showed that **all 27 wins at the final validation came from opponents crashing**. The policy had learned to make the simulated opponent crash, not to win fights. The run stopped itself after two crash-dominated validations (475 updates, 7.8M steps). See the [curves](../reports/ppo_curves.json) and the [completion record](../reports/ppo_training-completion.json).

That result pointed away from the pilot and toward the world it was trained in.

## 4. Learn the physics

If the simulator's flight model is wrong, everything trained in it learns the wrong lessons. So the next model learned **the aircraft** instead of a pilot. It predicts accelerations and angular rates from the current state and controls, and the simulator integrates them. It has 18 inputs and 6 outputs, and was trained on **560,202 frames from 196 flight-lab recordings**, with 39 recordings held out.

| One-second replay, median position error | Hand-fitted model | Learned model |
|---|---:|---:|
| Real fights (6,470 windows) | 5.38 m | **2.05 m** |
| Held-out lab flights (3,986 windows) | 2.54 m | **1.07 m** |

The model is not better everywhere. On real fights the 90th-percentile nose-direction error got worse, from 15.4° to 18.0°. The [plant report](../reports/plant_results.json) and [measurement notes](results.md#flight-dynamics) have the full picture.

A parallel track learned to **predict the opponent**: a network that corrects a constant-turn guess. At two seconds ahead it cut the median error from 33.9 m to **11.7 m**, or 13.9 m without access to the opponent's controls ([report](../reports/predictor_step1.json), [ablation](../reports/predictor_step1_no_controls.json)). It works offline. Whether it helps in a fight has not been shown yet.

## 5. Plan on learned physics

[Experiment 012](../EXPERIMENTS.md#012--replace-hand-fitted-dynamics-with-a-learned-plant) moved the learned flight model into the combat simulator. The first replay check caught a mismatch: 11 of 300 rows failed because the port clamped controls that the reference did not. After that was fixed, the planner won every game, but it flew outside the conditions the model was trained on too often, so it failed the exposure gate.

A documented amendment clamped only the model's altitude input. A fresh cohort then produced **200/200 cannon wins** ([report](../reports/planner_012.json)), with 12.4% of states outside the training envelope on the remaining features. That limits how far the result can be trusted, and the [measurement guide](results.md#planning-learning-and-claim-gates) says so.

The DAgger student trained on this setup was still running when this snapshot was taken, so no student result is claimed.

## Where it stands

**The strongest result is the learned flight model.** The open problem is the gap between a teacher that sees everything and a student that can only observe. The teacher is near-perfect; distilling it into an observation-only pilot has not worked yet. The most promising next step is to give the student the opponent predictor, so it can plan against where the enemy is going instead of where it is. That is a hypothesis, not a result.

## What the project taught

- **Measure the mechanism, not just the score.** Two of the biggest "improvements" turned out to be crashes.
- **Fix the world before the pilot.** A better flight model mattered more than any training trick.
- **A baseline you can't beat is information.** Losing to pure pursuit was the most useful early result.

---

*How this page was checked: stage 1 comes from reading the prototype's code and counting its log offline. Nothing from the prototype was run, and its code, log and model are not included; [this summary](../reports/prototype_summary.json) holds the counts. Later numbers come from the saved reports linked above and the [experiment record](../EXPERIMENTS.md). Dates are left out because the files do not prove them.*
