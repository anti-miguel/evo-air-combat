# Experiment 023: calibrating a dogfight simulator against a human pilot

## Goal

PIG trains and evaluates air-combat policies in a physics-based simulator of GTA V's jet flight model, which has been validated against in-game telemetry. A policy tuned in the simulator is only useful if the simulator predicts how fights against a real human go. Experiment 023 asked a narrow question: **does the simulator, flown by a stand-in for the human, reproduce the outcomes and fight geometry of real duels between that human and a scripted bot?**

## Data

The data are 58 logged duels between the author and an in-game scripted bot: positions, attitudes, controls and health at 10 Hz. A later audit of the edit history showed that those fights had been flown against 13 successive versions of the bot. Each version was reconstructed, ported to Python, and checked frame for frame against its own game script: 32,074 of 32,074 frames agree, with 0 kill mismatches.

## Method

- **Pass/fail gate.** A fixed calibration gate compares simulated and real fights:
  - outcome shares within ±15 points;
  - behavioural shares within ±5 points;
  - medians within 25%.
- **Data split.** The fights are split in half. Everything is fitted on the tuning half; the held-out half is touched only by the gate.
- **Fixed protocols.** Every hypothesis after the first failure got its protocol committed before any fit. Each fix had to be *identified* from data that doesn't involve the gate: open-loop replays, kill hazards, logged geometry.
- **Review.** Independent adversarial code reviews ran at each step, and the issues they found were fixed before results were trusted.

## What was found

1. **The bot side was largely right once versions were matched.**
   - The bot jet's simulated response to its own logged commands shows no unmodelled lag (best fit +33 ms) and no gain bias (turn slope 0.99).
   - Adding identified flight noise did not change outcomes.
2. **The human stand-ins were not the main problem.**
   - Behaviour-cloned stand-ins spend about as much time near the bot's nose line as the human does: 4.4% against 5.0% within 30 m.
   - Predictive dodging, discrete-key policies and adversarial imitation (GAIL) did not close the remaining gap.
3. **The human's gun model was the largest identified error.**
   - The simulated cannon turned good-aim exposure into kills about **6× less often** than the game did.
   - An effective hit radius fitted open loop on the tuning half (**16.1 m**, against the original 5 m) predicts 9.7 human wins on the held-out geometry, against 10 real. The old model predicted 1.7.
   - With it, simulated win shares come within or near tolerance.
4. **Remaining gaps.**
   - Simulated stand-ins win head-on, which the human never did.
   - They fight about 30 m further out.
   - Logs show the human's controls are entirely discrete keys and that his throttle follows fight geometry, not speed. Matching both still did not reproduce his close-range tactics.

## Status and next step

Because the held-out half was reused across several gates, the final acceptance test was fixed in advance and run on **31 fresh duels** against a version-stamped, frozen bot that logged every gun request and every damage event.

**The simulator failed that test.** The human won 87% of the fresh duels, while the deciding stand-in won 44% in simulation, and 6 of the 13 checks failed. On those fresh duels the outcome miss grew to 44 points, from 17 on the reused half. Five different stand-ins all failed in the same direction: too many head-on kills and too many bot wins. The zero head-on kills turned out to be a deliberate choice. The scripted bot only starts fighting after the first pass, so the pilot avoids kills at the merge to keep the fight fair, and the logs show this is done by rarely lining up head-on (1.5 s on target across all 31 duels), not by holding fire. Neither the logs nor the simulator contain that run-in. Making the stand-ins hold fire head-on fixes the kill-aspect checks but moves outcomes further from real. The largest gap comes later: after the opening seconds the bot killed the pilot in 0 of 28 duels and the stand-in in 18 of 39.

The simulator is therefore not accepted as calibrated. The tuned fighter (Part D) and its export to the game script (Part E, already ported with exact parity) have not been run on that basis.

## Lessons

- **Version-stamp everything.** A bot edited mid-data-collection silently invalidated a whole calibration stage.
- **Measure in the same way on both sides.** A 10 Hz real log and a 60 Hz simulation disagree on brief events even when the underlying behaviour is identical.
- **Check the contract, not only the agent.** The largest error was in the weapon model, not in either pilot.
- **Selection on noisy scores overstates.** A stand-in that looked best during the search scored 1.28 against its target, and 4.0 on fresh seeds.
