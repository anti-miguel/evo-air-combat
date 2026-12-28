# Offline fitting and learning code

Training scripts and reinforcement learning components for a combat flight simulation system. They cover plant model fitting, residual predictor training, imitation learning, PPO, and CEM-based planning. The full telemetry corpus is not included. None of the public examples reproduce any historical combat result.

## Plant Model

Fits a flight dynamics model from CSV recordings. Input files are sorted, shuffled with seed 0, and withheld whole before fitting. The saved artifact preserves the original feature order and architecture. The reported historical accuracy requires the original corpus and protocol.

## Residual Predictor

Fits a residual model over a constant-turn estimate using causal inputs. Runs whole-fight outer cross-validation before fitting the final model on all samples, writing fold metrics separately. Recorded opponent controls are removed by default; a flag selects the privileged variant. The original export used 300 maximum epochs with early stopping.

## Imitation Learning

Labels states visited by a teacher/student mixture at 5 Hz. The loss combines MSE with gear-BCE. Whole episode seeds ending in 9 are withheld. Label collection has an explicit decision cap, and a capped chunk is not a completed historical round.

## PPO and CEM

PPO includes mixed-action density, privileged critic, GAE with timeout bootstrapping, imitation anchor, and clipped loss. The gates module implements recorded mechanism/exposure thresholds and a consecutive crash-win stop condition. The full CEM search is expensive even for a single CPU game; the demo uses a reduced configuration.
