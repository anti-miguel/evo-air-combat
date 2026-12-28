# EVO Flight Replays

Six simulated dogfights between a model predictive controller (blue) and a scripted opponent (orange), rendered in a local JavaScript viewer. Open [index.html](index.html) to watch them.

## What the clips show

The blue pursuer runs a model predictive controller: it simulates candidate commands against an exact copy of the orange target's decision rules, executes one, then replans. This gives it advance knowledge of the opponent. The project's imitation and reinforcement learning experiments used different controllers.

Three fights end with a zone win (the pursuer holds the target in its aim zone) and three end with simulated cannon damage. Each clip includes a 3D view with fading flight paths, an altitude grid, and two charts tracking separation in metres and altitude over time.

## How they were chosen

The exporter scored every fight from two experiment sets (ten from 007, ten from final amendment D of 008) on a weighted mix of turning, relative motion, vertical span, and duration. It picked the highest-scoring fights, reserved the opening slot for one fight that also qualified by score, and filled three places per experiment without repeating a seed.

## Limits

All six clips are selected wins. They cannot establish a win rate. The separate study forecasting a human pilot's position used different recordings. See the [measurement guide](../results.md).

## Replay data

The viewer stores six clips locally. Each frame keeps position in metres and orientation as a quaternion. The exporter retains every sixth 60 Hz sample, rounds coordinates to millimetres, and reconstructs tracks by linear interpolation. Maximum compression error across all six clips stays below 0.105 m. Playback never advances the simulator or calls a model.
