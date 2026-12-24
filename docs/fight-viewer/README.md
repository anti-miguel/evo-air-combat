# EVO flight replays

Double-click [index.html](index.html) to watch six simulated fights. Keep the files in this folder together. The viewer runs locally with JavaScript and needs no server or build step.

For GitHub Pages, publish the repository's `docs/` folder. The [site entry point](../index.html) opens the viewer at `fight-viewer/`. If you publish from the repository root, open `docs/fight-viewer/` instead.

## What the clips show

The blue pursuer is a model predictive controller. It tries possible commands against an exact copy of the orange target's decision rules. It executes one command and plans again. These examples show a planner with advance knowledge of its opponent. The project's imitation and reinforcement learning experiments used other controllers.

The two experiments used different rules. In 007 the pursuer won by holding the target in its aim zone. In 008-D the fights shown ended with simulated cannon damage. The time shown is the recorded fight clock. A seed identifies a starting setup and the suffix identifies its mirrored version.

All six clips are selected wins. They cannot establish a win rate. The separate study forecasting a human pilot’s position used different recordings. See the [measurement guide](../results.md).

## Explore a flight

- Each clip opens paused at a selected moment. Use the circular arrow to go back to the start. Play continues from the cursor. The speed menu offers 0.5x, 1x, 2x and 4x.
- Drag to orbit, scroll or pinch to zoom, and use the corner brackets to reset the view. With the view focused, use the arrows, +, −, R or Space. A motion preference change to reduced motion pauses playback.
- Select a fight in the list or use the title menu on a narrow screen. Drag the slider or either chart to scrub. The focused slider moves in tenths of a second with the arrows. Home and End go to the limits.
- The solid blue and dashed orange lines fade over the preceding 22 seconds. The grid follows the local altitude and serves as a reference plane. N, E and U mean north, east and up. The jets are enlarged for readability. The camera fits recent motion, so screen distance changes with the view.
- The upper chart shows straight-line separation in metres. The lower chart shares one altitude scale for both aircraft. Range starts at zero. Altitude spans the recorded minimum and maximum. The live readings give the values at the cursor. Both charts cover the entire fight.

## Selection

The exporter verifies every archive against its experiment's example manifest. It also checks the event, winner, seed, mirror and clock against the individual game record. It scores the ten examples from 007 and the ten from final amendment D of 008. It excludes both superseded sets of ten from 008.

Each feature is divided by its maximum across those 20 examples. The score is 100 times the weighted sum.

| Weight | Feature | Calculation at the original timestamps |
|---:|---|---|
| 30% | Turning | Mean of the two aircraft's cumulative changes in 3D velocity direction |
| 30% | Relative motion | Cumulative change in direction of the vector between aircraft |
| 20% | Vertical span | Highest altitude minus lowest across both tracks, in metres |
| 20% | Time | Last physics timestamp in seconds |

For each direction sequence, sum the unsigned angles between successive unit vectors and divide by a full revolution. Reversals add to the total even when the aircraft never completes a loop. The exporter ranks by descending score, breaking ties by identifier. It reserves the opening slot for 952000-m0, then fills three places per experiment without repeating a seed. That opening flight would also qualify by score.

| Fight | Seed | Score | Duration | End | Frames kept / logged | Max error | Mean error |
|---|---|---:|---:|---|---:|---:|---:|
| Rolling scissors | 952000-m0 | 74.96 | 66.5 s | Cannon | 667 / 3,993 | 0.103443 m | 0.055601 m |
| Spiral descent | 952003-m1 | 82.22 | 76.6 s | Cannon | 768 / 4,598 | 0.104424 m | 0.058445 m |
| Low recovery | 952002-m0 | 48.74 | 44.2 s | Cannon | 443 / 2,653 | 0.104723 m | 0.058707 m |
| Long chase | 942015-m1 | 68.81 | 120.4 s | Zone win | 1,205 / 7,225 | 0.084546 m | 0.021682 m |
| Climbing circles | 942008-m1 | 60.98 | 108.8 s | Zone win | 1,089 / 6,529 | 0.094333 m | 0.029537 m |
| Close pass | 942011-m0 | 40.60 | 69.4 s | Zone win | 695 / 4,165 | 0.095762 m | 0.030362 m |

## Replay data

The original simulator runs and exporter are outside this release. The selection details and compression errors above come from the export record. `data.js` contains all six clips. Each frame stores seconds, both east/north/up positions in metres and both body-to-world quaternions in scalar-first order.

The exporter keeps every sixth 60 Hz sample and the final timestamp. It rounds coordinates to millimetres and quaternion components to six decimal places. It reconstructs both tracks by linear interpolation in time, retaining extra points if any original position differs by more than 1 m. The errors above use every original timestamp for both aircraft, including retained points. They measure compression error only. There is no bound on attitude error, the physical accuracy of the simulator or motion between original samples.

Canvas 2D projects the 3D paths and aircraft. Orientation uses normalized quaternion interpolation along the shorter arc. The chart samples come from the exported positions. The live range uses both interpolated positions. They can differ slightly between samples. Playback never advances the simulator or calls a model.
