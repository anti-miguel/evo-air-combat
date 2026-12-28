# GPU self-play

## Simulator against the game

The simulator passed **8 of 10 preset checks**. Across 84 recorded fights covering 28 match-ups, the mean absolute error in win rate was **10.0 percentage points**. Each match-up counts equally, with each direction counted separately. The simulator picked the wrong favourite in B-11 against Hydra. The B-11 won 11.7% of the simulations and 4 of 4 fights in the game.

The [self-play package](../src/evo/selfplay) includes the GPU simulator, training code and fitted flight and gun models. It omits trained pilots, the original recordings and the game connection. The public runs use generated starts and scripted rivals, so they cannot reproduce the figures on this page. None of these comparisons shows that a pilot beats a person.

## Hydra against the same rivals

The new and previous Hydra pilots each faced the same rivals from the same head-on starts. The new pilot won **1,484 of 1,536** fights and the previous pilot won **124 of 1,536**. The gain was 88.5 percentage points (95% interval 86.8 to 90.2). The new pilot had no collisions and the previous pilot had 67. Starting with a rival behind, the new pilot won only **423 of 1,536**.

## What the simulator does

Each fight has two aircraft. Physics advances at 20 Hz and the pilots choose pitch, roll, yaw, throttle and a nozzle or boost switch at 10 Hz. Four fitted flight networks predict acceleration and turn rates. Each fight uses one network for both seats. The gun model accounts for target orientation, bullet travel time, crossing speed and time since the last hit.

Practice mixes head-on passes, other approach angles and chases. The pilot learns with proximal policy optimisation (PPO) against delayed pursuit and braking rules and a rotating pool of its earlier policies.

## Learning by fighting itself

![Two copies of one network learn air combat over 5.2 million simulated fights](figures/training.gif)

[Full 45-second video](figures/training.mp4). Each clip is one fight at a saved stage of the same training run. The chart shows how fights ended: shot down (green), mid-air collision (yellow), into the ground (red) or no result (grey).

The network got no recordings of anyone flying. It fought mostly against itself and older copies, and partly against scripted opponents, in a simulator with the [learned flight model](results.md#flight-dynamics). The reward included aiming hints that faded during training. Early on, many fights ended with an aircraft hitting the ground. Later the main problem was two aircraft flying into each other.

### I credited the wrong fix

At one stage 38% of fights ended in a collision. A collision cost the network less than being shot down, so I raised the crash penalty, saw collisions fall and thought that was the reason.

I then repeated it with a control: the same starting network, the same extra training time, and only the penalty changed. Each figure below is from two sets of 1,024 fights.

| Per 100 fights | Starting point | More training, old penalty | More training, new penalty |
|---|---:|---:|---:|
| Collisions | 37.7 and 38.8 | 7.7 and 8.8 | 6.1 and 5.5 |
| Draws | 0.5 and 1.6 | 2.5 and 2.1 | 10.2 and 9.2 |

Most of the drop came from more practice. The higher penalty helped a little and produced many more draws.

## One network for six aircraft

Can one network fly six different aircraft as well as six specialists, one for each? I used a separate simulator with six invented aircraft. The shared network has 500 common weights and three numbers per aircraft. It was compared with six specialists given the same total practice, on 12 training seeds, with the scoring rule and a margin of 1 win per 100 fights fixed before the run. Opponents were scripted pilots.

| Fights of up to 2 minutes, per 100 | Wins | Losses |
|---|---:|---:|
| One shared network | 68.8 | 17.5 |
| Six specialists, same total practice | 69.1 | 17.4 |
| Six specialists, six times the practice | 70.4 | 17.1 |
| Table of settings for each aircraft | 59.8 | 23.3 |
| Network not told which aircraft it flies | 59.7 | 23.9 |
| Hand-written starting rule | 53.7 | 23.4 |

The shared network trailed the specialists by 0.38 wins per 100 (90% interval 0.14 to 0.61), inside the margin. Read the limits before quoting this:

- The tie is for the fleet average. For single aircraft the shared network ranged from 2.1 behind to 2.1 ahead.
- With six times the practice, the specialists led by 1.6.
- The hidden layers kept hand-set values in effect: resetting them changed nothing. What was learned sits in the output layer and the three numbers per aircraft, so this is a small controller, not a deep network.
- I changed the main fight length from 30 to 60 seconds and then to 2 minutes after seeing results. Each study used new seeds and starting positions and kept the same margin, and all three gave a tie.
