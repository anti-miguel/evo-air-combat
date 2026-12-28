# EVO: neural networks that fly fighter jets

I trained neural networks to fight air battles, then let them fly real matches inside the video game GTA V.

## Watch them fly

https://github.com/user-attachments/assets/9d52c6e3-0081-49ca-9395-6e656fad3b5b

This is real gameplay. Neural networks fly both jets in every fight. Nobody is touching the controls. I picked these fights as highlights. Turn the sound on.

## What goes on inside

![A fight in my simulator, with the network of the white jet drawn underneath](docs/figures/pilot.gif)

Ten times a second, each network reads 67 numbers about the fight: how it is flying, where the enemy is and how damaged both jets are. From those it decides how to move the controls.

## How it gets better

![Practice, prove it, then fly for real](docs/figures/how.png)

It learns by trial and error, called reinforcement learning (PPO): it is rewarded for winning fights and penalised for crashing.

![The previous version won 8% of its fights and the newest one won 97%](docs/figures/hydra.png)

## What I built to get there

- Measured how the jets in the game fly and shoot.
- Built a simulator that runs thousands of fights at once on a graphics card.
- Trained the networks with Python and PyTorch.
- Set up the tests that decide which version is good enough to keep.
- Connected the finished networks to the game.

## Read more

- [How I got here, including the ideas that failed](docs/earlier-work/README.md)
- [The training code](src/evo/selfplay)
- [Technical notes for engineers](docs/gpu-training.md)

This repository has the simulator and the training code. The trained networks and the connection to the game are kept private.
