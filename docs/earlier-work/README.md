# How I got here

Most of my first ideas did not work. Here is what I tried, in order, and what each attempt taught me. [Back to the finished result](../../README.md).

## 1. Copying a recorded pilot

I recorded some flights and trained a small network to copy the controls used in them. It barely flew, because rules I had written by hand were actually doing the real work. So I built a simulator where I could measure what was happening.

## 2. Learning from zero

![A simple chase rule succeeded 94% of the time and the learning network 0.03%](../figures/scratch.png)

Next, a network had to learn by trial and error from nothing. It did far worse than a very simple rule that just chases the other jet.

## 3. A teacher that knows too much

![A fight won by the planner](../figures/planner.gif)

I wrote a program that can see everything, including how the opponent thinks, and it tries many moves before picking one. It wins, but no real pilot knows that much, so it could only be a teacher.

## 4. Copying the teacher

![30 wins, 34 draws and 136 losses](../figures/copy.png)

A network copied the teacher while seeing only what a real pilot can see. More practice made its score go up, but when I looked at its final wins, all 27 came from the opponent crashing and not from being shot down. I didn't count that as skill, so I dropped the approach.

## 5. Making the simulator honest

![After one second the hand-written physics is 5.4 m off and the learned physics 2 m](../figures/flight.png)

If the simulator does not fly like the game, everything learned in it is wrong. So I replaced my hand-written flight physics with physics learned from recorded flights.

## 6. Guessing where a player will be

![The best simple method misses by 23 m and my network by 10 m](../figures/forecast.png)

I trained a network to guess where a player's jet will be two seconds from now. It was tested on one player.

## 7. Letting it fight itself

![Two copies of one network getting better over 5.2 million simulated fights](../figures/training.gif)

After that I stopped using a teacher and recordings, and I let two copies of the same network fight each other 5.2 million times. The finished pilots are built on this idea.

## 8. One network, six jets

I also tested whether one network can fly six different planes, using made-up aircraft. It did almost as well as six networks that each fly only one.

---

[Full experiment record, for engineers](../../EXPERIMENTS.md)
