# How big can the creature get on one laptop, at no cost

Measured on the build machine (16 cores, 62 GB of memory, 214 GB of free disk), with sparse
creatures: each character runs only the 2 arms the gate trusts most, and the lazy optimiser
updates only the arms a step used.

| creature | weights | ms per training step (32 examples, task text) | memory at start |
|---|---|---|---|
| dense, 2 arms | 4,398,786 | 650 | |
| sparse, 10 arms | 21,987,786 | 669 | |
| sparse, 46 arms | 101,138,286 | 666 | |
| sparse, 455 arms | 1,000,375,911 | 2,135 | 4.3 GB |

Up to about 64 arms a step costs the same as a 2-arm creature: 32 examples choose 2 arms each,
so a step can touch at most 64 arms and every touched arm gets a full optimiser update. Past that
the cost grows with the size of the arms touched, not with the number stored, which is why a
billion weights cost about three times as much per step as a hundred million, not ten times.

## The ceiling

Training keeps four numbers per weight (the weight, its gradient and two optimiser moments),
16 bytes, and pages are only used once an arm has been touched.

- **In memory:** about 3 billion weights once every arm has been trained (48 GB).
- **On disk** (arms kept in files and loaded when chosen, not built yet): about 10-13 billion
  weights in the free 214 GB, at a cost of disk reads on every step.
- **One trillion weights** needs about 16 TB for training state (4 TB for the weights alone).
  That is not reachable on one laptop at no cost; it needs a cluster or many contributors'
  machines each holding some of the arms, which is the direction the browser feeding was
  built for.

## What size has bought so far

Nothing yet, at equal training time: the 2.30M dense creature beat 10.34M and 99.97M sparse ones
on book text and tied them on tasks (docs/EXPERIMENTS.md, 2026-12-28). What moved the scores was
how answers are written (programs, variable binding) and what is practised (the ladder). The
race of 4.4M, 11M, 101M and 1B creatures on that recipe tests whether size starts to pay once
the data never runs out.

## Next steps up

1. Route through a tree of gates instead of scoring every arm, so choosing among a million arms
   costs about twenty comparisons.
2. Keep arms in files and load them when chosen, to pass the memory ceiling.
3. Group a batch by the arms it chooses, so fewer arms are touched per step.
