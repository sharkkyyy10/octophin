# ARC-AGI-2 public data

The public training (1,000 tasks) and public evaluation (120 tasks) sets of ARC-AGI-2, from
https://github.com/arcprize/ARC-AGI-2 at commit f3283f7, downloaded once and committed. Licensed under the
Apache License 2.0 (see LICENSE in this folder). Each file maps a task id to its `train` and `test`
pairs, unchanged.

Octophin trains only on `training.json`. `evaluation.json` is read only by the Phase 5 evaluation;
`tests/arc.test.mjs` checks that no training code path can reach it.
