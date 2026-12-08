# Experiments log

Every roadmap experiment, every run that changed its idea, and why. One change at a time,
always against a control. Results live in `results/phaseN.json`; the scorecard in
`results/gates.json`.

## 2026-12-08: first quick runs (build)

| Phase | Idea under test | Control | Outcome |
|---|---|---|---|
| 1 | episodic store (50,000 contexts per lesson, LRU) mixed through a fitted gate, plus a Fisher-weighted quadratic penalty (lambda chosen on exam A from {30, 300}) | replay + sleep | fail: v1 never forgot, but neither did v0 on alice, so "v1 forgets less on every earlier lesson" is a tie there |
| 2 | action head with an episodic store of successful actions, REINFORCE with potential-based shaping, 8,000 episodes | same head without the store | fail: 22% vs 25% of held-out levels |
| 3 | learning-progress curriculum, epsilon 0.1, k = 3, probes charged as compute | fixed-order twin | pass: 69% of the twin's compute |
| 4 | evolved per-arm Hebbian rule, 50 generations, 3 children per generation | frozen rule, same lineage and weight inheritance | pass: 81% fall vs 41% |
| 5 | proposal prior over 22 DSL primitives per shape class, budget 60 checks | uniform order, same budget | fail: 0 vs 0 of 120 |
| 6 | reputation-weighted median + secret 5% re-checks (simulation) | plain median, no re-checks | pending: needs 8 weeks of live data |

## 2026-12-08: re-runs of the failed gates (one changed idea each)

| Phase | Changed idea | Outcome |
|---|---|---|
| 1 | rehearsal scarce for both arms: replay 0.1 instead of 0.3 (`--replay 0.1`) | pass: v1 worst ratio 1.000 on the earlier books, v0 1.019 |
| 2 | a sense of direction: four inputs, one per move, set when the move shortens the breadth-first way to the current subgoal (`--sense`) | quick run 81% (control 50%); full run 83% (control 95%): pass. The red-team round also caught reward shaping that paid for circling far from the target; the shaping is now the plain change in distance, and both runs use it |
| 5 | fifteen object-level DSL primitives | fail: training coverage 40 -> 60 of 1,000, evaluation 0 of 120; an unlimited depth-2 search finds no program fitting the training pairs of any evaluation task |

The memory gate was also clamped to [0.001, 0.999] after the red team showed it could reach
exactly 1; Gate 1 was re-run on the clamped code with the same result.

## Next ideas

- Phase 2: the episodic store helps when training is short and hurts when it is long; let the
  store's mixing weight fall as the policy's own success rate rises.
- Phase 5: the DSL cannot express the evaluation tasks at depth 2. Grow it with per-object
  transformations conditioned on object properties (colour, size, position), and search deeper
  under the proposal prior.
