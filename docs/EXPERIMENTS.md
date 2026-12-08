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

## Next ideas for the failed gates (one change each)

- Phase 1: the gate's strict "forgets less" cannot be met when both arms forget nothing. The
  next run uses the full weekly budget, where v0 has more time to forget; the gate itself is
  unchanged.
- Phase 2: give the policy the BFS distance-to-target change as a shaped reward only (not as an
  input), and train the push task with a curriculum of small rooms first.
- Phase 5: grow the DSL with object-level primitives (per-object recolour, move to touch,
  copy pattern), since only 40 of 1,000 training tasks are reachable at depth 2.
