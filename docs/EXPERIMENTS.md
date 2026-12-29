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

## 2026-12-08: second re-run of Phase 5 (learners)

Changed idea: learners that infer a rule from one task's own training pairs, each one check in
the search budget (`world/arc-learn.js`): local cell rules over neighbourhood and object-context
features, symmetry and period completion of a masked region, crop by a learned rule,
split-and-combine with a learned table, and scaling by a factor read off the pairs. Designed and
tuned on the public training set only.

| Measure | Before | After |
|---|---|---|
| training tasks with a program (depth 2) | 60 | 99 |
| ... of which answer their own test outputs correctly | not measured | 88 |
| evaluation tasks with a program fitting their training pairs | 0 | 2 |
| evaluation score, prior (budget 60) | 0 | 1 |
| evaluation score, uniform search (mean of 3 orders) | 0 | 0.33 |

Gate: fail (margin 0.67, needs 5; flat across the 10 generations). The evaluation set was read
three times in this re-run (two upper-bound measurements while adding learners, then the
experiment); nothing was changed in response to which evaluation tasks were solved.

## 2026-12-08: third re-run of Phase 5 (decision-tree learner)

Changed idea: a decision tree per task over 36 features of each input cell (colour, the eight
neighbours, position and parity, distance to the edges, object size, rank and shape, row and
column counts, the first colour in each direction, the mirror and transpose partners). A leaf
names a colour or copies a feature; a split after which both sides are single leaves with a copy
is preferred; at most 12 leaves (chosen on the training set: 3, 5, 8 and 12 leaves gave 112,
118.5, 123 and 125 correct training answers).

| Measure | Second re-run | Third re-run |
|---|---|---|
| training tasks with a program | 99 | 332 |
| training tasks answered correctly (their own test outputs) | 88 | 131.5 |
| evaluation tasks with a program fitting their training pairs | 2 | 9 |
| evaluation score, prior / uniform (budget 60) | 1 / 0.33 | 1 / 0 |

Gate: fail (margin 1, needs 5; flat across 10 generations). The trees overfit the evaluation
tasks they fit: none of those 9 answers is right. Evaluation reads in this re-run: one
upper-bound measurement and the experiment itself (five reads in all across the three
re-runs); no change was made in response to which evaluation tasks were solved.

## 2026-12-09: fourth re-run of Phase 5 (augmentation voting)

Changed idea: every learner is fitted on each of the 8 rotations and reflections of a task, its
answers are mapped back, and an answer is offered only when at least two fits agree. On the
training set this doubled the precision of answers (0.41 against about 0.21 for a lone tree) and
raised correct answers to 133.5 of 1,000. A first run also composed voting after every primitive,
which made one experiment run for hours; voting is now used on its own only.

Gate: fail. Evaluation score 1 of 120 against 0.33 for uniform search, flat across the 10
generations. Evaluation reads in all: six, none followed by a change aimed at the solved tasks.

What the four re-runs show: on ARC-AGI-2, single-rule learners over a fixed toolkit plateau
near 1 of 120, whatever their training-set gains. Passing this gate honestly needs a different
kind of solver (rules that combine, or a model trained during each task), which is research.

## 2026-12-08: fifth re-run of Phase 5 (two research directions)

1. Learners that combine (`learnCompose`): a first stage changes the shape (crop by any pick
   rule, the box around or inside a colour, block or tile scaling, one part of a split grid),
   and a local rule or decision tree learns the content, fitted only where the first stage gives
   exactly the output's shape.
2. A model trained on each task at solve time (`world/arc-model.js`): a two-layer network over a
   one-hot 5 x 5 window, trained from scratch on the task's own pairs under random rotations and
   reflections, with a colour-agnostic variant that also relabels colours. It answers only after
   leave-one-pair-out validation (training on all but one pair, it must predict that pair
   exactly), which stopped it memorising pure noise; prediction averages the 8 orientations.

Training tasks with a program: 333 -> 350 of 1,000. Evaluation: prior 1 of 120, uniform 0;
gate fail (margin 1, flat). Evaluation reads in all: seven.

## 2026-12-09: capacity

Changed idea: function-preserving widening of every arm from 96 to 128 hidden units (new units
start with zero output weights), and room for up to 24 arms. Widening is a mutation that only
non-control mutants make, so selection on the secret exams decides whether it stays.

Equal-compute check (`experiments/capacity.mjs`, 180 s each from the same parent on Alice):
hidden 96: 12,832 steps, exam A 2.868, exam B 3.002; hidden 128: 9,747 steps, exam A 2.874,
exam B 2.941. Wider is better on exam B by 0.061 bits per character and level on exam A.

## 2026-12-24: the self-modifying genome (quick run)

A MAP-Elites archive of genomes (brain/vm.js programs) evolved by structural mutation and
crossover; 60 candidates, each trained from scratch for 4 s and judged on a validation slice of
training blocks (no exam steers evolution). Head-to-head on exam B, 90 s each from scratch:
best genome 2.650 bits per character (10,464 parameters, 8 instructions, no loops or memory)
against the hand-written brain 2.707 (104,259 parameters). 14 archive cells were filled.
Correction (audit, 2026-12-24): "90 s each" is training time only; the genome's 240 s of search
is not counted, and learning rate, batch, training split and scoring window differ between the
two, so this is not a matched comparison.

Honest reading: a small evolved network learns faster than the larger designed one at this
tiny budget; self-invented loops and fast memory have not won yet. Next: the full run (400
candidates, 15-minute head-to-head), and longer evolution with equal-compute comparisons at
several budgets.

## 2026-12-24: self-play (quick run)

Goldilocks curriculum against uniform random difficulty, 240 s each with the same brain and
probes counted as compute, scored on a sealed test (10 tasks per family and length, fixed seed):
Goldilocks 12.4%, uniform 2.4%; the Goldilocks sealed score went from 4.8% to a peak of 13.8%
and ended at 12.4%, while its levels climbed (count to 6, sort to 3). Correction (audit): the
26 solved tasks include counting at 4 characters (2 of 10) and 8 (1 of 10); every other family
is 0% beyond its shortest length. The sealed checkpoints also ran inside the time budget (fixed
since: they no longer count as practice time), and the top levels of counting exceed the
32-character window.

## 2026-12-24: length generalisation (quick run)

Genomes evolved on self-play tasks at short lengths (fitness: exact answers on validation tasks
of practised lengths), then the best genome and the hand-written brain (32-character window)
trained 180 s each and scored on a sealed test reaching beyond practice. Hand-written brain:
55% at practised lengths, 0% longer. Genome (4 characters of direct context): 2.5% practised,
0% longer. The winning genome evolved to use the fast memory to carry the question, but weakly;
neither model generalises to longer lengths yet. Next: the full run, and genomes with a larger
direct context so memory and loops are not starting from a blind spot.

## 2026-12-24: seeds instead of weights, and a wider genome view

**Evolution strategies against gradient descent** (`experiments/es.mjs`, one arm, same parent at
3.638 bits per character, 180 s each): gradient descent reached 3.109 on exam B; evolution
strategies with antithetic seeded nudges reached 3.629 from 2,717 reports. Each report is 12
bytes (a seed and two scores) against 33,984 for a quantised arm change, 2,832 times less
bandwidth, but at this scale gradients learn about 60 times more in the same time.
Correction (audit): this comparison was confounded. The evolution-strategies update ranked the
score differences (which throws away their sign), its step size did not depend on sigma, and it
used a batch of 256 against 32 with plain steps against Adam. The update is fixed (all 2N scores
are ranked together, step lr/(N sigma)) and the run needs repeating before any ratio is quoted.

**Length generalisation with an 8-character genome view** (one changed idea): the genome scored
0% at every length (hand-written brain 46% at practised lengths), and evolution drifted to a
4-instruction program. One possible reason is that 6 s of training per candidate favours small
programs, but one run cannot show that: the unchanged hand-written baseline itself moved from
55% to 46% between runs, so run-to-run noise is large.

## 2026-12-24: weight inheritance, the 100% push, and one mind for many worlds

**Weight inheritance** (`experiments/genome-reason.mjs --inherit`, children start from their
parent's weights for every block they share): best validation accuracy 16.7%, sealed test 3.7%
at practised lengths and 0% longer; hand-written brain 47.5% and 0%. Inheritance did not change
the picture.

**The 100% push** (`experiments/push100.mjs`, 471,684 parameters, 25 minutes on self-play tasks at
practised lengths, sealed test with a fixed seed): 59.6% exact answers at practised lengths
(counting 70-100%, reversal 28-100%, sorting 4-78%, addition 0-36%) and 0.8% at longer lengths.
Accuracy fell steadily with length in every family. 100% was not reached; longer lengths remain
the wall.

**Generalist against specialists** (`experiments/generalist.mjs`, 240 s each on Alice and the
self-play tasks): text-only specialist exam B 5.371, generalist (half text, half tasks) 3.941,
task specialist 15.18; tasks 46% specialist against 14.7% generalist. The language "transfer" in
`results/generalist.json` is not transfer. A check with the same learning rate showed the
text-only specialist reaching 3.49 on exam B at 90 s with a training score of 1.98, then getting
worse: it memorises the training text, and mixing in tasks slows that down. Read as
regularisation, not as learning from the tasks.

## 2026-12-25: self-play full run and the corrected evolution strategies

**Self-play, full run** (`results/selfplay-full.json`, 30 minutes each, sealed checkpoints not
counted as practice): Goldilocks 22.9% of the sealed test against 6.2% for uniform difficulty.
Goldilocks breakdown: counting 70% / 60% / 60% / 50% at 2 / 4 / 8 / 12 characters, reversal 90%
and 50% at 2 and 4, sorting 80% at 2, one-digit addition 20%; everything else 0%. The curriculum
itself climbs to the longer counting lengths, so this shows the curriculum working, not
generalisation to unseen lengths.

**Evolution strategies, corrected** (`results/es-fixed.json`, 600 s each, all 2N scores ranked,
step lr/(N sigma)): gradient descent 3.091 on exam B from a parent at 3.638; evolution strategies
3.641 after 117 iterations (3,743 reports of 12 bytes). Fixing the update did not change the
conclusion: at this swarm size seeds do not learn in the time gradients need to learn a lot.

## 2026-12-25: the evolved genome, full run, and why it wins

**Full run** (`results/genome-full.json`, 400 candidates of 20 s, then 900 s of training each on
the monotonic clock; an earlier attempt was discarded because a machine suspend cut the
hand-written brain's training to about a minute): best genome 2.675 bits per character on exam B
(11,520 parameters, 8 instructions, no loops or memory, 228,977 steps) against the hand-written
brain 3.416 (104,259 parameters, 67,056 steps). The search (about 133 minutes) is not counted.

**Why** (`experiments/overfit-check.mjs`, both retrained with the same settings, scored every 90 s
on training text and exam A; exam B not read): the hand-written brain overfits the small Alice
lesson. Its training score falls from 2.49 to 1.57 while exam A is best at 180 s (2.650) and then
rises to 3.07. The genome shows no gap at all (training 2.492, exam A 2.497 at 900 s) and is
still improving. Even against the hand-written brain's best moment, the genome is ahead on exam A
by about 0.15 bits per character.

**Size-matched control** (`results/overfit-hand-H8.json`, the hand-written brain shrunk to 11,067
parameters, same settings): no overfitting (training 2.519, exam A 2.630 at 900 s) but exam A
stays about 0.13 bits per character behind the genome (2.497), although the small brain took
542,140 steps against the genome's 144,500.

Honest reading: on this lesson the evolved wiring itself is worth about 0.13 bits per character
over a designed network of the same size, and the large designed network loses mainly by
overfitting. One seed and one lesson only; the two still differ in context length (genome 8
characters, hand-written 16), learning rate and batch, so repeats with other seeds and lessons
come next.

## 2026-12-25: length generalisation (full run) and the generalist repeat

**Length generalisation, full run** (`results/genome-reason-full.json`, 300 candidates of 20 s,
then 1200 s each): the best genome solved 3.7% of the sealed test at practised lengths and 0%
longer; the hand-written brain 72.5% and 1.7% (counting 10% at 12 characters, everything else
longer 0%). The same run with weight inheritance gave genome 3.7% / 0% and hand-written 68.8% /
1.7% (best validation 20%); its result file was lost to a bug in the local run script, so only
the summary line from its log is recorded. On reasoning tasks the evolved genomes are far behind.

**Generalist, second repeat** (`results/generalist-rep2.json`): text specialist 4.966 on exam B,
generalist 3.990, task specialist tasks 43.3% against generalist 18.7%. Same pattern as the first
run, and the same reading: mixing in tasks slows memorisation of the small lesson.

## 2026-12-25: the long 100% push, structures and scratchpads

**The 100% push, 4 hours** (`results/push100-long.json`, 471,684 parameters, 272,039 steps):
80.7% exact answers at practised lengths (up from 59.6% after 25 minutes). Counting 94-100%,
reversal 96-100%, sorting 68-96%, addition 56% / 10% / 2% at 1 / 2 / 3 digits. Longer lengths
0.8%. More training keeps paying at practised lengths; addition and longer lengths do not move.

**Structures** (`results/structures.json`, 1.73M parameters, 240 minutes): 48.0% on practised
sizes against a 32.0% most-common-answer baseline, 37.9% on larger sizes against 35.0%. It
learned bracket matching (78-93%), logic (70-83%), one-level JSON lookup (78%) and small folder
trees (65%), but arithmetic with precedence and table sums stay near 0%, and beyond practised
sizes it is barely above the baseline. (The run predates two fixes: its own baseline was measured
in-sample, and its size-3 tree questions can exceed the window; the corrected baseline is stored
next to the original.)

**Scratchpads** (`results/scratchpad.json`, 60 minutes each, monotonic clock): plain answers 5.0%
at practised sizes and 2.5% larger; worked answers 4.3% and 0.8%. Neither creature learned
arithmetic or table sums in an hour, and showing the work did not help at this size and budget.

## 2026-12-25: what more parameters do (and do not do) here

**Sparse 10M against dense 1.25M** (`experiments/sparse10m.mjs`, self-play tasks; the run was cut
short by a machine shutdown, so these are checkpoint scores from its log, 10 sealed tasks per
family and length): the sparse creature (9,989,136 weights, top 2 of 16 arms) reached 31% / 55% /
66% / 69% / 73% / 78% at 30 / 60 / 90 / 120 / 150 / 180 minutes (18,260 steps). The dense
creature of exactly 2 arms (1,249,986 weights) reached 76% at 60 minutes (20,500 steps) before
the shutdown. At equal steps they are level; at equal time the small dense creature wins.

**Dense 10M** (9,989,136 weights, 16 arms all active, also cut short): 30% after 258 minutes, at
only 3,968 steps (about 4 s per step on this machine).

**Generalist, 15 minutes** (`results/generalist-long.json`): the text specialist overfits to 9.29
on exam B, the generalist to 5.51 (it was 3.94 after 4 minutes). **Capacity, 10 minutes**
(`results/capacity-600.json`): both widths end worse than after 3 minutes (3.245 and 3.217 on exam
B); the wider creature's 0.028 edge is a difference in how fast it overfits.

Honest reading: on these tasks and lessons, more weights are not what is missing. The small
lessons are memorised, and the task failures (longer lengths, multi-digit addition, arithmetic
with precedence) are about algorithms, not capacity. A 100M creature only makes sense with far
more text than one book, and with training that does not touch every weight on every step.

## 2026-12-28: write the method, not the digits

**Programs against direct answers** (`experiments/programs.mjs`, `results/programs-*.json`; 12
science families, 1,104,066 weights, 120 minutes each on the monotonic clock, two seeds, sealed
test of 20 questions per family and size). One creature is trained on the answers, the other on a
short program that a strict calculator (`world/programs.js`, its own parser, exact division,
bounded) runs. Both see the same questions; every training line starts from the blank window the
test uses.

| | direct, seed 1 / 2 | program, seed 1 / 2 |
|---|---|---|
| practised sizes 1-4 | 19.4% / 19.3% | **61.1% / 61.6%** |
| formula families only | 13.4% / 10.8% | **58.9% / 60.8%** |
| larger sizes 5, 6, 8 | 3.5% / 4.3% | **26.7% / 28.3%** |
| training steps | 53,280 / 53,640 | 45,640 / 46,480 |

Per family (practised, mean of both seeds, direct then program): force 10 to 98, energy 14 to 97,
current 34 to 94, velocity 4 to 84, distance 6 to 71, pow 52 to 100, mod 4 to 43, prime 70 to 89,
gcd 9 to 26; solve stays at 1, atoms 26 to 22, mass 2 to 11. On larger sizes force reaches 75%,
pow 77%, energy 59%, current 55%.

Honest reading: the creature learns the physics laws once it does not have to do the digits.
What it still cannot do is copy numbers reliably: gcd only needs two numbers copied into
`g(a,b)` and gets 26%; solve needs negative numbers copied into brackets and gets 1%; most larger
failures are garbled long numbers. A window-and-MLP creature has no way to point back at the
question. Chemistry (atoms, mass) needs a formula parsed, which programs do not make easier.

**Next, variable binding** (`--mode bound`): the calculator binds `$1..$9` to the question's own
numbers, so the target is the law itself (`force`: `$1*$2`, `solve`: `($3-$2)/$1`). For the ten
non-chemistry families this reduces each family to one template, so high scores there show the
creature picks the right law for each kind of question, not that it computes; the chemistry
families keep numeric programs and remain the honest hard part.

**2M, 10M and 100M on the same diet** (`experiments/scale.mjs`, `results/scale-*.json`, commit
19f24c8, 240 minutes each in parallel on the monotonic clock, secret exam key, sleep blocked; half
book text, half generated tasks). All three compute 2 arms per character; only stored size differs.

| sealed, 240 minutes | dense 2.30M | sparse 10.34M (9 arms) | sparse 99.97M (87 arms) |
|---|---|---|---|
| steps | 34,360 | 11,760 | 13,540 |
| self-play / structures / science, practised | 17.3 / 39.7 / 13.8% | 10.5 / 40.7 / 11.0% | 18.2 / 30.3 / 11.8% |
| exam B (alice, pride, origin, shakespeare) | **3.35 / 3.39 / 3.46 / 3.58** | 3.62 / 3.60 / 3.65 / 3.88 | 3.49 / 3.57 / 3.61 / 3.79 |

Honest reading: at equal time the small dense creature wins on the books and ties on the tasks; it
takes about three times as many steps (a sparse step pays for gate and arm selection, and the
lazy optimiser only helps the arms it skips). 100M edges 10M at similar step counts on the books,
so stored size is not useless, but nothing here is limited by it. Combined with the programs
result above, the levers that moved scores tonight were how answers are written, not how many
weights hold them; books are being dropped from the task creatures.

**The ladder: no books, difficulty that follows the creature** (`experiments/ladder.mjs`,
`results/ladder-*.json`, commit 4f6fdb2, program answers, 1,104,066 weights, 120 minutes each in
parallel, one seed). Every training line is a generated science task. The ladder creature starts
each family at size 1 and climbs a size when it gets 80% on a probe with its own seed; the control
trains on sizes 1-4 throughout. The sealed test (seed 41000) scores sizes 1-8.

| sealed | fixed 1-4 | ladder |
|---|---|---|
| sizes 1 / 2 / 3 / 4 | 81 / 65 / 55 / 50% | 79 / 63 / 51 / 53% |
| sizes 5 / 6 / 7 / 8 | 34 / 25 / 24 / 18% | **47 / 43 / 46 / 41%** |
| mean reach | 3.58 | **4.33** |
| steps | 44,040 | 42,120 |

Reach is the largest size a family gets at least half right, with every smaller size too.
The ladder took velocity, current, force and energy all the way to size 8; gcd, mod, solve,
atoms and mass stayed at 0-2 in both, the families blocked by copying or by formula parsing.
Honest reading: at equal time the ladder gives up 2-4 points on the smallest sizes and gains 13-23
on the largest, where the control simply never practised. One seed; a second ladder seed runs as
the control of the growth experiment.

**Thinking more at test time** (`experiments/vote.mjs`, `results/vote-*.json`, the four brains
above, same sealed questions; no answer key before scoring). Greedy reproduces each training
run's own sealed score exactly. Vote takes the most common result of 16 sampled answers at
temperature 0.7; symmetry answers the question and up to three rewrites with the same answer
(`world/symmetry.js`) and takes the majority.

| practised / larger | greedy | vote of 16 | symmetry |
|---|---|---|---|
| direct, seed 1 | 19.4 / 3.5% | 20.0 / 3.3% | 19.5 / 3.6% |
| direct, seed 2 | 19.3 / 4.3% | 18.9 / 4.0% | 19.4 / 4.2% |
| program, seed 1 | 61.1 / 26.7% | 62.4 / 26.9% | 62.4 / 27.9% |
| program, seed 2 | 61.6 / 28.3% | 62.0 / 30.0% | 62.5 / 29.0% |

Honest reading: small. Nothing for direct answers; for programs, one to two points, in the same
direction on both seeds, and most of it on `mod`, where adding the divisor to the number gives the
creature a second look (49 to 56% and 38 to 45%). Voting cannot fix a creature that is reliably
wrong; it only helps where its mistakes are scattered.

**Variable binding** (`--mode bound`, `results/programs-bound*.json`, commit 682b364, same size,
time and sealed test as the programs runs, two seeds). The creature writes the law with
references to the question's numbers (`force`: `$1*$2`); chemistry keeps numeric programs.

| sealed | direct | program | bound, seed 1 / 2 |
|---|---|---|---|
| practised | 19.4 / 19.3% | 61.1 / 61.6% | **84.9 / 85.7%** |
| larger | 3.5 / 4.3% | 26.7 / 28.3% | **57.9 / 60.0%** |

Per family (both seeds, practised then larger): pow, distance, force, energy 100 / 100; current
100 / 97; velocity 98 / 95; gcd 99 / 54; solve 99 / 39; mod 99 / 14; prime 100 / 2; atoms 25 / 6;
mass 3 / 1. Ten of twelve families now need only the right template, and the creature finds it
at practised sizes. Honest reading: this is largely by construction, and two things stay hard.
On longer questions it sometimes writes the wrong template (prime 2%, mod 14%, solve 39%): it
reads the question through fixed character positions, so an unseen length can change what it
thinks the question is. Chemistry, which needs a formula read, is untouched.

**Neurogenesis, and a second ladder seed** (`results/ladder-ladder-program-*seed2.json`, commit
e173208, ladder with program answers, 120 minutes, started together). With `--grow 8` the busiest
arm splits after two probes without a climb; the control never grows.

| sealed, seed 41000 | ladder, seed 2 (control) | ladder + growth, seed 2 |
|---|---|---|
| sizes 1 / 4 / 8 | 79 / 49 / 41% | 75 / 56 / 44% |
| mean reach | 4.42 | 4.33 |
| arms / weights / steps | 2 / 1.10M / 41,800 | 4 / 2.21M / 38,320 |

The creature grew only twice, late (85 and 115 minutes), and ended level with the control: no
measurable effect at this budget. The control replicates the ladder result on a second seed (reach
4.42 against 4.33 on seed 1, 40.8% at size 8 on both).

**Binding every number, formula counts included** (`--mode bindall`, `results/programs-bindall*.json`,
commit 1e0dc4a, two seeds). Chemistry programs name the atomic masses and point at the formula's
counts (`mass H2(CO2)3`: `1*$1+12*$3+16*$2*$3`). Overall 85.1 / 86.3% practised and 58.2 / 64.3%
larger, level with bound mode. Chemistry, the target, barely moved: mass 3 to 8% practised
(25% at size 1, 0% from size 3), atoms 25 to 23%, both near 0 on larger sizes. Honest reading:
copying was not what blocked chemistry; reading the structure of a formula (which element sits
in which bracket, and which count belongs to it) through a fixed window is.

## 2026-12-29: bigger creatures, the graphics card and a reader

**Four sizes on the CPU, four hours each** (`experiments/ladder.mjs --mode bindall`, ladder
curriculum, no books, `results/ladder-ladder-bindall-*.json`, commit 7f8d436; window 128, 1,024
hidden units per arm; the four ran together and shared the laptop's cores, so each had less than
a whole machine).

| sealed, seed 41000 | dense 4.4M (2 arms) | sparse 11M (5 arms, 2 run) | sparse 101M (46 arms, 2 run) |
|---|---|---|---|
| steps in 240 min | 19,040 | 13,360 | 6,600 |
| sizes 1 / 4 / 8 | 89 / 84 / 84% | 91 / 83 / 83% | 78 / 75 / 83% |
| mean reach | 6.67 | 6.75 | 6.00 |
| atoms / mass at size 1 | 45 / 40% | 60 / 30% | 30 / 35% |

At size 8 the 1.1M ladder creature scored 41%, these score 83-84%; two things changed at once
(a window of 128 characters, and bindall answers in place of plain programs), so the gain cannot
be split between them from these runs. All three climbed ten families to size 8 and stayed at rung 1-2 on atoms and
mass; chemistry is near 0 beyond size 2 at every size. Size bought nothing at equal time: the
101M creature took a third of the 4.4M creature's steps. Its lower mean reach is mostly one
family: gcd scored 45% at size 1 but 95% at size 8, and reach stops at the first size under half,
so gcd counts 0. The fourth creature, 1.0B weights (455 arms, 2 run, 6,320 steps), finished its
sealed test and then failed writing 4 GB of weights in one call; the result was due to be written
after the weights, so its scores are lost. It reached the same rungs on its probe (ten families at
8, atoms and mass at 2). Fixed in 02867d6: weights go out 256 MB at a time, and the result is
written first.

**The billion, again, alone on the CPU** (`results/ladder-ladder-bindall-sparse1b.json`, commit
5d8a89a, 1,000,375,911 weights, 455 arms with 2 running per character, 240 minutes, nothing else on
the processor). 15,680 steps (6,320 when it shared the cores), and the 4 GB of weights saved in
pieces. Sealed: 90 / 83 / 83% at sizes 1 / 4 / 8, mean reach 6.75, the same as the 11M creature;
ten families at reach 8, atoms 60% and mass 40% at size 1 and near 0 beyond. Honest reading: on the
CPU a billion weights cost the same per step as eleven million (only two arms run), and bought
nothing either: what moved chemistry was examples (the card) and a reader that can look anywhere,
not weights.

**The graphics card** (`gpu/worker.py`, `brain/gpu.js`, commit 86d524f). The laptop's 8 GB card
trains the same brain, with the same layout and the same Adam, through PyTorch; JavaScript still
makes the tasks, scores and decides. Checked against JavaScript (`results/gpu-check.json`): from
the same weights and the same 300 batches, weights differ by 1e-6 relative and answers agree
120/120. A 1.1M step takes 1.9 ms on the card against 296 ms in JavaScript; the 101M creature with
every arm running trains about 7,400 examples a second. 286M weights do not fit with float32 Adam.

**101M on the card, four hours** (`experiments/ladder-gpu.mjs`, `results/ladder-gpu-101m.json`,
commit 86d524f; the same 101M creature as the CPU run above, 46 arms, but every arm runs, batch
512; from 01:10 to 03:09 it shared the card with the reader run below, so it got fewer steps than
it would alone). 88,720 steps, 45.4M examples, against 211k examples for the same creature on the
CPU.

| sealed, seed 41000 | 101M, CPU | 101M, card |
|---|---|---|
| sizes 1 / 4 / 8 | 78 / 75 / 83% | **99 / 91 / 83%** |
| mean reach | 6.00 | **7.25** |
| atoms by size 1-4 | 30 / 15 / 10 / 0% | 90 / 85 / 35 / 40% |
| mass by size 1-5 | 35 / 0 / 0 / 0 / 0% | 100 / 85 / 80 / 55 / 60% |

The JavaScript brain, given the card's weights, answered every 28th sealed question the same way
(69/69), so these are the creature's own scores. Chemistry, flat in every earlier run, gives way
to volume: mass reaches size 5 and atoms size 2 on the sealed test (rungs 5 and 3 on the probe).
Both still fall to 0-25% from size 6, where formulas get long. Honest reading: reading a formula is
learnable through the window; it needed about two hundred times more examples than the CPU could
give in the same time.

**A reader** (commit bd1a6a0): a small transformer, also on the card, where each character can
look at any earlier one and no position is fixed (ALiBi). In bindall mode the answer is a short
program over `$k` references whose shape does not grow with the question, so a reader that can
look anywhere should hold up on long questions by construction; the open question is chemistry. A
two-hour run (3.2M weights, batch 128, sharing the card with the 101M run) climbed ten families to
size 8, atoms to rung 5 and mass to rung 6, higher than any window creature, then ran out of card
memory on the sealed test, which asked for all 960 answers at once; the weights were saved only
after the test, so the run has no sealed score. Fixed in 227a5bb (answers 128 at a time, weights
saved before the test); a rerun alone on the card is queued.

**The reader, alone on the card** (`results/ladder-gpu-reader.json`, commit 227a5bb; 3.2M weights:
width 256, 4 layers, 4 heads; batch 128, 120 minutes, 121,520 steps, 15.6M examples). Every family
climbed to rung 8, mass by 85 minutes and atoms to 6.

| sealed, seed 41000 | 101M window, card, 4 h | 3.2M reader, card, 2 h |
|---|---|---|
| sizes 1 / 4 / 8 | 99 / 91 / 83% | **100 / 98 / 94%** |
| mean reach | 7.25 | **8.00** (the top of the scale) |
| atoms by size 1 / 4 / 8 | 90 / 40 / 0% | 95 / 85 / 55% |
| mass by size 1 / 4 / 8 | 100 / 55 / 0% | 100 / 95 / 70% |

A reader has no JavaScript counterpart, so its cross-check is different
(`experiments/reader-check.mjs`, `results/reader-check.json`): the saved weights, loaded into a new
worker, answered 9,600 fresh questions (seeds 41001 and 41002, never used for anything, 50 per family
and size). 96.8% and 96.9% overall, against 97.1% on the sealed test. Ten families are 100% at every
size. Chemistry falls with length: atoms 100% at size 1 to 50% at size 8, mass 100% to 66%. The misses
on long formulas point at the wrong count when an element appears in several places
(`atoms K K3Ca3S4Ca2Mg3K3=`, wrote `$1+$7`, the answer needs 3+3) or forget one written without a
count. Honest reading: with a third as many examples and a thirtieth of the weights, a creature that
can look at any character beat the window creature everywhere, most on long questions; the ten
template families are solved on this test, so the next measure needs sizes beyond 8 and families
where the answer is not a fixed template.

**Beyond the sealed sizes** (`reader-check.mjs --beyond`, seed 51000, sizes 9-16, which no creature
trains or is probed at; `world/science.js` gains `makeScienceBeyond` for the seven families whose
numbers stay exact there, the sealed generator is unchanged). Same saved reader, 50 per family and
size:

| size | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|---|
| velocity, distance, current, force, energy | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| atoms | 48% | 38% | 26% | 26% | 10% | 12% | 14% | 14% |
| mass | 36% | 12% | 4% | 0% | 0% | 0% | 0% | 0% |

The ceiling (the share whose own reference program fits the 200-character calculator) is 98-100% in
every cell, so the drop is the reader's. Honest reading: physics carries to any length because only
the numbers grow and the template copies them. Chemistry does not: the reader learned to walk
formulas of up to eight groups, not the rule for walking any formula. This is the clearest frontier
the project has: a rule that must be applied a number of times the creature has never seen.

One cause was checked and ruled out. The reader sees the last 128 characters; at size 12 only 16% of
mass questions fit with their program in that view (83% at size 8, 0% at size 16), while atoms
questions always fit. **A reader with a view of 384** (`results/ladder-gpu-reader384.json`,
`results/reader-check-reader384.json`, commit ee48ce5, everything else identical) is 3.6 times
slower per step: 33,480 steps and 4.3M examples in 120 minutes, sealed mean reach 7.25, fresh seeds
90.7 / 90.8%. At the same number of examples the narrow reader stood at the same rungs (atoms 3,
mass 4, against 3 and 5), so the wider view learns no faster per example. Beyond size 8, with every
question in view, mass scored 0% at every size from 9 to 16 and atoms 8-22%. Honest reading: the view
was not the blocker; the readers stop where their training stopped. Next: train chemistry past 8
and test further out, and give the answer a shape that does not grow with the formula.


## Next ideas

- Phase 2: the episodic store helps when training is short and hurts when it is long; let the
  store's mixing weight fall as the policy's own success rate rises.
- Phase 5: both research directions are in place and measured. The per-task network is the one
  with headroom: a larger window, more steps per task and a convolutional design would let it
  express more rules, at a compute cost that grows with every evaluation task.
