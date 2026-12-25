# Octophin

Octopus arms, dolphin sleep, a public lineage. It learns from the people who lend it a minute.

**Live:** https://octophin.shantpaulchanditala.workers.dev · **Code, weights and every exam score:** this repository and its [releases](https://github.com/sharkkyyy10/octophin/releases)

![The Octophin dashboard: live stats, growth chart and lineage](docs/screenshot.png)

Octophin is a small, open, character-level language creature:

- **Octopus arms.** A mixture of expert networks ("arms") and a gate that decides which arm to trust. Each arm is one contiguous slice of weights, so a visitor's browser can train one arm and send just that arm (about 46 KB). Busy arms split into twins without changing what the creature knows.
- **Dolphin sleep.** Two hemispheres. One evolves by day; at night the other replays every lesson so far while copying the awake one, and they may swap.
- **Evolution in CI.** Four times a day GitHub Actions trains three mutants for 15 minutes each and keeps a child only if it is measurably smarter on secret exams. Every generation is a GitHub Release; the release history is the lineage.
- **Visitors feed it**, opt-in only: 60 seconds of one browser trains one arm, and the update is merged only if it improves the secret exams without hurting anything learned before.

The mission is an open, crowd-grown creature that keeps learning without forgetting, as a measurable step toward general intelligence. There are no guarantees: every step below has a pass/fail gate, and failures are published.

## Measured so far

Every number here comes from a committed file in [`results/`](results/) or from a release asset. Bits per character: lower is smarter.

### The creature

Generation 1 was born on 2026-12-08 (release [`gen-1`](https://github.com/sharkkyyy10/octophin/releases/tag/gen-1)): 3 arms, 104,259 parameters per hemisphere. It is still on its warm-up lesson, a 1,750-character seed text that it is examined on and has memorised: exam B fell from 6.598 to 0.006 bits per character. That number measures memorisation, not skill; the creature moves on to its first book once its warm-up score stops improving, and feeding opens then. Its sample text is still letter soup.

### The roadmap gates

Short runs of each experiment, plus the full run where noted; the full versions run weekly in [`experiments.yml`](.github/workflows/experiments.yml). Each failed gate was re-run with one changed idea, recorded in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

| Gate | Result | Status |
|---|---|---|
| 1. Never forget | With rehearsal scarce for both arms (10% replay), memory v1 (episodic store + weight protection) ended every earlier book at its best (worst ratio 1.000), while the replay-and-sleep control v0 forgot up to 1.9%. In the first run, with 30% replay, neither arm forgot alice at all, a tie the gate could not pass. | pass |
| 2. A world | With a sense of direction (four inputs: does each move shorten the breadth-first way to the current subgoal?), the action head solved 83% of held-out levels with the episodic store in the full run (60,000 episodes), above the 80% threshold. The same head **without** the store solved 95%, so at this budget the store hurts; in the quick run it helped (81% against 50%). The first run, without the sense, solved 22%. | pass |
| 3. Curiosity | The learning-progress curriculum reached the fixed-order twin's final mean exam B (3.071) with 69% of the twin's compute, against a 70% threshold; it finished at 2.944. A narrow pass in a short run. | pass |
| 4. Learning to learn | On held-out synthetic languages, steps to learn fell from 415 to 80 (81%) over 50 generations of an evolving plasticity rule. The frozen-rule control, with the same lineage and weight inheritance, fell from 415 to 245 (41%). The margin is 40 points. | pass |
| 5. Abstraction | ARC-AGI-2 public evaluation: the learned prior solves 1 of 120 tasks, uniform search 0 (same budget of 60 checks); the gate needs a margin of 5. Five re-runs: object primitives; learners that infer each task's rule from its own pairs (local rules, completion, crop, split, scaling, decision trees); voting across the 8 rotations and reflections; learners that combine (a shape stage, then a content learner); and a small network trained on each task's own pairs at solve time, with rotations, recolourings and leave-one-out validation. Training tasks with a program rose from 60 to 350 of 1,000, but the evaluation score did not move. | fail |
| 6. Scale the swarm | A simulated swarm with 3 cheaters per round ended at the same exam B (3.391) with or without reputation and re-checks: the exam gate rejected the poisoned updates in both runs. The real gate needs 8 weeks of live contributions. | pending |

**The Shannon scoreboard.** No model can beat the true entropy of its source, but every better model is a tighter estimate of it, so the race is public: Octophin against the best general-purpose compressors on its own secret exam-B text, each compressor given the training text as context and charged only for the exam ([`results/shannon.json`](results/shannon.json), `node experiments/shannon.mjs`). Generation 7 on Alice: Octophin 2.806 bits per character, deflate at maximum level 2.857 (beaten), Brotli at maximum quality 2.367 (not yet; Brotli also carries a built-in dictionary of English).

**Capacity.** Arms can now grow from 96 to 128 hidden units (the widest that keeps one arm update inside the relay's limit) and the creature may grow up to 24 arms. Widening keeps every prediction unchanged at birth, and only non-control mutants widen, so a wider creature survives only by doing better on the secret exams. At equal compute (3 minutes on Alice, [`results/capacity.json`](results/capacity.json)) the wider creature scored 2.941 bits per character on exam B against 3.002, despite 24% fewer steps; on exam A it was level (2.874 against 2.868).

The WebGPU arm kernels match the JavaScript path to 3×10⁻⁷ on fixtures (forward and backward). Open `/gpu-check.html` on the live site to check your own browser.

## Teach it with your own model

Anyone can let a language model of their choice write lessons for Octophin: a model running on
your own machine, or any hosted API you have access to. Everything runs locally; your key goes only
to your teacher, and our side stays a free relay.

```bash
# a local model server with a chat-completions endpoint
node tools/teach.mjs --base http://127.0.0.1:11434/v1 --model <model> --label local:my-model
# a hosted API: name the environment variable that holds your key
node tools/teach.mjs --base <api base url> --model <model> --key-env MY_API_KEY
# options: --protocol chat|messages  --header "Name: value"  --persona "..."  --seconds 60  --dry-run
```

The teacher writes original prose in the style of the current book; one arm learns from it on
your machine; the update and the lesson text go to the relay. CI re-trains the update from that
text and must get identical numbers, refuses any lesson that contains exam text, and then the
usual secret-exam gate decides. Check your provider's terms before using its outputs to train a
model; a local open-weight model is the simplest choice.

**From your editor:** `tools/mcp.mjs` is an MCP server (stdio, no dependencies). Register it with
any MCP-capable editor or assistant (`{"command": "node", "args": ["<repo>/tools/mcp.mjs"]}`) and
it gains two tools: `octophin_status` and `octophin_teach`.

**The exams stay out of reach.** Teachers can never write exam material: whoever writes the exam
could write one their own updates ace. The exams grow the honest way, as new public-domain books
join the curriculum through a reviewed pull request, each with its own secret held-out blocks.

## How it works

```
 visitor's browser --opt-in--> POST /api/update --> edge worker (Cloudflare) --> D1 queue (3-day TTL)
        ^                                                |  GET /api/updates, POST /api/ack (token)
        |  GET /api/status, /live/creature.bin, ...      v
        +--------- edge worker <-- latest GitHub Release <-- GitHub Actions
                                    DAY x4:   fetch, merge, 3 mutants (15 min), select, release
                                    NIGHT x1: fetch, merge, sleep (25 min), release
```

- [`brain/brain.js`](brain/brain.js) is the model: pure JavaScript with zero dependencies, run unchanged by Node in CI and by browsers.
- [`ci/`](ci/) holds the cycle: exams, evolution, selection, the browser-update gate, sleep and packaging.
- [`worker/index.js`](worker/index.js) is the edge relay. It does no training. It serves the site, queues updates and proxies `/live/*` to the latest release, so CI never needs Cloudflare credentials.
- [`site/`](site/) is the dashboard (Vite + TypeScript). Feeding runs in a module Web Worker.

**Exams that cannot be gamed.** Each book is cut into 2,000-character blocks, and a secret key holds out 15% of them. Training, sleep and browsers never see those blocks. They alternate between exam A (decisions) and exam B (confirmation and reporting). A browser update must gain on A, must not lose on B, must not make any earlier lesson worse, and must gain consistently across both exams. An insider who memorised exam A is caught by exam B ([`tests/merge-gate.test.mjs`](tests/merge-gate.test.mjs)).

**The evolved genome.** The creature's architecture can now be data: a genome is a short program over vector registers (matrix products, sums, products, tanh, sigmoid gates, loops for depth on demand, and a fast-weight memory that changes while it reads; the program itself is fixed while it runs and changes only between generations), run by a small frozen machine ([`brain/vm.js`](brain/vm.js)) and trained by backpropagation through whatever program it currently is. Evolution rewrites the program itself ([`brain/genome-evolve.js`](brain/genome-evolve.js): insert, delete, duplicate, wrap in a loop, new weight blocks, fast memory, crossover) and a MAP-Elites archive keeps the best genome of each kind, so strange architectures survive long enough to matter. The glass is built in: a genome is plain data, every index is bounded, every run has a gas limit that loop headers and wide matrix steps also pay into, and the machine has no access to anything outside its own arrays, so a mutant can be useless but cannot escape. First quick run ([`results/genome.json`](results/genome.json)): after 60 candidates, judged on training text only, the best genome scored 2.650 bits per character on exam B against 2.707 for the hand-written brain with 90 s of training each, with 10,464 parameters against 104,259. This is not a matched comparison: the genome's 240 s of architecture search is not counted, and the two used different learning rates, batch sizes and scoring windows. The winner is a short plain program without loops or memory, so this shows a small evolved network learning faster at tiny compute, not yet self-invented structure winning; the long runs are where loops and memory get their chance. The full run ([`results/genome-full.json`](results/genome-full.json)) widened the gap (2.675 against 3.416 after 900 s each), but mostly because the large hand-written brain overfits the small lesson; even at its best moment it stays about 0.15 bits per character behind the genome on exam A, and a size-matched hand-written brain (11,067 parameters) does not overfit but stays about 0.13 behind, so the evolved wiring itself helps (one seed, one lesson).

**Self-play: learning without human text.** A graded curriculum of tasks (capped at a top level per family) with exact answers (addition, reversal, sorting, counting; [`world/selfplay.js`](world/selfplay.js)) and a Goldilocks controller that keeps each family where the creature succeeds about half the time, climbing after successes and falling back after failures. First quick run ([`results/selfplay.json`](results/selfplay.json), 4 minutes each, same compute including probes): the Goldilocks creature solved 12.4% of a sealed test (fixed seed, never used for decisions) against 2.4% for a twin practising uniformly random difficulty, and its sealed score peaked at 13.8% mid-run before ending at 12.4% (from 4.8% at the first checkpoint). Almost everything it solves is short (sorting 2 digits 90%, counting 2 characters 70%, one-digit addition 50%, reversing 2 characters 20%), with a little counting at 4 characters (20%) and 8 (10%); reversal, sorting and addition beyond the shortest length are 0%, so there is no real length generalisation yet.

**The genome species** lives beside the creature: every night after sleep, ten more minutes of genome evolution on the current book ([`ci/genome-cycle.mjs`](ci/genome-cycle.mjs)), steered by training text only, with the best genome's exam-B score in the public lineage.

**Protecting the ruler.** Every public accept/reject leaks a sliver of information about the exams it was decided on, so over many cycles selection itself could overfit them. Two defences: gate decisions see the gain on exam A through a little keyed Laplace noise (Thresholdout-style; reported scores stay exact), and a sealed **exam C**, about 5% of each book's training blocks chosen by a separate key, is removed from training and read by no decision (a test enforces it), only by a scheduled audit (`node experiments/audit-examc.mjs`, [`results/examc-audit.json`](results/examc-audit.json)). If exam B keeps improving while exam C stalls, the gate is being gamed. Exam C was sealed on 2026-12-24: generation 8 still scored 1.88 bits per character on it against 2.81 on exam B, because those blocks were training text until then; the gap should close from generation 9 on.

**Red team.** Every attack on the relay, the gate, the creature-file reader, the memory and the world is a regression test in [`tests/attacks/`](tests/attacks/); [`docs/ATTACK_PLAN.md`](docs/ATTACK_PLAN.md) lists them and the flaws they found and fixed: four in the reader, two in the relay, a memory gate that could shut the brain out, and reward shaping that paid for circling.

**Safety rules, enforced in code.** The creature pauses itself when exam B suddenly *improves* by more than 0.5 bits per character in one step (a surprise worth a human look), or when its sample contains a URL; the first generation, first browser merge and first night on a new book are expected to jump and are exempt. While paused, the creature changes nothing, but feeding stays open and updates wait in the queue; only a person can resume it (the day cycle's `resume` input). It never changes its own pipeline and has no network access. Disabling the two cycle workflows stops all growth.

## Honest limits

- It is tiny: about 100,000 parameters per hemisphere, trained on five texts. It writes letter patterns, not sense.
- Most gate results above come from short runs; weekly full runs may change them. Gate 3's pass is within one percentage point of its threshold.
- Gate 2's sense of direction is computed from the map by breadth-first search: the creature still has to learn what to do with it (order of key and door, how to push), but the hard search is given to it.
- The pause rule skips the warm-up lesson and the first generation of each new book, where a big drop is expected. Measured: generation 1 went from 6.60 to 0.005 bits per character on the warm-up text it memorises, and the warm-up creature scored 16.5 on alice before its first alice child reached 3.0.
- Gate 4's "learning to learn" uses small synthetic languages, and part of the measured speed-up may come from the evolved rule acting as a larger effective learning rate.
- An insider who knows `EXAM_SEED` could pass every gate. A coalition controlling many addresses could fill the update queue for up to three days, delaying honest feeders, but it cannot change the creature without passing the exams.
- The browser feed trains on the JavaScript path; the WebGPU kernels are verified but not yet used for feeding.

## Privacy

Nothing runs on your device until you click **Feed**. A feed sends one quantised arm update: the generation, hemisphere, arm, numbers, and the random seed and step count that let CI re-run it to check it. It also sends an anonymous random key kept in your browser, so that updates can be weighted by their track record. The relay keeps a salted hash of your address for one hour, for rate limiting, and deletes queued updates within three days.

## Development

Requires Node 22.13 or newer, npm, git, curl and bash.

```bash
bash scripts/setup.sh        # once: site dependencies and the Playwright browser
bash scripts/check.sh        # the quality gate: tests, attacks, one full creature cycle, site checks, deploy dry run
node scripts/dev-relay.mjs   # the edge worker on 127.0.0.1 with SQLite
node experiments/phase1.mjs --quick   # any roadmap experiment, short version
```

The curriculum (Project Gutenberg #11, #1342, #1228 and the first 1.5 million characters of #100) was downloaded once from Gutenberg mirrors and is committed with SHA-256 checksums. The ARC-AGI-2 public data is committed under its Apache 2.0 licence in [`data/arc/`](data/arc/).

## Prior art

Octophin builds on others' work, credited here:
- **Training in volunteers' browsers:** MLitB (Meeds, Welling et al., NeurIPS 2014 demo); JSDoop (Morell, Camero and Alba, IEEE Access 2019); DistML.js (2024).
- **Decentralised training at scale:** Pluralis Research, Prime Intellect (INTELLECT-1) and Nous Research. Epoch AI notes that their largest runs used about 1,000× less compute than frontier models.
- **Fast and slow dual-memory continual learning:** CLS-ER (Arani, Sarfraz and Zonooz, ICLR 2022) and DualNets (Pham, Liu and Hoi, 2021). Sleep-inspired replay against forgetting: Bazhenov, Delanois and Krishnan.
- **Function-preserving growth:** Net2Net (Chen, Goodfellow and Shlens, 2015).

We did not find prior work that combines the following:
- hemispheres that swap between browser-fed daytime learning and CI-run night consolidation;
- growth by splitting the busiest arm, driven by evolution in public CI;
- a $0 design in which CI is the evolution engine and the release history is the lineage;
- a poisoning defence with no trusted training server.

## Licence

MIT. See [LICENSE](LICENSE). To cite Octophin, see [CITATION.cff](CITATION.cff).
