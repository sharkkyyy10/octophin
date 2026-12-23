# Attack plan

Every input Octophin accepts, who controls it, and the attacks run against it. Each attack is a
test in `tests/attacks/` that passes while the defence holds. Attacks run only against a local
relay (`scripts/dev-relay.mjs` on 127.0.0.1) and the project's own scripts, never a live host.

## Inputs

| Input | Controlled by | Reaches | Defence |
|---|---|---|---|
| `POST /api/update` body | anyone | D1 queue, then `ci/merge-updates.mjs` | size limits, strict field validation, only five fields stored, per-address rate limit, queue cap |
| `GET /api/updates`, `POST /api/ack` | holder of `RELAY_TOKEN` | the queue | constant-length hash comparison of the bearer header, strict decimal ids |
| `GET /live/<file>` path | anyone | GitHub Release download | fixed allow-list of four file names |
| `GET /api/status` | anyone | the latest `status.json` | read-only, cached for 60 s |
| queued update contents | anyone (via the relay) | the awake hemisphere | generation and hemisphere match, arm range, exact size, scale bound, norm clip, coordinate-wise median (3+), exam A gain, no exam B loss, no lesson forgotten, A/B consistency |
| `creature.bin` | CI jobs, release assets | CI and every browser | header and size checks, config range, exact parameter count, finite weights, safe names |
| `lineage.json`, `status.json` | CI | the site | field-by-field parsing, text inserted with `textContent` only |
| `lesson.txt` | CI | browsers | built from training blocks only (exam blocks never leave CI) |

## Results of the first round

| Attack | File | Result |
|---|---|---|
| Malformed updates (wrong types, out-of-range arm, `1e309` scale, 50,000-deep nesting, arrays, scalars) | `relay.test.mjs` | held (400, never 500) |
| Generation `2^70` passes `Number.isInteger` | `relay.test.mjs` | **succeeded**; fixed with `Number.isSafeInteger` |
| Oversized body, lying `content-length` | `relay.test.mjs` | held (413) |
| Extra fields and `__proto__` keys | `relay.test.mjs` | held (only five fields stored) |
| Flood from one address | `relay.test.mjs` | held (429 after ten an hour) |
| Token variants (case, prefix, truncation) | `relay.test.mjs` | held (401) |
| `ack` with injection strings and `1e3`-style ids; misleading `deleted` count | `relay.test.mjs` | **succeeded** (count reported requested ids, `1e3` accepted); fixed: strict decimal ids, real deletion count |
| Queue exhaustion | `relay.test.mjs` | held (503 at 2,000) |
| `/live` path tricks | `relay.test.mjs` | held (404; dot segments resolve to the site itself) |
| Poisoned majority owning the median (3 gradient-ascent vs 2 honest) | `gate.test.mjs` | held (rejected) |
| Nine identical sybil updates | `gate.test.mjs` | held (rejected) |
| Maxed-out update at the largest scale | `gate.test.mjs` | held (clipped, rejected) |
| Wrong hemisphere, missing arm, zero scale | `gate.test.mjs` | held |
| Insider who memorised exam A | `merge-gate.test.mjs` | held (inconsistent) |
| `creature.bin` hemisphere outside the data | `deserialiser.test.mjs` | **succeeded** (silently truncated); fixed |
| Config that does not match the parameter count (giant allocation later) | `deserialiser.test.mjs` | **succeeded**; fixed |
| Hemisphere named `__proto__` | `deserialiser.test.mjs` | **succeeded**; fixed |
| NaN or infinite weights | `deserialiser.test.mjs` | **succeeded**; fixed |
| Lineage strings with markup | site e2e | held (rendered as text) |
| Episodic store flooded with 200,000 distinct contexts | `memory.test.mjs` | held (capped, least recently used evicted) |
| Colliding context hashes | `memory.test.mjs` | held (loss stays finite) |
| Memory gate pushed to its extremes | `memory.test.mjs` | **succeeded** (the mixing weight reached exactly 1, shutting the brain out); fixed by clamping to [0.001, 0.999] |
| Poisoned store writes (out-of-range, fractional, NaN) | `memory.test.mjs` | held (ignored) |
| Circling for shaped reward in the grid world | `world.test.mjs` | **succeeded** (loops far from the target paid); fixed: shaping is the plain change in distance |
| Invalid actions, walled-in goals, stuck boxes, finished levels | `world.test.mjs` | held |
| Teacher lesson that copies held-out exam text | `teach.test.mjs` | held (every 32-character window checked against the hidden blocks; refused, sender banned) |
| Teacher update whose numbers do not come from its lesson | `teach.test.mjs` | held (CI re-trains from the lesson text and seed) |
| Teacher lesson without a seed, a flood of teacher lessons | `teach.test.mjs`, `merge-updates.mjs` | held (refused as unverifiable; at most 20 re-checks per cycle, the rest refused, never merged unchecked) |

## Known limits

- Adaptive overfitting: every public verdict leaks a little about exams A and B. Gate decisions
  now see the exam-A gain through keyed Laplace noise (scale 0.005 bits per character), and the
  sealed exam C audit measures whether exam B is drifting away from unseen text.

- An insider who knows `EXAM_SEED` can train on both exams and pass every gate. The seed is a
  repository secret; rotating it would change the exams, so it never changes after generation 1.
- A coalition that controls most addresses can fill the queue for up to three days (2,000 updates)
  and so delay honest feeders. It cannot change the creature without passing the exams.
- Rate limits use a salted hash of the address per hour; addresses behind one NAT share a limit.
