// symmetry.js — rewrite a science question into other questions that must have the same answer
// (a known invariance of the task, like flipping an ARC grid). Used at test time: the creature
// answers every form and the most common answer wins, without any answer key.
//   gcd a b = gcd b a              force m a = force a m          velocity u a t = velocity u t a
//   solve k b c = solve -k -b -c   mod x y = mod x+y y            current V R = current 2V 2R
//   atoms / mass: the formula's groups in another order
// pow, prime, distance and energy have no rewrite here and keep only the original question.

const GROUP = /\([^()]*\)\d*|[A-Z][a-z]?\d*/g;
const shuffle = (xs, rand) => { const a = xs.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };

// The original question first, then up to `count - 1` distinct rewrites with the same answer.
export function variants(q, rand, count = 4) {
  const sp = q.indexOf(' ');
  const f = q.slice(0, sp), args = q.slice(sp + 1, -1).split(' ');
  const n = args.map(Number);
  const make = (...xs) => `${f} ${xs.join(' ')}=`;
  const out = [q];
  const add = (v) => { if (out.length < count && !out.includes(v)) out.push(v); };
  if (f === 'gcd' || f === 'force') add(make(n[1], n[0]));
  if (f === 'velocity') add(make(n[0], n[2], n[1]));
  if (f === 'solve') add(make(-n[0], -n[1], -n[2]));
  if (f === 'mod') for (let k = 1; out.length < count && k <= 3; k++) add(make(n[0] + k * n[1], n[1]));
  if (f === 'current') for (let k = 2; out.length < count && k <= 4; k++) add(make(k * n[0], k * n[1]));
  if (f === 'atoms' || f === 'mass') {
    const formula = args[args.length - 1], groups = formula.match(GROUP) || [];
    for (let tries = 0; out.length < count && tries < 12; tries++) {
      const g = shuffle(groups, rand).join('');
      add(f === 'atoms' ? make(args[0], g) : make(g));
    }
  }
  return out;
}

// Most common non-null answer; ties go to the earliest (the original question's answer first).
export function majority(answers) {
  const counts = new Map();
  for (const x of answers) if (x !== null && x !== undefined) counts.set(x, (counts.get(x) || 0) + 1);
  let best = null, bc = 0;
  for (const [x, c] of counts) if (c > bc) { best = x; bc = c; }
  return best;
}
