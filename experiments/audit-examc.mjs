// The sealed Exam C audit. Exam C is a keyed choice of training blocks that no decision ever
// reads (enforced by tests/examc.test.mjs); only this audit does, on a schedule. It scores the
// creature on exams A, B and C for every lesson seen so far. If selection were overfitting the
// exams it decides on, exam B would keep improving while exam C would not: `drift` is B minus C.
//
//   node experiments/audit-examc.mjs [--creature path/to/creature.bin]
import * as B from '../brain/brain.js';
import { args, commit, round, writeResult } from './lib.mjs';

const a = args();
const C = await import('../ci/common.mjs');
const creature = C.loadCreature(a.creature);
if (!creature) { console.error('no creature'); process.exit(1); }
const stages = C.loadStages();
const upTo = Math.min(creature.meta.stage, stages.length - 1);
const brain = creature.hemis[creature.meta.awake];
const bpc = (st, pos) => (pos.length ? round(B.evaluate(brain, st.tokens, pos) / Math.LN2) : null);
const lessons = [];
for (let s = 0; s <= upTo; s++) {
  const st = stages[s];
  if (st.warmup) continue;
  const A = bpc(st, st.examA), Bx = bpc(st, st.examB), Cx = bpc(st, st.examC);
  lessons.push({ lesson: st.name, examA: A, examB: Bx, examC: Cx, examCChars: st.heldC.reduce((t, [x, y]) => t + y - x, 0), drift: Cx === null ? null : round(Bx - Cx) });
}
const r = {
  name: 'Exam C audit', date: new Date().toISOString(), commit: commit(), generation: creature.meta.gen, lessons,
  note: 'Exam C was carved from training blocks on 2026-12-24; generations before that had trained on its alice blocks, so it is clean from generation 9 on.',
};
writeResult('-examc-audit', r);
console.log(JSON.stringify(r, null, 1));
