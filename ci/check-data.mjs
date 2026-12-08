// Verifies the committed curriculum: every lesson in creature.config.json is in
// data/manifest.json in the same order, every file exists with the recorded SHA-256,
// and every examined lesson is long enough to hold out two honest exams.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { ROOT, SETTINGS, loadStages, log } from './common.mjs';

const manifest = JSON.parse(fs.readFileSync(path.join(ROOT, 'data', 'manifest.json'), 'utf8'));
const problems = [];
if (manifest.stages.length !== SETTINGS.curriculum.length) problems.push('manifest and config list a different number of lessons');
manifest.stages.forEach((s, i) => {
  const c = SETTINGS.curriculum[i];
  if (!c || c.name !== s.name || c.file !== s.file || !!c.warmup !== !!s.warmup) problems.push(`lesson ${i} differs between manifest and config`);
  const file = path.join(ROOT, 'data', s.file);
  if (!fs.existsSync(file)) { problems.push(`missing data/${s.file}`); return; }
  const h = crypto.createHash('sha256').update(fs.readFileSync(file)).digest('hex');
  if (h !== s.sha256) problems.push(`data/${s.file} does not match its recorded SHA-256`);
});
if (problems.length) { for (const p of problems) console.error('data:', p); process.exit(1); }
const stages = loadStages();
for (const st of stages) log(`lesson ${st.name}: ${st.tokens.length} chars, ${st.warmup ? 'warm-up' : `${st.heldChars} held out`}`);
log('curriculum OK');
