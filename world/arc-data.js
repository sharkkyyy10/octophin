// ARC-AGI-2 data access. Training code gets only the public training set; the public
// evaluation set has its own loader, used only by the Phase 5 evaluation step.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', 'data', 'arc');
export const reads = [];

export function loadTraining() {
  reads.push('training');
  return JSON.parse(fs.readFileSync(path.join(DIR, 'training.json'), 'utf8'));
}

export function loadEvaluation() {
  reads.push('evaluation');
  return JSON.parse(fs.readFileSync(path.join(DIR, 'evaluation.json'), 'utf8'));
}
