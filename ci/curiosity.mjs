// Learning-progress curriculum (Phase 3). The next lesson is the one whose exam-A score moved
// fastest over its last k probes (absolute change per probe, so forgetting draws attention as
// well as learning), with probability epsilon of a uniformly random lesson instead.
export function progress(history, k = 3) {
  // history: exam-A scores of one lesson, oldest first
  if (history.length < 2) return Infinity; // never measured twice: worth a look
  const recent = history.slice(-(k + 1));
  return Math.abs(recent[0] - recent[recent.length - 1]) / (recent.length - 1);
}

export function chooseLesson(histories, { k = 3, epsilon = 0.1, rand = Math.random } = {}) {
  const n = histories.length;
  if (n === 0) throw new Error('no lessons to choose from');
  if (rand() < epsilon) return Math.min(n - 1, Math.floor(rand() * n));
  let best = 0, bestP = -1;
  for (let i = 0; i < n; i++) {
    const p = progress(histories[i], k);
    if (p > bestP) { bestP = p; best = i; }
  }
  return best;
}
