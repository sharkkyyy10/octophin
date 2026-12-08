// Keeps the release list small: the newest `keep` generation releases plus every 10th
// generation, forever. Deletes the others and their tags. lineage.json keeps the full
// family tree, so nothing about the creature's history is lost.
//
//   GH_TOKEN=... GITHUB_REPOSITORY=owner/repo node ci/prune-releases.mjs --keep 60
import { args, log } from './common.mjs';

export function genOf(tag) {
  const m = /^gen-(\d+)(?:-night-(\d+))?$/.exec(tag);
  return m ? { gen: Number(m[1]), night: m[2] ? Number(m[2]) : 0 } : null;
}

// Pure decision: which tags to delete, given all release tags.
export function choosePrune(tags, keep = 60) {
  const ours = tags.map((t) => ({ t, g: genOf(t) })).filter((x) => x.g)
    .sort((x, y) => (y.g.gen - x.g.gen) || (y.g.night - x.g.night));
  const kept = new Set(ours.slice(0, keep).map((x) => x.t));
  for (const x of ours) if (x.g.gen % 10 === 0 && x.g.night === 0) kept.add(x.t);
  return ours.filter((x) => !kept.has(x.t)).map((x) => x.t);
}

async function gh(method, url, token) {
  const res = await fetch(`${process.env.GH_API_BASE || 'https://api.github.com'}${url}`, {
    method, headers: { Authorization: `Bearer ${token}`, Accept: 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28' },
  });
  if (!res.ok && res.status !== 404) throw new Error(`${method} ${url}: ${res.status}`);
  return res.status === 204 || method === 'DELETE' ? null : res.json();
}

export async function main() {
  const a = args();
  const token = process.env.GH_TOKEN, repo = process.env.GITHUB_REPOSITORY;
  if (!token || !repo) throw new Error('GH_TOKEN and GITHUB_REPOSITORY are required');
  const releases = [];
  for (let page = 1; page <= 50; page++) {
    const batch = await gh('GET', `/repos/${repo}/releases?per_page=100&page=${page}`, token);
    releases.push(...batch);
    if (batch.length < 100) break;
  }
  const doomed = new Set(choosePrune(releases.map((r) => r.tag_name), Number(a.keep || 60)));
  for (const r of releases) {
    if (!doomed.has(r.tag_name)) continue;
    await gh('DELETE', `/repos/${repo}/releases/${r.id}`, token);
    await gh('DELETE', `/repos/${repo}/git/refs/tags/${encodeURIComponent(r.tag_name)}`, token);
  }
  log(`releases: ${releases.length}, pruned ${doomed.size}`);
}

if (process.argv[1] && process.argv[1].endsWith('prune-releases.mjs')) await main();
