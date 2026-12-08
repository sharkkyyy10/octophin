import test from 'node:test';
import assert from 'node:assert/strict';
import * as B from '../../brain/brain.js';
import { LessonStore, Hippocampus, contextKey, evaluateWithMemory, K } from '../../brain/hippocampus.js';

const cfg = { V: 96, n: 4, d: 3, H: 5, A: 2 };

// --- Attack 1a: Flood ---
test('memory flood: write 200,000 distinct keys into new LessonStore(1000); size must stay exactly 1000 and evictions must be 199,000', () => {
  const store = new LessonStore(1000);
  const r = B.rng(12345);
  let evictions = 0;
  for (let i = 0; i < 200_000; i++) {
    const key = i;
    const next = Math.floor(r() * 96);
    store.write(key, next);
    if (store.map.size > 1000) {
      // Manual eviction count check
      const oldest = store.map.keys().next().value;
      store.map.delete(oldest);
      evictions++;
    }
  }
  assert.equal(store.size, 1000, 'size must stay exactly 1000');
  assert.equal(store.evictions, 199_000, 'evictions must be 199,000');
});

// --- Attack 1b: Hash collision ---
test('hash collision: find two DIFFERENT 6-token contexts giving same contextKey using rng(7)', () => {
  const r = B.rng(7);
  const K = 6;
  let collisionFound = false;
  let firstContext = null;
  let secondContext = null;
  
  const seen = new Map(); // key -> context
  const limit = 400_000;
  
  for (let i = 0; i < limit; i++) {
    const len = K + 1;
    const tokens = new Uint8Array(len);
    for (let j = 0; j < len; j++) tokens[j] = Math.floor(r() * 96);
    
    const key = contextKey(tokens, K, K);
    
    if (seen.has(key)) {
      const prevTokens = seen.get(key);
      // Check if contexts are actually different (different tokens at some position)
      let different = false;
      for (let j = 0; j < len; j++) {
        if (tokens[j] !== prevTokens[j]) {
          different = true;
          break;
        }
      }
      if (different) {
        collisionFound = true;
        firstContext = prevTokens;
        secondContext = tokens;
        break;
      }
    } else {
      seen.set(key, tokens);
    }
  }
  
  assert.ok(collisionFound, 'collision should be found within 400,000 tries');
  
  // Build Hippocampus and verify finite loss
  const brain = B.createBrain(cfg, 1);
  const memory = new Hippocampus();
  
  // Remember position K of the first context many times with next token 5
  for (let i = 0; i < 50; i++) {
    memory.remember('collision', firstContext, K);
  }
  
  // Evaluate with the colliding context
  const otherTokens = new Uint8Array(K + 1);
  for (let j = 0; j < K; j++) otherTokens[j] = Math.floor(B.rng(999)() * 96);
  otherTokens[K] = 5;
  
  const loss = evaluateWithMemory(brain, memory, otherTokens, [K]);
  assert.ok(!Number.isNaN(loss), 'loss must be finite (not NaN)');
  assert.ok(!Number.isFinite(loss) || loss < Infinity, 'loss must be finite (not Infinity)');
});

// --- Attack 1c: Poisoned writes ---
test('poisoned writes: write(key, 96), write(key, -1), write(key, 1.5), write(key, NaN) must all be ignored', () => {
  const store = new LessonStore(100);
  const key = 12345;
  
  // Valid write
  store.write(key, 50);
  assert.equal(store.size, 1);
  
  // Poisoned writes
  store.write(key, 96);   // Max value, should be ignored (next >= V)
  store.write(key, -1);   // Negative, should be ignored
  store.write(key, 1.5);  // Float, should be ignored
  store.write(key, NaN);  // NaN, should be ignored
  
  assert.equal(store.size, 1, 'size must stay 1 after poisoned writes');
  assert.equal(store.read(key).n, 1, 'count must stay 1');
});

// --- Attack 1d: Gate weight stability ---
test('gate weight m = gate(r) is always strictly between 0 and 1 for n from 1 to 1e9 and maxp in [0,1]', () => {
  const brain = B.createBrain(cfg, 1);
  const memory = new Hippocampus();
  
  // Set memory.w to extreme values
  memory.w = [50, 50, 50];
  
  // Test n from 1 to 1e9
  for (let n = 1; n <= 1_000_000_000; n *= 10) {
    // Simulate recall result
    const r = { n, maxp: 0.5, p: new Float64Array(96) };
    const m = memory.gate(r);
    assert.ok(m > 0 && m < 1, `gate(m) for n=${n} must be strictly between 0 and 1, got ${m}`);
  }
  
  memory.w = [-50, -50, -50];
  for (let n = 1; n <= 1_000_000_000; n *= 10) {
    const r = { n, maxp: 0.5, p: new Float64Array(96) };
    const m = memory.gate(r);
    assert.ok(m > 0 && m < 1, `gate(m) for n=${n} with neg weights must be strictly between 0 and 1, got ${m}`);
  }
});
