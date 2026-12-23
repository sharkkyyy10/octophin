import zlib from 'node:zlib';

/**
 * Shannon scoreboard experiments.
 * 
 * Exports:
 * 1. compressedBits(text, method): returns compressed length in bits.
 *    - 'deflate': zlib.deflateRawSync with level 9.
 *    - 'brotli': zlib.brotliCompressSync with quality 11, window 24, text mode, size hint.
 *    - Other: throws Error('unknown method').
 * 2. conditionalBpc(context, text, method): (compressedBits(context + text) - compressedBits(context)) / text.length
 * 3. spansText(text, ranges): returns slices joined by '\n' (empty string if no ranges).
 * 4. scoreboard({ trainText, examText, creatureBpc }): returns analysis object.
 */

export function compressedBits(text, method) {
  const buf = Buffer.from(text, 'latin1');
  if (method === 'deflate') {
    const compressed = zlib.deflateRawSync(buf, { level: 9 });
    return compressed.length * 8;
  } else if (method === 'brotli') {
    const compressed = zlib.brotliCompressSync(buf, {
      params: {
        [zlib.constants.BROTLI_PARAM_QUALITY]: 11,
        [zlib.constants.BROTLI_PARAM_LGWIN]: 24,
        [zlib.constants.BROTLI_PARAM_MODE]: zlib.constants.BROTLI_MODE_TEXT,
        [zlib.constants.BROTLI_PARAM_SIZE_HINT]: buf.length
      }
    });
    return compressed.length * 8;
  } else {
    throw new Error('unknown method');
  }
}

export function conditionalBpc(context, text, method) {
  const contextBits = compressedBits(context, method);
  const combinedBits = compressedBits(context + text, method);
  return (combinedBits - contextBits) / text.length;
}

export function spansText(text, ranges) {
  if (!ranges || ranges.length === 0) {
    return '';
  }
  return ranges
    .map(([start, end]) => text.slice(start, end))
    .join('\n');
}

export function scoreboard({ trainText, examText, creatureBpc }) {
  const deflate = conditionalBpc(trainText, examText, 'deflate');
  const brotli = conditionalBpc(trainText, examText, 'brotli');
  
  // Round to 4 decimal places
  const deflateRounded = +deflate.toFixed(4);
  const brotliRounded = +brotli.toFixed(4);
  const creatureBpcRounded = +creatureBpc.toFixed(4);

  const beats = {
    deflate: creatureBpcRounded < deflateRounded,
    brotli: creatureBpcRounded < brotliRounded
  };

  // Determine best: lowest value. Tie-breaker: order ['creature', 'deflate', 'brotli']
  const values = [creatureBpcRounded, deflateRounded, brotliRounded];
  const names = ['creature', 'deflate', 'brotli'];
  
  let bestName = names[0];
  let bestValue = values[0];
  
  for (let i = 1; i < names.length; i++) {
    if (values[i] < bestValue) {
      bestValue = values[i];
      bestName = names[i];
    }
  }

  return {
    examChars: examText.length,
    creatureBpc: creatureBpcRounded,
    deflate: deflateRounded,
    brotli: brotliRounded,
    beats,
    best: bestName
  };
}

// CLI entry point
if (process.argv[1] && process.argv[1].endsWith('shannon.mjs')) {
  import('../brain/brain.js').then(({ decode, evaluate }) => {
    import('../ci/common.mjs').then(({ loadStages, loadCreature }) => {
      import('./lib.mjs').then(({ writeResult, commit }) => {
        const stages = loadStages();
        const creatureArgIndex = process.argv.indexOf('--creature');
        const creatureName = creatureArgIndex !== -1 ? process.argv[creatureArgIndex + 1] : undefined;
        const creature = loadCreature(creatureName);

        if (!creature) {
          console.log('no creature');
          process.exit(1);
        }

        const stageIndex = Math.min(creature.meta.stage, stages.length - 1);
        const st = stages[stageIndex];
        const brain = creature.hemis[creature.meta.awake];
        const text = decode(st.tokens);
        const trainText = spansText(text, st.train);
        const examText = spansText(text, st.heldB);
        const creatureBpc = +(evaluate(brain, st.tokens, st.examB) / Math.LN2).toFixed(4);

        const r = {
          name: 'Shannon scoreboard',
          date: new Date().toISOString(),
          commit: commit(),
          lesson: st.name,
          generation: creature.meta.gen,
          ...scoreboard({ trainText, examText, creatureBpc })
        };

        writeResult('-shannon', r);
        console.log(JSON.stringify(r, null, 1));
      }).catch((e) => { console.error(e); process.exitCode = 1; });
    }).catch((e) => { console.error(e); process.exitCode = 1; });
  }).catch((e) => { console.error(e); process.exitCode = 1; });
}
