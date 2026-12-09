#!/usr/bin/env node
// Teach Octophin with a language model of your choice (runs entirely on your machine).
//
//   node tools/teach.mjs --base http://127.0.0.1:11434/v1 --model <local model>
//   node tools/teach.mjs --base <api url> --model <model> --key-env MY_API_KEY [--protocol messages]
//
// Options: --chars 6000  --seconds 60  --label <name shown in the lineage>  --relay <url>  --dry-run
//          --header "Name: value" (repeatable; for providers that need extra headers)
//          --persona "a character for the teacher, for example a gleeful mad scientist"
// Your API key is read from the environment variable you name and is only sent to your teacher.
import { teach } from './teach-lib.mjs';

const argv = process.argv.slice(2);
const opt = (k, d) => { const i = argv.indexOf(`--${k}`); return i >= 0 && argv[i + 1] && !argv[i + 1].startsWith('--') ? argv[i + 1] : d; };
const flag = (k) => argv.includes(`--${k}`);

if (flag('help') || !opt('base') || !opt('model')) {
  console.log('usage: node tools/teach.mjs --base <teacher url> --model <name> [--key-env VAR] [--protocol chat|messages] [--chars 6000] [--seconds 60] [--label name] [--dry-run]');
  process.exit(flag('help') ? 0 : 2);
}
const keyEnv = opt('key-env');
const headers = {};
argv.forEach((a, i) => { if (a === '--header' && argv[i + 1]) { const [k, ...v] = argv[i + 1].split(':'); if (k && v.length) headers[k.trim()] = v.join(':').trim(); } });
try {
  const r = await teach({
    relay: opt('relay'), protocol: opt('protocol', 'chat'), base: opt('base'), model: opt('model'),
    key: keyEnv ? process.env[keyEnv] : undefined, headers, label: opt('label'), persona: opt('persona'),
    chars: Number(opt('chars', 6000)), seconds: Number(opt('seconds', 60)), dryRun: flag('dry-run'),
    log: (m) => console.log(`- ${m}`),
  });
  console.log(JSON.stringify(r, null, 1));
} catch (e) {
  console.error(`teach: ${e.message}`);
  process.exit(1);
}
