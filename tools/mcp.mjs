#!/usr/bin/env node
// Octophin as an MCP server (stdio), so any MCP-capable editor or assistant can check on the
// creature and teach it. Zero dependencies; runs on your machine.
//
// Register it with your client, for example:
//   { "command": "node", "args": ["/path/to/octophin/tools/mcp.mjs"] }
import readline from 'node:readline';
import { teach, status, DEFAULT_RELAY } from './teach-lib.mjs';

const TOOLS = [
  {
    name: 'octophin_status',
    description: "Octophin's live status: generation, lesson, exam B in bits per character, arms, whether feeding is open or the creature is paused.",
    inputSchema: { type: 'object', properties: { relay: { type: 'string', description: `relay URL (default ${DEFAULT_RELAY})` } } },
  },
  {
    name: 'octophin_teach',
    description: 'Teach Octophin: a language model of your choice writes a lesson in the style of the current book, one arm learns from it on this machine, and the update is sent for the secret exams to judge. Your key stays on this machine.',
    inputSchema: {
      type: 'object',
      required: ['base', 'model'],
      properties: {
        base: { type: 'string', description: 'teacher API base URL, for example http://127.0.0.1:11434/v1 for a local model server' },
        model: { type: 'string', description: 'teacher model name' },
        protocol: { type: 'string', enum: ['chat', 'messages'], description: 'chat-completions (default) or messages' },
        keyEnv: { type: 'string', description: 'name of the environment variable holding the API key, if any' },
        label: { type: 'string', description: 'teacher name shown in the lineage' },
        persona: { type: 'string', description: 'a character for the teacher to play while writing' },
        chars: { type: 'number', description: 'lesson length (default 6000)' },
        seconds: { type: 'number', description: 'training time on this machine (default 60)' },
        dryRun: { type: 'boolean', description: 'train but do not send' },
        relay: { type: 'string' },
      },
    },
  },
];

const send = (msg) => process.stdout.write(`${JSON.stringify(msg)}\n`);
const result = (id, r) => send({ jsonrpc: '2.0', id, result: r });
const error = (id, code, message) => send({ jsonrpc: '2.0', id, error: { code, message } });
const text = (t, isError = false) => ({ content: [{ type: 'text', text: t }], isError });

export async function handle(msg) {
  const { id, method, params = {} } = msg;
  if (method === 'initialize') return result(id, { protocolVersion: params.protocolVersion || '2025-06-18', capabilities: { tools: {} }, serverInfo: { name: 'octophin', version: '1.0.0' } });
  if (method === 'notifications/initialized' || id === undefined) return;
  if (method === 'ping') return result(id, {});
  if (method === 'tools/list') return result(id, { tools: TOOLS });
  if (method === 'tools/call') {
    const a = params.arguments || {};
    try {
      if (params.name === 'octophin_status') return result(id, text(JSON.stringify(await status(a.relay || DEFAULT_RELAY), null, 1)));
      if (params.name === 'octophin_teach') {
        const r = await teach({ relay: a.relay, protocol: a.protocol || 'chat', base: a.base, model: a.model, key: a.keyEnv ? process.env[a.keyEnv] : undefined, label: a.label, persona: a.persona, chars: a.chars || 6000, seconds: a.seconds || 60, dryRun: !!a.dryRun });
        return result(id, text(JSON.stringify(r, null, 1)));
      }
      return error(id, -32602, `unknown tool ${params.name}`);
    } catch (e) {
      return result(id, text(`octophin: ${e.message}`, true));
    }
  }
  return error(id, -32601, `method not found: ${method}`);
}

if (process.argv[1] && process.argv[1].endsWith('mcp.mjs')) {
  const rl = readline.createInterface({ input: process.stdin });
  rl.on('line', (line) => {
    let msg;
    try { msg = JSON.parse(line); } catch { return error(null, -32700, 'parse error'); }
    handle(msg).catch((e) => error(msg.id ?? null, -32603, e.message));
  });
}
