// The clock flow code has in the built CLI, at its process boundary: this
// computer's (or TZ's), the zone saved with the flow, or the one `--time-zone`
// gives over that; and a leaf script's, which is UTC unless `--local-time`.
//
//     node test/flow-clock.mjs [path/to/oaiy.mjs]
//
// Spawns dist/oaiy.mjs, so build first.
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { fileURLToPath } from 'node:url';
import { strToU8, zipSync } from 'fflate';

const cli = process.argv[2] ?? fileURLToPath(new URL('../dist/oaiy.mjs', import.meta.url));
const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'oaiy-flow-clock-'));

async function oaiy(args, { env = {}, input } = {}) {
  const child = spawn(process.execPath, [cli, ...args], { windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'], env: { ...process.env, ...env } });
  let stdout = '', stderr = '';
  child.stdout.on('data', (d) => { stdout += d; });
  child.stderr.on('data', (d) => { stderr += d; });
  child.stdin.end(input ?? '');
  const timer = setTimeout(() => child.kill(), 40_000);
  const [code] = await once(child, 'close');
  clearTimeout(timer);
  return { code, stdout, stderr };
}

// What the clock says at 1970-01-01T00:00Z, and at midnight of its own first of July: enough to tell the zones apart.
const CODE = 'return [new Date(0).getHours(), new Date(2026, 6, 1).toISOString().slice(0, 16), new Date(0).getTimezoneOffset()];';
const TOKYO = [9, '2026-06-30T15:00', -540];
const NEW_YORK = [19, '2026-07-01T04:00', 300];
const DUBAI = [4, '2026-06-30T20:00', -240];
const UTC = [0, '2026-07-01T00:00', 0];
const graph = (code = CODE) => ({
  nodes: [
    { id: 'b', type: 'logic_block', position: { x: 0, y: 0 }, data: { code } },
    { id: 'out', type: 'output', position: { x: 200, y: 0 }, data: { value: '$nodes.b' } },
  ],
  edges: [{ id: 'edge', source: 'b', target: 'out' }],
});
const file = async (name, data) => {
  const at = path.join(dir, name);
  await fs.writeFile(at, data instanceof Uint8Array ? data : JSON.stringify(data));
  return at;
};

try {
  const plain = await file('plain.json', graph());
  const zoned = await file('zoned.json', { name: 'zoned', timeZone: 'America/New_York', ...graph() });
  const project = await file('project.json', { flows: [{ id: 'a', name: 'a', timeZone: 'America/New_York', graph: graph() }] });
  const unknown = await file('unknown.json', { timeZone: 'Mars/Base', ...graph() });
  const pack = await file('pack.oaiy', zipSync({
    'manifest.json': strToU8(JSON.stringify({ id: 'p', name: 'p', entryFlow: 'flows/a.flow.json' })),
    'flows/a.flow.json': strToU8(JSON.stringify({ id: 'a', name: 'a', timeZone: 'America/New_York', graph: graph() })),
  }));
  const answer = async (flow, args = [], env = {}) => {
    const r = await oaiy(['run', flow, '--quiet', '--timeout', '30', ...args], { env });
    assert.equal(r.code, 0, r.stderr + r.stdout);
    return JSON.parse(r.stdout).output;
  };
  const here = [new Date(0).getHours(), new Date(2026, 6, 1).toISOString().slice(0, 16), new Date(0).getTimezoneOffset()];
  const noTz = { TZ: undefined };
  // (each is a process of its own: run side by side)
  const [own, tokyo, utc, saved, over, inProject, inPackage] = await Promise.all([
    answer(plain, [], process.env.TZ ? {} : noTz),
    answer(plain, [], { TZ: 'Asia/Tokyo' }),
    answer(plain, [], { TZ: 'UTC' }),
    answer(zoned, [], { TZ: 'Asia/Tokyo' }),
    answer(zoned, ['--time-zone', 'Asia/Dubai'], { TZ: 'Asia/Tokyo' }),
    answer(project, [], { TZ: 'Asia/Tokyo' }),
    answer(pack, ['--grant', 'code:execute'], { TZ: 'Asia/Tokyo' }),
  ]);
  assert.deepEqual(own, here);
  assert.deepEqual(tokyo, TOKYO);
  assert.deepEqual(utc, UTC);
  console.log("PASS: a flow's code has this computer's time, or TZ's");
  assert.deepEqual(saved, NEW_YORK);
  assert.deepEqual(inProject, NEW_YORK);
  assert.deepEqual(inPackage, NEW_YORK);
  console.log('PASS: a flow set to a time zone has that one: as a file, in a project, in a package');
  assert.deepEqual(over, DUBAI);
  console.log('PASS: --time-zone goes over it');

  const [bad, mars] = await Promise.all([oaiy(['run', plain, '--time-zone', 'Mars/Base']), oaiy(['run', unknown, '--quiet'])]);
  assert.notEqual(bad.code, 0);
  assert.match(bad.stderr, /--time-zone must be a time zone this computer knows/);
  assert.equal(mars.code, 1);
  assert.match(JSON.parse(mars.stdout).error, /time zone "Mars\/Base", which this computer does not know/);
  console.log('PASS: a zone this computer does not know is refused, and says which');

  const request = await file('request.json', { v: 1, jobs: [{ id: 'j', mode: 'body', source: CODE }] });
  const serve = `${JSON.stringify({ op: 'batch', id: 1, request: { v: 1, jobs: [{ id: 'j', mode: 'body', source: CODE }] } })}\n${JSON.stringify({ op: 'shutdown' })}\n`;
  const tz = { TZ: 'Asia/Tokyo' };
  const [once_, onceLocal, served, servedLocal, servedByVariable] = await Promise.all([
    oaiy(['script', '--request', request], { env: tz }),
    oaiy(['script', '--request', request, '--local-time'], { env: tz }),
    oaiy(['script', '--serve'], { env: tz, input: serve }),
    oaiy(['script', '--serve', '--local-time'], { env: tz, input: serve }),
    oaiy(['script', '--serve'], { env: { ...tz, OAIY_SCRIPT_LOCAL_TIME: '1' }, input: serve }),
  ]);
  const value = (r) => { assert.equal(r.code, 0, r.stderr); const m = JSON.parse(r.stdout); return (m.result ?? m).results[0].value; };
  assert.deepEqual(value(once_), UTC);
  assert.deepEqual(value(served), UTC);
  console.log('PASS: a leaf script has UTC wherever it is asked from');
  assert.deepEqual(value(onceLocal), TOKYO);
  assert.deepEqual(value(servedLocal), TOKYO);
  assert.deepEqual(value(servedByVariable), TOKYO);
  console.log("PASS: --local-time gives it this computer's time, and so does the variable the desktop sets");
} finally {
  await fs.rm(dir, { recursive: true, force: true });
}
