/**
 * The clock a flow's code has (vendor/oaiy-core/src/flow-clock.ts), on the real ZIPP engine.
 *
 *     npm run test:flow-clock
 *
 * What flow code says of the time is held against what Node says of it with the
 * same zone set (`TZ`): the hour, the day, the offset, a date made from its
 * parts, what it is written as. Over years of dates, and minute by minute
 * around the days clocks are put forward and back.
 *
 * Requires Node 22.18+ / 24+ (native type stripping), and the ZIPP install.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { computerZone, flowClock, isOtherZone, knownZone, ownZone } from '../vendor/oaiy-core/src/flow-clock.ts';
import { buildZippScript, ZippSession } from '../vendor/oaiy-core/src/zipp-executor.ts';
import { buildScriptProgram, runScriptJob } from '../vendor/oaiy-core/src/zipp-script.ts';

const vendor = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'vendor');
let checks = 0;
const check = async (name, fn) => {
  await fn();
  checks++;
  console.log(`  ok  ${name}`);
};

/** Run a flow's program as the editor's Worker and the CLI's do; its answer. */
async function runFlow(Engine, code, { hardened = false, clock } = {}) {
  const engine = new Engine();
  let value, error;
  const session = new ZippSession(engine, { onHostCall: async () => null, onConsole: () => {}, onFinish: (v) => { value = v; }, onError: (m) => { error = m; } });
  try {
    await session.run(buildZippScript(`host.call('__system.finish', [JSON.stringify((function () { ${code} })())], function () {});`, hardened, { clock }));
  } finally {
    engine.dispose();
  }
  assert.equal(error, undefined);
  return value;
}

/** What `fn` gives on a computer whose clock is in `zone`. (Put back by its name: with TZ taken away again Node keeps the last one.) */
const here = computerZone();
function computerIn(zone, fn) {
  process.env.TZ = zone;
  try {
    return fn();
  } finally {
    process.env.TZ = here;
  }
}

/** The same code on Node, with its clock in `zone`. */
const onNode = (zone, code) => computerIn(zone, () => JSON.parse(JSON.stringify(new Function(code)())));

/** What a flow asks of a date, for `times`. */
const ASK = (times) => `
  return ${JSON.stringify(times)}.map(function (t) {
    var d = new Date(t);
    return [d.getFullYear(), d.getMonth(), d.getDate(), d.getDay(), d.getHours(), d.getMinutes(), d.getTimezoneOffset(),
      new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime(), new Date(d.getFullYear(), d.getMonth(), d.getDate(), 9, 30).toISOString(), d.toISOString(),
      d.toString().slice(0, 33)];
  });`;

const ZONES = ['Australia/Sydney', 'America/New_York', 'Europe/London', 'Asia/Kolkata', 'Asia/Kathmandu', 'Pacific/Auckland', 'America/St_Johns', 'Africa/Casablanca', 'Australia/Lord_Howe', 'UTC'];

for (const folder of ['zipp-wasm', 'zipp-wasm-python']) {
  console.log(`\n=== ${folder} ===`);
  const { Engine, initSync } = await import(pathToFileURL(path.join(vendor, folder, 'zipp_wasm.js')));
  initSync({ module: new WebAssembly.Module(fs.readFileSync(path.join(vendor, folder, 'zipp_wasm_bg.wasm'))) });

  await check('a flow has the hours and days of its zone, through the years, as Node has them there', async () => {
    const times = [];
    for (let t = Date.UTC(1972, 0, 3, 1, 17); t < Date.UTC(2060, 0, 1); t += 86_400_000 * 97.31) times.push(Math.floor(t));
    for (const zone of ZONES) assert.deepEqual(await runFlow(Engine, ASK(times), { clock: flowClock(zone) }), onNode(zone, ASK(times)), zone);
  });

  await check('and in the hours around a clock put forward or back', async () => {
    const around = (at) => Array.from({ length: 33 }, (_, i) => at + (i - 16) * 15 * 60_000);
    const days = {
      'Australia/Sydney': [Date.UTC(2026, 3, 4, 16), Date.UTC(2026, 9, 3, 16)],
      'America/New_York': [Date.UTC(2026, 2, 8, 7), Date.UTC(2026, 10, 1, 6)],
      'Australia/Lord_Howe': [Date.UTC(2026, 3, 4, 15), Date.UTC(2026, 9, 3, 15, 30)],
    };
    for (const [zone, at] of Object.entries(days)) {
      const ask = ASK(at.flatMap(around));
      assert.deepEqual(await runFlow(Engine, ask, { clock: flowClock(zone) }), onNode(zone, ask), zone);
    }
  });

  await check('now, a date read from text and a date alone are what they are in a browser there', async () => {
    const code = `var before = Date.now(), now = new Date();
      return [now.getTime() - before < 5000, typeof Date(), new Date('2026-01-05T09:00').toISOString(), new Date('2026-01-05').toISOString(),
        new Date('2026-01-05').getDate(), Date.UTC(2026, 0, 5), now instanceof Date, new Date(NaN).getHours(), JSON.stringify({ at: new Date(0) }), Object.prototype.toString.call(now)];`;
    assert.deepEqual(await runFlow(Engine, code, { clock: flowClock('America/New_York') }), onNode('America/New_York', code));
  });

  await check('a date as it is written for a person is the one there', async () => {
    const code = `var d = new Date(Date.UTC(2026, 11, 30, 20, 5)); return [d.toLocaleDateString('en-US'), d.toLocaleTimeString('en-US'), d.toLocaleDateString('en-US', { timeZone: 'UTC' })];`;
    const said = await runFlow(Engine, code, { clock: flowClock('Australia/Sydney') });
    assert.deepEqual(said.map((s) => s.replace(/\s/g, ' ')), ['12/31/2026', '7:05:00 AM', '12/30/2026']);
  });

  await check('with no clock given a program is the one it was, and has the engine\u2019s UTC', async () => {
    for (const hardened of [false, true]) {
      assert.equal(buildZippScript('x', hardened, { clock: '' }), buildZippScript('x', hardened));
      assert.equal(buildZippScript('x', hardened, { clock: flowClock('UTC') }), buildZippScript('x', hardened));
    }
    assert.equal(await runFlow(Engine, 'return new Date(0).getHours();'), 0);
  });

  await check('an untrusted flow has it too, and it leaves nothing else behind', async () => {
    const code = "return [new Date(0).getHours(), typeof __softnZone];";
    assert.deepEqual(await runFlow(Engine, code, { hardened: true, clock: flowClock('Asia/Kolkata') }), [5, 'undefined']);
    assert.deepEqual(await runFlow(Engine, code, { clock: flowClock('Asia/Kolkata') }), [5, 'undefined']);
  });

  await check('code a flow compiles as it runs has the same clock', async () => {
    assert.equal(await runFlow(Engine, "return Function('return new Date(0).getHours()')();", { clock: flowClock('Asia/Kolkata') }), 5);
  });

  await check('a leaf script has UTC, and the clock its host gives it only where it can tell', async () => {
    const job = (source) => ({ id: 'a', language: 'js', mode: 'program', source });
    const run = (source, clock) => runScriptJob(Engine, { id: 'a', mode: 'program', source }, { languages: ['javascript'], clock });
    assert.equal(run('new Date(0).getHours()').value, 0);
    assert.equal(run('new Date(0).getHours()', flowClock('Asia/Kolkata')).value, 5);
    assert.equal(buildScriptProgram(job('1 + 1'), undefined, flowClock('Asia/Kolkata')), buildScriptProgram(job('1 + 1')));
  });
}

console.log('\nzones');
await check('no zone is this computer\u2019s, whatever that is when it is asked', () => {
  const before = flowClock();
  assert.equal(computerIn('Asia/Tokyo', () => flowClock()), flowClock('Asia/Tokyo'), 'a computer taken to Tokyo');
  assert.equal(computerIn('UTC', () => flowClock()), '', 'a computer on UTC has the engine\u2019s own');
  assert.equal(flowClock(), before, 'and back home');
  for (const none of [undefined, '', '  ']) assert.equal(flowClock(none), before);
  // Worked out from the computer's clock or from the zone's name, it is one clock.
  for (const zone of ZONES.filter((z) => z !== 'Asia/Kolkata' && z !== 'Asia/Kathmandu')) assert.equal(computerIn(zone, () => flowClock()), flowClock(zone), zone);
});
await check('a zone this computer does not know is refused, by name, with what to do', () => {
  assert.throws(() => flowClock('Mars/Base'), /"Mars\/Base", which this computer does not know\. Use a name like Australia\/Sydney/);
  assert.equal(knownZone('Mars/Base'), false);
  assert.equal(knownZone('Australia/Sydney'), true);
});
await check('a flow needs a clock of its own only for a zone other than this computer\u2019s', () => {
  assert.equal(isOtherZone(undefined), false);
  assert.equal(isOtherZone(computerZone()), false);
  assert.equal(isOtherZone(computerZone() === 'Asia/Tokyo' ? 'UTC' : 'Asia/Tokyo'), true);
  assert.equal(computerIn('Asia/Kolkata', () => isOtherZone('Asia/Kolkata') || isOtherZone('Asia/Calcutta')), false, 'one zone by either name');
  assert.deepEqual([ownZone(' UTC '), ownZone(''), ownZone(7), ownZone(null)], ['UTC', undefined, undefined, undefined]);
});

console.log(`\n${checks} checks passed`);
