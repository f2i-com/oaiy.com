import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { confirmByPressingTwice, followPackJob, formatElapsed, unfinishedPackJob } from "../pack-actions.js";

const status = (code) => Object.assign(new Error(`HTTP ${code}`), { status: code });

/** A transport whose checks answer with `answers` in turn (an Error: that check fails), and a clock its waits move. */
function fake(answers, jobs = []) {
  const clock = { at: 0 };
  return {
    clock,
    transport: {
      async getPackJob() {
        const next = answers.length > 1 ? answers.shift() : answers[0];
        if (next instanceof Error) throw next;
        return next;
      },
      async listPackJobs() {
        if (jobs instanceof Error) throw jobs;
        return { data: jobs };
      },
    },
    waits: { now: () => clock.at, sleep: async (ms) => { clock.at += ms; } },
  };
}

const running = { id: "j", status: "running", stage: "Baking", elapsed_secs: 9 };
const done = { id: "j", status: "completed", pack: { id: "p" } };

test("one failed check does not end a pack's making", async () => {
  const { transport, waits } = fake([new TypeError("Failed to fetch"), status(502), running, done]);
  const seen = [];
  const ended = await followPackJob(transport, running, {
    ...waits,
    onProgress: () => seen.push("progress"),
    onReconnecting: () => seen.push("reconnecting"),
  });
  assert.equal(ended.pack.id, "p");
  assert.deepEqual(seen, ["progress", "reconnecting", "reconnecting", "progress"]);
});

test("a gateway that stays away is given up on after half a minute, and the job is not called failed", async () => {
  const { transport, waits, clock } = fake([status(502)]);
  await assert.rejects(followPackJob(transport, running, waits), (e) => e.lost && /press Connect/.test(e.message));
  assert.ok(clock.at >= 30_000 && clock.at < 35_000, String(clock.at));
});

test("a check that is never answered counts as a failed one", { timeout: 5000 }, async () => {
  const silent = () => new Promise(() => {});
  const { waits } = fake([]);
  const seen = [];
  const follow = (transport) => followPackJob(transport, running, { ...waits, patience: 5, every: 10_000, onReconnecting: () => seen.push("again") });
  await assert.rejects(follow({ getPackJob: silent, listPackJobs: silent }), (e) => e.lost && /press Connect/.test(e.message));
  assert.equal(seen.length, 3);
  let asked = 0;
  assert.equal(await follow({ getPackJob: () => (asked++ ? Promise.resolve(done) : silent()) }), done);
});

test("a job the restarted plugin no longer has is said to be gone at once, one behind an absent plugin is not", async () => {
  const gone = fake([status(404)], [{ id: "other", status: "completed" }]);
  await assert.rejects(followPackJob(gone.transport, running, gone.waits), (e) => e.lost && /restarted/.test(e.message));
  assert.ok(gone.clock.at < 2000);
  const away = fake([status(404), done], status(404));
  assert.equal((await followPackJob(away.transport, running, away.waits)).status, "completed");
  const refused = fake([status(401)]);
  await assert.rejects(followPackJob(refused.transport, running, refused.waits), (e) => e.lost && refused.clock.at < 2000);
});

test("a cancelled or failed job is returned as it ended", async () => {
  for (const how of ["cancelled", "failed"]) {
    const { transport, waits } = fake([{ id: "j", status: how }]);
    assert.equal((await followPackJob(transport, running, waits)).status, how);
  }
});

test("a page loaded again finds the job being made, else the one that waits longest", async () => {
  const list = (...jobs) => unfinishedPackJob(fake([], jobs).transport);
  const job = (id, s) => ({ id, status: s });
  assert.equal((await list(job("c", "queued"), job("b", "queued"), job("a", "completed"))).id, "b");
  assert.equal((await list(job("c", "queued"), job("b", "running"), job("a", "queued"))).id, "b");
  assert.equal(await list(job("a", "cancelled")), null);
  assert.equal(await unfinishedPackJob(fake([], status(405)).transport), null);
});

test("elapsed time reads as time", () => {
  assert.deepEqual([0, 59, 60, 125, undefined].map(formatElapsed), ["0 s", "59 s", "1 min 00 s", "2 min 05 s", "0 s"]);
});

test("a pack is deleted by a second press, not by one, a double click or a late one", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const attributes = { "aria-label": "Delete Ava" };
  const on = {};
  const press = (e) => on.click(e);
  const button = {
    textContent: "×",
    classList: { add() {}, remove() {} },
    getAttribute: (k) => attributes[k] ?? null,
    setAttribute: (k, v) => { attributes[k] = v; },
    addEventListener: (type, f) => { on[type] = f; },
  };
  let deleted = 0;
  confirmByPressingTwice(button, async () => { deleted += 1; });
  await press({ detail: 1 });
  assert.equal(button.textContent, "Delete?");
  assert.match(attributes["aria-label"], /^Delete Ava: press again/);
  await press({ detail: 2 });
  assert.equal(deleted, 0);
  t.mock.timers.tick(4000);
  assert.equal(button.textContent, "×");
  await press({ detail: 1 });
  assert.equal(deleted, 0, "the first press had been forgotten");
  await press({ detail: 1 });
  assert.equal(deleted, 1);
  assert.deepEqual([button.textContent, attributes["aria-label"], button.disabled], ["×", "Delete Ava", false]);
});

test("every script the page loads is packed, served and staged", () => {
  const read = (path) => fs.readFileSync(new URL(path, import.meta.url), "utf8");
  const named = JSON.parse(read("../manifest.json")).files;
  const served = read("../../../plugins/avatar/src/oaiy-avatar-plugin/src/api.rs");
  const staged = read("../../../scripts/build-avatar-plugin.ps1").replaceAll("\\", "/");
  const imported = [...read("../app.js").matchAll(/^import .* from "\.\/(.+)";/gm)].map((m) => m[1]);
  assert.ok(imported.includes("pack-actions.js"));
  for (const file of [...imported, ...named.ui, ...named.logic, ...named.assets]) {
    assert.ok([...named.ui, ...named.logic, ...named.assets].includes(file), `${file} in manifest.json`);
    assert.ok(served.includes(`("${file}", `), `${file} in the plugin's list`);
    assert.ok(staged.includes(`"${file}"`), `${file} in the build script's list`);
  }
});
