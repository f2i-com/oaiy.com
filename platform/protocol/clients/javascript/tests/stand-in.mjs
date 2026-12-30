// The desktop's own code with stand-in models, for a check to talk to over HTTP: `a_desktop_to_try_it_on` in
// platform/desktop/src-tauri/src/orchestrate/tests.rs. OAIY_TEST_BINARY names a built test program; without it, cargo builds one.
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const crate = fileURLToPath(new URL('../../../../desktop/src-tauri', import.meta.url));

export async function standIn(seconds = 120) {
  const args = ['orchestrate::tests::a_desktop_to_try_it_on', '--ignored', '--exact', '--nocapture'];
  const [program, all] = process.env.OAIY_TEST_BINARY ? [process.env.OAIY_TEST_BINARY, args] : ['cargo', ['test', '--no-default-features', '--lib', '--', ...args]];
  const child = spawn(program, all, { cwd: crate, env: { ...process.env, OAIY_STAND_IN_SECONDS: String(seconds) }, stdio: ['ignore', 'pipe', 'pipe'] });
  let said = '';
  const at = await new Promise((resolve, reject) => {
    const hear = (chunk) => {
      said += chunk;
      const line = /STAND-IN (\{.*\})/.exec(said);
      if (line) resolve(JSON.parse(line[1]));
    };
    child.stdout.on('data', hear);
    child.stderr.on('data', hear);
    child.on('exit', (code) => reject(new Error(`the stand-in desktop ended (${code}):\n${said.slice(-2000)}`)));
  });
  /** The owner, at the dashboard's window. */
  const asOwner = async (method, path, body) => {
    const reply = await fetch(`${at.origin}/api/ai/orchestration${path}`, {
      method, headers: { origin: at.window, authorization: `Bearer ${at.owner}`, 'content-type': 'application/json' }, body: body && JSON.stringify(body),
    });
    const text = await reply.text();
    if (!reply.ok) throw new Error(`${method} ${path}: ${reply.status} ${text}`);
    return text ? JSON.parse(text) : null;
  };
  return {
    ...at,
    asOwner,
    asked: async () => (await fetch(`${at.origin}/stand-in/asked`)).json(),
    stopModels: () => fetch(`${at.origin}/stand-in/stop-models`, { method: 'POST' }),
    /** Let in whoever waits with `code`: `hosted` names the agents that get the company's model, the others get the engine's. */
    async letIn(code, hosted = [], ceilingUsd = 1) {
      if (hosted.length) await asOwner('POST', '/prices', { provider: at.company, model: at.hosted, inputUsd: 1, outputUsd: 2 });
      const ask = (await asOwner('GET', '')).requests.find((r) => r.code === code);
      const agents = Object.fromEntries(ask.agents.map((a) => [a.id, hosted.includes(a.id) ? { provider: at.company, model: at.hosted } : { provider: 'oaiy-engine', model: at.local }]));
      await asOwner('POST', `/requests/${ask.id}/approve`, { agents, ceilingUsd, hours: 1 });
      return ask;
    },
    stop: () => child.kill(),
  };
}
