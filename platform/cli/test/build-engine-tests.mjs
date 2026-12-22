/**
 * Bundle + run the engine-level tests (those that import the real createEngine +
 * node-host), reusing the CLI's esbuild config so the @tauri-apps→node-host and
 * oaiy-core aliases resolve exactly as in the shipped CLI. The lightweight unit tests
 * (module-ctx / cross-module isolation) don't need this — plain esbuild bundles them.
 */
import esbuild from 'esbuild';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { genBundledModules, buildZippAssets, commonBuildOptions } from '../esbuild.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// The engine tests import src/generated/bundled-modules (codegen). Ensure it's fresh.
genBundledModules();
// Every engine test runs its flows on ZIPP (createCliEngine), which needs the
// staged artifact and the worker shell beside the test bundles in dist/.
await buildZippAssets({ logLevel: 'warning' });

const entries = ['parallel-jobs.ts', 'connector-flow.ts', 'logic-block-scope.ts', 'output-value-refs.ts', 'zipp-engine.ts', 'flow-nodes.ts', 'node-defaults.ts'];
// (a data folder of their own: these flows keep Memory values and write files, and did so in the person's ~/.oaiy)
const data = fs.mkdtempSync(path.join(os.tmpdir(), 'oaiy-engine-tests-'));
let failed = false;
for (const entry of entries) {
  const out = path.join(__dirname, '..', 'dist', `_engine_${entry.replace(/\.ts$/, '')}.mjs`);
  await esbuild.build({
    entryPoints: [path.join(__dirname, entry)],
    outfile: out,
    ...commonBuildOptions,
  });
  const r = spawnSync(process.execPath, [out], { stdio: 'inherit', env: { ...process.env, OAIY_DATA_DIR: data } });
  if ((r.status ?? 1) !== 0) failed = true;
}
fs.rmSync(data, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });

process.exit(failed ? 1 : 0);
