import { defineConfig } from 'vitest/config';
import { searchForWorkspaceRoot } from 'vite';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { copyBridge, installBridge } from './scripts/softn-bridge/install.mjs';
import { buildThreeHost, buildViewer } from './scripts/modelview/build.mjs';

/** Code the Agent shares with the flow editor and the providers origin: `@oaiy/shared/...` (plain TypeScript). */
const sharedDir = fileURLToPath(new URL('../shared', import.meta.url));
/** The client an app asks OAIY's AI models with, which the Agent's starter for it carries. */
const clientDir = fileURLToPath(new URL('../platform/protocol/clients/javascript', import.meta.url));

// The sandbox blocks a Worker on SharedArrayBuffer + Atomics.wait while the
// page answers its host calls, which needs a cross-origin isolated page.
// Dev and preview send the headers; a static host gets them from the service
// worker (public/sw.js), which stamps them on every response it serves.
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'credentialless',
};

// The SoftN preview is an opaque-origin (sandboxed) iframe: the runtime it
// loads from /softn/ is a cross-origin fetch from its point of view.
const softnHeaders = {
  name: 'softn-runtime-headers',
  // The runtime in public/softn/ and the web page preview in public/webpage/ get
  // the Agent's bridge (errors, inspect, act, screenshot); the 3D model
  // preview in public/modelview/ gets its viewer.
  async buildStart() {
    installBridge('public/softn');
    copyBridge('public/webpage');
    await buildViewer();
    await buildThreeHost();
  },
  configureServer(server: { middlewares: { use: (fn: (req: { url?: string }, res: { setHeader: (k: string, v: string) => void }, next: () => void) => void) => void } }) {
    server.middlewares.use(softnMiddleware);
  },
  configurePreviewServer(server: { middlewares: { use: (fn: (req: { url?: string }, res: { setHeader: (k: string, v: string) => void }, next: () => void) => void) => void } }) {
    server.middlewares.use(softnMiddleware);
  },
};
function softnMiddleware(req: { url?: string }, res: { setHeader: (k: string, v: string) => void }, next: () => void): void {
  if (req.url?.startsWith('/softn/') || req.url?.startsWith('/webpage/')) {
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Cross-Origin-Resource-Policy', 'cross-origin');
  }
  next();
}

// The service worker's cache is named after the build, so an update replaces
// everything it cached (the old cache is deleted when the new worker takes over).
const CACHE_PLACEHOLDER = "const CACHE = 'oaiy-agent-v1';";
let agentBase = '/';
const stampServiceWorker = {
  name: 'stamp-service-worker',
  apply: 'build' as const,
  configResolved(config: { base: string }) {
    agentBase = config.base;
  },
  writeBundle(options: { dir?: string }, bundle: Record<string, unknown>) {
    const dir = options.dir ?? 'dist';
    if (agentBase === '/agent/') {
      const path = join(dir, 'manifest.webmanifest');
      const manifest = JSON.parse(readFileSync(path, 'utf8'));
      writeFileSync(path, JSON.stringify({ ...manifest, id: '/agent/', name: 'OAIY Agent', short_name: 'OAIY Agent' }, null, 2));
    }
    const hash = createHash('sha256');
    for (const name of Object.keys(bundle).sort()) hash.update(name);
    // (softn/SOURCE.json too: a move to another SoftN runtime on the same ZIPP changes neither the bundle's file
    // names nor the engine, and an installed Agent then served the old runtime-manifest.json and bridge from its cache)
    for (const file of ['zipp/zipp_wasm.js', 'zipp/SOURCE.json', 'softn/SOURCE.json']) {
      try {
        hash.update(readFileSync(join('public', file)));
      } catch {
        /* not installed */
      }
    }
    const sw = join(dir, 'sw.js');
    const source = readFileSync(sw, 'utf8');
    // Without the placeholder every build would ship the same cache name and an update would never replace the cache.
    if (!source.includes(CACHE_PLACEHOLDER)) throw new Error(`public/sw.js no longer contains ${CACHE_PLACEHOLDER}: the build cannot stamp its cache name`);
    writeFileSync(sw, source.replace(CACHE_PLACEHOLDER, `const CACHE = 'oaiy-agent-${hash.digest('hex').slice(0, 12)}';`));
  },
};

export default defineConfig({
  plugins: [softnHeaders, stampServiceWorker],
  // Code the Agent shares with the flow editor and the providers origin (../shared, plain TypeScript).
  resolve: { alias: { '@oaiy/shared': sharedDir } },
  // One fixed port, so a local server (OAIY) can allow the Agent by its origin, http://localhost:5317.
  // Watchers on Windows can lock Cargo outputs and prevent the SoftN installer
  // from renaming its staged directories while the dev server is running.
  server: {
    port: 5317, strictPort: true, headers: isolation,
    watch: { ignored: ['**/src-tauri/**', '**/.softn-install-*', '**/.softn-fetch-*-*'] },
    fs: { allow: [searchForWorkspaceRoot(process.cwd()), sharedDir, clientDir] },
  },
  preview: { port: 5317, strictPort: true, headers: isolation },
  // Older worker URLs can still have a Chromium-only isolation header at the CDN.
  worker: {
    format: 'es',
    rolldownOptions: { output: { entryFileNames: 'assets/[name]-corp-[hash].js' } },
  },
  build: {
    target: 'es2022',
    chunkSizeWarningLimit: 1500,
    rollupOptions: {
      input: {
        main: 'index.html',
      },
      // Chunks keep their export names (the desktop check loads the editor chunk by name).
      output: { minifyInternalExports: false },
    },
  },
  test: {
    include: ['tests/unit/**/*.test.{ts,mjs}'],
    environment: 'node',
  },
});
