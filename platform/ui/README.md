# The flow editor and the site (`platform/ui`)

The site uses the same Agent and Flows frontends as OAIY Desktop and serves them as static files.

| Page | What it is |
|---|---|
| `/` (`index.html`) | The landing page: what OAIY is, what works in a browser and what needs OAIY Desktop, screenshots |
| `/workspace.html#agent` and `/workspace.html#flows` | Shared browser workspace. Editors load on first use and stay open when switching. |
| `/agent/` | Standalone Agent, built from `app/` with its own worker and manifest |
| `/app.html` | The flow editor. OAIY Desktop shows this same build as its Flows page (told apart by `window.__OAIY_DESKTOP__`) |
| `/desktop.html` | The OAIY Desktop page: what it is, installing it on Windows, Linux and Apple silicon Macs, the headless server, the service format and library |

The landing and desktop pages run none of the editor's start-up (`src/landing/main.tsx`): they make no request beyond their own
site (the desktop page's service library asks the site's own `/api`, or the API base the site was built for) and never look for a
desktop. Use the connection controls inside the editors to connect a provider.

```bash
npm ci
npm --prefix ../../app ci
npm run build:site   # complete web release in dist/, including dist/agent/
npm run preview      # http://localhost:4173
# In a second terminal
npm run test:workspace
node tests/flows-first-run.mjs http://localhost:4173
npm test             # types, CSS tokens, node contracts, the ZIPP engines, and the suites named in ../TESTING.md
```

For development, run `npm run dev` here and `npm --prefix ../../app run dev -- --base /agent/` in another terminal. The site proxies /agent/ to port 5317. The regular `npm run build` here builds the UI for desktop packaging and omits the Agent, which Tauri stages separately.

## Hosting the browser workspace

Serve the contents of `dist/` at an HTTPS origin root, including the dotfiles. Apache uses `public/.htaccess` with mod_headers and overrides enabled. Other hosts should implement the responses in `public/_headers`. The workspace and Agent need COOP/COEP for SharedArrayBuffer. Flows, workers and preview frames need the corresponding embedder policy. Only the public preview runtime assets need cross-origin reads. The compiler worker has a separate CSP. Keep `/app.html` and `/agent/` as direct URLs with separate worker scopes. Verify the site with `npm run test:workspace -- https://your-host.example`.

The web sidebar reuses desktop layout only. It does not give either editor desktop permissions. Providers and API keys are configured inside each editor. Switching views preserves drafts while the workspace is open. Browser data and OAIY Desktop projects are stored separately.

## The flow editor as an installable app

`/app.html` registers a service worker (`/sw.js`, scope `/app.html`, `src/pwa/`). The landing and desktop pages never do,
OAIY's own window never does, and neither does the dev server (there is no `/sw.js` there).

- **What it keeps.** The shell, when it installs: `app.html` and the scripts, preloads and stylesheets it names, read from the
  build's own output by `scripts/serviceWorkerPlugin.ts` (a shell file the build did not emit, or one over the limit, fails the build).
  Everything else the page fetches from its own origin is kept as it goes by: HTML network-first, the rest stale-while-revalidate.
- **What it never touches.** Other origins (every engine on `127.0.0.1` or `localhost`, every provider), `/api/`, `?flow=` share
  links, range requests, and its own script. It adds no headers: the editor runs without COOP and COEP on purpose.
- **The size limit.** Nothing over 4 MiB is kept, counted on the bytes the page gets (not `Content-Length`, which a compressing
  host makes small): `MAX_CACHED_BYTES` in `src/pwa/swCore.ts`, read by the worker and the build. The ffmpeg core, the esbuild and
  ZIPP engines and the language workers are over it, so the editor opens offline after one visit but a flow that needs one of them
  needs the network. The code editor (Monaco) is split into two chunks in `vite.config.ts` (`manualChunks`) to stay under it; if a
  shell chunk grows past the limit the build says which one.
- **Updates.** A new build installs beside the old one and waits. The editor says "A new version is ready" with Reload; only then
  does the new worker take over, the page reload and the old build's caches go. The first install says nothing.
- **Install.** "Install app" appears in the sidebar when the browser offers it (never in OAIY's own window or the installed app).
- **Icons.** `scripts/make-icons.py` makes the 192, 512, maskable and apple-touch icons from the desktop's icon
  (`python scripts/make-icons.py`, `--check` to verify).

A static host has to serve `/sw.js` from the site's root, and `/app.html` must be served as itself, not redirected (Cloudflare
Pages redirects `/app.html` to `/app` unless its pretty-URL behaviour is off). The page asks for the worker only when it is at
`/app.html`, so on a host that moves it the editor registers no worker and works as it did, online only. Only the page at exactly
`/app.html` is answered from the shell: another address under the scope (`/app.html/x`) is left to the network, and a redirected or
wrongly typed answer is never kept. `public/_headers` (Netlify, Cloudflare Pages) says `/sw.js` is never cached, and sets the CSP of
the compiler sandbox worker.

## The download buttons

`components/DownloadDesktop.tsx` (on the landing and desktop pages, and in the editor's sidebar and Settings while no desktop
answers) offers the OAIY Desktop file for the visitor's system: the Windows installer, or the Linux AppImage with the `.deb`
and the headless server under "other downloads" (no `.rpm`: a release may not have one). A Mac or a phone is told OAIY Desktop is for Windows and Linux (Linux with a touch screen is a phone, as Android asked for the
desktop site is), and a 32-bit or ARM computer, which the files are not built for, is told so and not given an installer button
(the files stay listed). The system comes from what the browser already says of itself (`lib/downloads.ts`), and the processor is
asked of the browser after the first draw (`userAgentData.getHighEntropyValues`, a call in the page: the user agent string is
frozen and says x64 on ARM); there is no request and no probe of a desktop.

The links are **made when the site is built**: the files' names carry the release's version, so `VITE_OAIY_RELEASE_TAG` (the
tag the release was pushed as, `github.ref_name`, set by the release workflow's web job) is baked into the build. The release is
published under that tag, `0.1.0` or `v0.1.0`, so the links are
`https://github.com/f2i-com/oaiy.com/releases/download/<tag>/<file>` with the tag as pushed and the version, without the `v`, in
the file's name. Built without a version tag (a local build, a run on a branch, where `github.ref_name` is the branch's name) the
button links to the latest release and says "Download OAIY Desktop". **The site has to be redeployed with each release**, or it
keeps offering the previous one ([`docs/RELEASING.md`](../../docs/RELEASING.md#the-web-site)).

## Pictures

`scripts/make-site-images.py` makes the landing page's four screenshots (`public/images/*.webp`, from `docs/images`, the README's
demo setup) and the social card (`public/og-image.png`, 1200 x 630). Sizes and descriptions are in `src/landing/screenshots.ts`.
The only phone numbers the site shows are `0491 570 006`, `0491 570 156` and `0491 570 157`: the calendar screenshot also shows
another number from the same reserved ranges, which the script covers with a bar in the site's copy (`docs/images` is not changed),
and `tests/site-assets.mjs` checks the bar is there and that each picture's numbers are declared.

## Tests

`npm test` covers all of the above without a browser (`tests/sw-core.mjs`, `sw-build.mjs`, `pwa-controllers.mjs`, `pwa-assets.mjs`,
`downloads.mjs`, `site-assets.mjs`). The browser suites need a build or a server: `tests/e2e.mjs` and `tests/pwa-e2e.mjs`
(see [`../TESTING.md`](../TESTING.md)).

## What the landing page says about privacy

It depends on the build (`src/landing/privacy.ts`). The release is built with no sharing service (`VITE_API_BASE` unset): nothing a
person builds or runs is uploaded. A build with a service has sharing on by default, so the page says a flow reaches the service only
when the person presses Share, that a run someone queues on it passes through the service, and that sharing can be turned off. Keys are
"sealed where the browser supports it": the editor keeps them in plain storage where it cannot seal them.
