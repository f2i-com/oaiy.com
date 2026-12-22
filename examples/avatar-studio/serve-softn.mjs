#!/usr/bin/env node
/**
 * Local SoftN v2 Container dev server for OAIY Avatar Studio (`http://127.0.0.1:4830/`).
 *
 * Dynamically packs this directory into `/bundles/avatar-studio.softn` (zero npm deps)
 * and hosts it inside SoftN's real `@softn/container` Web Worker sandbox.
 *
 * Usage:
 *   node examples/avatar-studio/serve-softn.mjs
 * Set SOFTN_RUNTIME_DIR to the directory containing softn.js if the SoftN
 * repository is outside the default sibling directory.
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const DIR = path.dirname(fileURLToPath(import.meta.url));
const PORT = Number(process.env.SOFTN_PORT || process.env.CONTAINER_PORT || 4830);

const RUNTIME_CANDIDATES = [
  process.env.SOFTN_RUNTIME_DIR,
  path.resolve(DIR, "..", "..", "..", "softn.com", "packages", "@softn", "container", "dist", "runtime"),
].filter(Boolean);

const RUNTIME_DIR = RUNTIME_CANDIDATES.find((d) => fs.existsSync(path.join(d, "softn.js")));
if (!RUNTIME_DIR) {
  console.error(
    "Could not locate SoftN container dist runtime (softn.js).\n" +
      "Set SOFTN_RUNTIME_DIR to <softn.com>/packages/@softn/container/dist/runtime."
  );
  process.exit(1);
}

// Read the manifest on each request so adding a module never requires a
// second list here. ZIP paths must be relative and stay inside the example.
function readBundleFile(rel) {
  if (typeof rel !== "string" || /[\\:\x00-\x1f]/.test(rel) ||
      rel.split("/").some(part => !part || part === "." || part === "..")) {
    throw new Error("Invalid Avatar Studio bundle path");
  }
  const file = fs.realpathSync(path.join(DIR, rel));
  if (!file.startsWith(fs.realpathSync(DIR) + path.sep)) {
    throw new Error(`Bundle file outside Avatar Studio: ${rel}`);
  }
  return fs.readFileSync(file);
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
  ".ttsn": "application/octet-stream",
  ".ttso": "application/octet-stream",
  ".txt": "text/plain; charset=utf-8",
  ".softn": "application/zip",
  ".map": "application/json",
};

// Minimal zero-dependency ZIP (STORE method) builder for `.softn` bundles.
const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[i] = c >>> 0;
  }
  return t;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function buildSoftnZip() {
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  const manifest = readBundleFile("manifest.json");
  const { files } = JSON.parse(manifest.toString("utf8"));
  const entries = new Set(["manifest.json", "permission.json", ...Object.values(files).flat()]);
  for (const rel of entries) {
    const data = rel === "manifest.json" ? manifest : readBundleFile(rel);
    const name = Buffer.from(rel, "utf8");
    const crc = crc32(data);

    const lh = Buffer.alloc(30);
    lh.writeUInt32LE(0x04034b50, 0);
    lh.writeUInt16LE(20, 4); // version needed
    lh.writeUInt16LE(0x0800, 6); // UTF-8
    lh.writeUInt16LE(0, 8); // STORE
    lh.writeUInt16LE(0, 10); // mod time
    lh.writeUInt16LE(0x2821, 12); // mod date (2000-01-01)
    lh.writeUInt32LE(crc, 14);
    lh.writeUInt32LE(data.length, 18);
    lh.writeUInt32LE(data.length, 22);
    lh.writeUInt16LE(name.length, 26);
    lh.writeUInt16LE(0, 28);

    localParts.push(lh, name, data);

    const ch = Buffer.alloc(46);
    ch.writeUInt32LE(0x02014b50, 0);
    ch.writeUInt16LE(20, 4);
    ch.writeUInt16LE(20, 6);
    ch.writeUInt16LE(0x0800, 8);
    ch.writeUInt16LE(0, 10);
    ch.writeUInt16LE(0, 12);
    ch.writeUInt16LE(0x2821, 14);
    ch.writeUInt32LE(crc, 16);
    ch.writeUInt32LE(data.length, 20);
    ch.writeUInt32LE(data.length, 24);
    ch.writeUInt16LE(name.length, 28);
    ch.writeUInt16LE(0, 30);
    ch.writeUInt16LE(0, 32);
    ch.writeUInt16LE(0, 34);
    ch.writeUInt16LE(0, 36);
    ch.writeUInt32LE(0, 38);
    ch.writeUInt32LE(offset, 42);

    centralParts.push(ch, name);
    offset += lh.length + name.length + data.length;
  }

  const centralBuf = Buffer.concat(centralParts);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);
  eocd.writeUInt16LE(0, 4);
  eocd.writeUInt16LE(0, 6);
  eocd.writeUInt16LE(centralParts.length / 2, 8);
  eocd.writeUInt16LE(centralParts.length / 2, 10);
  eocd.writeUInt32LE(centralBuf.length, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, centralBuf, eocd]);
}

function resolveUnder(baseDir, rawRel) {
  let decoded;
  try {
    decoded = decodeURIComponent(rawRel);
  } catch {
    return null;
  }
  if (decoded.includes("\0") || decoded.includes("\\") || decoded.includes(":")) return null;
  const realBase = fs.realpathSync(baseDir);
  const resolved = path.resolve(realBase, decoded.replace(/^\/+/, ""));
  if (!resolved.startsWith(realBase + path.sep)) return null;
  return resolved;
}

function hostHtml(permMode) {
  const safePerm = permMode === "preapproved" ? "preapproved" : "prompt";
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>OAIY Avatar Studio · SoftN v2 Container</title>
  <script type="module" src="/runtime/softn.js"></script>
  <style>
    html, body { height: 100%; margin: 0; background: #0b0e14; color: #f1f5f9; font-family: system-ui, -apple-system, sans-serif; }
    body { display: flex; flex-direction: column; }
    .host-bar {
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
      padding: 6px 14px; background: #07090f; border-bottom: 1px solid #1e293b; font-size: 12px; color: #94a3b8;
    }
    .host-bar a { color: #93c5fd; text-decoration: none; }
    .host-bar a:hover { text-decoration: underline; }
    .host-bar .right { display: flex; gap: 12px; align-items: center; }
    softn-app { flex: 1; width: 100%; min-height: 0; display: block; }
  </style>
</head>
<body>
  <div class="host-bar">
    <span><strong>SoftN v2 Container Host</strong> · running <code>avatar-studio.softn</code> in isolated ZIPP Worker</span>
    <span class="right">
      <a href="/bundles/avatar-studio.softn" download="avatar-studio.softn">Download .softn</a>
      <a href="${safePerm === "preapproved" ? "/" : "/?perm=preapproved"}">Permissions: ${safePerm}</a>
      <a href="/direct/">Direct (non-container) view</a>
      <a href="http://127.0.0.1:7860/" target="_blank" rel="noopener">OAIY Studio UI</a>
    </span>
  </div>
  <softn-app
    src="/bundles/avatar-studio.softn"
    runtime-url="/runtime/"
    host-kind="oaiy"
    theme="dark"
    permission-mode="${safePerm}"
  ></softn-app>
</body>
</html>`;
}

const SECURITY_HEADERS = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "credentialless",
  "X-Content-Type-Options": "nosniff",
};

const server = http.createServer((req, res) => {
  const url = new URL(req.url || "/", `http://127.0.0.1:${PORT}`);
  const urlPath = url.pathname;
  const isHead = (req.method || "GET").toUpperCase() === "HEAD";

  if (urlPath === "/" || urlPath === "/index.html") {
    const html = Buffer.from(hostHtml(url.searchParams.get("perm") || "preapproved"), "utf8");
    res.writeHead(200, {
      "Content-Type": "text/html; charset=utf-8",
      "Content-Length": html.byteLength,
      "Cache-Control": "no-store",
      ...SECURITY_HEADERS,
    });
    res.end(isHead ? undefined : html);
    return;
  }

  if (urlPath === "/bundles/avatar-studio.softn") {
    let zip;
    try {
      zip = buildSoftnZip();
    } catch (error) {
      console.error("Could not build avatar-studio.softn:", error.message);
      res.writeHead(500, { "Content-Type": "text/plain", "Cache-Control": "no-store", ...SECURITY_HEADERS });
      res.end(isHead ? undefined : "Could not build Avatar Studio. Check the manifest and server log.");
      return;
    }
    res.writeHead(200, {
      "Content-Type": "application/zip",
      "Content-Length": zip.byteLength,
      "Cache-Control": "no-store",
      ...SECURITY_HEADERS,
    });
    res.end(isHead ? undefined : zip);
    return;
  }

  let filePath = null;
  if (urlPath.startsWith("/runtime/")) {
    filePath = resolveUnder(RUNTIME_DIR, urlPath.slice("/runtime/".length));
  } else if (urlPath === "/direct" || urlPath === "/direct/") {
    filePath = path.join(DIR, "index.html");
  } else if (urlPath.startsWith("/direct/")) {
    filePath = resolveUnder(DIR, urlPath.slice("/direct/".length));
  }

  if (!filePath || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
    res.writeHead(404).end("Not found");
    return;
  }

  const ext = path.extname(filePath).toLowerCase();
  const acceptsBr = /\bbr\b/.test(req.headers["accept-encoding"] || "");
  if (ext === ".wasm" && acceptsBr && fs.existsSync(filePath + ".br")) {
    const br = fs.readFileSync(filePath + ".br");
    res.writeHead(200, {
      "Content-Type": "application/wasm",
      "Content-Encoding": "br",
      Vary: "Accept-Encoding",
      "Content-Length": br.byteLength,
      "Cache-Control": "no-cache",
      ...SECURITY_HEADERS,
    });
    res.end(isHead ? undefined : br);
    return;
  }

  const bytes = fs.readFileSync(filePath);
  res.writeHead(200, {
    "Content-Type": MIME[ext] || "application/octet-stream",
    ...(ext === ".wasm" ? { Vary: "Accept-Encoding" } : {}),
    "Content-Length": bytes.byteLength,
    "Cache-Control": "no-cache",
    ...SECURITY_HEADERS,
  });
  res.end(isHead ? undefined : bytes);
});

server.listen(PORT, "127.0.0.1", () => {
  console.log(`OAIY Avatar Studio (SoftN v2 Container) listening at http://127.0.0.1:${server.address().port}/`);
  console.log(`SoftN runtime: ${RUNTIME_DIR}`);
  console.log(`To let this page call OAIY, add "http://127.0.0.1:${server.address().port}" to gateway.cors_origins in OAIY's settings file while you develop.`);
});
