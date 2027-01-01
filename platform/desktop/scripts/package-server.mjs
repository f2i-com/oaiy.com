// Stage an offline headless distribution. Requires an empty destination: never
// overwrite an installed server or mix files from two releases.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';
import { verifyStaged } from './sync-cli-lib.mjs';
import { ENGINES, engineFile, stagedEnginesDir } from './stage-engines-lib.mjs';

const desktop = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const [serverArg, destinationArg] = process.argv.slice(2);
if (!serverArg || !destinationArg) throw new Error('Usage: package-server.mjs <server-binary> <empty-destination>');
const server = path.resolve(serverArg);
const destination = path.resolve(destinationArg);
const cli = path.join(desktop, 'src-tauri/resources/cli');
// The AI engines (stage-engines.mjs puts their builds there): the server starts them from resources/engines beside it.
const engines = ENGINES.map(({ name }) => path.join(stagedEnginesDir(desktop), engineFile(name)));
// The dashboard for a browser (`npm run build:server`), which the server serves at its own address (src/pages.rs).
const pages = path.join(desktop, 'dist-server');
// What installs it as a service on Linux.
const service = ['install.sh', 'oaiy-server.service', 'oaiy.env.example', 'oaiyctl'];
// The bundle, what it imports, and the ENGINE it runs flows on: the ZIPP worker
// shell and the staged wasm with its record. A distribution missing any of
// these serves, resolves its CLI, and fails every run `engine_unavailable`.
for (const required of [
  server,
  path.join(cli, 'oaiy.mjs'),
  path.join(cli, 'node_modules/undici/package.json'),
  path.join(cli, 'oaiy-zipp-worker.mjs'),
  path.join(cli, 'oaiy-script-worker.mjs'),
  path.join(cli, 'zipp/zipp_wasm_bg.wasm'),
  path.join(cli, 'zipp/SOURCE.json'),
  ...engines,
  path.join(pages, 'index.html'),
]) {
  if (!fs.statSync(required).isFile()) throw new Error(`Required distribution file missing: ${required}`);
}
// And the same check sync-cli made: the staged wasm is the one the staged
// SOURCE.json records, and the bundle was built for it.
verifyStaged(cli);
fs.mkdirSync(destination); // deliberately fails if anything is already there
fs.mkdirSync(path.join(destination, 'resources/node'), { recursive: true });
fs.copyFileSync(server, path.join(destination, path.basename(server)));
fs.cpSync(cli, path.join(destination, 'resources/cli'), { recursive: true });
fs.cpSync(pages, path.join(destination, 'resources/dashboard'), { recursive: true });
fs.mkdirSync(path.join(destination, 'resources/engines'));
for (const engine of engines) {
  const to = path.join(destination, 'resources/engines', path.basename(engine));
  fs.copyFileSync(engine, to);
  if (process.platform !== 'win32') fs.chmodSync(to, 0o755);
}
if (process.platform === 'linux') {
  fs.mkdirSync(path.join(destination, 'systemd'));
  for (const name of service) {
    const to = path.join(destination, name === 'install.sh' ? name : path.join('systemd', name));
    fs.copyFileSync(path.join(desktop, 'systemd', name), to);
    fs.chmodSync(to, ['install.sh', 'oaiyctl'].includes(name) ? 0o755 : 0o644);
  }
}
fs.copyFileSync(process.execPath, path.join(destination, 'resources/node', path.basename(process.execPath)));
fs.writeFileSync(path.join(destination, 'README.txt'), `OAIY headless distribution
Contains the server, its AI engines, the CLI, its ZIPP engine, undici and Node ${process.version} (${process.platform}/${process.arch}).
${process.platform === 'linux' ? `
To install it as a service (Linux with systemd), from this folder:  sudo ./install.sh
It makes the owner login, starts the server, and says how to open the engines' pages and how to connect an MCP client.
Run it again from a newer download to update. To try it without installing anything, read on.
` : ''}
The dashboard is on http://dash.oaiy.localhost:17972 (sign in with the password oaiy-server auth init makes).
The AI engines start with the server. Open their pages from the dashboard, under Engines; their API is on
http://127.0.0.1:8080/v1, for this computer only, and another user of it needs the key shown there. They use a graphics card through Vulkan where there is one, else the processor. OAIY_ENGINES=off
leaves them off. From another computer: ssh -L 27972:127.0.0.1:17972 -L 17860:127.0.0.1:7860 -L 18080:127.0.0.1:8080 <this computer>
and then http://dash.oaiy.localhost:27972 there.
Set OAIY_SERVER_TOKEN to a private random credential (openssl rand -base64 32) before making API requests.
Run ${path.basename(server)}. The default listener is loopback. OAIY_SERVER_BIND=lan needs an
owner login first (oaiy-server auth init) and answers bearer tokens only; behind a reverse proxy set
OAIY_PUBLIC_URL and OAIY_TRUSTED_PROXIES. oaiy-server check lists what a configuration gets wrong.
Core flows run offline without Node/npm on PATH. Optional browser/image nodes
still require their documented services/dependencies. Keep resources beside the server.
`);
function inventory(dir, prefix = '') {
  return fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name)).flatMap(entry => {
    const relative = prefix + entry.name;
    const full = path.join(dir, entry.name);
    return entry.isDirectory() ? inventory(full, relative + '/') : [{
      path: relative, sha256: createHash('sha256').update(fs.readFileSync(full)).digest('hex'),
    }];
  });
}
fs.writeFileSync(path.join(destination, 'distribution.json'), JSON.stringify({
  nodeVersion: process.version, platform: process.platform, arch: process.arch, files: inventory(destination),
}, null, 2) + '\n');
console.log(`Staged complete headless distribution: ${destination}`);
