/**
 * Typed wrapper around OAIY Desktop's localhost HTTP API.
 *
 * One module per concern (services / models / python) so the components
 * each pull a focused slice. All requests are JSON in/out and surface
 * non-2xx as thrown errors with the body's `error` field when present.
 */

import { visibleText } from './visibleText';
import { desktopLaunch } from './nativeLaunch';
import { SERVER_PAGE, type ServerInit } from './serverPage';
import { KEY_REFUSAL, WINDOW_KEY_ERROR, windowFetch } from './windowKey';

/** The native bootstrap is validated once before any API client can run. */
export const DESKTOP_LAUNCH = desktopLaunch(typeof window === 'undefined' ? undefined : window);
export const API_BASE = DESKTOP_LAUNCH.apiBase;

/**
 * A request OAIY answered with an error: its message is what OAIY said, in words for a person (shown as it is), and
 * the HTTP status is kept beside it for the code that tells a missing route (404) or a refusal (409) from the rest.
 */
export class ApiError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

/**
 * What a request says when OAIY did not answer at all (its local API is stopped, or still starting): the browser's own
 * "Failed to fetch" said for a person. Such an `ApiError` has the status 0.
 */
export const NOT_ANSWERING = 'OAIY isn’t answering. It may still be starting, or it has stopped.';

/** A request that got no answer from OAIY at all (`NOT_ANSWERING`), as against one OAIY answered with an error. */
export function isNotAnswering(e: unknown): boolean {
  return e instanceof ApiError ? e.status === 0 : (e instanceof Error ? e.message : String(e)) === NOT_ANSWERING;
}

/** What OAIY said when the body says nothing: the status's own words, with its number. */
const statusWords = (resp: Response) => (resp.statusText ? `${resp.statusText} (${resp.status})` : `OAIY answered with an error (${resp.status}).`);

/**
 * An error's HTTP status: an `ApiError`'s, or the number at the start of a message in the older form ("404: …", as a
 * test or a caller of its own may still throw); null where it has none.
 */
export function statusOf(e: unknown): number | null {
  if (e instanceof ApiError) return e.status;
  const m = e instanceof Error ? /^(\d{3}): /.exec(e.message) : null;
  return m ? Number(m[1]) : null;
}

async function request<T>(
  path: string,
  init?: ServerInit,
  /** How long to wait (ms): 15 s unless a call is known to take longer (a model's plan asks Hugging Face and the network). */
  waitMs = 15000,
): Promise<T> {
  // Bound every call so a wedged OAIY Desktop handler (TCP accepted but no response)
  // can't leave the promise pending forever and stack up under the 1.5-2s pollers.
  let ac = new AbortController();
  let timer = setTimeout(() => ac.abort(), waitMs);
  const clock = {
    stop: () => clearTimeout(timer),
    start: () => {
      ac = new AbortController();
      const now = ac;
      timer = setTimeout(() => now.abort(), waitMs);
      return ac.signal;
    },
  };
  try {
    // (with this window's key, as every request to the API is: windowKey.ts)
    const resp = await windowFetch(`${API_BASE}${path}`, {
      headers: { 'Content-Type': 'application/json' },
      ...init,
      signal: ac.signal,
      ...(SERVER_PAGE ? { clock } : {}),
    }).catch((e: unknown) => {
      // (the 15 s bound: said as what happened, not as the browser's "signal is aborted without reason")
      if (ac.signal.aborted) throw new ApiError(504, `OAIY did not answer within ${Math.round(waitMs / 1000)} seconds. It may be busy: try again in a moment.`);
      // (nothing answered at all, which the browser says as a bare "Failed to fetch": said for a person, the status 0)
      if (e instanceof TypeError) throw new ApiError(0, NOT_ANSWERING);
      throw e;
    });
    if (!resp.ok) {
      // Try to surface the API's error message — falls back to status text.
      let detail = statusWords(resp);
      try {
        const body = await resp.json();
        // Two error shapes in this API: the plain `{ error: "msg" }` the
        // services/models/python routes use, and the taxonomy `{ error: { code,
        // message } }` the bridge + AI gateway routes use. Surface either.
        // (refused for the lack of this window's key: said for a person, the same on every page and in the banner)
        if (body?.error === KEY_REFUSAL) detail = WINDOW_KEY_ERROR;
        else if (typeof body?.error === 'string') detail = body.error;
        else if (typeof body?.error?.message === 'string') detail = body.error.message;
      } catch {
        /* not JSON — ignore */
      }
      throw new ApiError(resp.status, detail);
    }
    // Empty body → no JSON to parse. Covers 204 No Content AND 202 Accepted
    // (fire-and-forget endpoints like /api/python/install return an empty
    // 202). Reading text first avoids "Unexpected end of JSON input" that
    // `resp.json()` throws on an empty body.
    const text = await resp.text();
    return (text ? JSON.parse(text) : undefined) as T;
  } finally {
    clearTimeout(timer);
  }
}

// ----- services -----

export type ServiceStatus =
  | 'stopped'
  | 'installing'
  | 'starting'
  | 'running'
  | 'errored';

export type VoiceBackend = 'standard' | 'cpu' | 'webgpu';
type VoiceDevice = 'cpu' | 'webgpu';
export interface ServiceSnapshot {
  id: string;
  /** Present on desktops supporting a choice of local OAIY Voice engines. */
  voiceBackend?: VoiceBackend;
  /** Actual device per model from the last successful local health check. */
  voiceDevices?: { stt: VoiceDevice; tts: VoiceDevice; hears?: 'tinyasr' | 'stt' };
  name: string;
  description: string;
  category: string;
  status: ServiceStatus;
  error: string | null;
  port: number;
  defaultPort: number;
  pid: number | null;
  startedAt: string | null;
  lastStatusChange: string;
  docsUrl: string | null;
  installable: boolean;
  /** True when the service declares an `uninstall` spec — show an Uninstall button. */
  uninstallable: boolean;
  /** True when the run executable exists on disk. Drives a single Install/Uninstall toggle
   *  button (Install when not installed, Uninstall when installed) instead of two buttons. */
  installed: boolean;
  /** GPU index this service is pinned to (CUDA_VISIBLE_DEVICES), or null for default
   *  placement. Set via the GPU picker. */
  gpu: number | null;
  /** Consecutive automatic restarts since it last ran healthily. */
  restartAttempts?: number;
  /** Why it died last time — survives the restart that replaces its log buffer. */
  lastCrash?: { code: number; at: string; detail?: string | null } | null;
  /** Automatic recovery gave up; a human needs to look (offer Repair). */
  needsRepair?: boolean;
  /** The user ticked "start with the app" for this service. Independent of
   *  whether it is running right now. Optional so a snapshot from an older
   *  desktop build (no such field) reads as unticked rather than undefined. */
  autostart?: boolean;
}

/** A CUDA GPU present on the machine (from nvidia-smi). */
export interface GpuInfo {
  index: number;
  name: string;
}

export interface RegistrySnapshot {
  services: ServiceSnapshot[];
  dataDir: string;
}

export interface LogLine {
  timestamp: string;
  stream: 'stdout' | 'stderr';
  text: string;
}

/**
 * Service template — same shape as the on-disk JSON, used both for
 * snapshot replies AND POST /api/services bodies.
 */
export interface ServiceTemplateInput {
  id: string;
  name: string;
  description: string;
  category: string;
  defaultPort: number;
  install?: { kind: 'none' } | {
    kind: 'script';
    windows?: string;
    unix?: string;
  };
  run: {
    command: string;
    args: string[];
    env: Record<string, string>;
    cwd?: string | null;
  };
  health?: {
    url: string;
    timeoutSecs: number;
  };
  docsUrl?: string | null;
  /**
   * Bundled scripts (filename → contents) that make this a self-contained,
   * plug-and-play package. Written into the scripts dir on load so install/run
   * commands resolve. Empty for built-ins; populated by Export + on Import.
   */
  files?: Record<string, string>;
}

export const services = {
  list: () => request<RegistrySnapshot>('/api/services'),
  setVoiceBackend: (backend: VoiceBackend) =>
    request<void>('/api/voice/backend', { method: 'PUT', body: JSON.stringify({ backend }) }),
  add: (template: ServiceTemplateInput) =>
    request<void>('/api/services', {
      method: 'POST',
      body: JSON.stringify(template),
    }),
  /** Import a self-contained service package (same shape as add). */
  import: (pkg: ServiceTemplateInput) =>
    request<void>('/api/services', {
      method: 'POST',
      body: JSON.stringify(pkg),
    }),
  /** Export a service as a self-contained package (template + bundled scripts). */
  export: (id: string) =>
    request<ServiceTemplateInput>(
      `/api/services/${encodeURIComponent(id)}/export`,
      { asks: true },
    ),
  delete: (id: string) =>
    request<void>(`/api/services/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    }),
  start: (id: string) =>
    request<void>(`/api/services/${encodeURIComponent(id)}/start`, {
      method: 'POST',
    }),
  /** Clear a tripped crash breaker and start from a clean slate. */
  repair: (id: string) =>
    request<void>(`/api/services/${encodeURIComponent(id)}/repair`, { method: 'POST' }),
  /** Tick/untick "start this service when the app starts". A stored preference
   *  only — it never starts or stops the service now. */
  setAutostart: (id: string, enabled: boolean) =>
    request<void>(`/api/services/${encodeURIComponent(id)}/autostart`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled }),
    }),
  stop: (id: string) =>
    request<void>(`/api/services/${encodeURIComponent(id)}/stop`, {
      method: 'POST',
    }),
  install: (id: string) =>
    request<void>(`/api/services/${encodeURIComponent(id)}/install`, {
      method: 'POST',
    }),
  /** Remove a service's installed files so it can be cleanly reinstalled. */
  uninstall: (id: string) =>
    request<{ removed: number }>(
      `/api/services/${encodeURIComponent(id)}/uninstall`,
      { method: 'POST' },
    ),
  cancelInstall: (id: string) =>
    request<void>(`/api/services/${encodeURIComponent(id)}/cancel-install`, {
      method: 'POST',
    }),
  logs: (id: string, tail = 200) =>
    request<LogLine[]>(
      `/api/services/${encodeURIComponent(id)}/logs?tail=${tail}`,
    ),
};

// ----- models / downloads -----

export interface ModelFile {
  name: string;
  path: string;
  sizeBytes: number;
  modified: string | null;
}

export interface ModelsSnapshot {
  rootDir: string;
  /** One PAGE of the library — see `total`. */
  models: ModelFile[];
  /** Files in the whole library, so the count shown is never a page length. */
  total: number;
  offset: number;
  limit: number;
  /** Free space on the drive holding the models dir (null if unknown). */
  freeBytes: number | null;
}

export type DownloadStatus =
  | 'queued'
  | 'active'
  | 'paused'
  | 'completed'
  | 'failed'
  | 'cancelled';

export interface DownloadProgress {
  id: string;
  url: string;
  filename: string;
  subdir: string | null;
  destPath: string;
  status: DownloadStatus;
  bytesDownloaded: number;
  bytesTotal: number | null;
  startedAt: string;
  finishedAt: string | null;
  error: string | null;
  resumable: boolean | null;
  speedBps: number | null;
  etaSecs: number | null;
  /** SHA-256 of what was written, computed as it streamed. */
  sha256?: string | null;
  expectedSha256?: string | null;
  /** true matched, false did not (the file was deleted), null nothing to check
   *  against. Three-valued on purpose — "unverified" is not "bad". */
  verified?: boolean | null;
}

export interface CatalogModel {
  id: string;
  name: string;
  description: string;
  url: string;
  filename: string;
  subdir: string | null;
  sizeBytes: number;
}

export interface CatalogCategory {
  id: string;
  name: string;
  description: string;
  models: CatalogModel[];
}

export interface CatalogSnapshot {
  sourcePath: string;
  catalog: {
    categories: CatalogCategory[];
  };
}

export const models = {
  /** One page of the library. The panel polls this, so a big library must not
   *  be serialised in full every tick. */
  list: (limit = 200, offset = 0) =>
    request<ModelsSnapshot>(`/api/models?offset=${offset}&limit=${limit}`),
  catalog: () => request<CatalogSnapshot>('/api/models/catalog'),
  download: (url: string, filename?: string, subdir?: string) =>
    request<{ downloadId: string }>('/api/models/download', {
      method: 'POST',
      body: JSON.stringify({ url, filename, subdir }),
    }),
  downloads: () => request<DownloadProgress[]>('/api/models/downloads'),
  pause: (id: string) =>
    request<void>(`/api/models/downloads/${encodeURIComponent(id)}/pause`, {
      method: 'POST',
    }),
  resume: (id: string) =>
    request<void>(`/api/models/downloads/${encodeURIComponent(id)}/resume`, {
      method: 'POST',
    }),
  cancel: (id: string) =>
    request<void>(`/api/models/downloads/${encodeURIComponent(id)}/cancel`, {
      method: 'POST',
    }),
  delete: (name: string) =>
    request<void>(`/api/models/${encodeURIComponent(name)}`, {
      method: 'DELETE',
    }),
};

// ----- python -----

export interface VenvInfo {
  name: string;
  path: string;
  pythonExecutable: string | null;
  sizeBytes: number;
  created: string | null;
  boundServices: string[];
}

export type PythonJobKind = 'installruntime' | 'createvenv';

export interface PythonJobStatus {
  kind: PythonJobKind;
  target: string;
  startedAt: string;
  finishedAt: string | null;
  exitCode: number | null;
  error: string | null;
}

export interface PythonSnapshot {
  installed: boolean;
  runtimeDir: string;
  interpreterPath: string | null;
  venvsDir: string;
  venvs: VenvInfo[];
  currentJob: PythonJobStatus | null;
}

export const python = {
  status: () => request<PythonSnapshot>('/api/python'),
  install: () => request<void>('/api/python/install', { method: 'POST' }),
  logs: (tail = 200) => request<LogLine[]>(`/api/python/logs?tail=${tail}`),
  createVenv: (name: string, requirements: string[] = []) =>
    request<{ path: string }>('/api/python/venvs', {
      method: 'POST',
      body: JSON.stringify({ name, requirements }),
    }),
  deleteVenv: (name: string) =>
    request<void>(`/api/python/venvs/${encodeURIComponent(name)}`, {
      method: 'DELETE',
    }),
};

// ----- plugins (Bridge Protocol) -----

export type PluginState =
  | 'installed'
  | 'stopped'
  | 'starting'
  | 'running'
  | 'unhealthy'
  | 'crashed'
  | 'disabled';

/**
 * What is known about a plugin's package (`plugins/trust.rs`).
 *
 * `verified`: signed by a publisher this OAIY trusts, every file as signed.
 * `quarantined`: it carries a signature that does not check out; never started.
 * `unsigned`: no signature, in a release build, and not trusted by the person; never
 * started until they trust this exact package.
 * `unsigned-dev`: no signature; it runs because this is a developer build.
 * `trusted-local`: no signature; the person trusted this exact package.
 */
export type PackageTrustState = 'verified' | 'quarantined' | 'unsigned' | 'unsigned-dev' | 'trusted-local';

export interface PackageTrust {
  state: PackageTrustState;
  /** Who signed it (`verified` only). */
  publisher?: string;
  /** The pinned key that verified it (`verified` only). */
  keyId?: string;
  /** The release the signer wrote into the signed payload (`verified` only). */
  version?: string;
  /** Why, for every state but `verified`. */
  reason?: string;
  /** When the person trusted it (`trusted-local` only). */
  trustedAt?: string;
}

/** One plugin as the registry reports it (`GET /api/plugins`). */
export interface PluginRecord {
  id: string;
  state: PluginState;
  /** What a plugin held back (not trusted yet) says it is, for showing alone: its name, version and capabilities. */
  declared?: { name: string; version: string; capabilities: string[] };
  /** Present for every state that is not `running`. */
  reason?: string;
  dir: string;
  /** Absent only when the manifest could not be loaded. */
  trust?: PackageTrust;
  manifest?: {
    name: string;
    version: string;
    publisher?: string;
    description?: string;
    connectors?: Array<{ id: string; commands: string[] }>;
    events?: string[];
    /** Declared host permissions; each call is still gated server-side. */
    capabilities?: string[];
    /** Commands with effects a retry must not repeat. */
    commands?: { journalled?: string[] };
    /** schemaVersion 4: the built-in modules it provides (the phone, the calendar). */
    modules?: { provides: string[]; connector?: string };
    /** schemaVersion 4: its service-definition actions offered to the agent. */
    agentTools?: Array<{ action: string; name: string; description?: string; audience?: string[]; confirm?: string }>;
    /** schemaVersion 4: its setup wizard, as the desktop validated it (version and title filled in). */
    setup?: SetupDeclJson;
    /** Its screens, pages and cards (presentation only; see sections.ts). */
    ui?: { screens?: Array<{ id: string; title?: string; entry?: string; files?: string[] }> } & Record<string, unknown>;
  };
  /** Capability names rewritten from a pre-OAIY spelling, for a UI nudge. */
  legacyCapabilities?: Array<[string, string]>;
  /** Declared capabilities that grant nothing (a typo, or a name OAIY has no
   *  equivalent for). Worth surfacing so a mystery denial has a cause. */
  unknownCapabilities?: string[];
  userDisabled: boolean;
  restartAttempts: number;
  /** Supervisor health report; absent before the first probe or after failure. */
  lastHealth?: { status: string; detail?: string; components?: Record<string, unknown> };
  lastHealthAt?: string;
  lastHealthError?: string;
}

/** One test of a command's answer: a dot-separated `path` and exactly one operator. A missing path equals null. */
export interface SetupConditionJson {
  path: string;
  equals?: unknown;
  present?: boolean;
  in?: unknown[];
  notIn?: unknown[];
}

/** A step's `done` or `when`: a read-only command sent with no payload, and one condition inline or `all` of a list. */
export type SetupCheckJson = { command: string; all?: SetupConditionJson[] } & Partial<SetupConditionJson>;

export type SetupRequirementJson =
  | { kind: 'service'; id: string; why?: string }
  /** Met by the model chosen in Engines for the group: a plugin never names a model. */
  | { kind: 'engineModel'; group: string; why?: string };

export interface SetupFieldJson {
  key: string;
  label: string;
  type: 'bool' | 'choice' | 'text' | 'number';
  options?: Array<{ value: string | number | boolean; label: string }>;
  help?: string;
}

/** One step of a plugin's setup (the manifest's `setup.steps[]`). */
export type SetupStepJson = {
  id: string;
  title: string;
  description?: string;
  optional?: boolean;
  when?: SetupCheckJson;
} & (
  | { kind: 'permissions' }
  | { kind: 'requirements'; requires: SetupRequirementJson[] }
  /** `read` absent: `settings.get`, the settings under `settings`; a `read` with no path: the whole answer. */
  | { kind: 'settings'; fields: SetupFieldJson[]; read?: { command: string; path?: string }; write?: { command: string } }
  | { kind: 'screen'; screen: string; view: string; done?: SetupCheckJson }
  | { kind: 'host'; action: string }
);

/** A plugin's setup (schemaVersion 4), as its record carries it. */
export interface SetupDeclJson {
  version: number;
  title: string;
  steps: SetupStepJson[];
}

export interface PluginsSnapshot {
  plugins: PluginRecord[];
  root: string;
  scan: { added: number; unchanged: number; invalid: number };
}

// ----- modules (the parts of OAIY a plugin brings: the phone, the calendar) -----

/** One module as `GET /api/modules` reports it. */
export interface ModuleRecord {
  id: string;
  name: string;
  /** On while a plugin provides it (a crashed or stopped provider keeps it on). */
  enabled: boolean;
  builtin: boolean;
  /** Why it is off. */
  reason?: string;
  provider: { pluginId: string; name: string; state: PluginState; connector?: string; declared: boolean } | null;
  leases?: string[];
  uses?: string[];
  store?: string[];
}

/** One plugin screen in the dashboard (`ui.nav[]`). */
export interface PageContribution {
  /** `plugin:<pluginId>:<navId>`. */
  view: string;
  pluginId: string;
  pluginName: string;
  navId: string;
  label: string;
  /** The `ui.screens` id it shows. */
  screen: string;
  icon?: string;
  badge?: string;
  module?: string;
}

/**
 * A sidebar section plugins add or extend. `id` is a built-in section's id
 * (its pages go after that section's own tabs), `plugin-section:<pluginId>:<id>`
 * for a plugin's own (`ui.sections`), or a lone page's own view id.
 */
export interface SectionContribution {
  id: string;
  builtin: boolean;
  pluginId?: string;
  pluginName?: string;
  label?: string;
  icon?: string;
  /** A plugin's own section only; a built-in keeps its own group. */
  group?: 'Home' | 'Work' | 'Setup';
  badge?: string;
  module?: string;
  pages: PageContribution[];
}

/** An Overview card a plugin contributes (`ui.overview[]`). */
export interface OverviewContribution {
  pluginId: string;
  pluginName: string;
  id: string;
  kind: 'hero' | 'status' | 'tile';
  title: string;
  icon?: string;
  module?: string;
  /** Texts by name: plain, `$health.<path>` or `$poll.<statusCardId>.<path>` (looked up by bind.ts, never evaluated). */
  bind: Record<string, string>;
  cta?: { label: string; view: string };
  /** Where a click on a tile goes. */
  view?: string;
}

/** A read-only plugin command polled for `$poll` bindings (`ui.statusCards[]`). */
export interface PollContribution {
  pluginId: string;
  /** The status card's id, as `$poll.<id>` names it. */
  id: string;
  connector: string;
  command: string;
  /** At least 5000. */
  intervalMs: number;
}

/** A plugin's service-definition action offered to the agent (`agentTools[]`). */
export interface AgentToolContribution {
  pluginId: string;
  name: string;
  action: string;
  definition: string;
  actionId: string;
  description: string;
  inputSchema: Record<string, unknown>;
  sideEffects?: string;
  audience: string[];
  confirm?: string;
  timeoutMs?: number;
}

/** What the enabled plugins add (a turned-off plugin's, and a module that is off's, are left out). */
export interface Contributions {
  sections: SectionContribution[];
  overview: OverviewContribution[];
  polls: PollContribution[];
  agent: { tools: AgentToolContribution[] };
  setup: Array<{ pluginId: string; title: string; version: number; steps: number }>;
}

/** Something of a plugin that could not be used, and why. `pluginId` is left out when it is about more than one plugin. */
export interface ModuleWarning {
  message: string;
  pluginId?: string;
}

export interface ModulesSnapshot {
  /** Moves only when something here changes (it is the ETag). */
  revision: number;
  modules: ModuleRecord[];
  /** Partial from an older desktop (step 1's was `{}`): read each list with `?? []`. */
  contributions: Partial<Contributions>;
  /** (an older desktop sends the sentence alone) */
  warnings: Array<ModuleWarning | string>;
}

export const modules = {
  /** The snapshot and its ETag; `null` when it has not changed since `etag` (304). */
  list: async (etag?: string | null): Promise<{ snapshot: ModulesSnapshot; etag: string | null } | null> => {
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), 15000);
    try {
      const resp = await windowFetch(`${API_BASE}/api/modules`, {
        headers: etag ? { 'If-None-Match': etag } : {},
        cache: 'no-store',
        signal: ac.signal,
      });
      if (resp.status === 304) return null;
      if (!resp.ok) throw new ApiError(resp.status, statusWords(resp));
      return { snapshot: (await resp.json()) as ModulesSnapshot, etag: resp.headers.get('ETag') };
    } finally {
      clearTimeout(timer);
    }
  },
};

// ----- pairing (a consumer earning a bearer token) -----

/** What a paired app may reach: an app's (flows, plugins, AI models) or an Agent's (those, the phone, calendar, contacts and settings). */
export type PairingAccess = 'apps' | 'agent';

export interface PendingPairing {
  pairingId: string;
  product: string;
  label?: string;
  origin?: string;
  code: string;
  /** What it asks for (an older desktop does not say: an app's). */
  access?: PairingAccess;
  status: 'pending' | 'approved' | 'denied' | 'expired';
  createdAtMs: number;
}

export interface CompanionEndpointKey {
  kty: string;
  crv: string;
  publicKey: string;
  thumbprint: string;
}
export interface CompanionApproved {
  deviceId: string;
  displayName: string;
  endpointKey: CompanionEndpointKey;
  approvedAt: string;
}
export interface CompanionPending {
  id: string;
  deviceId: string;
  displayName: string;
  thumbprint: string;
  /** Grouped hex the operator reads aloud against the phone's screen. */
  fingerprint: string;
  endpointKey: CompanionEndpointKey;
  receivedAt: string;
}
export interface CompanionStatus {
  available: boolean;
  protectionLabel?: string;
  endpointKey?: CompanionEndpointKey;
  rosterRevision: number;
  rosterHash: string;
  approvedMobiles: CompanionApproved[];
  pendingApprovals: CompanionPending[];
  remoteAccessReady: boolean;
  warning?: string;
}
export interface CompanionOfferRequest {
  appId?: string;
  workspaceId?: string;
  desktopConnectionId?: string;
}
export interface CompanionOffer {
  requestId: string;
  payload: Record<string, unknown>;
  /** The exact JSON to paste into the phone when a camera isn't an option. */
  encodedPayload: string;
  qrSvg: string;
}

export interface PairedApp {
  id: string;
  product: string;
  label?: string;
  /** The browser origin this token was granted to. `product` and `label` are
   *  both supplied by the consumer and neither is unique, so this is the only
   *  field that says WHICH site holds the grant. Absent for a native caller. */
  origin?: string | null;
  access?: PairingAccess;
  createdAtMs: number;
  /** When it was last used (the desktop notes it at most once a day); none: not since it was approved. */
  lastUsedMs?: number | null;
}

export const pairing = {
  /** Pending requests awaiting the user's approval (privileged — the webview). */
  pending: () => request<{ pending: PendingPairing[] }>('/api/bridge/pairing'),
  approve: (id: string) =>
    request<void>(`/api/bridge/pairing/${encodeURIComponent(id)}/approve`, { method: 'POST' }),
  deny: (id: string) =>
    request<void>(`/api/bridge/pairing/${encodeURIComponent(id)}/deny`, { method: 'POST' }),
  /** Apps currently paired (secret-free). */
  paired: () => request<{ paired: PairedApp[] }>('/api/bridge/pairings'),
  revoke: (id: string) =>
    request<void>(`/api/bridge/pairings/${encodeURIComponent(id)}`, { method: 'DELETE' }),
};

// ----- orchestration (apps that put questions to the AI models: the desktop's `orchestrate/`) -----

/** Where an app asks from: the part of its request it did not write. */
export type AskingFrom = { kind: 'page'; origin: string } | { kind: 'program' } | { kind: 'preview'; origin: string; project: string } | { kind: 'own' };
/** Where what a model is told goes. */
export type ModelPlace = { kind: 'engine' } | { kind: 'thisComputer' | 'network' | 'cloud'; host: string };

/**
 * The kind of work an agent does: OAIY has an order of models for each. `look` is questions about pictures, `picture` makes
 * them from words and `edit` out of others.
 */
export type AgentWork = 'everyday' | 'quick' | 'careful' | 'look' | 'picture' | 'edit';

/** A model a question can go to. The engine's has no name here: it is whichever model the engine has. */
export interface ModelWay {
  provider: string;
  providerName: string;
  model: string;
  destination: ModelPlace;
}

/**
 * The models for one kind of work, the first choice first. Without an order of its `own`, other questions go the way everyday
 * work does, changing pictures the way making them does, and making them to OAIY's engine.
 */
export interface WorkRoute {
  work: AgentWork;
  own: boolean;
  models: ModelWay[];
  /** A question waits for the first model, rather than going to another of the owner's computers that is free. */
  waits: boolean;
}

/** How an app's agents are routed: the ones fixed to one model, and whether OAIY may send the others to a company. */
export interface AgentRouting {
  agents: Record<string, { provider: string; model: string }>;
  cloud: boolean;
}

export interface OrchestrationAsk {
  id: string;
  code: string;
  app: { id: string; name: string };
  from: AskingFrom;
  purpose?: string | null;
  /** What each agent's work is like, and whether it must stay on this computer. Which model does it is OAIY's to say. */
  agents: { id: string; label: string; wants: { where: 'any' | 'local'; work: AgentWork } }[];
  budgetUsd: number;
  hours: number;
  /** The earlier run it asks to go on with. */
  resumes?: { runId: string; openedAtMs: number; spentUsd: number } | null;
  createdAtMs: number;
}

export interface ModelChoice {
  provider: string;
  name: string;
  model: string | null;
  destination: ModelPlace;
  available: boolean;
  why?: string | null;
  /** How it stands for the work that not every model does: an engine has another model for it. */
  works?: Partial<Record<AgentWork, { model: string | null; available: boolean; why?: string | null }>>;
}

/** What a model costs: in dollars for a million tokens, or for a picture it makes. */
export type ModelRate = { inputUsd: number; outputUsd: number } | { pictureUsd: number };
/** A price that was entered. A model can have one of each kind; what is not of its kind is null. */
export interface ModelPrice {
  provider: string;
  model: string;
  inputUsd: number | null;
  outputUsd: number | null;
  pictureUsd?: number | null;
  version: number;
  setAtMs: number;
}

export interface OrchestrationSession {
  id: string;
  app: { id: string; name: string };
  from: AskingFrom;
  agents: {
    id: string;
    label: string;
    work: AgentWork;
    local: boolean;
    /** The one model it is fixed to; else OAIY routes it. */
    pinned: ModelWay | null;
    /** The model that answered it last. */
    last: { model: string; provider: string; destination: ModelPlace; atMs: number } | null;
  }[];
  /** Whether OAIY may send its questions to a company's model. */
  cloud: boolean;
  live: boolean;
  createdAtMs: number;
  expiresAtMs: number;
  ceilingUsd: number;
  spentUsd: number;
  heldUsd: number;
  /** Calls that were sent and whose cost is not known. */
  uncertain: { runId: string; requestId: string; agentId: string; heldUsd: number }[];
  runs: { id: string; chat: boolean; open: boolean; openedAtMs: number; decisions: number }[];
}

export interface OrchestrationOverview {
  requests: OrchestrationAsk[];
  sessions: OrchestrationSession[];
  prices: ModelPrice[];
  routes: WorkRoute[];
  /** The models to choose from; there while a request waits, and when asked for. */
  choices?: ModelChoice[];
  /** What waits and what is being answered, in the order it came; and what was done lately, the last first. */
  queue?: OrchestrationJob[];
  recent?: OrchestrationJob[];
}

/** Its place in OAIY's queue: how many are before it, and whether it waits for a model that is busy with something else. */
export interface QueuePlace {
  ahead: number;
  paused: boolean;
}

/** One question or picture that waits, is under way or is over: what kind of work it is, not what was said. */
export interface OrchestrationJob {
  runId: string;
  requestId: string;
  agent: string;
  work: AgentWork;
  status: OrchestrationDecision['status'];
  app: { name: string; from: AskingFrom | null };
  askedAtMs: number;
  sentAtMs: number | null;
  endedAtMs: number | null;
  model: string | null;
  provider: string | null;
  latencyMs: number;
  costUsd: number;
  settlement: OrchestrationDecision['settlement'];
  error: string | null;
  queue?: QueuePlace;
}

/** One question an app put to an agent, as its owner sees it: what became of it, not what was said. */
export interface OrchestrationDecision {
  requestId: string;
  agentId: string;
  status: 'queued' | 'running' | 'decided' | 'failed' | 'cancelled';
  action?: string;
  /** Only for the owner's own question (`trial`). */
  arguments?: Record<string, unknown>;
  model: { asked: string | null; answered: string | null };
  provider: string | null;
  /** The models OAIY tried before that one, and why each did not take it. */
  passed: { model: string; why: string }[];
  latencyMs: number;
  costUsd: number;
  settlement: 'free' | 'pending' | 'settled' | 'uncertain';
  error?: { code: string; message: string };
  askedAtMs: number;
  /** While it is queued. */
  queue?: QueuePlace;
  /** What it made, where it was to make pictures. */
  pictures?: { id: string; type: string; width: number; height: number; bytes: number }[];
}

export interface OrchestrationRun {
  runId: string;
  status: string;
  agents: { id: string; label: string }[];
  decisions: OrchestrationDecision[];
}

export const orchestration = {
  overview: (choices = false) => request<OrchestrationOverview>(`/api/ai/orchestration${choices ? '?choices=true' : ''}`),
  /** Let an app in: how its agents are routed, the most it may spend, and for how long. */
  approve: (id: string, answer: { routing: AgentRouting; ceilingUsd: number; hours: number }) =>
    request<void>(`/api/ai/orchestration/requests/${encodeURIComponent(id)}/approve`, { method: 'POST', body: JSON.stringify(answer) }),
  deny: (id: string) => request<void>(`/api/ai/orchestration/requests/${encodeURIComponent(id)}/deny`, { method: 'POST' }),
  end: (id: string) => request<void>(`/api/ai/orchestration/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  run: (id: string) => request<OrchestrationRun>(`/api/ai/orchestration/runs/${encodeURIComponent(id)}`),
  /** OAIY's order of models for a kind of work; an empty one gives up its own. */
  setRoute: (work: AgentWork, models: { provider: string; model: string }[], waits = false) =>
    request<void>('/api/ai/orchestration/routes', { method: 'POST', body: JSON.stringify({ work, models, waits }) }),
  /** Route an app that is let in another way, from its next question on. */
  reroute: (id: string, routing: AgentRouting) =>
    request<void>(`/api/ai/orchestration/sessions/${encodeURIComponent(id)}/routes`, { method: 'POST', body: JSON.stringify(routing) }),
  /** Take one job back, out of the queue or while it is under way. */
  withdraw: (runId: string, requestId: string) =>
    request<void>(`/api/ai/orchestration/queue/${encodeURIComponent(runId)}/${encodeURIComponent(requestId)}`, { method: 'DELETE' }),
  /** A picture made in one of the owner's own tries, as a `data:` URL. */
  picture: (runId: string, id: string) =>
    request<{ url: string }>(`/api/ai/orchestration/runs/${encodeURIComponent(runId)}/pictures/${encodeURIComponent(id)}?as=url`),
  /** Put one question, or one picture to make or change, to a few models at once, each `times` times; `null` is whichever OAIY sends that work to. */
  trial: (body: { work: AgentWork; question: string; answers: string[]; images: string[]; size?: string; models: ({ provider: string; model: string } | null)[]; times: number; ceilingUsd: number }) =>
    request<{ runId: string; sessionId: string }>('/api/ai/orchestration/trial', { method: 'POST', body: JSON.stringify(body) }),
  setPrice: (provider: string, model: string, price: ModelRate | null) =>
    request<void>('/api/ai/orchestration/prices', { method: 'POST', body: JSON.stringify({ provider, model, ...price }) }),
  /** The person looked at the provider's usage page: that call was charged, or was not. */
  settle: (runId: string, requestId: string, charged: boolean) =>
    request<void>('/api/ai/orchestration/charges/settle', { method: 'POST', body: JSON.stringify({ runId, requestId, charged }) }),
};

/**
 * Companion device trust, scoped to the broker plugin that asked.
 *
 * The plugin id is a path segment rather than an implicit "the companion
 * plugin" because the host gates each route on that plugin declaring
 * `oaiy.companion.admission` — the id IS the authorisation subject, so it has
 * to travel with the call.
 */
export interface CompanionRelayStatus {
  configured: boolean;
  baseUrl?: string;
  appId?: string;
  /** Whether a credential is held. The credential itself never comes back. */
  hasToken: boolean;
}
export interface CompanionRelayRequest {
  baseUrl: string;
  token: string;
  appId?: string;
}

export const companion = {
  /** The relay is per-machine, not per-plugin: it is the user's account with a
   *  relay deployment, and two broker plugins reach the same one. */
  relayStatus: () => request<CompanionRelayStatus>('/api/companion/relay'),
  setRelay: (body: CompanionRelayRequest) =>
    request<CompanionRelayStatus>('/api/companion/relay', {
      method: 'POST',
      body: JSON.stringify(body),
    }),
  clearRelay: () => request<CompanionRelayStatus>('/api/companion/relay', { method: 'DELETE' }),
  status: (plugin: string) => request<CompanionStatus>(`/api/companion/${encodeURIComponent(plugin)}/pairing`),
  createOffer: (plugin: string, body: CompanionOfferRequest) =>
    request<CompanionOffer>(`/api/companion/${encodeURIComponent(plugin)}/pairing/offers`, {
      method: 'POST',
      body: JSON.stringify(body ?? {}),
    }),
  receiveResponse: (plugin: string, response: unknown) =>
    request<CompanionPending>(`/api/companion/${encodeURIComponent(plugin)}/pairing/responses`, {
      method: 'POST',
      body: JSON.stringify(response),
    }),
  approve: (plugin: string, id: string) =>
    request<CompanionApproved>(
      `/api/companion/${encodeURIComponent(plugin)}/pairing/approvals/${encodeURIComponent(id)}/approve`,
      { method: 'POST' },
    ),
  deny: (plugin: string, id: string) =>
    request<void>(
      `/api/companion/${encodeURIComponent(plugin)}/pairing/approvals/${encodeURIComponent(id)}/deny`,
      { method: 'POST' },
    ),
  revoke: (plugin: string, thumbprint: string) =>
    request<void>(
      `/api/companion/${encodeURIComponent(plugin)}/mobiles/${encodeURIComponent(thumbprint)}`,
      { method: 'DELETE' },
    ),
  rotate: (plugin: string) =>
    request<CompanionStatus>(`/api/companion/${encodeURIComponent(plugin)}/identity/rotate`, {
      method: 'POST',
    }),
};

export interface LinkConnector {
  id: string;
  name: string;
  description?: string;
  docsUrl?: string;
  defaultBaseUrl?: string;
  scopes: string[];
}
export type LinkPhase =
  | { phase: 'idle' }
  | { phase: 'awaitingBrowser'; authorizeUrl: string }
  | { phase: 'exchanging' }
  | { phase: 'linked' }
  | { phase: 'failed'; message: string }
  | { phase: 'cancelled' };
/** What a `LinkStatus.linkError` is about: see there. */
export type LinkErrorKind = 'unusable' | 'notForgotten' | 'copiesLeft';

export interface LinkStatus {
  linked: boolean;
  connectorId?: string;
  connectorName?: string;
  baseUrl?: string;
  accountName?: string;
  accountId?: string;
  grantedScopes?: string;
  linkedAt?: string;
  /** When the provider was last told this desktop is here. */
  lastHeartbeatAt?: string;
  /** Why the last heartbeat failed, if it did. */
  heartbeatError?: string;
  /** When the command lane last polled cleanly. On a long poll, a clean return
   *  is the only evidence it is alive — without it, "never started" and
   *  "running fine" look identical. */
  lastRelayAt?: string;
  /** Why the command lane stopped. Its failures are invisible on this machine:
   *  they show up on the provider's website as "no desktop picked it up in
   *  time", which reads as a broken connection rather than a lane erroring. */
  relayError?: string;
  /** Why the command lane is not used at all: the provider gives this link no
   *  commands (a link made for AI alone), in its words. Neither an error nor a
   *  lane listening; the lane rests until the link changes. */
  relayNotUsed?: string;
  /** When this desktop last looked at the account's queued flow runs, and why
   *  it stopped if it did (a run it claimed and could not report on). */
  lastFlowRunAt?: string;
  flowRunError?: string;
  /** Which lanes the linked connector declares at all, so the UI can tell a
   *  lane that is broken from one this provider never had. Absent from an older
   *  host, hence optional. */
  heartbeatSupported?: boolean;
  relaySupported?: boolean;
  sealedFlowsSupported?: boolean;
  lastSealedFlowAt?: string;
  sealedFlowError?: string;
  /** This desktop's storage-node enrolment. The fingerprint is what the owner
   *  compares against the one their browser shows before approving — the whole
   *  ceremony rests on the two matching, so it has to be visible here. */
  dataNode?: {
    fingerprint: string;
    /** The provider's vocabulary: pending | approved | revoked. */
    status: string;
    /** Approved AND holding an unexpired certificate — a node can be approved
     *  with an expired one and have no authority. */
    approved: boolean;
    keyGeneration: number;
    displayName?: string;
  };
  dataNodeError?: string;
  dataNodeSupported?: boolean;
  /** Plugin events kept for the account until FormLogic can take them. */
  outbox?: { waiting: number; oldestAt?: string | null; lastError?: string | null; lastSentAt?: string | null; nextAttemptAt?: string | null };
  /** A stored file of the link that could not be used, a link that could not be
   *  forgotten, or a copy of an earlier key that forgetting it could not remove. `kind`
   *  says which. With `unusable` and `linked: false` it is NOT "nobody linked this
   *  desktop": the file is there, was left as it was, and a new link puts it aside. With
   *  `notForgotten` the key is still stored and `linked` is true. With `copiesLeft` the
   *  link was forgotten and a copy of the key is still on the disk: `link.removeCopies`
   *  tries again. The message never holds what is in the file. */
  linkError?: { file: string; message: string; kind: LinkErrorKind };
  attempt: LinkPhase;
  /** Every provider this build can link to — the UI hardcodes no list. */
  available: LinkConnector[];
}

/** The one outbound account link. Generic over the provider: see
 *  `resources/connectors/*.json`. */
export const link = {
  status: () => request<LinkStatus>('/api/link'),
  start: (connectorId: string, baseUrl: string) =>
    request<{ authorizeUrl: string }>('/api/link/start', {
      method: 'POST',
      body: JSON.stringify({ connectorId, baseUrl }),
    }),
  unlink: () => request<LinkStatus>('/api/link', { method: 'DELETE' }),
  /** Try again to remove the copies of an earlier key that `unlink` could not (the
   *  `copiesLeft` error). Only the copies: a link there is now is not forgotten by it. */
  removeCopies: () => request<LinkStatus>('/api/link?copiesOnly=true', { method: 'DELETE' }),
  /** Abandon an attempt in flight. Distinct from unlink, which throws away a
   *  credential we already hold. */
  cancel: () => request<LinkStatus>('/api/link/cancel', { method: 'POST' }),
};

export const plugins = {
  list: () => request<PluginsSnapshot>('/api/plugins'),
  /** Its answer comes once the plugin runs: after an earlier stop, its files checked, the engines up and its handshake,
   *  which together can pass the 15 s default with nothing wrong. */
  start: (id: string) =>
    request<void>(`/api/plugins/${encodeURIComponent(id)}/start`, { method: 'POST' }, 60_000),
  stop: (id: string) =>
    request<void>(`/api/plugins/${encodeURIComponent(id)}/stop`, { method: 'POST' }),
  setEnabled: (id: string, enabled: boolean) =>
    request<PluginRecord>(`/api/plugins/${encodeURIComponent(id)}/enabled`, {
      method: 'POST',
      body: JSON.stringify({ enabled }),
    }),
  logs: (id: string, tail = 200) =>
    request<{ lines: LogLine[] }>(
      `/api/plugins/${encodeURIComponent(id)}/logs?tail=${tail}`,
    ),
  /** Install (or replace) a plugin from a path on this machine — a plugin folder,
   *  .zip or .tar.gz of one. Installing native code, so it's Desktop-window only.
   *  `setup` is there when the plugin declares a setup wizard; `trust` is what its
   *  package was found to be (a signed package that fails is not installed at all). */
  install: (source: string) =>
    request<{
      id: string;
      name: string;
      version: string;
      replaced: boolean;
      trust?: PackageTrust;
      setup?: { version: number; title: string };
      /** An update of a plugin that was running: started again, or not, and why not (the new package not trusted, say). */
      restarted?: boolean;
      notRestarted?: string;
    }>(
      '/api/plugins/install',
      { method: 'POST', body: JSON.stringify({ source }) },
      // Large archives + stopping a running plugin + restarting/handshaking can easily exceed the 15 s default.
      120_000,
    ),
  /** Trust this exact, unsigned package (bound to a digest of its files: a change to
   *  any file needs it again). Takes the plugin's id and nothing else; Desktop-window
   *  only, like install. Every file is read for it, which takes a while for a large package. */
  trust: (id: string) =>
    request<PluginRecord>(`/api/plugins/${encodeURIComponent(id)}/trust`, { method: 'POST' }, 60_000),
  /** Stop a plugin and remove it from disk. */
  uninstall: (id: string) =>
    request<void>(`/api/plugins/${encodeURIComponent(id)}`, { method: 'DELETE' }, 60_000),
};

/** An invocable action surface a plugin contributes (`manifest.serviceDefinitions`). */
export interface ServiceDefinitionAction {
  id: string;
  title?: string;
  description?: string;
  sideEffects?: string;
  timeoutMs?: number;
  transport: { kind: string; command?: string };
  inputSchema?: unknown;
}

export interface ServiceDefinition {
  id: string;
  name: string;
  version?: string;
  description?: string;
  category?: string;
  actions: ServiceDefinitionAction[];
  /** Which plugin contributed it — stamped by the host, not self-declared. */
  pluginId: string;
}

export const serviceDefinitions = {
  list: () => request<{ definitions: ServiceDefinition[] }>('/api/services/definitions'),
  invoke: (definitionId: string, actionId: string, input?: unknown, idempotencyKey?: string) =>
    request<{ ok: boolean; result?: unknown }>(
      `/api/services/actions/${encodeURIComponent(definitionId)}/${encodeURIComponent(actionId)}/invoke`,
      { method: 'POST', body: JSON.stringify({ input, idempotencyKey }) },
    ),
};

// ----- bridge (connector commands + plugin events) -----

/** What a plugin-contributed screen needs from the host to be useful. */
/** The Node runtime the bundled CLI runs under. */
export interface NodeSnapshot {
  available: boolean;
  source: 'bundled' | 'portable' | 'system' | 'none';
  path?: string | null;
  version?: string | null;
  installing: boolean;
  installsVersion: string;
}

export const nodeRuntime = {
  status: () => request<NodeSnapshot>('/api/node'),
  /** Download the pinned portable Node; progress streams via logs. */
  install: () => request<void>('/api/node/install', { method: 'POST' }),
  logs: (tail = 200) => request<LogLine[]>(`/api/node/logs?tail=${tail}`),
};

export interface RuntimeStatus {
  ready: boolean;
  deviceId: string;
  flowRuntime: {
    cliResolved: boolean;
    cliKind: string;
    /** What the CLI runs flows on. `ready` only when it answered that it is ZIPP; `unknown` until it has been asked. */
    engine?: { name: string | null; release: string | null; status: 'ready' | 'unavailable' | 'unknown'; reason?: string | null };
    detail?: string | null;
  };
  /** `lastFailedAt`: when the newest failed or timed-out run ended (Overview judges "failed since you looked" by it). */
  runs: { queued: number; known: number; failed?: number; lastFailedAt?: string | null };
  nodeRuntime?: NodeSnapshot | null;
  plugins: { serving: number; total: number };
}

export type RunStatus =
  | 'queued'
  | 'running'
  | 'succeeded'
  | 'failed'
  | 'timed_out'
  | 'cancelled';

/** One row of run history. Mirrors the ledger's `RunRecord` wire shape. */
export interface RunRecord {
  runId: string;
  status: RunStatus;
  callerProduct: string;
  /** Who asked, in the caller's own words (its `caller.label`), when it gave them. */
  caller?: { product: string; label?: string };
  flowId?: string;
  correlationId: string;
  idempotencyKey?: string;
  /** The flow's named inputs, as it was asked. */
  input?: Record<string, unknown> | null;
  /** Its time limit (ms); none is the worker's own (two minutes). */
  timeoutMs?: number;
  mode: string;
  /** Asked to stop while it runs: it stays `running` until the runner notices. */
  cancelRequested?: boolean;
  runtime?: string;
  claimedBy?: string;
  /** The runner's report: `output.output` is the flow's own answer, `output.results` each step's. */
  output?: unknown;
  error?: {
    code: string;
    message: string;
    detail?: string;
    nodeId?: string;
    capability?: string;
    retryable?: boolean;
  };
  reservedAt: string;
  startedAt?: string;
  finishedAt?: string;
  /** The run (and the first of its tree) that started this one, through a trigger's binding. */
  lineage?: { rootRunId?: string | null; parentRunId?: string | null; bindingId?: string | null; depth?: number };
  triggerEvent?: string;
  /** Run confined whoever asked: a run again of a run with outside input. */
  confined?: boolean;
}

/** A stored flow, by its id and name (`GET /api/bridge/flows`). */
export interface FlowName {
  flowId: string;
  name: string;
  /** A macro of the flow editor's: a part its flows use as a node, kept for them, not a flow of its own. */
  macro?: boolean;
}

/**
 * What starts a flow by itself: its event happens, and the flow runs (`GET /api/bridge/triggers`, a trigger's binding).
 * A save replaces the whole trigger, so one is always sent back with every field it was read with, those this page has
 * no name for among them.
 */
export interface FlowTrigger {
  id: string;
  /** The event's name: a plugin's (`aokie.call.ended`), or a flow's end (`flow.succeeded`). */
  event: string;
  flowId: string;
  /** `manual`: made as a button; no event starts it, whatever its `event` says. */
  mode: string;
  enabled: boolean;
  /** JavaScript over the event; the flow starts only when it is true. */
  condition?: string | null;
  /** The flow's inputs, each from the event (`$event.data.<field>`) or a text. */
  inputMap?: Record<string, string>;
  sortOrder?: number;
  [field: string]: unknown;
}

/** A key no other request has, for a run asked for from here. */
function freshKey(): string {
  try {
    return crypto.randomUUID();
  } catch {
    return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;
  }
}

export interface RunHistory {
  runs: RunRecord[];
  total: number;
  byStatus?: Partial<Record<RunStatus, number>>;
  /** Older runs this filter and search find, past this answer (a desktop from before says nothing). */
  more?: boolean;
}

/** Where a page of history starts, and what it is narrowed to: the runs asked before `before` (the last run of the
 *  page before), those `q` finds (their flow, who asked, event, error, ids or inputs), one flow's. */
export interface RunPage {
  before?: Pick<RunRecord, 'reservedAt' | 'runId'>;
  q?: string;
  flowId?: string;
}

/** An event that arrived and produced no work. */
export interface DeadLetter {
  id: string;
  source: string;
  event: string;
  reason: { kind: 'shed' | 'not_reserved' | 'not_delivered'; detail?: string };
  envelope: unknown;
  recordedAtMs: number;
  attempts: number;
  lastAttemptMs?: number;
  lastOutcome?: string;
}

export const bridge = {
  /** Can this runtime actually run a flow? (health only asserts identity.) */
  status: () => request<RuntimeStatus>('/api/bridge/status'),
  /** Run history, newest first. `statuses` empty means every state — omitting
   *  the filter entirely is the worker's queued-only poll, not what a UI wants. */
  runs: (statuses: RunStatus[] | 'all' = 'all', limit = 50, page?: RunPage) => {
    const extra = [
      page?.before ? `&before=${encodeURIComponent(page.before.reservedAt)}&beforeRun=${encodeURIComponent(page.before.runId)}` : '',
      page?.q?.trim() ? `&q=${encodeURIComponent(page.q.trim())}` : '',
      page?.flowId ? `&flowId=${encodeURIComponent(page.flowId)}` : '',
    ].join('');
    return request<RunHistory>(
      `/api/bridge/runs?status=${encodeURIComponent(
        statuses === 'all' ? 'all' : statuses.join(','),
      )}&limit=${limit}${extra}`,
    );
  },
  /** Forget finished runs. Queued and running work is kept — the host refuses
   *  to delete a record for work still in flight. Returns how many went. */
  clearRuns: () =>
    request<{ cleared: number; total: number }>('/api/bridge/runs', { method: 'DELETE' }),
  /** One run, as it is now. */
  run: (runId: string) => request<RunRecord>(`/api/bridge/runs/${encodeURIComponent(runId)}`),
  /** Stop a run: a queued one is cancelled at once (`cancelled`); a running one is asked to stop and stays
   *  `running` (`cancelRequested`) until its runner notices. */
  cancelRun: (runId: string) =>
    request<{ runId: string; status: RunStatus; cancelRequested?: boolean }>(
      `/api/bridge/runs/${encodeURIComponent(runId)}/cancel`,
      { method: 'POST', body: '{}' },
    ),
  /** Run a stored flow again, here, as a new run (`async`: this desktop's worker runs it). The desktop takes the inputs
   *  and time limit from the run it repeats (`again`), and its confinement too: a run again of a run with outside input
   *  (a text's, a webhook's) is confined as that run was. Its own key, so it is never taken for that run's retry. */
  runAgain: (run: Pick<RunRecord, 'runId' | 'flowId'>) => {
    const key = `oaiy-desktop:${run.flowId}:${freshKey()}`;
    return request<RunRecord>('/api/bridge/runs', {
      method: 'POST',
      body: JSON.stringify({
        protocol: 'oaiy-bridge/1',
        caller: { product: 'oaiy-desktop', label: 'You, from Run history' },
        flowId: run.flowId,
        again: run.runId,
        mode: 'async',
        correlationId: key,
        idempotencyKey: key,
      }),
    });
  },
  /** The flows stored on this desktop, each by its id and name. */
  flows: () => request<{ flows: FlowName[] }>('/api/bridge/flows'),
  /** What starts the flows by itself, in the order it was made. */
  triggers: () => request<{ bindings: FlowTrigger[] }>('/api/bridge/triggers'),
  /** Store a trigger whole (a new id adds one, a known one is replaced). A condition is checked by the flows' own
   *  engine first, which may have to start for it: longer than the 15 s default with nothing wrong. */
  saveTrigger: (trigger: FlowTrigger) =>
    request<{ bindings: FlowTrigger[]; warning?: string }>('/api/bridge/triggers', { method: 'POST', body: JSON.stringify(trigger) }, 60_000),
  deleteTrigger: (id: string) => request<void>(`/api/bridge/triggers/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  /** Invoke a connector command on a plugin, exactly as a flow would.
   *  `idempotencyKey` is required by the gateway for the plugin's journalled
   *  (physically side-effecting) commands, so callers should always pass one. */
  connectorRequest: (
    connectorId: string,
    command: string,
    payload?: unknown,
    idempotencyKey?: string,
  ) =>
    request<{ ok: boolean; result?: unknown }>(
      `/api/bridge/connectors/${encodeURIComponent(connectorId)}/request`,
      { method: 'POST', body: JSON.stringify({ command, payload, idempotencyKey }) },
    ),
  /** Poll plugin events after `since` (0 = from the oldest event still kept, not the tail: page on to `next` for the newest). */
  events: (since: number, limit = 100) =>
    request<{ events: Array<{ seq: number; envelope: Record<string, unknown> }>; next: number }>(
      `/api/bridge/events?since=${since}&limit=${limit}`,
    ),
  /** Events that arrived and produced no work, newest first. */
  deadLetters: (limit = 100) =>
    request<{ deadLetters: DeadLetter[]; total: number }>(
      `/api/bridge/deadletters?limit=${limit}`,
    ),
  /** Re-dispatch one against the CURRENT bindings. `reserved` says whether it
   *  finally produced a run; a redrive that fails again is not an error. */
  redrive: (id: string) =>
    request<{ reserved: boolean; outcomes: string[] }>(
      `/api/bridge/deadletters/${encodeURIComponent(id)}/redrive`,
      { method: 'POST' },
    ),
  dismissDeadLetter: (id: string) =>
    request<void>(`/api/bridge/deadletters/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  /** The AI sources union (local services + configured providers). */
  aiSources: () => request<{ sources: unknown[] }>('/api/ai/sources'),
};

// ----- AI providers (the local AI gateway) -----

export type AiProtocol = 'openai' | 'anthropic';
export type AiCapability = 'chat' | 'transcription' | 'speech' | 'embeddings' | 'realtime';

/** A configured AI provider, secret-free: the API key never leaves the device,
 *  so the wire carries only `hasKey`. */
export interface AiProviderPublic {
  id: string;
  name: string;
  category?: string | null;
  protocol: AiProtocol;
  baseUrl: string;
  model?: string | null;
  capabilities: AiCapability[];
  enabled: boolean;
  allowLocal: boolean;
  hasKey: boolean;
}

/** Upsert body — no key (the key is set separately via `setKey`; an edit that
 *  omits it preserves the existing key). */
export interface AiProviderInput {
  id: string;
  name: string;
  category?: string;
  protocol: AiProtocol;
  baseUrl: string;
  model?: string;
  capabilities?: AiCapability[];
  enabled?: boolean;
  allowLocal?: boolean;
}

/** The ChatGPT connector: a managed `codex` child that owns its own OAuth. */
export interface CodexStatus {
  available: boolean;
  connected: boolean;
  email?: string | null;
  planType?: string | null;
  accountType?: string | null;
  detail?: string | null;
}

export interface CodexLogin {
  loginId?: string | null;
  authUrl?: string | null;
  verificationUrl?: string | null;
  userCode?: string | null;
}

export const codex = {
  status: () => request<CodexStatus>('/api/ai/codex/status'),
  /** Begin sign-in. `deviceCode` shows a code to type instead of a redirect. */
  startLogin: (deviceCode = true) =>
    request<CodexLogin>('/api/ai/codex/login', {
      method: 'POST',
      body: JSON.stringify({ deviceCode }),
    }),
  cancelLogin: () => request<void>('/api/ai/codex/login', { method: 'DELETE' }),
  logout: () => request<void>('/api/ai/codex/logout', { method: 'POST' }),
};

export const aiProviders = {
  list: () => request<{ providers: AiProviderPublic[]; problem?: string }>('/api/ai/providers'),
  upsert: (input: AiProviderInput) =>
    request<{ id: string }>('/api/ai/providers', { method: 'POST', body: JSON.stringify(input) }),
  delete: (id: string) =>
    request<void>(`/api/ai/providers/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  /** Set the plaintext key (stored on-device), or clear it with `null`. */
  setKey: (id: string, key: string | null) =>
    request<void>(`/api/ai/providers/${encodeURIComponent(id)}/key`, {
      method: 'POST',
      body: JSON.stringify({ key }),
    }),
  /** A real authenticated round trip. Resolves on reachable+authorized; throws
   *  (the API returns 502) otherwise. */
  test: (id: string) =>
    request<{ ok: boolean }>(`/api/ai/providers/${encodeURIComponent(id)}/test`, { method: 'POST' }),
  /** The models the provider lists (its `/v1/models`, through the desktop's gateway): reaching it says it answers and takes the key. */
  models: (id: string) =>
    request<{ data?: Array<{ id: string }> }>(`/api/ai/providers/${encodeURIComponent(id)}/v1/models`).then((r) =>
      (r?.data ?? []).map((m) => m.id).filter((m): m is string => typeof m === 'string' && m.trim() !== ''),
    ),
};

// ----- updates -----

export type UpdateState = 'idle' | 'checking' | 'upToDate' | 'available' | 'downloading' | 'ready' | 'installing' | 'failed';

/** One reason an update cannot be installed now, in words for a person. */
export interface UpdateBlocker {
  /**
   * call (OAIY's own line), phoneCall (a phone plugin reports one), callUnknown (a phone plugin cannot say), agentTask, download,
   * mediaJob, enginesUnknown (the engines cannot say), installing, migration or starting. The window shows the message and keys on the code.
   */
  code: string;
  message: string;
}

/** `GET /api/update/status`: what OAIY knows about a newer release. */
export interface UpdateStatus {
  state: UpdateState;
  currentVersion: string;
  /** Always the stable releases. */
  channel: string;
  latestVersion: string | null;
  notes: string | null;
  publishedAt: string | null;
  lastCheckedAt: string | null;
  /** The last thing that went wrong, in words for a person. An install that failed and changed nothing keeps its
   *  download: `ready` again, with this error and `failedDuring: 'install'`. */
  error: string | null;
  failedDuring: 'check' | 'download' | 'install' | null;
  progress: { downloaded: number; total: number | null } | null;
  /** Something to say beside the state: no release for this platform, a Mac's update not out yet, a newer release whose
   *  update for this computer is not out while the one downloaded can be installed, a local build not offered its own
   *  release (beside `upToDate`). */
  note: string | null;
  /** The page the note sends a person to (the releases page, where a Mac's disk image is); null where the note asks
   *  nothing to be done there (a local build's), or there is no note. */
  noteLink?: string | null;
  /** This copy can download and install an update itself. */
  canAutoUpdate: boolean;
  /** When it cannot, why. */
  manualReason: string | null;
  /** No release of OAIY is built for this kind of computer (an Intel Mac): it gets no updates, and the releases page has
   *  nothing for it. `manualReason` says so in words; go by this, not by them. */
  noRelease?: boolean;
  /** What stops an install now; empty when nothing does. */
  blockers: UpdateBlocker[];
  /** The releases page, for a manual download. */
  manualUrl: string;
  /** Whether OAIY looks for updates by itself (a little after it starts, then daily). */
  autoCheck: boolean;
  /** Seconds until a check is allowed again; null when now. */
  nextCheckIn: number | null;
}

export const updates = {
  status: () => request<UpdateStatus>('/api/update/status'),
  /** Look for a newer release now (at most once every 30 seconds). Inside the desktop app it is the window's own command. */
  check: () => (isTauri() ? tauriInvoke<UpdateStatus>('update_check') : request<UpdateStatus>('/api/update/check', { method: 'POST' })),
  /** Download and verify the release the last check found. Answers the status; follow the progress in `status`. */
  download: () => tauriInvoke<UpdateStatus>('update_download'),
  /** Restart to update: stops OAIY, hands over to the installer, and OAIY starts again. Takes no argument. */
  install: () => tauriInvoke<void>('update_install'),
  /** Whether OAIY looks for updates by itself. A check asked for here works either way. */
  setAutoCheck: (enabled: boolean) => tauriInvoke<void>('set_update_auto_check', { enabled }),
};

// ----- formatting helpers used by multiple components -----

/**
 * A size as people see one on a download page or a drive: decimal units (1 GB is 1,000,000,000 bytes), as the
 * engines' catalogue gives its sizes. One download said "6.1 GB" there and "5.68 GiB" beside it.
 */
export function formatBytes(n: number | null | undefined): string {
  if (n == null) return '—';
  if (n < 1000) return `${n} B`;
  if (n < 1e6) return `${(n / 1e3).toFixed(1)} kB`;
  if (n < 1e9) return `${(n / 1e6).toFixed(1)} MB`;
  return `${(n / 1e9).toFixed(1)} GB`;
}

/** A day and a time as this computer writes them, to the minute (nobody needs a backup's or a check's seconds). */
export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return '';
  return new Date(iso).toLocaleString(undefined, { year: 'numeric', month: 'numeric', day: 'numeric', hour: 'numeric', minute: '2-digit' });
}

export function formatSpeed(bps: number | null | undefined): string {
  if (bps == null || bps === 0) return '';
  // `formatBytes` is already per-unit; just append /s.
  return `${formatBytes(bps)}/s`;
}

export function formatEta(secs: number | null | undefined): string {
  if (secs == null || secs < 0) return '';
  if (secs < 60) return `${secs}s left`;
  if (secs < 3600) {
    const m = Math.floor(secs / 60);
    const s = secs % 60;
    return s > 0 ? `${m}m ${s}s left` : `${m}m left`;
  }
  const h = Math.floor(secs / 3600);
  const m = Math.floor((secs % 3600) / 60);
  return m > 0 ? `${h}h ${m}m left` : `${h}h left`;
}

/**
 * Call a Tauri command on OAIY Desktop's Rust side. Inside the
 * OAIY Desktop webview the `__TAURI_INTERNALS__` global is always present;
 * in a plain browser tab it's absent, so we reject with a clear message.
 */
export function tauriInvoke<T>(cmd: string, args?: Record<string, unknown>): Promise<T> {
  const tauri = (window as unknown as {
    __TAURI_INTERNALS__?: { invoke: (cmd: string, args: unknown) => Promise<unknown> };
  }).__TAURI_INTERNALS__;
  if (!tauri) {
    return Promise.reject(new Error('Not running in the OAIY desktop app.'));
  }
  return tauri.invoke(cmd, args ?? {}) as Promise<T>;
}

/** Whether we're running inside OAIY Desktop's Tauri webview. */
export function isTauri(): boolean {
  return !!(window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__;
}

/** Open a folder or file in the OS file manager. */
export function openInExplorer(path: string): Promise<void> {
  return tauriInvoke<void>('open_path', { path });
}

/**
 * Open an external URL in the system default browser. In the Tauri app this
 * invokes the native `open_url` command; in a plain dev browser (vite :17973)
 * it falls back to window.open so the link works there too. Only `http:` and
 * `https:` URLs are permitted, and a Tauri rejection never falls back to
 * `window.open`.
 */
export function openExternal(url: string): void {
  let safeUrl: string;
  try {
    const parsed = new URL(url);
    if (!/^https?:$/i.test(parsed.protocol) || !parsed.host) return;
    safeUrl = parsed.href;
  } catch {
    return;
  }
  const internals = (
    window as unknown as {
      __TAURI_INTERNALS__?: { invoke: (cmd: string, args: unknown) => Promise<unknown> };
    }
  ).__TAURI_INTERNALS__;
  if (internals?.invoke) {
    void internals.invoke('open_url', { url: safeUrl }).catch(() => undefined);
  } else {
    window.open(safeUrl, '_blank', 'noopener,noreferrer');
  }
}

// ----- config (data dir) — Tauri commands, desktop-only -----

export interface DesktopConfig {
  /** The dir the running app is actually using right now. */
  activeDir: string;
  /** OS default (what "Reset" returns to). */
  defaultDir: string;
  /** Override written to the pointer file, if any. */
  configuredDir: string | null;
  /** A custom dir is configured (differs from default). */
  isCustom: boolean;
  /** A change is pending — app must restart to apply it. */
  restartRequired: boolean;

  // ----- models dir (separate override; defaults to <dataDir>/models) -----
  /** The models dir the running app is actually using. */
  modelsActiveDir: string;
  /** Where the models dir falls back to (`<activeDataDir>/models`). */
  modelsDefaultDir: string;
  /** The `modelsDir` override written to the pointer, if any. */
  modelsConfiguredDir: string | null;
  /** A custom models dir is configured. */
  modelsIsCustom: boolean;
  /** A models-dir change is pending — restart to apply. */
  modelsRestartRequired: boolean;
}

/** What a data-folder migration would move (old → pending folder). */
export interface MigratePlan {
  oldDir: string;
  newDir: string;
  fileCount: number;
  totalBytes: number;
  /** Migratable subdirs present in the old folder (models/templates/bin). */
  subdirs: string[];
  /** True when there's a pending change AND something to move. */
  canMigrate: boolean;
}

/** Live migration progress (polled while a copy/move runs). */
export interface MigrationProgress {
  running: boolean;
  mode: string;
  filesTotal: number;
  filesDone: number;
  bytesTotal: number;
  bytesDone: number;
  current: string;
  done: boolean;
  error: string | null;
}

export const appConfig = {
  get: () => tauriInvoke<DesktopConfig>('get_config'),
  setDataDir: (path: string) => tauriInvoke<void>('set_data_dir', { path }),
  /** Set (or reset, with '') the models folder — separate from the data dir. */
  setModelsDir: (path: string) => tauriInvoke<void>('set_models_dir', { path }),
  pickFolder: () => tauriInvoke<string | null>('pick_folder'),
  /** A native picker for a plugin archive (.zip, .tar.gz, .tgz); `null` when it was closed. */
  pickPluginArchive: () => tauriInvoke<string | null>('pick_plugin_archive'),
  restart: () => tauriInvoke<void>('restart_app'),
  migrationPlan: () => tauriInvoke<MigratePlan>('migration_plan'),
  startMigration: (mode: 'copy' | 'move') =>
    tauriInvoke<void>('start_migration', { mode }),
  migrationStatus: () => tauriInvoke<MigrationProgress>('migration_status'),
  /** Whether a HuggingFace token is saved (never returns the token itself). */
  getHfTokenStatus: () => tauriInvoke<boolean>('get_hf_token_status'),
  /** Save (or clear, with '') the HuggingFace token for gated downloads. */
  setHfToken: (token: string) => tauriInvoke<void>('set_hf_token', { token }),

  // ----- additional model folders (extra search roots beyond the primary) -----
  /** The extra model folders registered beyond the primary models dir. */
  listModelDirs: () => tauriInvoke<string[]>('list_model_dirs'),
  /** Register an extra (read-only) model folder; returns the updated list. */
  addModelDir: (path: string) => tauriInvoke<string[]>('add_model_dir', { path }),
  /** Remove a registered extra model folder; returns the updated list. */
  removeModelDir: (path: string) => tauriInvoke<string[]>('remove_model_dir', { path }),

  // ----- per-service GPU pinning -----
  /** CUDA GPUs present (index + name). Empty on a box without an NVIDIA GPU. */
  listGpus: () => tauriInvoke<GpuInfo[]>('list_gpus'),
  /** Where the desktop app writes its log, if logging is attached. */
  logPath: () => tauriInvoke<string | null>('log_path'),
  /** Pin a service to a GPU index (CUDA_VISIBLE_DEVICES), or pass null to clear. Applies to
   * the service's next start — no app restart needed. */
  setServiceGpu: (id: string, gpu: number | null) =>
    tauriInvoke<void>('set_service_gpu', { id, gpu }),
};

// ----- backup and restore (Rust commands; the status is read over HTTP) -----

/** What a backup holds, counted. */
export interface BackupCounts {
  files: number;
  bytes: number;
  agentProjects: number;
  agentConversations: number;
  agentFiles: number;
}

/** Something a backup leaves out on purpose, why, and what to do about it after a restore. */
export interface BackupExcluded {
  pattern: string;
  reason: string;
  redo?: string;
}

/** A backup that was written and read back to check it. */
export interface BackupCreateResult {
  path: string;
  fileName: string;
  size: number;
  createdAt: string;
  counts: BackupCounts;
  includesKeys: boolean;
  /** Plain warnings: what could not be included (e.g. the Agent's conversations). */
  partial: string[];
  excluded: BackupExcluded[];
  verified: boolean;
}

/** What restoring would do to one kind of data. */
export interface RestoreCategory {
  id: string;
  label: string;
  added: number;
  replaced: number;
  unchanged: number;
  leftAlone: number;
}

/**
 * The kinds of thing in a backup that can run programs, send messages, point OAIY at another
 * server or change what OAIY and the Agent may do. Each is brought back only when it is ticked.
 */
export type RestoreClassId = 'settings' | 'templates' | 'flows' | 'providers' | 'connections' | 'plugins' | 'agentSettings' | 'voices' | 'memory' | 'calendar' | 'messages' | 'transfers' | 'conversations' | 'outreach' | 'agentData';

/** One such kind, and how many items of it the backup holds. */
export interface RestoreClass {
  id: RestoreClassId;
  label: string;
  description: string;
  count: number;
}

/** One item of such a kind, by its name in the backup, and what it does. */
export interface ReviewItem {
  class: RestoreClassId;
  name: string;
  title: string;
  what: string;
}

/** Something in a backup that is not brought back, and why. */
export interface NotRestored {
  name: string;
  why: string;
}

/** The dry run of a restore: what is in the file and what would change. Nothing has changed yet. */
export interface RestorePreview {
  inspectId: string;
  fileName: string;
  createdAt: string;
  appVersion: string;
  platform: string;
  includesKeys: boolean;
  categories: RestoreCategory[];
  /** What the backup does not have. */
  lacks: string[];
  /** Warnings recorded when the backup was made. */
  partial: string[];
  excluded: BackupExcluded[];
  /** What the person has to do again afterwards. */
  redo: string[];
  totalFiles: number;
  totalBytes: number;
  /** The kinds of item that can run or reconfigure things: each needs its own tick. */
  classes: RestoreClass[];
  /** Every item of those kinds, by name. */
  items: ReviewItem[];
  /** What the backup holds that is never restored: a name OAIY does not know ("not restored: unknown item"), or a key of a settings file that is excluded. */
  notRestored: NotRestored[];
  /** Whether the file holds API keys (the person decides at restore time whether they come back). */
  keys: { inBackup: boolean };
  notes: string[];
}

/** What the person ticked when they prepared a restore. */
export interface RestoreTicks {
  classes: RestoreClassId[];
  keys: boolean;
}

/** A restore (or an undo) made ready; it is applied at the next start. */
export interface StagedRestore {
  id: string;
  kind: 'restore' | 'undo';
  files: number;
  bytes: number;
  agentStorage: boolean;
  redo: string[];
  /** Plain lines: what was left out, stripped or skipped. */
  skipped: string[];
}

export type BackupPhase = 'collecting' | 'agent' | 'packing' | 'encrypting' | 'verifying';

export interface BackupStatus {
  lastBackupAt: string | null;
  lastBackupOk: boolean | null;
  lastBackupSize: number | null;
  /** A restore that waits for the next start (and is discarded, unapplied, after `expiresAt`). */
  pendingRestore: null | {
    id: string;
    kind: 'restore' | 'undo';
    stagedAt: string;
    expiresAt: string;
    /** It has waited more than a day: the next start discards it unapplied, and restarting for it is pointless. */
    expired: boolean;
    files: number;
    agentStorage: boolean;
    /** The kinds of item the person ticked (ids), for a restore. */
    classes: string[];
    /** The same, in the words the desktop calls them by (the labels of the kinds the dry run listed). */
    classLabels?: string[];
  };
  /** How the last restore (or undo) went, reported at the start that applied it (or refused to). */
  lastRestore: null | {
    id: string;
    kind: 'restore' | 'undo';
    at: string;
    ok: boolean;
    error?: string;
    redo: string[];
    notes: string[];
    agentStorage: 'applied' | 'pending' | 'failed' | 'none';
  };
  undoAvailable: boolean;
  /** Whether the snapshot an undo would use came from a restore or from an undo (then it is a redo). */
  undoKind: 'restore' | 'undo' | null;
  /** A backup being made right now. */
  running: null | { phase: BackupPhase; label: string };
}

/**
 * Backup and restore. The commands open the native save and open dialogs themselves (no path ever
 * passes through here), and take the passphrase as an argument only: it is never stored.
 */
/**
 * The dry run as the person reads it: every text in it that came from a backup has the characters they cannot see made visible (a tag,
 * a zero-width or a direction character), whoever built it. The desktop does it too; this is the last place before the screen.
 */
export function inPlainSight(preview: RestorePreview): RestorePreview {
  const seen = (list: string[]) => list.map(visibleText);
  return {
    ...preview,
    lacks: seen(preview.lacks),
    partial: seen(preview.partial),
    excluded: preview.excluded.map((e) => ({ ...e, pattern: visibleText(e.pattern), reason: visibleText(e.reason), ...(e.redo === undefined || e.redo === null ? {} : { redo: visibleText(e.redo) }) })),
    redo: seen(preview.redo),
    items: preview.items.map((i) => ({ ...i, name: visibleText(i.name), title: visibleText(i.title), what: visibleText(i.what) })),
    notRestored: preview.notRestored.map((n) => ({ name: visibleText(n.name), why: visibleText(n.why) })),
    notes: seen(preview.notes),
  };
}

const staged = (made: StagedRestore): StagedRestore => ({ ...made, redo: made.redo.map(visibleText), skipped: made.skipped.map(visibleText) });

export const backup = {
  status: () =>
    request<BackupStatus>('/api/backup/status').then((s) => (s.lastRestore ? { ...s, lastRestore: { ...s.lastRestore, ...(s.lastRestore.error ? { error: visibleText(s.lastRestore.error) } : {}), redo: s.lastRestore.redo.map(visibleText), notes: s.lastRestore.notes.map(visibleText) } } : s)),
  /** Make a backup; `null` when the person closed the save dialog. */
  create: (passphrase: string, includeKeys: boolean) =>
    tauriInvoke<BackupCreateResult | null>('backup_create', { passphrase, includeKeys }),
  /** Choose a backup and check it (nothing changes); `null` when the person closed the dialog. */
  inspectRestore: (passphrase: string) =>
    tauriInvoke<RestorePreview | null>('backup_restore_inspect', { passphrase }).then((found) => (found ? inPlainSight(found) : found)),
  /**
   * Make the checked restore ready: it is applied at the next start. Only the kinds of item
   * ticked (and, with `keys`, the API keys in the backup) are brought back besides the data.
   */
  stageRestore: (inspectId: string, passphrase: string, ticks: RestoreTicks) =>
    tauriInvoke<StagedRestore>('backup_restore_stage', { inspectId, passphrase, classes: ticks.classes, keys: ticks.keys }).then(staged),
  /** Make "undo the last restore" ready the same way. */
  undo: () => tauriInvoke<StagedRestore>('backup_undo_stage').then(staged),
  /** Cancel a restore that waits for the next start. */
  discardPending: () => tauriInvoke<void>('backup_discard_pending'),
  /** Restart OAIY so the waiting restore is applied; refused while the app is busy. */
  restartToApply: () => tauriInvoke<void>('backup_restart_to_apply'),
};

// ----- calendar -----

/** Open from `open` to `close` (`HH:MM`). */
export interface CalendarSpan {
  open: string;
  close: string;
}

export interface CalendarService {
  id?: string;
  name: string;
  minutes: number;
  description?: string;
  price?: string;
}

export interface CalendarSettings {
  business: string;
  /** The name the receptionist calls itself on calls and texts; empty: the phone's own (Aokie). */
  receptionist: string;
  /** Seven days, Monday first; an empty day is closed. */
  hours: CalendarSpan[][];
  services: CalendarService[];
  slotMinutes: number;
  noticeMinutes: number;
  horizonDays: number;
  textConfirmations: boolean;
}

export type AppointmentStatus = 'requested' | 'confirmed' | 'declined' | 'cancelled' | 'done';

export interface Appointment {
  id: string;
  service: string;
  /** Local time, `YYYY-MM-DDTHH:MM`. */
  start: string;
  minutes: number;
  status: AppointmentStatus;
  name: string;
  phone: string;
  notes: string;
  source: string;
  requestId?: string;
  callId?: string;
  createdAt: string;
  updatedAt: string;
}

export interface NewAppointment {
  service: string;
  date: string;
  time: string;
  minutes?: number;
  status?: AppointmentStatus;
  name?: string;
  phone?: string;
  notes?: string;
  source?: string;
}

/** How the calendar's sync with FormLogic stands. */
export interface CalendarSync {
  linked: boolean;
  /** `offline`: FormLogic could not be reached; `error`: it answered, and refused.
   *  Absent from an older desktop. */
  state?: 'unlinked' | 'waiting' | 'syncing' | 'synced' | 'offline' | 'busy' | 'error';
  /** When the last sync was tried. */
  at: string | null;
  /** When a sync last went through. */
  lastSuccessAt?: string | null;
  nextAttemptAt?: string | null;
  pulled: number;
  pushed: number;
  removed?: number;
  /** Changes made here that FormLogic has not had yet. */
  pending?: { creates: number; updates: number; deletes: number; total: number };
  error: string | null;
  /** Appointments FormLogic would not take, and why (sent again once changed here). */
  problems?: { id: string; message: string }[];
}

export const calendar = {
  /** The settings and the appointments from `from` to before `to`; `receptionistName` is the name the receptionist goes by (the one set, or Aokie's). */
  get: (from?: string, to?: string) =>
    request<{ available?: boolean; receptionistName?: string; settings: CalendarSettings; appointments: Appointment[]; now: string }>(
      `/api/calendar${from || to ? `?${new URLSearchParams({ ...(from ? { from } : {}), ...(to ? { to } : {}) })}` : ''}`,
    ),
  saveSettings: (s: CalendarSettings) => request<CalendarSettings>('/api/calendar/settings', { method: 'PUT', body: JSON.stringify(s) }),
  /** Free times from `from` for `days` days, for `service` (its length) or `minutes` long. */
  free: (from: string, days: number, service?: string, minutes?: number) =>
    request<{ minutes: number; days: { date: string; times: string[] }[] }>(
      `/api/calendar/free?${new URLSearchParams({ from, days: String(days), ...(service ? { service } : {}), ...(minutes ? { minutes: String(minutes) } : {}) })}`,
    ),
  create: (a: NewAppointment) => request<Appointment>('/api/calendar/appointments', { method: 'POST', body: JSON.stringify(a) }),
  update: (id: string, change: Partial<Pick<Appointment, 'status' | 'start' | 'minutes' | 'service' | 'name' | 'phone' | 'notes'>>) =>
    request<Appointment>(`/api/calendar/appointments/${encodeURIComponent(id)}`, { method: 'PATCH', body: JSON.stringify(change) }),
  remove: (id: string) => request<void>(`/api/calendar/appointments/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  /** How the last FormLogic sync went (`linked` false when this desktop is not linked). */
  syncStatus: () => request<CalendarSync>('/api/calendar/sync'),
  syncNow: () => request<CalendarSync>('/api/calendar/sync', { method: 'POST' }),
  /** Text someone through the phone (Aokie). */
  text: (to: string, body: string) =>
    request<unknown>('/api/bridge/connectors/aokie/request', {
      method: 'POST',
      body: JSON.stringify({ command: 'sms.send', payload: { to, body }, idempotencyKey: `oaiy-calendar-${Date.now()}-${Math.random().toString(36).slice(2)}` }),
    }),
};

// ----- the voice calls are answered in -----

/** A voice: a clip of someone speaking, kept on this machine by name. */
export interface VoiceClip {
  name: string;
  file: string;
  bytes: number;
  /** What it says is written beside it (else OAIY's speech server hears it). */
  written: boolean;
}

/**
 * How a call is answered, kept with the voices (`/api/voice/settings`).
 * `greetingDelayMs`: how long the greeting waits after a call connects, 0 to
 * 5000 (sooner if the caller speaks first; calls the agent places wait for the
 * other person's hello whatever it is).
 */
export interface CallSettings {
  greetingDelayMs: number;
}

/** Selected call route. Paired workers may report preset support alone. */
export interface CallVoiceInfo {
  remote: boolean;
  preset: boolean;
  backend?: VoiceBackend;
  installed?: boolean;
  status?: ServiceStatus;
  devices?: ServiceSnapshot['voiceDevices'] | null;
  /** It speaks in the lightweight voice chosen here (a paired computer with an older OAIY speaks in one alone). */
  voiceChoice?: boolean;
}

/** What answers calls: OAIY Voice with the Agent's model (`chosen` ''), or a model of the engines' that hears and speaks itself. */
export interface CallSpeakers {
  chosen: string;
  models: { name: string; loaded: boolean }[];
  /** One being loaded for calls, or why it was not. */
  loading?: { model: string; failed: string | null } | null;
  /** The voice such a model speaks in, those there are, and the pitches each has (not on a desktop without them). */
  voice?: SpeakerVoice;
  voices?: { name: string; about: string; gender: 'female' | 'male' }[];
  pitches?: number[];
}

/** A voice of a model that speaks itself, and how far its recording is moved from how it comes, in semitones. */
export interface SpeakerVoice {
  name: string;
  pitch: number;
}

/** What a lightweight voice is changed by, from how it comes: `{pitch: -2, speed: 10}`. What is left out, or 0, is as it comes. */
export type VoiceChanges = Record<string, number>;

/** One of the lightweight engines' voices, or one of the person's own, made from one of those (`base`). */
export interface LightweightVoice {
  name: string;
  about?: string;
  base?: string;
  gender: 'female' | 'male';
  /** How far down its pitch goes, in semitones. */
  lowestPitch: number;
  changes: VoiceChanges;
}

export interface LightweightVoices {
  /** The voice calls are answered in. */
  chosen: string;
  presets: LightweightVoice[];
  own: LightweightVoice[];
  /** What can be changed, and how far. */
  changes: { key: string; min: number; max: number; step: number }[];
  engine: CallVoiceInfo;
  /** What the voice does besides say words, each written as a tag in a line ("[laugh]"). Missing on an older desktop, null where the engine says words alone. */
  effects?: { sounds: { name: string; label: string; group: string }[]; deliveries: string[] } | null;
}

/** One of the engines lightweight speech is made of, and its version. */
export interface SpeechEngine {
  kind: 'stt' | 'tts' | 'tinyasr';
  name: string;
  version: string;
  /** The version OAIY came with, and whether a newer one has taken its place. */
  shipped: string;
  updated: boolean;
  /** Not downloaded (an OAIY from before it installed the others alone). */
  missing?: boolean;
  /** The files here are from an earlier OAIY: `version`, which this one ships, can be downloaded. */
  older?: boolean;
  /** After a check: a newer version its repository has, or why it could not be asked. */
  latest?: string;
  error?: string;
  /** What `latest`, or the one OAIY ships where it is not here, takes to download. */
  bytes?: number;
}

export interface SpeechEngines {
  hears: 'tinyasr' | 'stt';
  engines: SpeechEngine[];
  /** After a change: OAIY Voice uses it now, or (false) from its next start. */
  applied?: boolean | null;
}

/** An update downloads up to some 36 MB, and is tested before it is used. */
const ENGINE_UPDATE_MS = 20 * 60_000;

const lightweightVoice = (name: string) => `/api/voice/lightweight/${encodeURIComponent(name)}`;

export const voices = {
  /** `greetingDelayMs` is there on a desktop that has `/api/voice/settings`. */
  list: () => request<{ voices: VoiceClip[]; chosen: string | null; greetingDelayMs?: number; cpuVoice?: string | null; engine?: CallVoiceInfo | null }>('/api/voice/voices'),
  choose: (voice: string) => request<{ chosen: string }>('/api/voice/voices/chosen', { method: 'PUT', body: JSON.stringify({ voice }) }),
  /** A 404 on an older desktop (see `optional`). */
  settings: () => request<CallSettings>('/api/voice/settings'),
  /** The desktop keeps it to 0 to 5000 and answers with what it kept; it applies from the next call. */
  saveSettings: (s: CallSettings) => request<CallSettings>('/api/voice/settings', { method: 'PUT', body: JSON.stringify(s) }),
  /** Keep a clip (MP3, WAV, ...) as the voice `name`; `words` is what it says, when known. */
  add: (name: string, file: File, words?: string, choose?: boolean) =>
    request<{ voice: VoiceClip; chosen: string | null }>(
      `/api/voice/voices?${new URLSearchParams({ name, file: file.name, ...(words?.trim() ? { words: words.trim() } : {}), ...(choose ? { choose: 'true' } : {}) })}`,
      { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: file },
    ),
  remove: (name: string) => request<{ chosen: string | null }>(`/api/voice/voices/${encodeURIComponent(name)}`, { method: 'DELETE' }),
  /** A 404 on an older desktop (see `optional`). Choosing one that is not loaded loads it. */
  speakers: () => request<CallSpeakers>('/api/voice/speaker'),
  chooseSpeaker: (model: string) => request<CallSpeakers>('/api/voice/speaker', { method: 'PUT', body: JSON.stringify({ model }) }),
  chooseSpeakerVoice: (voice: SpeakerVoice) => request<CallSpeakers>('/api/voice/speaker/voice', { method: 'PUT', body: JSON.stringify(voice) }),
  /** The model saying a line in that voice, as audio: a recording, there at once. */
  hearSpeaker: (voice: SpeakerVoice) => sound(`/api/voice/speaker/voice?name=${encodeURIComponent(voice.name)}&pitch=${voice.pitch}`, 15_000),
  /** The lightweight engines' voices: each of these answers with all of them, as they are then. */
  lightweight: () => request<LightweightVoices>('/api/voice/lightweight'),
  chooseLightweight: (voice: string) => request<LightweightVoices>('/api/voice/lightweight', { method: 'PUT', body: JSON.stringify({ voice }) }),
  /** Keep `changes` to a voice; with `base`, as a new voice of one's own, which is chosen. */
  keepLightweight: (name: string, changes: VoiceChanges, base?: string) =>
    request<LightweightVoices>(lightweightVoice(name), { method: 'PUT', body: JSON.stringify({ changes, base }) }),
  removeLightweight: (name: string) => request<LightweightVoices>(lightweightVoice(name), { method: 'DELETE' }),
  /** What lightweight speech is made of (a 404 on an older desktop). */
  engines: () => request<SpeechEngines>('/api/voice/engines'),
  /** The same, with what their repositories have that is newer. */
  checkEngines: () => request<SpeechEngines>('/api/voice/engines/check', { method: 'POST' }, 60_000),
  chooseHearing: (hears: SpeechEngines['hears']) => request<SpeechEngines>('/api/voice/engines', { method: 'PUT', body: JSON.stringify({ hears }) }, 60_000),
  updateEngine: (kind: SpeechEngine['kind']) => request<SpeechEngines>(`/api/voice/engines/${kind}/update`, { method: 'POST' }, ENGINE_UPDATE_MS),
  restoreEngine: (kind: SpeechEngine['kind']) => request<SpeechEngines>(`/api/voice/engines/${kind}/update`, { method: 'DELETE' }, 60_000),
  /**
   * A line spoken in a voice, as audio. The speech server starts if it has to (up to a minute the first time).
   * `changes`: a lightweight voice changed so, in place of how it is kept.
   */
  hear: (name: string, text?: string, changes?: VoiceChanges): Promise<Blob> =>
    sound(`/api/voice/voices/${encodeURIComponent(name)}/try`, 90_000, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: text || undefined, changes }),
    }),
};

/** What answers with audio, within `ms`. */
async function sound(path: string, ms: number, init?: RequestInit): Promise<Blob> {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), ms);
  try {
    const resp = await windowFetch(`${API_BASE}${path}`, { ...init, signal: ac.signal });
    if (!resp.ok) {
      const body = await resp.json().catch(() => null);
      throw new ApiError(resp.status, body?.error?.message ?? statusWords(resp));
    }
    return await resp.blob();
  } finally {
    clearTimeout(timer);
  }
}

// ----- contacts: the people who ring and text -----

/** Who named a contact (or wrote a fact): the person (`owner`), or the receptionist on a call (`agent`). */
export type NamedBy = 'owner' | 'agent';

/** Something the receptionist remembered about a contact. */
export interface ContactFact {
  text: string;
  at: string;
  by: NamedBy;
}

export interface Contact {
  /** The last nine digits of their number: one person however the number is written. */
  key: string;
  /** The number last seen for them (a call's, or one given); empty when only the key is known. */
  number: string;
  /** One word is a whole name ("Lance"). */
  name: string;
  /** Who named them; `null` while they have no name. The receptionist never renames an `owner` name. */
  nameBy: NamedBy | null;
  /** The person's notes, which the receptionist reads on every call and text with them. */
  notes: string;
  facts: ContactFact[];
  createdAt: string;
  updatedAt: string;
}

/** A change to a contact: only the fields given change; a name given is the person's. */
export interface ContactChange {
  name?: string;
  notes?: string;
  number?: string;
}

/** One row of an import's file, as it goes. */
export interface ImportRow {
  /** Its line in the file. */
  row: number;
  action: 'add' | 'update' | 'unchanged' | 'skip';
  name: string;
  number: string;
  key?: string;
  /** Why it is skipped: no_number, not_a_phone_number, hidden, duplicate, notes_too_long. */
  reason?: string;
  why?: string;
  /** The person's own name, kept over the file's. */
  keptName?: string;
  notes: boolean;
}

/** What an import did, or (a preview) would do. */
export interface ImportReport {
  preview: boolean;
  country: string;
  headerRow: number | null;
  /** The headings read. */
  columns: string[];
  rows: number;
  added: number;
  updated: number;
  unchanged: number;
  skipped: number;
  reasons: Record<string, number>;
  skips: ImportRow[];
  sample: ImportRow[];
}

export interface ImportRequest {
  csv: string;
  /** Whose local numbers they are (`0491 570 006`): AU unless given. */
  country: string;
  /** Let the file's names replace the ones the person set. */
  replaceNames: boolean;
  preview: boolean;
}

const contactPath = (number: string) => `/api/contacts/${encodeURIComponent(number)}`;

export const contacts = {
  /** Everyone, by name (a 404 on a desktop older than contacts, see `isNotFound`). */
  list: () => request<{ contacts: Contact[]; total: number }>('/api/contacts'),
  get: (number: string) => request<Contact>(contactPath(number)),
  /** Made when there is none. */
  save: (number: string, change: ContactChange) => request<Contact>(contactPath(number), { method: 'PUT', body: JSON.stringify(change) }),
  remove: (number: string) => request<void>(contactPath(number), { method: 'DELETE' }),
  /** Forget a fact by its place; refused (409) when the fact there no longer says `text`. */
  forgetFact: (number: string, index: number, text: string) =>
    request<{ contact: Contact; forgotten: ContactFact }>(`${contactPath(number)}/facts/${index}?${new URLSearchParams({ text })}`, { method: 'DELETE' }),
  importCsv: (body: ImportRequest) => request<ImportReport>('/api/contacts/import', { method: 'POST', body: JSON.stringify(body) }),
  /** The CSV file as the desktop wrote it: its bytes, byte-order mark and all (reading it as text would drop the mark). */
  exportCsv: async (): Promise<Blob> => {
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), 30_000);
    try {
      const resp = await windowFetch(`${API_BASE}/api/contacts/export.csv`, { signal: ac.signal });
      if (!resp.ok) {
        const body = await resp.json().catch(() => null);
        throw new ApiError(resp.status, body?.error?.message ?? statusWords(resp));
      }
      return new Blob([await resp.arrayBuffer()], { type: 'text/csv;charset=utf-8' });
    } finally {
      clearTimeout(timer);
    }
  },
};

// ----- messages callers leave for the owner -----

export type MessageState = 'new' | 'seen' | 'handled';

/** A message the receptionist took because the owner could not be reached. */
export interface CallerMessage {
  id: string;
  /** When it was taken (RFC 3339). */
  at: string;
  callId: string;
  /** The number the call came from ('' for a hidden number). */
  from: string;
  /** The name the caller gave ('' when none). */
  name: string;
  /** Where to ring them back. */
  callback: string;
  message: string;
  urgency: 'normal' | 'urgent';
  wantsCallback: boolean;
  state: MessageState;
  seenAt: string | null;
  handledAt: string | null;
  handledBy: string | null;
}

const messagePath = (id: string) => `/api/messages/${encodeURIComponent(id)}`;

export const messages = {
  /** Newest first: all, or those of one `state`, or those `q` finds in names, numbers and words. */
  list: (state?: MessageState, q = '') => {
    const params = new URLSearchParams({ ...(state ? { state } : {}), ...(q.trim() ? { q: q.trim() } : {}) }).toString();
    return request<{ messages: CallerMessage[]; total: number; unread: number; notice?: string | null }>(`/api/messages${params ? `?${params}` : ''}`);
  },
  /** Mark one `new`, `seen` or `handled`. */
  mark: (id: string, state: MessageState) => request<CallerMessage>(messagePath(id), { method: 'PATCH', body: JSON.stringify({ state }) }),
  remove: (id: string) => request<void>(messagePath(id), { method: 'DELETE' }),
};

// ----- putting callers through to the owner (settings, and the ring that is going now) -----

export type Initiative = 'on_request' | 'on_request_or_urgent';
export type PhoneRing = 'when_away' | 'always' | 'never';
export type DesktopRing = 'auto' | 'always' | 'never';
export type AwayMode = 'auto' | 'on' | 'off';

export interface QuietHours {
  enabled: boolean;
  start: string;
  end: string;
  /** One bit a day the window starts on, Sunday (bit 0) to Saturday (bit 6). */
  days: number;
  allowUrgent: boolean;
  allowVip: boolean;
}

/** The owner's settings for transferring calls to them and taking messages (`<data>/ring.json`). */
export interface RingSettings {
  /** "Transfer calls to me". */
  enabled: boolean;
  /** "Take messages": on whenever transfers are. */
  takeMessages: boolean;
  initiative: Initiative;
  urgentPhrases: string[];
  ringSeconds: number;
  phoneRing: PhoneRing;
  desktopRing: DesktopRing;
  away: AwayMode;
  awayUntil: number | null;
  desktopActiveSeconds: number;
  quietHours: QuietHours;
  vipNumbers: string[];
  limits: { perCall: number; gapSeconds: number; perCallerHour: number; globalHour: number };
  windowsCompanions: string[];
  excludedDevices: string[];
}

export interface RingFeatures {
  transfer: boolean;
  messages: boolean;
}

/** What the owner may do with a ring going now: decline it and have the receptionist take a message. (Taking the call is the Companion's.) */
export type RingAction = 'decline' | 'message';

/** One caller the receptionist is trying to reach the owner for. */
export interface ActiveRing {
  /** The transfer request's id. */
  id: string;
  callId: string;
  callerName: string;
  callerNumber: string;
  /** What the caller last said (their own words, as the desktop heard them). */
  said: string[];
  /** When it began and when it stops ringing (Unix milliseconds). */
  startedAt: number;
  expiresAt: number;
  /** The desktop's clock now, in the same unit: the countdown does not trust the window's clock. */
  now: number;
  /** Who else is rung: a phone or Companion (their names), or nobody but this computer. */
  devices: string[];
  /** The owner declined and the phone is being asked to withdraw the request: the dialog waits for its answer. */
  stopping: boolean;
  /** The phone said an owner device had already taken the call as the owner declined it: it is being connected, and there is nothing left to decline. */
  taken: boolean;
  /** The last thing the owner asked of it here, and what came of it. */
  note: string;
}

/** Somebody asked for the owner and nobody could be rung, for want of a device that may ring: the sentence says which. */
export interface RingNotice {
  id: string;
  callId: string;
  callerName: string;
  callerNumber: string;
  /** Unix milliseconds, by the desktop's clock. */
  at: number;
  /** Why nobody was rung, after "asked for you". */
  text: string;
  /** The cause: `noCompanion`, `allNever`, `phonesOff`, `onlyThisComputers` or `nothing`. */
  cause?: string;
}

/** What a caller who asks for the owner would get right now, from the desktop's own policy (nothing is counted by asking). */
export interface RingPreview {
  /** Transfers are on: when they are not, nothing else here is said. */
  enabled: boolean;
  /** Something would ring. */
  rings: boolean;
  /** What would ring, by name. */
  devices: string[];
  /** In plain words: what would ring, or why nothing would. */
  text: string;
  /** When nothing would ring for want of a device that may: why (`noCompanion`, `allNever`, `phonesOff`, `onlyThisComputers`, `nothing`). */
  cause: string | null;
  /** What the phone plugin has done with the calls while transfers were on, when that is a problem for the owner. */
  plugin: string | null;
}

export const ring = {
  /** `loadProblem` is set when the file of settings could not be used at the start (everything is then off), in plain words and with where it is kept. */
  settings: () => request<{ settings: RingSettings; features: RingFeatures; loadProblem?: string | null }>('/api/ring/settings'),
  /** Change some settings (any of them; `quietHours` and `limits` member by member). */
  save: (change: Partial<Omit<RingSettings, 'quietHours' | 'limits'>> & { quietHours?: Partial<QuietHours>; limits?: Partial<RingSettings['limits']> }) =>
    request<{ settings: RingSettings; features: RingFeatures }>('/api/ring/settings', { method: 'PUT', body: JSON.stringify(change) }),
  /** What a caller who asks for the owner would get right now, and what the phone plugin has done with the calls. */
  preview: () => request<RingPreview>('/api/ring/preview'),
  /** The rings going now (none most of the time), and the callers who asked for the owner when nothing could be rung. */
  active: async () => {
    const r = await request<{ rings?: ActiveRing[]; notices?: RingNotice[] }>('/api/ring/active');
    return { rings: r.rings ?? [], notices: r.notices ?? [] };
  },
  /** The owner has read a notice. */
  dismissNotice: (id: string) => request<{ ok: boolean }>(`/api/ring/notices/${encodeURIComponent(id)}/dismiss`, { method: 'POST' }),
  /** Decline one: the phone is asked to withdraw the request, and the caller is offered a message. */
  respond: (id: string, action: RingAction) =>
    request<{ ok: boolean; note: string }>(`/api/ring/active/${encodeURIComponent(id)}/respond`, { method: 'POST', body: JSON.stringify({ action }) }),
};

// ----- the engines and the phone, for Overview -----

export interface EnginesStatus {
  running: boolean;
  uiUrl?: string;
  /** Where the engines' gateway is: the port they have, which is not their configuration's where another program held it. */
  gatewayUrl?: string | null;
  /** The port OAIY's own API listens on. */
  apiPort?: number | null;
  /** What a program of another user of a server's computer gives the gateway. */
  gatewayKey?: string | null;
  llm?: { state: string | null; resident: string | null; models: string[] | null; loadSeconds: number | null };
  gpus?: Array<{ index: number; name: string; memory_used_mb: number; memory_total_mb: number }> | null;
}

/** A download from the engines' catalog, as it stands. */
export interface EngineDownload {
  id: string;
  /** `queued`, `downloading`, `adding`, `done`, `paused`, `cancelled`, `failed`. */
  status: string;
  done: number;
  total: number;
  file?: string;
  filesDone?: number;
  filesTotal?: number;
  /** Bytes a second, as the engines measure it (smoothed, to a tenth); 0 while nothing is moving. */
  speed?: number;
  error?: string | null;
  /** What it added: a model, and what it still needs (`image model x (needs vae)`). */
  added?: string[];
  /** The bytes and files this computer had already, used where they are rather than downloaded. */
  reused?: number;
  reusedFiles?: number;
  /** The bytes fetched from paired computers over the LAN (OAIY Network), and from which. */
  lan?: number;
  lanFrom?: string[];
}

/** What getting a catalog model takes, before it is got. */
export interface EnginePlan {
  id: string;
  name: string;
  /** Its licence is accepted on huggingface.co first, with a Hugging Face token (`token`: one is set). */
  gated: boolean;
  token: boolean;
  free?: number | null;
  hereBytes: number;
  /** On this computer already elsewhere (another model's, another drive's): used where it is. */
  elsewhereBytes: number;
  /** On a paired computer (OAIY Network): fetched from it over the LAN. */
  networkBytes?: number;
  downloadBytes: number;
  /** Catalog models it needs that are not here yet. */
  needs: string[];
  files: Array<{ path: string; size?: number | null; status: 'here' | 'elsewhere' | 'network' | 'download'; from?: string | null; checked?: boolean }>;
}

/** One model of the engines' catalog. */
export interface EngineCatalogModel {
  id: string;
  group: string;
  name: string;
  runtime?: string | null;
  backend?: string | null;
  /** From Engines' host check, when the model cannot run here. */
  unsupported?: string | null;
  about?: string;
  license?: string;
  sizeGb?: number;
  vramGb?: number;
  recommended: boolean;
  /** A language model the Agent can use its tools with (the engine reads its tool calls); the others chat only. */
  agentTools?: boolean;
  /** The computer's memory it needs, in GB, when that is more than a usual computer's. */
  ramGb?: number | null;
  /** The GPUs it takes, when more than one. */
  gpuCount?: number | null;
  needs: string[];
  /** Its licence is accepted on huggingface.co first, and a Hugging Face token added in Settings. */
  gated?: boolean;
  installed: boolean;
  partial: boolean;
  download: EngineDownload | null;
}

/** A language model file added to the engines from this computer. */
export interface AddedModelFile {
  /** Its name in Engines. */
  name: string | null;
  /** Architecture reported by the Engines detector. */
  architecture: string;
  /** The Agent can use its tools with it; otherwise it chats only. */
  tools: boolean;
}

/** The engines' catalog, and the model chosen in Engines for each group (`null`: none). */
export interface EngineCatalog {
  running: boolean;
  error?: string;
  dir?: string;
  free?: number | null;
  groups?: Array<{ id: string; name: string; about?: string }>;
  models?: EngineCatalogModel[];
  defaults?: Record<string, string | null>;
}

export const engines = {
  status: () => request<EnginesStatus>('/api/engines'),
  /** Where the engines' own page opens, its key in the address (a server's: it asks who opens it). */
  open: () => request<{ url: string }>('/api/engines/open', { method: 'POST' }),
  /** The catalog and the models chosen in Engines. */
  catalog: () => request<EngineCatalog>('/api/engines/catalog'),
  downloads: () => request<{ running: boolean; downloads: EngineDownload[]; error?: string }>('/api/engines/downloads'),
  /** What getting a catalog model takes: its files here already, on this computer elsewhere, or to download. */
  plan: (id: string) => request<EnginePlan>(`/api/engines/downloads?plan=${encodeURIComponent(id)}`, undefined, 65_000),
  /** Download a catalog model into the engines' own folder (every part it needs; none this computer has already). */
  download: (id: string) =>
    request<{ running: boolean; downloads: EngineDownload[] }>('/api/engines/downloads', { method: 'POST', body: JSON.stringify({ id }) }),
  /** A native picker for GGUF or Neutrino-2 weights. `null` when it was closed. The desktop's window only. */
  pickModelFile: () => tauriInvoke<string | null>('pick_model_file'),
  /**
   * Add a language model file this computer already has to the engines, which choose it when none is chosen. A
   * command of the desktop's window, not a route: the desktop refuses a file the engine cannot run.
   */
  addModelFile: (path: string) => tauriInvoke<AddedModelFile>('add_engine_model', { path }),
};

// ----- OAIY Network (other OAIY computers on the LAN: docs/NETWORK.md) -----

/** What a computer does on the network: uses others (`primary`), lends itself (`worker`), or `both`. */
export type NetworkRole = 'standalone' | 'primary' | 'worker' | 'both';

export interface NetworkSettings {
  enabled: boolean;
  role: NetworkRole;
  /** It uses other computers. */
  uses?: boolean;
  /** It lends itself to the computers that pair with it. */
  lends?: boolean;
  /** The person lets the Agent set up OAIY Network here; computers that both have it on pair by themselves. */
  agent?: boolean;
  /** Lending itself, it lends its model files too (on unless switched off). */
  shareModels?: boolean;
  /** Open pairing by itself for this many minutes (1..10; 0 closes it): a computer asking meanwhile pairs with no codes. */
  openPairingMinutes?: number;
  /** The name other computers show for this one (the computer's own where empty). */
  name: string;
  /** The port a worker listens on. */
  port: number;
  /** The address a worker listens on (empty: every interface). */
  bind: string;
}

export interface NetworkStatus {
  enabled: boolean;
  /** The role in effect (standalone while Network is off; `both` while it uses others and lends itself). */
  role: NetworkRole;
  /** It uses other computers now. */
  uses: boolean;
  /** It lends itself now. */
  lends: boolean;
  /** The person lets the Agent set up OAIY Network here (see NetworkSettings). */
  agent?: boolean;
  /** Lending itself, it lends its model files too. */
  shareModels?: boolean;
  /** Pairing by itself open until (ms since the epoch), or none. */
  pairingOpenUntilMs?: number | null;
  /** The computers that paired with this one by itself lately, and when (ms). */
  pairedByItself?: { name: string; at: number }[];
  /** Why this computer cannot lend itself now (its port taken), where it cannot. */
  listenError?: string | null;
  /** What could not be read of OAIY Network's files at start: paired computers or settings missing for a reason. */
  storeProblems?: string[];
  settings: NetworkSettings;
  nodeId: string | null;
  name: string;
  /** This computer's certificate's fingerprint, as a person compares it. */
  fingerprint: string | null;
  /** Where a worker listens. */
  listening: string | null;
  /** This computer's LAN addresses with the worker's port: what a primary types where discovery is blocked. */
  addresses: string[];
  discovery: boolean;
  protocol: number;
  /** Pairing requests waiting here (a worker). */
  waiting: number;
  /** Workers found on the LAN (a primary). */
  found: number;
  paired: number;
  /** Of them, the computers this one uses, and the ones that use it (one paired both ways is in both). */
  using?: number;
  usedBy?: number;
  /** A primary's engine defaults on its workers, by kind (`llm`, `image`…): the rest are this computer's own. */
  defaults?: Record<string, NetworkDefault>;
  /** A primary's workers answering now. */
  online?: number;
  /** A primary's pairings in progress (the code it is showing), so a page opened again shows them. */
  pairings?: NetworkPairing[];
  /** A primary's services used on a worker in place of its own (`oaiy-voice`), by service: `heard: false` while that
   *  computer has not been heard from since this one started (a desktop older than the field leaves it out). */
  services?: Record<string, { nodeId: string; nodeName: string; heard?: boolean; online?: boolean }>;
}

/** A flow a worker shares (Let apps run it there), run there from this computer. */
export interface NetworkFlow {
  flowId: string;
  name: string;
  description?: string;
  /** Its text inputs, by the name a run's `input` takes, with the value each has when none is given. */
  inputs: { name: string; default?: unknown }[];
}

/** A run on a worker, as it is now. */
export interface NetworkRun {
  runId: string;
  status: 'queued' | 'running' | 'succeeded' | 'failed' | 'timed_out' | 'cancelled';
  flowId?: string;
  /** The runner's report: `output.output` is the flow's own answer. */
  output?: { output?: unknown; error?: string | null } & Record<string, unknown>;
  error?: { code: string; message: string } | null;
  reservedAt?: string;
  startedAt?: string | null;
  finishedAt?: string | null;
}

/** A computer's processor, memory and GPUs, as it tells the computers that use it. */
export interface NetworkMachine {
  cpu?: { name?: string; cores?: number; busy?: number | null } | null;
  ram?: { total_mb?: number | null; available_mb?: number | null } | null;
  gpus?: { name?: string; temperature?: number | null; utilization?: number | null }[];
}

/** One job in a worker's queue: a media job (its kind and model, never its prompt) or a flow run. */
export interface NetworkJob {
  kind: string;
  model?: string | null;
  flow?: string | null;
  runId?: string | null;
  status: 'running' | 'waiting';
  stage?: string | null;
  progress?: number | null;
  /** A run this computer asked for. */
  mine?: boolean;
}

/** A service a worker lends (OAIY Voice). */
export interface NetworkService {
  id: string;
  name: string;
  installed: boolean;
  /** Running, stopped…, as it last said (null for one in use here that it has not listed since this computer started). */
  status: string | null;
  /** Listed by that computer since this one started; false for one in use here it has not been heard from about. */
  heard?: boolean;
}

/** A paired worker's model chosen as this computer's engine default of its kind (Engines → Other computers). */
export interface NetworkDefault {
  /** Its id in the engine catalogue (`engine:<kind>:node.<nodeId>/<model>`). */
  id: string;
  nodeId: string;
  nodeName: string;
  model: string;
  /** This computer's own default of the kind when it was chosen (one chosen in Engines since takes its place again). */
  insteadOf?: string | null;
  /** Whether it is in effect now: false while the paired computer cannot run it, and this computer's own runs meanwhile
   *  (a desktop older than this field leaves it out). */
  inEffect?: boolean;
  /** Why it is not in effect: not heard from since this computer started, its engines down, or the model gone there. */
  waiting?: 'not_heard' | 'engines_down' | 'model_gone' | null;
}

export interface NetworkFound {
  nodeId: string;
  name: string;
  addresses: string[];
  protocol: number;
  /** What it says it has, in a line: its GPUs (VRAM), memory and cores. */
  hardware?: string;
  seenMs: number;
  paired: boolean;
  compatible: boolean;
}

export interface NetworkRequest {
  id: string;
  nodeId: string;
  name: string;
  address: string;
  code: string;
  fingerprint: string;
  secondsLeft: number;
}

export interface NetworkDevice {
  id: string;
  name: string;
  unified?: boolean;
  memory_total_mb?: number | null;
  memory_used_mb?: number | null;
  load?: number | null;
}

export interface NetworkModel {
  /** Its id in this computer's engine catalogue (`engine:<kind>:node.<id>/<model>`). */
  id: string;
  kind: string;
  model: string;
  state: string;
  device: string | null;
  /** Kept loaded on the worker (a pin): `warming` while it loads, `ready`, `failed` (with why) or `waiting`. */
  pinned: boolean;
  pinState?: 'warming' | 'ready' | 'failed' | 'waiting' | null;
  pinError?: string | null;
}

export interface NetworkNode {
  nodeId: string;
  name: string;
  /** What it is to this computer first: a worker (this computer uses it), else a primary (it uses this computer). */
  role: NetworkRole;
  /** This computer uses it. */
  uses?: boolean;
  /** It uses this computer. */
  usesThis?: boolean;
  address: string;
  fingerprint: string;
  pairedAtMs: number;
  /** Paired by itself (both computers let their Agent set up OAIY Network): no codes were compared. */
  pairedByItself?: boolean;
  online: boolean;
  lastSeenMs: number | null;
  lastError: string | null;
  node: { appVersion?: string; os?: string; arch?: string } | null;
  enginesError: string | null;
  devices: NetworkDevice[];
  models: NetworkModel[];
  /** The flows it shares (a worker). */
  flows?: NetworkFlow[];
  /** The services it lends (a worker): OAIY Voice. */
  services?: NetworkService[];
  /** What it has and how busy it is (a worker): its processor, memory and GPUs. */
  machine?: NetworkMachine | null;
  /** Its queue (a worker): what it is making and what waits, media jobs and flow runs, running first. */
  jobs?: NetworkJob[];
  /** Its engines' job queue: the job running (if any) and how many wait. */
  queue?: { running: { model?: string; kind?: string } | null; queued: number; max_queued?: number } | null;
}

export interface NetworkPairing {
  pairingId: string;
  code: string;
  worker: { nodeId: string; name: string; address: string; fingerprint: string };
  status: string;
}

export const network = {
  status: () => request<NetworkStatus>('/api/network/status'),
  /** Switch Network on or off, choose this computer's role, name or (a worker's) port. */
  setSettings: (change: Partial<NetworkSettings>) =>
    request<NetworkStatus>('/api/network/settings', { method: 'PUT', body: JSON.stringify(change) }),
  /** The workers advertised on the LAN (a primary). */
  /** `asks`: the person pressed something for it. The page looks by itself too, every few seconds. */
  discover: (asks = false) => request<{ discovery: boolean; found: NetworkFound[] }>('/api/network/discover', { method: 'POST', asks }),
  /** Ask a worker to pair, by its address or as found on the LAN: the code to compare with its screen. */
  startPairing: (target: { address?: string; nodeId?: string; bothWays?: boolean }) =>
    request<NetworkPairing>('/api/network/pairings/start', { method: 'POST', body: JSON.stringify(target) }),
  /**
   * Whether the worker's person approved (`approved_there`: then this computer's person says whether the worker showed
   * the same code, `accept`, and only with `true` is it paired here too).
   */
  confirmPairing: (pairingId: string, accept?: boolean, bothWays?: boolean) =>
    request<{
      status: 'pending' | 'approved_there' | 'approved' | 'denied' | 'declined' | 'expired';
      code?: string;
      node?: NetworkNode;
      /** Asked for both ways: whether the other computer may use this one too now, and why not where it may not. */
      bothWays?: boolean;
      bothWaysError?: string | null;
    }>(
      '/api/network/pairings/confirm',
      { method: 'POST', body: JSON.stringify(accept === undefined ? { pairingId } : { pairingId, accept, ...(bothWays ? { bothWays } : {}) }) },
    ),
  /** Primaries asking to pair with this worker, each with its code. */
  requests: () => request<{ requests: NetworkRequest[] }>('/api/network/requests'),
  approve: (id: string) => request<{ status: string }>(`/api/network/requests/${encodeURIComponent(id)}/approve`, { method: 'POST' }),
  deny: (id: string) => request<{ status: string }>(`/api/network/requests/${encodeURIComponent(id)}/deny`, { method: 'POST' }),
  nodes: () => request<{ nodes: NetworkNode[] }>('/api/network/nodes'),
  /** Keep a worker's model loaded there (a picture model, or its chosen language model), by its id here. */
  pin: (nodeId: string, id: string) =>
    request<unknown>(`/api/network/nodes/${encodeURIComponent(nodeId)}/pins`, { method: 'PUT', body: JSON.stringify({ id }) }),
  /** Let a worker's pinned model go as any other again, by its name there. */
  unpin: (nodeId: string, model: string) =>
    request<unknown>(`/api/network/nodes/${encodeURIComponent(nodeId)}/pins/${encodeURIComponent(model)}`, { method: 'DELETE' }),
  /** Unpair: its certificate no longer lets it in. */
  unpair: (nodeId: string) => request<void>(`/api/network/nodes/${encodeURIComponent(nodeId)}`, { method: 'DELETE' }),
  /** A worker's model as this computer's engine default of `kind` (its id), or this computer's own again (null). */
  setDefault: (kind: string, id: string | null) =>
    request<NetworkStatus>('/api/network/settings', { method: 'PUT', body: JSON.stringify({ defaults: { [kind]: id } }) }),
  /** A worker's service (`oaiy-voice`) used in place of this computer's own (its node id), or this computer's again (null). */
  useService: (service: string, nodeId: string | null) =>
    request<NetworkStatus>('/api/network/settings', { method: 'PUT', body: JSON.stringify({ services: { [service]: nodeId } }) }),
  /** The flows a worker shares. */
  flows: (nodeId: string) => request<{ flows: NetworkFlow[] }>(`/api/network/nodes/${encodeURIComponent(nodeId)}/flows`),
  /** One of a worker's shared flows, run there: answered at once with the run (`queued`). */
  runFlow: (nodeId: string, flowId: string, input: Record<string, unknown>) =>
    request<NetworkRun>(`/api/network/nodes/${encodeURIComponent(nodeId)}/flows/${encodeURIComponent(flowId)}/runs`, {
      method: 'POST',
      body: JSON.stringify({ input }),
    }),
  run: (nodeId: string, runId: string) => request<NetworkRun>(`/api/network/nodes/${encodeURIComponent(nodeId)}/runs/${encodeURIComponent(runId)}`),
  cancelRun: (nodeId: string, runId: string) =>
    request<unknown>(`/api/network/nodes/${encodeURIComponent(nodeId)}/runs/${encodeURIComponent(runId)}/cancel`, { method: 'POST' }),
  /** A picture a run names (a worker's, or this desktop's own), by its address, read at its path on this desktop (the
   *  address may name the desktop's port when the run was made), as a Blob to show. */
  picture: async (address: string): Promise<Blob> => {
    const path = new URL(address, API_BASE).pathname;
    const resp = await windowFetch(`${API_BASE}${path}`);
    if (!resp.ok) throw new ApiError(resp.status, statusWords(resp));
    return resp.blob();
  },
};

// ----- setup (the wizard's record, on the desktop) -----

export interface FirstRunState {
  finished: boolean;
  /** The step it is on. */
  position?: string | null;
  skipped: string[];
  chosenPlugins: string[];
  /** Why a desktop already in use was recorded as set up. */
  migrated?: string;
}

export interface PluginSetupState {
  /** The setup version last finished (0: never). */
  version: number;
  done: string[];
  skipped: string[];
  permissionsAccepted?: string[];
}

export interface SetupState {
  firstRun: FirstRunState;
  plugins: Record<string, PluginSetupState>;
}

/** A plugin's setup as the desktop reads it, its capabilities, and its record. */
export interface SetupPluginDetail {
  pluginId: string;
  name: string;
  setup: SetupDeclJson | null;
  /** Its capabilities, wildcards expanded. */
  capabilities: string[];
  legacyCapabilities?: Array<[string, string]>;
  unknownCapabilities?: string[];
  /** The person accepted everything it asks for now. */
  permissionsAccepted: boolean;
  needsSetup: boolean;
  state: PluginSetupState;
}

export interface CheckOutcome {
  passed: boolean;
  detail: string;
}

/** A plugin OAIY knows how to install (the bundled catalog). */
export interface CatalogPlugin {
  id: string;
  name: string;
  plugin?: string;
  publisher?: string;
  description?: string;
  provides?: string[];
  needs?: string;
  /** Installed from a folder on this machine; `path` is where one was found (null: the person chooses). `note` says
   *  where to get it, and `notes` says it for each system (`macos`, `windows`, `linux`) where that differs. */
  source: { kind: 'folder'; note?: string; notes?: Partial<Record<'macos' | 'windows' | 'linux', string>>; path: string | null };
  installed: boolean;
  installedVersion: string | null;
}

export type StepMark = 'done' | 'skipped' | 'todo';

export const setup = {
  get: () => request<SetupState>('/api/setup'),
  /** Replace the first-run part of the record. */
  putFirstRun: (firstRun: Omit<FirstRunState, 'migrated'>) =>
    request<SetupState>('/api/setup', { method: 'PUT', body: JSON.stringify({ firstRun }) }),
  catalog: () => request<{ plugins: CatalogPlugin[] }>('/api/setup/catalog'),
  plugin: (id: string) => request<SetupPluginDetail>(`/api/setup/plugins/${encodeURIComponent(id)}`),
  /** Record a step done, skipped, or neither. `permissions` done records what is accepted now. */
  markStep: (id: string, step: string, status: StepMark = 'done') =>
    request<SetupState>(`/api/setup/plugins/${encodeURIComponent(id)}/steps/${encodeURIComponent(step)}`, {
      method: 'POST',
      body: JSON.stringify({ status }),
    }),
  finish: (id: string) => request<SetupState>(`/api/setup/plugins/${encodeURIComponent(id)}/finish`, { method: 'POST' }),
  /** Run a step's `done` (or `when`) check on the desktop. */
  check: (id: string, step: string, which: 'done' | 'when' = 'done') =>
    request<CheckOutcome>(
      `/api/setup/plugins/${encodeURIComponent(id)}/check/${encodeURIComponent(step)}${which === 'when' ? '?check=when' : ''}`,
      { method: 'POST' },
    ),
};

/**
 * What the dashboard may ask the Agent (its page in OAIY's window) to do, by
 * name only (embed.rs `AGENT_INTENTS`): answer calls and texts (its settings
 * live in its own storage), or set up the rest of OAIY with the person, in a
 * "Set up OAIY" conversation.
 */
export type AgentIntent = 'answerWithOaiy' | 'setupWithAgent';

/** Ask the Agent to do something only it can. Fails when the Agent's page is not made yet. */
export function agentIntent(intent: AgentIntent): Promise<void> {
  return tauriInvoke<void>('agent_intent', { intent });
}

/**
 * Ask the flow editor's page to open flow `flowId` (Run history's "Open the editor" on a run): handed to the page as it
 * finishes loading when it is not made or loaded yet. The dashboard shows the editor itself.
 */
export function openFlowInEditor(flowId: string): Promise<void> {
  return tauriInvoke<void>('flows_intent', { intent: 'openFlow', flowId });
}

// ----- the Agent's access to OAIY, what it changed, and its model (CONTROL_API.md §1, §2) -----

/** A 404 from `request()`: a route this desktop does not have (an older desktop). */
export function isNotFound(e: unknown): boolean {
  return statusOf(e) === 404;
}

/** A route this desktop may not have yet: `null` on a 404, its answer otherwise (any other failure still throws). */
export async function optional<T>(pending: Promise<T>): Promise<T | null> {
  try {
    return await pending;
  } catch (e) {
    if (isNotFound(e)) return null;
    throw e;
  }
}

/** `<data>/control.json`: while `agentMayChange` is false the Agent's change tools refuse, and its read tools still work. */
export interface ControlSettings {
  agentMayChange: boolean;
}

/** Who asked, as the Agent app says with `X-OAIY-Session`. */
export type AgentSession = 'project' | 'setup' | 'runner' | 'call' | 'sms' | 'task';

/** One change the Agent made through the MCP API (`<data>/control-log.jsonl`), secrets redacted. */
export interface ControlLogEntry {
  /** When: an ISO time, or seconds or milliseconds since 1970. */
  at: string | number;
  /** The MCP tool, e.g. `plugin_install`. */
  tool: string;
  args?: unknown;
  session?: AgentSession | string | null;
  ok: boolean;
  /** A sentence about what it did, when the tool wrote one. */
  summary?: string | null;
}

/** The log's answer, as a list or in an object that holds one (the route's wrapper is not pinned). */
export function logEntries(body: unknown): ControlLogEntry[] {
  const list = Array.isArray(body)
    ? body
    : body && typeof body === 'object'
      ? ((['entries', 'log', 'items', 'changes'] as const).map((k) => (body as Record<string, unknown>)[k]).find(Array.isArray) ?? [])
      : [];
  return (list as unknown[]).filter(
    (e): e is ControlLogEntry => !!e && typeof e === 'object' && typeof (e as ControlLogEntry).tool === 'string',
  );
}

export const control = {
  /** `null`: this desktop has no control API yet (the switch shows as on, and cannot be changed). */
  settings: () => optional(request<ControlSettings>('/api/control/settings')),
  setSettings: async (s: ControlSettings) =>
    (await request<ControlSettings | undefined>('/api/control/settings', { method: 'PUT', body: JSON.stringify(s) })) ?? s,
  /** Newest first. `null`: this desktop keeps no log yet. */
  log: async (limit = 100): Promise<ControlLogEntry[] | null> => {
    const body = await optional(request<unknown>(`/api/control/log?limit=${limit}`));
    return body === null ? null : logEntries(body);
  },
};

/**
 * What the Agent thinks with: the engine's language model, ChatGPT (Codex's default model when `model` is left out), or
 * one of the AI providers (`provider`, by id, with its `model`: LM Studio, Ollama, an API key).
 */
export type AgentModelSource = 'engine' | 'chatgpt' | 'provider';
export interface AgentModelPreference {
  source: AgentModelSource;
  /** The AI provider's id, for `provider`. */
  provider?: string | null;
  model?: string | null;
}
export interface AgentPreferences {
  model: AgentModelPreference;
  /** The provider's name, beside a `provider` choice (the desktop's answer only). */
  providerName?: string;
  /** On the engine with no model named, where the engine's default language model is a paired computer's (OAIY
   *  Network, Engines → Other computers): its id (`engine:llm:node.<nodeId>/<model>`), which the Agent runs on as the
   *  engine's chats do, and that computer's name (the desktop's answer only). */
  engineDefault?: string;
  engineDefaultName?: string;
}

export const agentPreferences = {
  /** `null`: this desktop does not keep the Agent's model yet. */
  get: () => optional(request<AgentPreferences>('/api/agent/preferences')),
  set: async (prefs: AgentPreferences) =>
    (await request<AgentPreferences | undefined>('/api/agent/preferences', { method: 'PUT', body: JSON.stringify(prefs) })) ?? prefs,
};

/** How the Agent looks things up (Settings → Agent): `braveKey` says only whether a key is kept. */
export interface AgentWebSettings {
  searxng: string;
  showBrowser: boolean;
  /** The person's own Chrome, rather than a clean browser of the Agent's own. */
  chrome?: boolean;
}

export interface AgentWeb {
  settings: AgentWebSettings;
  braveKey: boolean;
  browser: { name: string } | null;
  canShow: boolean;
  /** The person's own Chrome: its name while it is joined, whether a code was given, and where the extension is to be loaded from. */
  chrome?: { joined: string | null; code: boolean; folder: string };
}

export const agentWeb = {
  /** `null`: this desktop does not open the web for the Agent yet. */
  get: () => optional(request<AgentWeb>('/api/web')),
  /** `braveKey` only where it changes: a new one, or '' for none. */
  set: (next: AgentWebSettings & { braveKey?: string }) => request<AgentWeb>('/api/web/settings', { method: 'PUT', body: JSON.stringify(next) }),
  /** A new code for the person's Chrome, said this once: the one before it ends. */
  chromeCode: () => request<{ code: string }>('/api/web/chrome', { method: 'POST' }),
  /** No browser of the person's has a code any more. */
  forgetChrome: () => request<AgentWeb>('/api/web/chrome', { method: 'DELETE' }),
};

/** One GPU, as Engines reports it. */
export interface GpuMemory {
  name: string;
  totalGb: number;
  freeGb?: number | null;
}

/** The catalog's recommended language model, as the recommendation names it (the catalog's own entry). */
export type SuggestedModel = Partial<EngineCatalogModel> & { id: string; name?: string };

/** Local or ChatGPT for the Agent, from this computer's hardware and what Engines has chosen. */
export interface EngineRecommendation {
  recommend: AgentModelSource;
  local: {
    ok: boolean;
    reason?: string | null;
    gpus?: GpuMemory[];
    /** The language model chosen in Engines, or null. */
    chosen?: string | null;
    suggested?: SuggestedModel | null;
  };
  /** `available`: false where the Codex app ChatGPT signs in through is not installed (an older desktop leaves it out). */
  chatgpt: { signedIn: boolean; available?: boolean };
}

/** `null`: this desktop does not recommend yet (the wizard falls back to "local if Engines has a model chosen"). */
export function engineRecommendation(): Promise<EngineRecommendation | null> {
  return optional(request<EngineRecommendation>('/api/engines/recommendation'));
}

/** The ChatGPT connector's provider id (ai/codex.rs `CODEX_PROVIDER_ID`): a route, not a model. */
export const CODEX_PROVIDER_ID = 'openai-codex-agent';

/** One model of Codex's catalogue: `id` is what to send back as the model. */
export interface CodexModel {
  id: string;
  displayName?: string | null;
  isDefault?: boolean;
}

/** The models this ChatGPT account can use (fails while signed out). */
export async function codexModels(): Promise<CodexModel[]> {
  const r = await request<{ data?: CodexModel[] }>(`/api/ai/providers/${CODEX_PROVIDER_ID}/v1/models`);
  return (r?.data ?? []).filter((m) => !!m && typeof m.id === 'string' && m.id !== '');
}

export const phone = {
  /** Whether Aokie has the phone connected. */
  status: async () => {
    const r = await request<{ result?: { data?: { connected?: boolean } } }>('/api/bridge/connectors/aokie/request', {
      method: 'POST',
      body: JSON.stringify({ command: 'phone.status', payload: {}, idempotencyKey: `oaiy-overview-${Date.now()}` }),
    });
    return { connected: !!r?.result?.data?.connected };
  },
  /** The calls live now. */
  calls: async () => (await request<{ calls: unknown[] }>('/api/voice/calls')).calls ?? [],
};
