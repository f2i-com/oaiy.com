import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { TriangleAlert } from 'lucide-react';
import {
  API_BASE,
  bridge,
  companion,
  engines,
  plugins,
  voices,
  type CallVoiceInfo,
  type CompanionOfferRequest,
  type ModulesSnapshot,
  type PluginRecord,
} from './api';
import { useToast } from './Toasts';
import { moduleOn, useModules } from './useModules';
import { serializePluginCallError, unwrapPluginCommandResponse, type PluginErrorDetails } from './pluginRpc';
import { PluginAiSession } from './pluginAi';
import { PluginVoiceSession, type VoiceView } from './pluginVoice';
import { PluginVoiceControls } from './PluginVoiceControls';
import { PluginScreenDocument } from './pluginScreenRpc';
import { useVisiblePoll } from './useVisiblePoll';
import PluginRunNote from './PluginRunNote';
import { SERVER_PAGE } from './serverPage';
import { windowFetch } from './windowKey';

/**
 * Host for a plugin-contributed screen.
 *
 * A plugin ships its screen as a BODY FRAGMENT plus css/js files (declared in
 * `manifest.ui.screens[].files`); the host composes them into one document and
 * runs it in a sandboxed, opaque-origin iframe under a strict CSP. The plugin's
 * scripts therefore have no network of their own — everything they need reaches
 * the host through `window.PluginHost`, a postMessage RPC bridge this component
 * injects before any plugin script executes.
 *
 * That indirection is the point: the screen is third-party code, so it gets a
 * named capability surface (invoke a connector command, subscribe to declared
 * events, read a snapshot) instead of a network and an origin.
 */

/** The dashboard pages a plugin screen may open with `PluginHost.navigate`. */
export const PLUGIN_NAV_TARGETS = ['agent', 'calendar', 'hours', 'engines', 'services', 'overview', 'plugins', 'providers'] as const;
export type PluginNavTarget = (typeof PLUGIN_NAV_TARGETS)[number];

export function isPluginNavTarget(value: unknown): value is PluginNavTarget {
  return typeof value === 'string' && (PLUGIN_NAV_TARGETS as readonly string[]).includes(value);
}

/** The pages that are there only while their module is (a plugin provides it). */
const TARGET_MODULE: Partial<Record<PluginNavTarget, string>> = { calendar: 'calendar', hours: 'calendar' };

/** May a plugin screen open `value` now: one of the pages, and not one whose module is off (or not yet known)? */
export function pluginNavAllowed(value: unknown, modules: ModulesSnapshot | null): value is PluginNavTarget {
  if (!isPluginNavTarget(value)) return false;
  const module = TARGET_MODULE[value];
  return !module || moduleOn(modules, module) === true;
}

/** What OAIY answers calls with, for a plugin screen to show: the voice
 *  chosen for calls and the engines' language model. Names and states only;
 *  a part that cannot be read comes back null rather than failing the rest. */
export interface PluginOaiyStatus {
  voice: ({ chosen: string | null } & Partial<CallVoiceInfo>) | null;
  llm: { running: boolean; state: string | null; resident: string | null } | null;
}

/** Keep paths, clip metadata and hardware identifiers out of the sandbox.
 * Older desktops expose just the chosen voice and optional preset name. */
function pluginCallVoice(list: Awaited<ReturnType<typeof voices.list>>): PluginOaiyStatus['voice'] {
  const name = list.cpuVoice ?? list.chosen;
  const result: NonNullable<PluginOaiyStatus['voice']> = { chosen: typeof name === 'string' ? name : null };
  if (!list.engine) return result;
  const { backend, devices, installed, status, remote, preset } = list.engine;
  if (typeof remote === 'boolean') result.remote = remote;
  if (typeof preset === 'boolean') result.preset = preset;
  if (remote) return result;
  if (backend === 'standard' || backend === 'cpu' || backend === 'webgpu') result.backend = backend;
  if (typeof installed === 'boolean') result.installed = installed;
  if (['running', 'starting', 'stopped', 'errored', 'installing'].includes(status ?? '')) result.status = status;
  if (result.backend === 'webgpu' && result.status === 'running' && devices
    && (devices.stt === 'webgpu' || devices.stt === 'cpu') && (devices.tts === 'webgpu' || devices.tts === 'cpu')) {
    result.devices = { stt: devices.stt, tts: devices.tts };
  }
  return result;
}

export async function pluginOaiyStatus(): Promise<PluginOaiyStatus> {
  const [voice, engine] = await Promise.allSettled([voices.list(), engines.status()]);
  return {
    voice: voice.status === 'fulfilled' ? pluginCallVoice(voice.value) : null,
    llm:
      engine.status === 'fulfilled'
        ? {
            running: !!engine.value.running,
            state: engine.value.llm?.state ?? null,
            resident: engine.value.llm?.resident ?? null,
          }
        : null,
  };
}

/** The most `GET /api/bridge/events` answers at once (the host keeps as many). */
const EVENTS_PAGE = 500;

/** Where a screen's event feed starts when it subscribes: after the newest event the host keeps, so the screen hears
 *  only what happens from then on. (`since=0` answers from the OLDEST kept event: started there, a screen opened late
 *  in the day had up to 500 old events replayed into it.) Paged to the end, a few pages at most. */
export async function pluginEventsTail(signal?: AbortSignal): Promise<number> {
  let since = 0;
  for (let pages = 0; pages < 4; pages++) {
    const page = await bridge.events(since, EVENTS_PAGE);
    signal?.throwIfAborted();
    if (page.next > since) since = page.next;
    if (page.events.length < EVENTS_PAGE) break;
  }
  return since;
}

/** What a setup wizard's `screen` step hears from the screen (`PluginHost.setup`). */
export interface SetupScreenCalls {
  /** `fraction` 0..1 or null, and a short text, shown under the step. */
  progress: (fraction: number | null, text: string) => void;
  /** A hint: check the step's `done` now (a step with no check is recorded done). */
  done: (detail?: string) => void | Promise<void>;
  /** A message to show on the step. */
  fail: (message: string) => void;
  /** The plugin's own wizard is finished. */
  finish: () => void | Promise<void>;
}

/** A plugin screen shown as a step of its setup wizard. */
export interface SetupScreen {
  /** The step's id (the frame is a fresh document per step). */
  step: string;
  /** The view the screen shows (the step's `view`). */
  view: string;
  calls: SetupScreenCalls;
}

interface Props {
  pluginId: string;
  /** The `ui.nav[].id` that was clicked. */
  navId?: string;
  /** Or the `ui.screens[].id` to show (a setup step names its screen directly). */
  screenId?: string;
  /** Opens one of the dashboard's own pages for the screen's `navigate`. */
  onNavigate?: (view: PluginNavTarget) => void;
  /** Setup mode: the screen is a step of the plugin's setup wizard. */
  setup?: SetupScreen;
  /** The top bar's Refresh: a new value loads the screen again from the start (a fresh document, as reopening it
   *  gives), so a message the screen still shows is cleared. */
  reload?: number;
}

interface UiNav {
  id?: string;
  label?: string;
  screen?: string;
}
interface UiScreen {
  id?: string;
  title?: string;
  entry?: string;
  files?: string[];
}

/** Resolve provider routes at the host, which knows its configured API port.
 * Plugin screens cannot infer it from their opaque iframe origin. */
export function pluginAiSources(sources: unknown[], apiBase = API_BASE): unknown[] {
  return sources.map((source) => {
    if (!source || typeof source !== 'object' || Array.isArray(source)) return source;
    const record = source as Record<string, unknown>;
    if (record.kind !== 'provider') return source;
    const providerId = typeof record.providerId === 'string' ? record.providerId
      : typeof record.id === 'string' && record.id.startsWith('provider:') ? record.id.slice(9) : '';
    if (!providerId) return source;
    return {
      ...record,
      gatewayUrl: `${apiBase.replace(/\/+$/, '')}/api/ai/providers/${encodeURIComponent(providerId)}`,
    };
  });
}

/**
 * The dashboard's own fonts, as `@font-face` rules with data: URLs.
 *
 * A plugin screen's CSP allows fonts only from data:, so without this every
 * screen fell back to the system font and read as a different app. The files
 * are the ones the dashboard self-hosts; they are read once per session. Any
 * failure gives '' and the screen keeps its fallback fonts.
 */
let hostFontCss: Promise<string> | null = null;
export function pluginFontCss(): Promise<string> {
  if (!hostFontCss) {
    const face = async (family: string, file: string, weight: string) => {
      const resp = await fetch(`/fonts/${file}`);
      if (!resp.ok) throw new Error(`${file} → HTTP ${resp.status}`);
      const bytes = new Uint8Array(await resp.arrayBuffer());
      let binary = '';
      for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
      return `@font-face{font-family:'${family}';src:url(data:font/woff2;base64,${btoa(binary)}) format('woff2');font-weight:${weight};font-display:swap}`;
    };
    hostFontCss = Promise.all([
      face('Public Sans', 'public-sans.woff2', '300 700'),
      face('JetBrains Mono', 'jetbrains-mono.woff2', '400 700'),
    ]).then(
      (faces) => faces.join('\n'),
      () => {
        hostFontCss = null;
        return '';
      },
    );
  }
  return hostFontCss;
}

/** The page's gutters as a padding (top, sides, bottom): a plugin screen runs
 *  edge to edge and draws them inside its own document, so its cards line up
 *  with the page's header as a built-in page's do. */
/**
 * A wizard step's gutter. The step's pane draws no padding, so the screen runs to its edges (its scrollbar at the
 * pane's edge) and draws the gutter itself: the step heading's 24px either side, so its cards line up with it.
 */
export const SETUP_SCREEN_GUTTER = '14px 24px 20px';

export function pageGutter(): string {
  const style = getComputedStyle(document.documentElement);
  const read = (name: string, fallback: string) => style.getPropertyValue(name).trim() || fallback;
  return `${read('--page-pad-t', '24px')} ${read('--page-pad-x', '30px')} ${read('--page-pad-b', '40px')}`;
}

/** What every screen starts from, ahead of the plugin's own css (which may
 *  override any of it): the page's gutters, and scrollbars like the host's. */
export const SCREEN_BASE_CSS =
  'body { box-sizing: border-box; min-height: 100vh; padding: var(--host-page-pad, 24px 30px 40px); }' +
  ' * { scrollbar-width: thin; scrollbar-color: var(--strong-border, #9f998f) transparent; }';

/** The bootstrap injected ahead of the plugin's own scripts. Plain ES5-ish so it
 *  runs before any transform, and self-contained: the iframe has no imports. */
export const HOST_BOOTSTRAP = `
(function () {
  var documentNonce = own(window, '__oaiyDocumentNonce');
  delete window.__oaiyDocumentNonce;
  var documentActive = typeof documentNonce === 'string' && /^[a-zA-Z0-9-]{16,100}$/.test(documentNonce);
  var transport = documentActive && typeof window.MessageChannel === 'function' ? new window.MessageChannel() : null;
  if (!transport) documentActive = false;
  function post(value) { if (transport) transport.port1.postMessage(value); }
  var seq = 0;
  var pending = Object.create(null);
  var subs = [];
  var voiceSubs = [];
  var voiceSessions = Object.create(null);
  function voiceEvent(value) {
    if (!value || typeof value !== 'object' || Array.isArray(value) || Object.keys(value).some(function (key) {
      return ['sessionId','requestId','type','text','code','message','elapsedMs'].indexOf(key) < 0;
    })) return null;
    var sessionId = own(value, 'sessionId');
    var session = voiceSessions[sessionId];
    var type = own(value, 'type');
    var requestId = own(value, 'requestId');
    if (typeof sessionId !== 'string' || !session || ['enabled','recording','transcribing','transcript','speaking','finished','cancelled','closed','failed'].indexOf(type) < 0 ||
        (requestId !== undefined && (typeof requestId !== 'string' || !session[requestId])) ||
        (['recording','transcribing','transcript','speaking','finished','cancelled'].indexOf(type) >= 0 && !requestId)) return null;
    var text = own(value, 'text'); var code = own(value, 'code'); var message = own(value, 'message'); var elapsed = own(value, 'elapsedMs');
    if ((type === 'transcript' && (typeof text !== 'string' || !text.trim() || text.length > 4000 || Array.from(text).length > 2000 || !requestId)) ||
        (type !== 'transcript' && text !== undefined) ||
        (code !== undefined && (typeof code !== 'string' || !/^[a-zA-Z0-9_.:-]{1,64}$/.test(code))) ||
        (message !== undefined && (typeof message !== 'string' || message.length > 300)) ||
        (elapsed !== undefined && (typeof elapsed !== 'number' || !Number.isFinite(elapsed) || elapsed < 0 || elapsed > 15000))) return null;
    return value;
  }
  function voiceRequest(method, request) {
    var session = request && typeof request.sessionId === 'string' && voiceSessions[request.sessionId];
    var id = request && request.requestId;
    if (!session || typeof id !== 'string' || !/^[a-zA-Z0-9_.:-]{1,96}$/.test(id) || Object.keys(session).length >= 512 || session[id]) return Promise.reject(new Error('Supply a current voice session and fresh bounded request ID.'));
    session[id] = true;
    return call(method, [request]).catch(function (error) {delete session[id];throw error;});
  }
  function own(value, key) {
    if (!value || typeof value !== 'object') return undefined;
    var descriptor = Object.getOwnPropertyDescriptor(value, key);
    return descriptor && descriptor.value;
  }
  function errorText(value) {
    return typeof value === 'string' ? value.slice(0, 1024).replace(/[\\u0000-\\u001f\\u007f]/g, ' ').trim() : '';
  }
  function typedError(value) {
    if (!value || typeof value !== 'object' || Array.isArray(value)) return null;
    var prototype = Object.getPrototypeOf(value);
    if (prototype !== Object.prototype && prototype !== null) return null;
    var keys = Reflect.ownKeys(value);
    if (keys.some(function (key) {
      return (key !== 'code' && key !== 'message' && key !== 'version') ||
        !Object.prototype.hasOwnProperty.call(Object.getOwnPropertyDescriptor(value, key), 'value');
    })) return null;
    var code = own(value, 'code');
    var text = errorText(own(value, 'message'));
    var version = own(value, 'version');
    var hasVersion = Object.prototype.hasOwnProperty.call(value, 'version');
    if (typeof code !== 'string' || !/^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}$/.test(code) || !text ||
        (hasVersion && (typeof version !== 'number' || !Number.isSafeInteger(version) || version < 1))) return null;
    var error = new Error(text);
    error.name = 'PluginCommandError';
    error.code = code;
    if (hasVersion) error.version = version;
    return error;
  }
  // Setup mode: the host stamped the step's context into the document before
  // this ran (a wizard step). Absent on an ordinary screen.
  var SETUP = window.__oaiySetup && typeof window.__oaiySetup === 'object' ? window.__oaiySetup : null;
  function call(method, args) {
    if (!documentActive) return Promise.reject(new Error('This plugin document is no longer current. Reopen it from OAIY.'));
    return new Promise(function (resolve, reject) {
      var id = 'r' + ++seq;
      pending[id] = { resolve: resolve, reject: reject };
      pending[id].timer = setTimeout(function () {
        delete pending[id];
        if (method === 'aiComplete' && args && args[0] && typeof args[0].requestId === 'string') {
          post({ __pluginHost: 1, documentNonce: documentNonce, id: 'cancel-' + id, method: 'aiCancel', args: [args[0].requestId] });
        }
        reject(new Error('The desktop did not respond. The outcome may be unknown; check its status before trying the action again.'));
      }, 20000);
      post({ __pluginHost: 1, documentNonce: documentNonce, id: id, method: method, args: args || [] });
    });
  }
  // The plugin document is opaque-origin, so the host cannot reach in and
  // restyle it: the theme has to arrive as a message and be applied from in
  // here. Both conventions are written — 'fl-dark' is what the shipped plugin
  // stylesheets key their dark tokens off, and data-theme mirrors the host's
  // own attribute so a newer plugin can use either without a host change.
  function applyTheme(mode) {
    var el = document.documentElement;
    if (!el) return;
    if (mode === 'dark') el.classList.add('fl-dark');
    else el.classList.remove('fl-dark');
    el.setAttribute('data-theme', mode === 'dark' ? 'dark' : 'light');
  }
  if (transport) transport.port1.addEventListener('message', function (e) {
    var m = e.data;
    if (!documentActive || own(m, '__pluginHost') !== 1 || own(m, 'documentNonce') !== documentNonce) return;
    if (m.theme) { applyTheme(m.theme); return; }
    // The page's gutters: the screen runs edge to edge and draws them itself.
    // Not in a wizard step, whose pane draws its own padding (the gutter stays 0).
    if (m.gutter) { if (!SETUP) document.documentElement.style.setProperty('--host-page-pad', m.gutter); return; }
    if (m.voiceEvent) {
      var event = voiceEvent(m.voiceEvent);
      if (event) {
        if (['transcript','finished','cancelled','failed'].indexOf(event.type) >= 0 && event.requestId) delete voiceSessions[event.sessionId][event.requestId];
        voiceSubs.forEach(function (s) {try {s(event);} catch (_) {}});
        if (event.type === 'closed') delete voiceSessions[event.sessionId];
      }
      return;
    }
    if (m.event) { subs.forEach(function (s) { try { s(m.event); } catch (_) {} }); return; }
    var id = own(m, 'id');
    if (typeof id !== 'string' || !Object.prototype.hasOwnProperty.call(pending, id)) return;
    var p = pending[id];
    if (!p) return;
    delete pending[id];
    clearTimeout(p.timer);
    if (own(m, 'ok') === true) p.resolve(own(m, 'data'));
    else {
      // Revalidate the closed scalar metadata, then create a local Error. No
      // arbitrary properties or plugin prototypes are copied into the frame.
      var error = typedError(own(m, 'errorDetails')) || new Error(errorText(own(m, 'error')) || 'Host call failed.');
      p.reject(error);
    }
  });
  if (transport) {
    transport.port1.start();
    parent.postMessage({__pluginHost:1,documentNonce:documentNonce,id:'document-connect',method:'document.connect',args:[]},'*',[transport.port2]);
  }
  function retireDocument() {
    if (!documentActive) return;
    documentActive = false;
    post({__pluginHost:1,documentNonce:documentNonce,id:'document-close',method:'document.close',args:[]});
    Object.keys(pending).forEach(function (id) {var request=pending[id];delete pending[id];clearTimeout(request.timer);request.reject(new Error('The plugin document closed. Pending delivery was cancelled; an action already sent may still finish.'));});
    subs=[];voiceSubs=[];voiceSessions=Object.create(null);
    if (transport) transport.port1.close();
  }
  window.addEventListener('pagehide',retireDocument,{once:true});
  window.addEventListener('beforeunload',retireDocument,{once:true});
  window.PluginHost = {
    command: function (name, payload) { return call('command', [name, payload]); },
    toast: function (kind, message) { return call('toast', [kind, message]); },
    snapshot: function () { return call('snapshot', []); },
    aiSources: function () { return call('aiSources', []); },
    aiComplete: function (request) { return call('aiComplete', [request]); },
    aiCancel: function (requestId) { return call('aiCancel', [requestId]); },
    voice: {
      status: function () { return call('voice.status', []); },
      open: function () { return call('voice.open', []).then(function (session) {voiceSessions[session.sessionId] = Object.create(null); return session;}); },
      record: function (request) { return voiceRequest('voice.record', request); },
      speak: function (request) { return voiceRequest('voice.speak', request); },
      cancel: function (request) { return call('voice.cancel', [request]); },
      close: function (sessionId) { return call('voice.close', [sessionId]).then(function (result) {delete voiceSessions[sessionId]; return result;}); },
      subscribe: function (cb) {
        if (typeof cb !== 'function') return Promise.reject(new Error('Supply a voice event callback.'));
        voiceSubs.push(cb);
        return call('voice.subscribe', []).then(function () {return {unsubscribe:function () {voiceSubs = voiceSubs.filter(function (s) {return s !== cb;}); if (!voiceSubs.length) call('voice.unsubscribe', []).catch(function () {});}};},function (error) {voiceSubs = voiceSubs.filter(function (s) {return s !== cb;});throw error;});
      }
    },
    restartPlugin: function () { return call('restartPlugin', []); },
    // Open one of the dashboard's own pages ('agent', 'calendar', 'engines',
    // ...). The frame cannot navigate itself out of the sandbox, so the host
    // does it, and only to its fixed list.
    navigate: function (view) { return call('navigate', [view]); },
    // Read-only: the voice chosen for calls and the engines' language model.
    oaiyStatus: function () { return call('oaiyStatus', []); },
    events: {
      // Resolves to a HANDLE (with .unsubscribe()), not the function itself —
      // callers do subscribe(...).then(h => handle = h).
      subscribe: function (names, cb) {
        subs.push(cb);
        return call('subscribe', [names || []]).then(function () {
          return {
            unsubscribe: function () {
              subs = subs.filter(function (s) { return s !== cb; });
            }
          };
        }, function (error) {
          subs = subs.filter(function (s) { return s !== cb; });
          throw error;
        });
      }
    },
    // Consent is a plain connector surface on the plugin (consent.get/set/revoke
    // are declared commands), so it routes through the same gateway as any other
    // command — the plugin owns the grant, the host just carries it.
    consent: {
      get: function () { return call('command', ['consent.get']); },
      issue: function (grant) { return call('command', ['consent.set', grant]); },
      revoke: function () { return call('command', ['consent.revoke']); }
    },
    // Companion device trust. Served by the host, not by the plugin.
    //
    // The plugin does hold the endpoint SIGNING key — it hosts the WebRTC peer,
    // so it has to sign as this desktop. What it must not hold is the power to
    // change who is trusted: approving and revoking a phone stay here, on the
    // side of the boundary the plugin cannot reach.
    //
    // All SEVEN methods are defined, including the three the screen only calls
    // from a confirm step. A missing one throws synchronously inside a handler
    // that has already set busy = true and cannot clear it, which leaves every
    // button on the tab disabled until reload.
    companionPairing: {
      status: function () { return call('companion.status', []); },
      createOffer: function (body) { return call('companion.createOffer', [body]); },
      receiveResponse: function (response) { return call('companion.receiveResponse', [response]); },
      approve: function (id) { return call('companion.approve', [id]); },
      deny: function (id) { return call('companion.deny', [id]); },
      revoke: function (thumbprint) { return call('companion.revoke', [thumbprint]); },
      rotateDesktopKey: function () { return call('companion.rotate', []); }
    }
  };
  // The setup wizard's side of a step, defined only in setup mode, so a
  // screen can tell a wizard step from its normal page by its presence.
  // Every call returns a Promise.
  if (SETUP) {
    var context = { mode: 'setup', step: String(SETUP.step || ''), view: String(SETUP.view || '') };
    window.PluginHost.setup = {
      context: function () { return Promise.resolve({ mode: context.mode, step: context.step, view: context.view }); },
      progress: function (fraction, text) {
        var f = fraction == null || isNaN(Number(fraction)) ? null : Math.max(0, Math.min(1, Number(fraction)));
        return call('setup.progress', [f, text == null ? '' : String(text)]);
      },
      done: function (detail) { return call('setup.done', detail == null ? [] : [String(detail)]); },
      fail: function (message) { return call('setup.fail', [message == null ? '' : String(message)]); },
      finish: function () { return call('setup.finish', []); }
    };
  }
})();
`;

/** Escape text for an HTML attribute value. */
function attr(text: string): string {
  return text.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

/** The pieces of a plugin screen's document. */
export interface ScreenParts {
  /** Private transport identity, consumed before plugin scripts execute. */
  documentNonce?: string;
  /** The screen's body fragment. */
  body: string;
  /** Its css, then the host's fonts. */
  css: string;
  fonts: string;
  /** Its scripts, one `<script>` each, in manifest order. */
  scripts: string[];
  dark: boolean;
  /** The page's gutters (ignored in setup mode, where the gutter is the wizard pane's: SETUP_SCREEN_GUTTER). */
  gutter: string;
  /** Setup mode: the wizard step's context, stamped before the bootstrap runs. */
  setup?: { step: string; view: string };
}

/**
 * A plugin screen's whole document, for the iframe's srcdoc (an opaque origin).
 *
 * In setup mode it is stamped for the step before first paint: the view on
 * `<html data-oaiy-setup>` (so the plugin's CSS can hide its own chrome), the
 * context as `window.__oaiySetup` ahead of the bootstrap (which then defines
 * `PluginHost.setup`), and the wizard pane's gutter (SETUP_SCREEN_GUTTER), which the
 * page's resizes do not change.
 */
export function assembleScreenDocument(parts: ScreenParts): string {
  const documentNonce = parts.documentNonce ?? crypto.randomUUID();
  const theme = parts.dark ? ' class="fl-dark" data-theme="dark"' : ' data-theme="light"';
  const setupAttr = parts.setup ? ` data-oaiy-setup="${attr(parts.setup.view)}"` : '';
  const pad = parts.setup ? SETUP_SCREEN_GUTTER : parts.gutter;
  // JSON in a script: `<` escaped so a view can never close the tag.
  const stamp = parts.setup
    ? `<script>window.__oaiySetup=${JSON.stringify({ mode: 'setup', step: parts.setup.step, view: parts.setup.view }).replace(/</g, '\\u003c')};</script>`
    : '';
  const scripts = parts.scripts.map((s) => `<script>${s.replace(/<\/script/gi, '<\\/script')}</script>`).join('');
  // Plugin CSS must stay raw text: closing the style tag could run code before
  // the document bootstrap consumes its nonce and transfers the private port.
  const styles = `${SCREEN_BASE_CSS}\n${parts.fonts}\n${parts.css}`.replace(/<\/style/gi, '<\\/style');
  return (
    `<!doctype html><html${theme}${setupAttr} style="--host-page-pad: ${attr(pad)}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">` +
    // No external anything: the plugin ships inline SVG and its own CSS.
    `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none'">` +
    `<style>${styles}</style>${stamp}<script>window.__oaiyDocumentNonce=${JSON.stringify(documentNonce).replace(/</g, '\\u003c')};</script></head><body>` +
    `<script>${HOST_BOOTSTRAP}</script>${parts.body}${scripts}</body></html>`
  );
}

/** How the plugin stands, apart from its manifest: what the page's note says and the button it offers go by it. */
type RuntimeStatus = Pick<PluginRecord, 'state' | 'reason' | 'trust' | 'userDisabled'>;

function runtimeOf(p: PluginRecord): RuntimeStatus {
  return { state: p.state, reason: p.reason, trust: p.trust, userDisabled: p.userDisabled };
}

/** The same as it was (a reading that changes nothing keeps the object, so nothing re-renders for it). */
function sameRuntime(previous: RuntimeStatus | null | undefined, now: PluginRecord): boolean {
  return (
    !!previous &&
    previous.state === now.state &&
    previous.reason === now.reason &&
    previous.trust?.state === now.trust?.state &&
    previous.userDisabled === now.userDisabled
  );
}

export default function PluginScreenPage(props: Props) {
  // Changing screens discards the old document, pending RPCs and event cursor.
  // A setup step is a fresh document per step; a Refresh, a fresh document too.
  const key = props.setup
    ? `${props.pluginId}:setup:${props.setup.step}`
    : `${props.pluginId}:${props.navId ?? ''}:${props.screenId ?? ''}:${props.reload ?? 0}`;
  return <PluginScreenContent key={key} {...props} />;
}

function PluginScreenContent({ pluginId, navId, screenId, onNavigate, setup }: Props) {
  const toast = useToast();
  // Held in a ref so a new callback each render does not re-register the
  // message pump (handleCall depends on nothing that changes per render).
  const navigateRef = useRef(onNavigate);
  navigateRef.current = onNavigate;
  // The step's context is fixed for this document (it is keyed by step); its
  // callbacks may change each render, so they are read through a ref.
  const setupRef = useRef(setup);
  setupRef.current = setup;
  const setupContext = useMemo(() => (setup ? { step: setup.step, view: setup.view } : undefined), [setup?.step, setup?.view]);
  // Which pages may be opened depends on the modules on now (the calendar only while there is one).
  const modules = useModules();
  const modulesRef = useRef(modules);
  modulesRef.current = modules;
  const [record, setRecord] = useState<PluginRecord | null | undefined>(undefined);
  const recordRef = useRef(record);
  recordRef.current = record;
  const aiSession = useRef<PluginAiSession | null>(null);
  const voiceSession = useRef<PluginVoiceSession | null>(null);
  const [voiceView, setVoiceView] = useState<VoiceView | null>(null);
  // The manifest selects and assembles the iframe once. Runtime status changes
  // separately so a health refresh cannot remount a call console or transcript.
  const [runtimeStatus, setRuntimeStatus] = useState<RuntimeStatus | null>();
  const snapshotGeneration = useRef(0);
  const snapshotSequence = useRef(0);
  const [doc, setDoc] = useState<{ html: string; nonce: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const frameRef = useRef<HTMLIFrameElement>(null);
  const documentChannel = useRef<PluginScreenDocument | null>(null);
  const documentLoads = useRef<{ nonce: string; count: number } | null>(null);
  const [documentRevoked, setDocumentRevoked] = useState(false);
  /** Event names the screen subscribed to, and the poll cursor. */
  const subscribed = useRef<string[]>([]);
  const cursor = useRef<number>(0);

  useEffect(() => {
    let cancelled = false;
    const generation = ++snapshotGeneration.current;
    setRecord(undefined);
    setRuntimeStatus(undefined);
    setDoc(null);
    setError(null);
    subscribed.current = [];
    cursor.current = 0;
    (async () => {
      try {
        const snap = await plugins.list();
        if (!cancelled) {
          const initial = snap.plugins.find((p) => p.id === pluginId) ?? null;
          setRecord(initial);
          setRuntimeStatus(initial ? runtimeOf(initial) : null);
        }
      } catch (e) {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e));
      }
    })();
    return () => {
      cancelled = true;
      if (snapshotGeneration.current === generation) snapshotGeneration.current++;
    };
  }, [pluginId, attempt]);

  // How the plugin stands, read again while the page shows (a plugin started from Plugins, or that stopped, says so
  // here without a reload; the frame is not touched), and at once after its button here started or trusted it.
  const refreshStatus = useCallback(() => {
    const generation = snapshotGeneration.current;
    const sequence = ++snapshotSequence.current;
    return plugins
      .list()
      .then((snap) => {
        if (generation !== snapshotGeneration.current || sequence !== snapshotSequence.current) return;
        const current = snap.plugins.find((p) => p.id === pluginId) ?? null;
        setRuntimeStatus((previous) => {
          if (!current) return null;
          return sameRuntime(previous, current) ? previous! : runtimeOf(current);
        });
      })
      .catch(() => {
        /* a missed reading: the next one says */
      });
  }, [pluginId]);
  useVisiblePoll(() => void refreshStatus(), 4000);

  const screen = useMemo(() => {
    const ui = (record?.manifest as unknown as { ui?: { nav?: UiNav[]; screens?: UiScreen[] } } | undefined)?.ui;
    if (!ui) return null;
    const wanted = screenId ?? (ui.nav ?? []).find((n) => n.id === navId)?.screen;
    return (ui.screens ?? []).find((s) => s.id === wanted) ?? null;
  }, [record, navId, screenId]);

  // Compose the document: fragment + inlined css + the bootstrap + the plugin's
  // scripts in manifest order. Assembled here (not server-side) so the iframe can
  // use srcdoc, which is what gives it an opaque origin.
  useEffect(() => {
    if (!screen?.id || !screen.entry) return;
    let cancelled = false;
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 15000);
    (async () => {
      const base = `${API_BASE}/api/plugins/${encodeURIComponent(pluginId)}/ui/${encodeURIComponent(screen.id!)}`;
      const fetchText = async (rel: string) => {
        // (read here with the dashboard's key and handed to the frame as text: the frame is given no key and no address)
        const resp = await windowFetch(`${base}/${rel.split('/').map(encodeURIComponent).join('/')}`, {
          cache: 'no-store',
          signal: controller.signal,
        });
        if (!resp.ok) throw new Error(`${rel} → HTTP ${resp.status}`);
        return resp.text();
      };
      try {
        const files = screen.files ?? [screen.entry!];
        const body = await fetchText(screen.entry!);
        const css = (
          await Promise.all(files.filter((f) => f.endsWith('.css')).map(fetchText))
        ).join('\n');
        // Manifest order matters: app.js defines the registry the tab modules
        // register into, and it is listed first.
        //
        // One <script> PER FILE, not one concatenated blob: concatenating puts
        // every module in a single script, so a throw anywhere aborts all the
        // modules after it — which silently cost us every tab that registers
        // after the first failure. Separate tags give identical global semantics
        // and identical ordering, but isolate a bad module to itself.
        const jsFiles = files.filter((f) => f.endsWith('.js'));
        const [sources, fonts] = await Promise.all([Promise.all(jsFiles.map(fetchText)), pluginFontCss()]);
        if (cancelled) return;
        // Stamped at assembly rather than messaged in after load, so the screen
        // never paints light-then-flips. Read from the live attribute instead of
        // a prop on purpose: this must NOT be a dependency of this effect, or a
        // theme flip would re-assemble srcdoc and remount the plugin — losing a
        // live call console mid-call to change a colour.
        const dark = document.documentElement.getAttribute('data-theme') !== 'light';
        const nonce = crypto.randomUUID();
        documentLoads.current = { nonce, count: 0 };
        setDoc({ nonce, html: assembleScreenDocument({ body, css, fonts, scripts: sources, dark, gutter: pageGutter(), setup: setupContext, documentNonce: nonce }) });
        setError(null);
      } catch (e) {
        if (!cancelled) setError(controller.signal.aborted ? 'Loading took too long. Check that OAIY is running on this computer, and try again.' : e instanceof Error ? e.message : String(e));
      } finally {
        window.clearTimeout(timer);
      }
    })();
    return () => {
      cancelled = true;
      controller.abort();
      window.clearTimeout(timer);
    };
  }, [screen, pluginId, setupContext]);

  /** Service one RPC from the screen. */
  const handleCall = useCallback(
    async (method: string, args: unknown[], signal: AbortSignal): Promise<unknown> => {
      signal.throwIfAborted();
      switch (method) {
        case 'command': {
          const [name, payload] = args as [string, unknown];
          // Always send an idempotency key: the gateway REQUIRES one for the
          // plugin's journalled (physically side-effecting) commands, and a
          // fresh key per user action is the correct semantics for the rest.
          const key = `ui-${name}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
          const res = await bridge.connectorRequest(pluginId, name, payload, key);
          signal.throwIfAborted();
          return unwrapPluginCommandResponse(res);
        }
        case 'toast': {
          const [kind, message] = args as [string, string];
          toast.push({
            kind: kind === 'error' ? 'error' : kind === 'success' ? 'success' : 'info',
            title: String(message ?? ''),
          });
          return true;
        }
        case 'snapshot': {
          const generation = snapshotGeneration.current;
          const sequence = ++snapshotSequence.current;
          const snap = await plugins.list();
          const current = snap.plugins.find((p) => p.id === pluginId) ?? null;
          signal.throwIfAborted();
          if (generation === snapshotGeneration.current && sequence === snapshotSequence.current) {
            setRuntimeStatus((previous) => {
              if (!current) return null;
              return sameRuntime(previous, current) ? previous! : runtimeOf(current);
            });
          }
          return current;
        }
        case 'aiSources':
          // Older screens keep their metadata-only catalogue. The new
          // completion capability uses the scoped server catalogue instead.
          if (recordRef.current?.manifest?.capabilities?.includes('oaiy.ai.complete')) {
            return await aiSession.current?.sources() ?? [];
          }
          return pluginAiSources((await bridge.aiSources()).sources);
        case 'aiComplete':
          if (args.length !== 1 || !aiSession.current) throw new Error('The AI completion screen is unavailable.');
          return await aiSession.current.complete(args[0]);
        case 'aiCancel':
          if (args.length !== 1 || !aiSession.current) throw new Error('The AI completion screen is unavailable.');
          return await aiSession.current.cancel(args[0]);
        case 'voice.status': case 'voice.open': case 'voice.record': case 'voice.speak': case 'voice.cancel': case 'voice.close': case 'voice.subscribe': case 'voice.unsubscribe': {
          const session = voiceSession.current;
          if (!session || !recordRef.current?.manifest?.capabilities?.includes('oaiy.voice.session')) throw new Error('The plugin does not declare the voice session capability.');
          const methodName = method.slice(6);
          const needsArgument = ['record','speak','cancel','close'].includes(methodName);
          if (args.length !== (needsArgument ? 1 : 0)) throw new Error('Supply the bounded voice session arguments.');
          switch (methodName) {
            case 'status': return await session.status();
            case 'open': return await session.open();
            case 'record': return session.record(args[0]);
            case 'speak': return session.speak(args[0]);
            case 'cancel': return await session.cancel(args[0]);
            case 'close': return await session.close(args[0]);
            case 'subscribe': return session.subscribe();
            default: return session.unsubscribe();
          }
        }
        case 'restartPlugin':
          await plugins.stop(pluginId).catch(() => {});
          signal.throwIfAborted();
          await plugins.start(pluginId);
          return true;
        case 'navigate': {
          const [target] = args as [unknown];
          const go = navigateRef.current;
          if (!go || !pluginNavAllowed(target, modulesRef.current)) throw new Error('That page cannot be opened from a plugin screen.');
          go(target);
          return true;
        }
        case 'oaiyStatus':
          return await pluginOaiyStatus();
        // Companion trust. The screen never names a plugin: it gets its OWN id
        // from the host, so a screen cannot administer another plugin's phones
        // by asking nicely.
        case 'companion.status':
          return await companion.status(pluginId);
        case 'companion.createOffer':
          return await companion.createOffer(pluginId, (args[0] ?? {}) as CompanionOfferRequest);
        case 'companion.receiveResponse':
          return await companion.receiveResponse(pluginId, args[0]);
        case 'companion.approve':
          return await companion.approve(pluginId, String(args[0] ?? ''));
        case 'companion.deny':
          // The DELETE/deny routes answer 204, so there is no body to hand
          // back; the screen only awaits completion and then refreshes.
          await companion.deny(pluginId, String(args[0] ?? ''));
          return true;
        case 'companion.revoke':
          await companion.revoke(pluginId, String(args[0] ?? ''));
          return true;
        case 'companion.rotate':
          return await companion.rotate(pluginId);
        case 'subscribe': {
          const [names] = args as [string[]];
          const wanted = Array.isArray(names) ? names : [];
          // This poll runs with the dashboard's own origin, so it can read every plugin's
          // events: what a screen may ask for is its manifest's, or a screen is a way to read
          // another plugin's callers and messages.
          const declared = recordRef.current?.manifest?.events ?? [];
          const undeclared = wanted.filter((name) => !declared.includes(name));
          if (undeclared.length) throw new Error(`This plugin does not declare ${undeclared.join(', ')}.`);
          subscribed.current = wanted;
          // Start from the tail so a screen doesn't replay history on open (`since=0` is the oldest kept event, not the newest).
          cursor.current = await pluginEventsTail(signal);
          return true;
        }
        // The setup wizard's calls: only a wizard step answers them.
        case 'setup.progress':
        case 'setup.done':
        case 'setup.fail':
        case 'setup.finish': {
          const calls = setupRef.current?.calls;
          if (!calls) throw new Error('This screen is not a setup step.');
          if (method === 'setup.progress') {
            const [fraction, text] = args as [unknown, unknown];
            const f = typeof fraction === 'number' && Number.isFinite(fraction) ? Math.max(0, Math.min(1, fraction)) : null;
            calls.progress(f, String(text ?? '').slice(0, 300));
          } else if (method === 'setup.done') {
            await calls.done(args[0] == null ? undefined : String(args[0]).slice(0, 300));
          } else if (method === 'setup.fail') {
            calls.fail(String(args[0] ?? '').slice(0, 500) || 'This step could not continue.');
          } else {
            await calls.finish();
          }
          return true;
        }
        default:
          throw new Error(`unsupported host call "${method}"`);
      }
    },
    [pluginId, toast],
  );

  // Follow the host's theme for as long as this screen is mounted.
  //
  // Watching the attribute rather than taking a prop keeps this independent of
  // who flips the theme (the header toggle today, anything else later) and, more
  // importantly, keeps the theme out of the srcdoc effect's dependencies — that
  // effect remounts the plugin, and a colour change must never do that.
  useEffect(() => {
    const send = () => {
      const mode = document.documentElement.getAttribute('data-theme') === 'light' ? 'light' : 'dark';
      documentChannel.current?.post({ theme: mode });
    };
    const observer = new MutationObserver(send);
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    // Also once now: the iframe may have finished loading after it was stamped,
    // and a re-assembled document starts from the host's current theme anyway.
    send();
    return () => observer.disconnect();
  }, [doc]);

  // And the page's gutters, which change with the window's width. Not for a
  // wizard step: its pane draws its own padding, and the screen's stays 0.
  useEffect(() => {
    if (setupContext) return;
    const send = () => documentChannel.current?.post({ gutter: pageGutter() });
    window.addEventListener('resize', send);
    send();
    return () => window.removeEventListener('resize', send);
  }, [doc, setupContext]);

  // RPC pump: only messages from OUR iframe are serviced.
  useLayoutEffect(() => {
    if (!doc) return;
    let active = true;
    const session = new PluginAiSession(pluginId, API_BASE);
    aiSession.current = session;
    const ownedFrame = frameRef.current;
    const ownedSource = ownedFrame?.contentWindow;
    const channel = new PluginScreenDocument(doc.nonce, ownedSource ?? null, () => {
      active = false;
      session.dispose();
      voice.dispose();
      subscribed.current = []; cursor.current = 0;
      snapshotGeneration.current++;
      if (aiSession.current === session) aiSession.current = null;
      if (voiceSession.current === voice) voiceSession.current = null;
      setVoiceView(null); setDocumentRevoked(true);
    });
    documentChannel.current = channel; setDocumentRevoked(false);
    const voice = new PluginVoiceSession(pluginId, API_BASE, (event) => {
      if (active && ownedFrame && frameRef.current === ownedFrame && ownedFrame.contentWindow === ownedSource) channel.post({ voiceEvent: event });
    }, view => {if (active) setVoiceView(view);});
    voiceSession.current = voice;
    setVoiceView(null);
    if (documentLoads.current?.nonce === doc.nonce) {
      for (let i = 0; i < documentLoads.current.count; i++) channel.loaded();
    }
    const onCall = (e: MessageEvent) => {
      const m = e.data as { __pluginHost?: number; documentNonce?: string; id?: string; method?: string; args?: unknown[] };
      if (!m || m.__pluginHost !== 1 || typeof m.id !== 'string' || !m.id || m.id.length > 128 ||
          typeof m.method !== 'string' || !m.method || (m.args !== undefined && !Array.isArray(m.args))) return;
      const frame = frameRef.current;
      if (!frame || channel.signal.aborted) return;
      if (m.method === 'document.close') { channel.revoke(); return; }
      const source = frame.contentWindow;
      const id = m.id;
      const reply = (result: { ok: true; data: unknown } | { ok: false; error: string; errorDetails?: PluginErrorDetails }) => {
        // A reply belongs to this mounted document, never to a replacement screen.
        if (active && frameRef.current === frame && frame.contentWindow === source) {
          channel.post({ id, ...result });
        }
      };
      handleCall(m.method, m.args ?? [], channel.signal)
        .then((data) => reply({ ok: true, data }))
        .catch((err) => reply({ ok: false, ...serializePluginCallError(err) }));
    };
    const onMessage = (event: MessageEvent) => {
      const data = event.data;
      if (data?.__pluginHost === 1 && data.method === 'document.connect') channel.connect(event, onCall);
    };
    window.addEventListener('message', onMessage);
    return () => {
      channel.revoke();
      if (documentChannel.current === channel) documentChannel.current = null;
      if (aiSession.current === session) aiSession.current = null;
      if (voiceSession.current === voice) voiceSession.current = null;
      window.removeEventListener('message', onMessage);
    };
  }, [handleCall, attempt, doc, pluginId]);

  // Forward declared plugin events to the screen.
  useEffect(() => {
    let busy = false;
    let cancelled = false;
    const id = window.setInterval(async () => {
      if (busy || document.hidden || subscribed.current.length === 0) return;
      const channel = documentChannel.current;
      if (!channel || channel.signal.aborted) return;
      const names = [...subscribed.current];
      busy = true;
      try {
        const res = await bridge.events(cursor.current, 100);
        if (cancelled || channel.signal.aborted || documentChannel.current !== channel) return;
        cursor.current = res.next;
        for (const e of res.events) {
          const env = e.envelope as { name?: string; source?: string };
          // A declared name is not enough: what the frame is given is the whole envelope, so it must be this plugin's own.
          if (env?.name && env.source === pluginId && names.includes(env.name)) {
            channel.post({ event: env });
          }
        }
      } catch {
        /* transient — the next tick retries */
      } finally {
        busy = false;
      }
    }, 2000);
    return () => { cancelled = true; window.clearInterval(id); };
  }, [attempt, doc, pluginId]);

  if (error) {
    return (
      <div className="panel">
        <div className="banner banner-err" role="alert">
          <span>Couldn't load the plugin screen: {error}</span>
          <button className="btn" onClick={() => setAttempt((value) => value + 1)}>Retry loading</button>
        </div>
      </div>
    );
  }
  if (record === undefined) {
    return (
      <div className="panel">
        <div className="empty-state is-loading">Loading…</div>
      </div>
    );
  }
  if (record === null) {
    return (
      <div className="panel">
        <div className="empty-state">
          <TriangleAlert size={22} style={{ opacity: 0.5 }} />
          <p>That plugin is no longer installed.</p>
        </div>
      </div>
    );
  }
  if (!screen) {
    return (
      <div className="panel">
        <div className="empty-state">
          <TriangleAlert size={22} style={{ opacity: 0.5 }} />
          <p>This page is not in the plugin.</p>
          <p>The plugin that provides it has no page of this name. Updating the plugin may bring it back.</p>
          {/* (the exact fault, for whoever wrote the plugin: closed until asked for) */}
          <details className="setup-more">
            <summary>For the plugin’s author</summary>
            <p className="form-hint">
              Its manifest declares no <code>ui.screens</code> entry for “{screenId ?? navId}”.
            </p>
          </details>
        </div>
      </div>
    );
  }

  const currentStatus = runtimeStatus === undefined ? record : runtimeStatus;
  return (
    <div className={setup ? 'panel plugin-setup-frame' : 'panel'}>
      {currentStatus === null ? (
        <div className="banner banner-err" role="alert">This plugin is no longer installed. Its open screen has been kept so you can review the current information.</div>
      ) : setup ? // A wizard step keeps going while the plugin restarts (a driver
        // install restarts it): the wizard says how the plugin stands, and
        // the frame is never reloaded for it.
        null : currentStatus.state === 'unhealthy' ? (
        // An unhealthy plugin is RUNNING and still answers commands (health is a coarse signal), so telling the user
        // to start it would be wrong — and often the screen itself is where the fix lives.
        <div className="banner banner-err" role="alert">
          <span>
            <TriangleAlert size={13} /> {record.manifest?.name ?? record.id} is not well
            {currentStatus.reason ? `: ${currentStatus.reason.trim().replace(/\.+$/, '')}` : ''}. The screen still works, and you may be able to put it right here.
          </span>
        </div>
      ) : (
        // Not running: said as the wizard says it, with the button that gets it running (Start it; Trust this plugin
        // first for one not signed), not a word for its state and a trip to Plugins.
        <PluginRunNote record={{ ...record, ...currentStatus }} place="screen" onChanged={() => void refreshStatus()} />
      )}
      <PluginVoiceControls view={voiceView} session={voiceSession.current} pluginName={record.manifest?.name ?? record.id} />
      {documentRevoked && <div className="banner banner-err" role="alert">This plugin document navigated or closed. Its voice permission and pending deliveries were revoked. Reopen the screen from OAIY to continue; actions already sent may still finish.</div>}
      {SERVER_PAGE ? (
        // (a frame of this kind is held to the page's own rules, and a server's page runs no script written into it)
        <div className="empty-state">A plugin’s own screen cannot be shown in a browser yet. The plugin still runs, and OAIY Desktop shows its screen.</div>
      ) : doc === null ? (
        <div className="empty-state is-loading" role="status">Loading screen…</div>
      ) : (
        <iframe
          key={`${attempt}:${doc.nonce}`}
          ref={frameRef}
          className="plugin-screen"
          title={screen.title ?? screenId ?? navId}
          srcDoc={doc.html}
          onLoad={() => {
            const loads = documentLoads.current;
            if (loads?.nonce !== doc.nonce) return;
            loads.count++;
            if (documentChannel.current?.nonce === doc.nonce) documentChannel.current.loaded();
          }}
          /* allow-scripts WITHOUT allow-same-origin: the screen runs at an opaque
             origin, so it has no access to the host's storage or the local API
             except through the PluginHost bridge above. */
          sandbox="allow-scripts allow-forms allow-modals"
        />
      )}
    </div>
  );
}
