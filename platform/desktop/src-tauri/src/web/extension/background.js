// OAIY's Agent in this browser. It works in tabs it opened, in a window of its own, and in a tab the person hands it from
// the toolbar or the page's menu (a right click); no other tab is seen or touched, whatever OAIY asks. What it may do on a page is OAIY's to judge (it asks
// the person there); what it can reach at all is kept here.
import { PORTS, connect, secretOf } from './link.js';

/** What OAIY may ask of a tab: to go to a page, read it, point, type and take its picture. Nothing of cookies, storage or the network. */
const MAY = new Set([
  'Emulation.setFocusEmulationEnabled',
  'Fetch.continueRequest', 'Fetch.enable', 'Fetch.failRequest',
  'Input.dispatchKeyEvent', 'Input.dispatchMouseEvent', 'Input.insertText',
  'Page.captureScreenshot', 'Page.createIsolatedWorld', 'Page.enable', 'Page.getFrameTree', 'Page.getLayoutMetrics', 'Page.getNavigationHistory', 'Page.handleJavaScriptDialog', 'Page.navigate', 'Page.navigateToHistoryEntry',
  'Runtime.evaluate',
]);
const TOLD = new Set(['Fetch.requestPaused', 'Inspector.targetCrashed', 'Page.javascriptDialogOpening']);
const MOST_TABS = 12;

/** The Agent's tabs: which conversation each is of, and whether the Agent opened it. */
const tabs = new Map();
/** The tab the person handed over ({ id, url, at }: the page it showed then, and when), until a conversation takes it. */
let handed = null;
const HANDED_FOR = 10 * 60_000;
let windowId = null;
let socket = null;
let state = 'off';
let why = '';

const send = (message) => socket?.readyState === WebSocket.OPEN && socket.send(JSON.stringify(message));
const tell = (method, params, tab) => send({ method, params, ...(tab === undefined ? {} : { sessionId: String(tab) }) });

// ---- its tabs

async function attach(tabId, session, mine) {
  await chrome.debugger.attach({ tabId }, '1.3');
  tabs.set(tabId, { session, mine, acted: 0 });
  await show();
}

async function take(tabId) {
  const t = await chrome.tabs.get(tabId);
  return { tab: String(tabId), url: t.url || t.pendingUrl || '', title: t.title || '' };
}

/** A new tab in the Agent's window (made where there is none: behind nothing, and the keys stay where the person types). */
async function open(session) {
  if (tabs.size >= MOST_TABS) throw new Error('the Agent has enough tabs open in this browser: close some');
  let tab = null;
  if (windowId !== null) tab = await chrome.tabs.create({ windowId, url: 'about:blank' }).catch(() => null);
  if (!tab) {
    const made = await chrome.windows.create({ url: 'about:blank', type: 'normal', focused: false, width: 1280, height: 900 });
    windowId = made.id;
    tab = made.tabs[0];
  }
  await attach(tab.id, session, true);
  await group(tab.id);
  return take(tab.id);
}

async function group(tabId) {
  try {
    const { windowId } = await chrome.tabs.get(tabId);
    const [there] = await chrome.tabGroups.query({ windowId, title: 'OAIY' });
    const groupId = await chrome.tabs.group({ tabIds: [tabId], ...(there ? { groupId: there.id } : { createProperties: { windowId } }) });
    if (!there) await chrome.tabGroups.update(groupId, { title: 'OAIY', color: 'purple' });
  } catch {
    // (a tab that cannot be grouped is used all the same)
  }
}

/** Let go of a tab; closed too where the Agent opened it and is done with it. */
async function release(tabId, close) {
  const tab = tabs.get(tabId);
  if (!tab) return;
  tabs.delete(tabId);
  await chrome.debugger.detach({ tabId }).catch(() => undefined);
  if (close && tab.mine) await chrome.tabs.remove(tabId).catch(() => undefined);
  await show();
}

const of = (session) => [...tabs].filter(([, t]) => t.session === session).map(([id]) => id);
const mineOnly = (tab) => {
  const id = Number(tab);
  if (!Number.isInteger(id) || !tabs.has(id)) throw new Error('that tab is not the Agent\'s');
  return id;
};

const own = {
  'Oaiy.open': ({ session }) => open(String(session)),
  /** The tab the person handed over, if one waits, and the page they saw as they did (`given`). */
  'Oaiy.adopt': async ({ session }) => {
    const was = handed;
    handed = null;
    if (was) void show();
    if (!was || tabs.has(was.id) || Date.now() - was.at > HANDED_FOR) return null;
    await attach(was.id, String(session), false);
    return { ...(await take(was.id)), given: was.url };
  },
  /** A search with the search engine this browser is set to. */
  'Oaiy.search': async ({ tab, text }) => {
    await chrome.search.query({ tabId: mineOnly(tab), text: String(text).slice(0, 2000) });
    return {};
  },
  'Oaiy.close': async ({ tab }) => {
    await release(mineOnly(tab), true);
    return {};
  },
  'Oaiy.end': async ({ session, close }) => {
    for (const id of of(String(session))) await release(id, close === true);
    return {};
  },
  'Oaiy.where': ({ tab }) => take(mineOnly(tab)),
};

async function asked(message) {
  const { id, sessionId, method, params } = message;
  try {
    if (sessionId === undefined) {
      if (!Object.hasOwn(own, method)) throw new Error(`no ${method} here`);
      return send({ id, result: (await own[method](params ?? {})) ?? null });
    }
    const tabId = mineOnly(sessionId);
    if (!MAY.has(method)) throw new Error(`${method} is not for the Agent`);
    if (method.startsWith('Input.')) tabs.get(tabId).acted = Date.now();
    return send({ id, result: (await chrome.debugger.sendCommand({ tabId }, method, params ?? {})) ?? {} });
  } catch (e) {
    return send({ id, error: { message: String(e?.message ?? e).slice(0, 500) } });
  }
}

chrome.debugger.onEvent.addListener((source, method, params) => {
  if (source.tabId !== undefined && tabs.has(source.tabId) && TOLD.has(method)) tell(method, params, source.tabId);
});
chrome.debugger.onDetach.addListener((source, reason) => {
  const tab = tabs.get(source.tabId);
  if (!tab) return;
  tabs.delete(source.tabId);
  // ("Cancel" on the bar the browser shows while the Agent is at work)
  tell(reason === 'canceled_by_user' ? 'Oaiy.stopped' : 'Oaiy.closed', { tab: String(source.tabId), session: tab.session });
  void show();
});
chrome.tabs.onRemoved.addListener((tabId) => {
  if (handed?.id !== tabId) return;
  handed = null;
  void show();
});
chrome.windows.onRemoved.addListener((id) => {
  if (windowId === id) windowId = null;
});
// A tab that a page of the Agent's opened is the Agent's too, in the same conversation. From a tab that was handed over
// only what opens as the Agent presses something there is used, and it is never closed: the person may open some too.
chrome.tabs.onCreated.addListener((tab) => {
  const from = tabs.get(tab.openerTabId);
  if (!from || tabs.has(tab.id) || tab.openerTabId === tab.id) return;
  if (!from.mine && Date.now() - from.acted > 3000) return;
  if (of(from.session).length >= 8) return void (from.mine && chrome.tabs.remove(tab.id).catch(() => undefined));
  // (one that cannot be looked at first is not used)
  void opened(tab, from).catch(() => release(tab.id, true));
});
/**
 * A tab a page opened. Where it goes is not known yet as it is made: from the moment it is attached each page it asks for
 * waits for OAIY's word, and one asked for before that is dropped here, for OAIY to look at and send it to itself.
 */
async function opened({ id }, { session, mine }) {
  await attach(id, session, mine);
  await chrome.debugger.sendCommand({ tabId: id }, 'Fetch.enable', { patterns: ['Request', 'Response'].map((requestStage) => ({ urlPattern: '*', resourceType: 'Document', requestStage })) });
  const { pendingUrl, url } = await chrome.tabs.get(id);
  const to = [pendingUrl, url].find((u) => /^https?:/.test(u ?? '')) ?? '';
  if (to) await chrome.tabs.update(id, { url: 'about:blank' });
  tell('Oaiy.opened', { tab: String(id), session, mine, url: to });
}

// ---- the line

async function settings() {
  return { secret: '', paused: false, ...(await chrome.storage.local.get(['secret', 'paused'])) };
}

let connecting = null;
/** `anew`: the code or the pause changed, so what was begun before that does not count. */
function line(anew = false) {
  if (anew && connecting) return connecting.then(() => line(), () => line());
  connecting ??= dial().finally(() => {
    connecting = null;
  });
  return connecting;
}

async function dial() {
  const { secret, paused } = await settings();
  if (!secret || paused) return set(secret ? 'paused' : 'off');
  if (socket?.readyState === WebSocket.OPEN) return undefined;
  let wrong = '';
  for (const port of PORTS) {
    try {
      const got = await connect(port, secret, { version: chrome.runtime.getManifest().version, browser: browserName() });
      const mine = (socket = got.socket);
      mine.onmessage = (event) => void asked(JSON.parse(event.data));
      mine.onclose = () => socket === mine && void lost();
      // (disconnected, paused or given another code while this was on its way: it is not kept)
      const now = await settings();
      if (now.secret !== secret || now.paused) {
        hangUp();
        return set(now.secret ? 'paused' : 'off');
      }
      // (OAIY came with a newer one of these in the folder this was loaded from)
      if (got.said.extension && newer(got.said.extension, chrome.runtime.getManifest().version)) await refresh(got.said.extension);
      return set('on');
    } catch (e) {
      if (e.wrong) wrong = e.message;
    }
  }
  return set('waiting', wrong);
}

const newer = (a, b) => {
  const [x, y] = [a, b].map((v) => v.split('.').map(Number));
  for (let i = 0; i < 3; i++) if ((x[i] || 0) !== (y[i] || 0)) return (x[i] || 0) > (y[i] || 0);
  return false;
};
/** Loaded again from its folder, once for each version: a folder that still has the old one is left at that. */
async function refresh(version) {
  const { tried } = await chrome.storage.local.get('tried');
  if (tried === version) return;
  await chrome.storage.local.set({ tried: version });
  chrome.runtime.reload();
}

function browserName() {
  const brands = navigator.userAgentData?.brands?.map((b) => b.brand) ?? [];
  return brands.find((b) => !/not|chromium/i.test(b)) ?? 'Chrome';
}

function hangUp() {
  const was = socket;
  socket = null;
  was?.close();
}

/** OAIY went: nothing here is held any longer. The pages stay open, as they are. */
async function lost() {
  socket = null;
  for (const id of [...tabs.keys()]) await release(id, false);
  await set('waiting');
}

async function set(next, reason = '') {
  state = next;
  why = reason;
  await show();
}

async function show() {
  const working = tabs.size > 0;
  const waits = state === 'on' && handed && Date.now() - handed.at <= HANDED_FOR;
  await chrome.action.setBadgeBackgroundColor({ color: state !== 'on' ? '#64748b' : waits ? '#d97706' : working ? '#7c3aed' : '#16a34a' });
  await chrome.action.setBadgeText({ text: state !== 'on' ? '' : waits ? 'tab' : working ? String(tabs.size) : 'on' });
  await chrome.action.setTitle({ title: waits ? 'OAIY: a tab waits for the Agent. Ask it there to look at the tab you handed it' : 'OAIY' });
  // (in the page's menu only while there is an Agent to hand it to)
  await chrome.contextMenus.update('hand', { visible: state === 'on' }).catch(() => undefined);
  chrome.runtime.sendMessage({ changed: true }).catch(() => undefined);
}

// (a word now and then keeps both the line and this worker awake)
setInterval(() => tell('Oaiy.here', {}), 20_000);
chrome.alarms.create('line', { periodInMinutes: 0.5 });
chrome.alarms.onAlarm.addListener(() => void line());
chrome.runtime.onStartup.addListener(() => void line());
chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({ id: 'hand', title: 'Hand this tab to OAIY\'s Agent', contexts: ['page', 'selection', 'link', 'image'], documentUrlPatterns: ['http://*/*', 'https://*/*'], visible: false }, () => void (chrome.runtime.lastError, show()));
  void line();
});
void line();

// ---- the person: the page's menu, and the toolbar's window (popup.js), the only other that may ask

const USABLE = /^(https?:|about:blank)/;
/** Hand a tab over, as the page it shows now. */
async function hand(tab) {
  handed = { id: tab.id, url: tab.url, at: Date.now() };
  await show();
  setTimeout(() => void show(), HANDED_FOR + 1000);
}
chrome.contextMenus.onClicked.addListener((_, tab) => {
  if (state === 'on' && tab && USABLE.test(tab.url || '') && !tabs.has(tab.id)) void hand(tab);
});
/** What the window shows: how things stand, and the tab in front (or the one just handed over). */
const shown = async (of) => {
  const { secret, paused } = await settings();
  const tab = of ?? (await chrome.tabs.query({ active: true, lastFocusedWindow: true }))[0];
  return { state, why, set: !!secret, paused, working: tabs.size, tab: tab && { id: tab.id, title: tab.title || tab.url || '', can: USABLE.test(tab.url || ''), its: tabs.has(tab.id), handed: handed?.id === tab.id } };
};
const popup = {
  state: () => shown(),
  code: async ({ code }) => {
    const secret = secretOf(code);
    if (!secret) return { error: 'That is not a code from OAIY. It begins with "oaiy-" and is 48 characters long.' };
    await chrome.storage.local.set({ secret, paused: false });
    hangUp();
    await line(true);
    return popup.state();
  },
  // (the one the window showed as it was pressed, whatever is in front by now)
  hand: async ({ tab: id }) => {
    const tab = await chrome.tabs.get(id).catch(() => null);
    if (!tab || !USABLE.test(tab.url || '') || tabs.has(tab.id)) return { error: 'The Agent cannot use this page.' };
    if (handed?.id === tab.id) {
      handed = null;
      await show();
    } else await hand(tab);
    return shown(tab);
  },
  stop: async () => {
    const sessions = new Set([...tabs.values()].map((t) => t.session));
    for (const id of [...tabs.keys()]) {
      const { session } = tabs.get(id) ?? {};
      await release(id, false);
      tell('Oaiy.stopped', { tab: String(id), session });
    }
    handed = null;
    return { ...(await popup.state()), stopped: sessions.size };
  },
  pause: async ({ on }) => {
    await chrome.storage.local.set({ paused: on === true });
    if (on === true) {
      await popup.stop();
      hangUp();
      await set('paused');
    } else await line(true);
    return popup.state();
  },
  forget: async () => {
    await popup.stop();
    await chrome.storage.local.remove(['secret', 'paused', 'tried']);
    hangUp();
    await set('off');
    return popup.state();
  },
  again: async () => {
    await line();
    return popup.state();
  },
};
chrome.runtime.onMessage.addListener((message, sender, answer) => {
  if (sender.id !== chrome.runtime.id || !sender.url?.startsWith(chrome.runtime.getURL('popup.html')) || !Object.hasOwn(popup, message?.ask)) return false;
  popup[message.ask](message).then(answer, (e) => answer({ error: String(e?.message ?? e) }));
  return true;
});
