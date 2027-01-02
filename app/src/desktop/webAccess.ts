/** The web as a desktop opens it, for the Agent's tools (agent/web.ts): its requests in the forms of its routes. */
import type { BrowserAnswer, FetchedPage, WebAccess } from '../agent/web';
import type { Desktop } from './bridge';

const page = (r: Record<string, unknown>): FetchedPage => ({
  url: String(r.url ?? ''),
  status: Number(r.status) || 0,
  contentType: String(r.contentType ?? ''),
  cut: r.cut === true,
  bytes: Uint8Array.from(atob(typeof r.body === 'string' ? r.body : ''), (c) => c.charCodeAt(0)),
});

/** The language sites are asked for, as the person's browser asks for it. */
const language = (): string => (typeof navigator === 'undefined' ? 'en' : [...new Set([...(navigator.languages ?? []), 'en'])].slice(0, 4).map((l, i) => (i ? `${l};q=${(1 - i / 10).toFixed(1)}` : l)).join(','));

/** `approve` asks the person, where one is at the conversation. */
export function webAccess(desktop: Desktop, approve?: WebAccess['approve']): WebAccess {
  return {
    fetch: async (url, gate, signal) => page(await desktop.webAsk('fetch', { url, gate, language: language() }, signal)),
    search: async (query, period, session, gate, signal) => {
      const r = await desktop.webAsk('search', { query, ...(period ? { period } : {}), session, attended: !!approve, gate, language: language() }, signal);
      if (r.engine === 'chrome') {
        const hits = (Array.isArray(r.hits) ? r.hits : []).map((h: Record<string, unknown>) => ({ title: String(h?.title ?? ''), url: String(h?.url ?? ''), text: String(h?.text ?? '') }));
        return { engine: 'chrome', host: String(r.host ?? ''), hits };
      }
      return { ...page(r), engine: String(r.engine ?? ''), ...(typeof r.note === 'string' ? { note: r.note } : {}) };
    },
    browser: async (ask, gate, signal) => (await desktop.webAsk('browser', { ...ask, gate }, signal)) as BrowserAnswer,
    ...(approve ? { approve } : {}),
  };
}
