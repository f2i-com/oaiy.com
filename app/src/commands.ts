/**
 * Slash commands typed into the chat: `/internet` (`/net`) drives the network
 * gate, `/clear` removes the conversation's messages and starts again, `/help` lists them.
 */
import { pageHost } from '@oaiy/shared/capabilities/host';
import { parseMode, type NetGate } from './gate/netgate';

export const INTERNET_USAGE =
  'usage: /internet [status] | on | off | allowlist [host…] | allow <host…> | deny <host…> | forget <host…> | reset   (/net for short)';

export function internetStatus(gate: NetGate): string {
  const status = gate.status();
  const s = status.settings;
  const mode = {
    open: 'on (open: tools may reach any host not on the deny list)',
    allowlist: 'allowlist (tools may reach only the allowed hosts)',
    blocked: 'off (blocked: no tool traffic leaves)',
  }[s.mode];
  const lines = [
    `internet=${mode}`,
    `  allow: ${s.allow.length ? s.allow.join(', ') : '(none)'}`,
    `  deny:  ${s.deny.length ? s.deny.join(', ') : '(none)'}`,
    `  requests this session: ${status.allowed} allowed, ${status.blocked} blocked`,
  ];
  if (status.recentBlocked.length) {
    lines.push(`  recently blocked: ${status.recentBlocked.slice(-6).reverse().map((b) => `${b.host} (${b.via})`).join(', ')}`);
  }
  lines.push('  covers: fetch/curl/wget in the sandbox, web_search, web_fetch and the browser. Requests to your AI provider are not gated. Local-network hosts (localhost, 192.168.x.x, …) need an explicit allow.');
  return lines.join('\n');
}

/** What a host that is not one is told: it is named, with how a host is written, and nothing was changed. */
const notHosts = (given: string[]): string =>
  `Not a host name: ${given.join(', ')}. Nothing was changed. A host is written like example.com, *.example.com or 192.168.1.20.`;

/** Run `/internet …`; returns the text to show. */
export function internetCommand(gate: NetGate, args: string[]): string {
  const action = args[0]?.toLowerCase();
  // (hosts may be given with commas between them too: "allow a.com, b.com" is two)
  const hosts = args.slice(1).flatMap((a) => a.split(',')).map((a) => a.trim()).filter(Boolean);
  let note = '';
  if (!action || action === 'status' || action === '?') return `${internetStatus(gate)}\n${INTERNET_USAGE}`;
  switch (action) {
    case 'reset':
      gate.replace({ mode: 'open', allow: [], deny: [] });
      break;
    case 'allow': case 'add': case 'permit': {
      if (!hosts.length) return 'usage: /internet allow <host> [host…]';
      const tried = hosts.map((h) => ({ given: h, host: gate.allowHost(h) }));
      const added = tried.flatMap((t) => (t.host ? [t.host] : []));
      const bad = tried.filter((t) => !t.host).map((t) => t.given);
      // (nothing allowed, nothing changed: the gate is not opened for a mistyped host)
      if (!added.length) return notHosts(hosts);
      if (gate.mode === 'blocked') {
        gate.setMode('allowlist');
        note = ' (the gate was closed; it now lets through only the allowed hosts)';
      }
      note = `allowed ${added.join(', ')}${note}${bad.length ? ` (not host names, left out: ${bad.join(', ')})` : ''}`;
      break;
    }
    case 'deny': case 'ban': {
      if (!hosts.length) return 'usage: /internet deny <host> [host…]';
      const tried = hosts.map((h) => ({ given: h, host: gate.denyHost(h) }));
      const denied = tried.flatMap((t) => (t.host ? [t.host] : []));
      const bad = tried.filter((t) => !t.host).map((t) => t.given);
      if (!denied.length) return notHosts(hosts);
      note = `denied ${denied.join(', ')}${bad.length ? ` (not host names, left out: ${bad.join(', ')})` : ''}`;
      break;
    }
    case 'forget': case 'remove': case 'rm': {
      if (!hosts.length) return 'usage: /internet forget <host> [host…]';
      const forgot = hosts.filter((h) => gate.forgetHost(h));
      const unknown = hosts.filter((h) => !forgot.includes(h));
      note = forgot.length ? `forgot ${forgot.join(', ')}${unknown.length ? ` (not on either list: ${unknown.join(', ')})` : ''}` : `${unknown.join(', ')} ${unknown.length === 1 ? 'is' : 'are'} not on the allow or deny list: nothing was changed`;
      break;
    }
    default: {
      const mode = parseMode(action);
      if (!mode) return INTERNET_USAGE;
      gate.setMode(mode);
      // (the hosts given with it are allowed, and one that is not a host is said, not dropped without a word)
      const bad = mode === 'allowlist' ? hosts.filter((h) => !gate.allowHost(h)) : [];
      if (bad.length) note = `not host names, left out: ${bad.join(', ')}`;
    }
  }
  return note ? `${note}\n${internetStatus(gate)}` : internetStatus(gate);
}

/**
 * What /help says: the commands, and where everything runs. In OAIY's own window that is the window, on this
 * computer, not "this tab"; and the Agent's model is OAIY's, not necessarily an AI provider of the person's.
 */
export function helpText(inOaiy: boolean): string {
  // Each command on a line of its own with what it does under it, and the closing sentence left to wrap by itself:
  // in two columns, with line breaks written in, it came apart on a phone (a column of single words down the side).
  return `Commands:
  /internet … (/net)
      the network gate: on | off | allowlist | allow <host> | deny <host> | forget <host> | reset | status
  /softn …
      SoftN apps: new | import | export | check | preview | apps (/softn alone says what each does)
  /compact
      prune older tool outputs and summarize earlier turns to free context room
  /plan [on|off]
      toggle collaborative Plan Mode (inspect & design a plan for review before editing files)
  /undo [list]
      revert the files changed in the latest agent turn (or list recent turn checkpoints)
  /clear
      remove this conversation's messages and start again (the project's files stay)
  /help
      this list

${inOaiy
    ? `Everything runs in this window, on this computer: files are kept in it, code runs on the Zipp VM in a Web Worker, and nothing leaves except requests to the Agent's model and what the network gate lets through.`
    : `Everything runs in this tab: files live in the browser, code runs on the Zipp VM in a Web Worker, and nothing leaves except requests to your AI provider and what the network gate lets through.`}`;
}

/** /help, for the window this page is in. */
export const HELP = helpText(pageHost().kind === 'oaiy-window');

/** What a phone conversation's box takes: words for its agent, and /clear. */
export const PHONE_HELP = "Here, what you write goes to this conversation's agent (the receptionist on a call, or the agent of their texts). /clear removes this conversation's messages and starts it again, once its call has ended (it asks first).";
