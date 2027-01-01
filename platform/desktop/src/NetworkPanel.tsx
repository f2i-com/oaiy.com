import { useCallback, useEffect, useRef, useState, type FormEvent } from 'react';
import { AudioLines, Bot, Check, Copy, Unlock, Laptop, Link2, Loader2, Pin, PinOff, Server, TriangleAlert, Unplug, Workflow, X, type LucideIcon } from 'lucide-react';
import { useVisiblePoll } from './useVisiblePoll';
import { ask } from './ask';
import {
  ApiError,
  isNotFound,
  network,
  type NetworkDefault,
  type NetworkDevice,
  type NetworkJob,
  type NetworkMachine,
  type NetworkFound,
  type NetworkModel,
  type NetworkNode,
  type NetworkPairing,
  type NetworkRequest,
  type NetworkRole,
  type NetworkStatus,
} from './api';
import { hostOS } from './platform';
import LoadError from './LoadError';

/** How many answers in a row a pairing may miss (two seconds apart) before this screen gives it up. */
const PAIRING_MISSES = 5;

/**
 * What each pairing under way was asked for, both ways or one, by its id, kept for this session: the page may be left
 * while a pairing waits (it is shown again on return), and what was asked comes back with it, for its tick and for
 * saying, once it is paired, that it came about one way only.
 */
const ASKED_KEY = 'oaiy.network.bothWaysAsked';
/** A pairing's outcome that came after the page was left: said when the page opens again, once. */
const OUTCOME_KEY = 'oaiy.network.pairingOutcome';

type PairingOutcome = { text: string; paired: boolean; oneWay?: boolean };

function readAsked(): Record<string, boolean> {
  try {
    const got: unknown = JSON.parse(sessionStorage.getItem(ASKED_KEY) ?? '{}');
    return got && typeof got === 'object' && !Array.isArray(got) ? (got as Record<string, boolean>) : {};
  } catch {
    return {};
  }
}
/** Whether pairing `id` was asked for both ways (`undefined`: not known here). */
function askedFor(id: string | undefined): boolean | undefined {
  const asked = id ? readAsked()[id] : undefined;
  return typeof asked === 'boolean' ? asked : undefined;
}
function rememberAsked(id: string, bothWays: boolean) {
  try {
    // (the last few only: a pairing lasts minutes, and an old one's answer is never asked again)
    const kept = Object.entries({ ...readAsked(), [id]: bothWays }).slice(-10);
    sessionStorage.setItem(ASKED_KEY, JSON.stringify(Object.fromEntries(kept)));
  } catch {
    /* storage can be unavailable: a page left meanwhile ticks both ways again, as it did */
  }
}
function storedOutcome(): PairingOutcome | null {
  try {
    const got = JSON.parse(sessionStorage.getItem(OUTCOME_KEY) ?? 'null') as PairingOutcome | null;
    return got && typeof got.text === 'string' ? got : null;
  } catch {
    return null;
  }
}
function storeOutcome(outcome: PairingOutcome | null) {
  try {
    if (outcome) sessionStorage.setItem(OUTCOME_KEY, JSON.stringify(outcome));
    else sessionStorage.removeItem(OUTCOME_KEY);
  } catch {
    /* storage can be unavailable: the outcome is not said again */
  }
}

/**
 * Setup → Networking: OAIY Network (docs/NETWORK.md). This computer's place on the network (off, a primary that uses
 * other computers' models, or a worker that lends its own), pairing (the same six-digit code on both screens, approved
 * on both), and the paired computers with their GPUs and models.
 *
 * Off by default: a computer that never switches it on sees only the switch.
 */
export default function NetworkPanel({ onNavigate }: { onNavigate?: (view: 'flow-workers' | 'services' | 'engine-workers') => void } = {}) {
  const [status, setStatus] = useState<NetworkStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [nodes, setNodes] = useState<NetworkNode[]>([]);
  const [requests, setRequests] = useState<NetworkRequest[]>([]);
  const [found, setFound] = useState<NetworkFound[]>([]);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  // The "paired by itself" notices the person has seen, remembered on this computer.
  const [seenByItself, setSeenByItself] = useState<string[]>(() => {
    try {
      return JSON.parse(localStorage.getItem('oaiy.network.byItselfSeen') ?? '[]') as string[];
    } catch {
      return [];
    }
  });
  const dismissByItself = (key: string) =>
    setSeenByItself((all) => {
      const next = [...all, key].slice(-20);
      try {
        localStorage.setItem('oaiy.network.byItselfSeen', JSON.stringify(next));
      } catch {
        /* storage can be unavailable: shown again next time */
      }
      return next;
    });

  // (each read numbered: one answered after a newer one began, or after a change was saved, is not shown)
  const reads = useRef(0);
  const [notLooking, setNotLooking] = useState(false);
  const refresh = useCallback(async () => {
    const seq = ++reads.current;
    try {
      const s = await network.status();
      if (seq !== reads.current) return;
      setStatus(s);
      setError(null);
      if (!s.uses && !s.lends) {
        setNodes([]);
        setRequests([]);
        setFound([]);
        return;
      }
      const [n, r, f] = await Promise.all([
        network.nodes(),
        s.lends ? network.requests() : Promise.resolve({ requests: [] }),
        // (on a server, looking takes the password given in the last ten minutes: then only when the person asks)
        s.uses ? network.discover().catch((e: unknown) => { if (e instanceof ApiError && e.status === 403) return null; throw e; }) : { found: [] },
      ]);
      if (seq !== reads.current) return;
      setNotLooking(f === null);
      setNodes(n.nodes);
      setRequests(r.requests);
      setFound(f?.found ?? []);
    } catch (e) {
      if (seq !== reads.current) return;
      setError(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useVisiblePoll(() => void refresh(), 3000);

  const change = async (next: Parameters<typeof network.setSettings>[0]) => {
    setBusy(true);
    setActionError(null);
    // (a read under way began before the change: what it answers is the settings before, not shown)
    reads.current++;
    try {
      setStatus(await network.setSettings(next));
      await refresh();
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  // (not read yet: what went wrong, with a way to ask again, rather than a page with nothing on it)
  if (!status) {
    return (
      <div className="panel is-form">
        {error ? (
          <>
            <LoadError error={error} what="OAIY Network’s status" onRetry={refresh} />
            <div className="empty-state">This computer’s place on OAIY Network, and the computers paired with it, show here once it can be read.</div>
          </>
        ) : (
          <div className="empty-state is-loading">Loading…</div>
        )}
      </div>
    );
  }

  return (
    <div className="panel is-form" data-testid="network-panel">
      {error && <LoadError error={error} what="OAIY Network’s status" onRetry={refresh} />}
      {actionError && <div className="banner banner-err" role="alert">{actionError}</div>}
      <ThisComputer status={status} busy={busy} onChange={change} />
      {status.listenError && (
        <div className="banner banner-err" role="alert">
          This computer cannot lend itself right now: {status.listenError}
        </div>
      )}
      {(status.storeProblems ?? []).map((problem) => (
        <div className="banner banner-err" role="alert" key={problem}>{problem}</div>
      ))}
      {(status.pairedByItself ?? [])
        .filter((p) => !seenByItself.includes(`${p.name}:${p.at}`))
        .map((p: { name: string; at: number; code?: string }) => (
          <div className="banner banner-pending banner-dismissable network-by-itself" key={`${p.name}:${p.at}`} role="status">
            <span>
              <Bot size={13} aria-hidden /> <strong>{p.name}</strong> paired with this computer by itself {pairedWhen(p.at)}
              {p.code ? (
                <>
                  , showing code <strong>{p.code}</strong>: {p.name} asks its person whether this computer shows the same code. Unpair it below if
                  you do not know it, or if the codes differ.
                </>
              ) : (
                <>. Unpair it below if you do not know it.</>
              )}
            </span>
            <button className="banner-dismiss" aria-label={`Dismiss: ${p.name} is known`} title="Dismiss" onClick={() => dismissByItself(`${p.name}:${p.at}`)}>
              <X size={13} aria-hidden />
            </button>
          </div>
        ))}
      <AgentMaySetUp status={status} busy={busy} onChange={change} />
      {status.lends && (
        <WorkerRequests
          requests={requests}
          onDecide={async (id, approve) => {
            setActionError(null);
            try {
              await (approve ? network.approve(id) : network.deny(id));
              await refresh();
            } catch (e) {
              setActionError(e instanceof Error ? e.message : String(e));
            }
          }}
        />
      )}
      {status.uses && notLooking && (
        <p>
          <button type="button" className="btn btn-secondary" onClick={() => void network.discover(true).then(refresh, (e: unknown) => setActionError(e instanceof Error ? e.message : String(e)))}>
            Look for computers on this network
          </button>
        </p>
      )}
      {status.uses && <FindWorkers found={found} discovery={status.discovery && !notLooking} inProgress={status.pairings} lends={status.lends} onPaired={refresh} />}
      {(status.uses || status.lends) && (
        <PairedComputers
          nodes={nodes}
          uses={status.uses}
          lends={status.lends}
          defaults={status.defaults}
          services={status.services}
          onNavigate={onNavigate}
          onChanged={refresh}
          onUnpair={async (n) => {
            if (!(await ask(`Unpair ${n.name}? Neither can use the other until you pair them again.`))) return;
            setActionError(null);
            try {
              await network.unpair(n.nodeId);
              await refresh();
            } catch (e) {
              setActionError(e instanceof Error ? e.message : String(e));
            }
          }}
        />
      )}
    </div>
  );
}

/** What this computer does on the network: either, or both. */
const WAYS: { key: 'uses' | 'lends'; label: string; icon: LucideIcon; hint: string }[] = [
  {
    key: 'uses',
    label: 'Use other computers',
    icon: Laptop,
    hint: 'Run models, shared flows and OAIY Voice on paired computers.',
  },
  {
    key: 'lends',
    label: 'Lend this computer',
    icon: Server,
    hint: 'Let paired computers use your GPUs, models, shared flows and OAIY Voice.',
  },
];

/** What this computer does now, in a word or two. */
export function doesNow(status: Pick<NetworkStatus, 'enabled' | 'uses' | 'lends'>): string {
  if (!status.enabled || (!status.uses && !status.lends)) return 'Off';
  return status.uses && status.lends ? 'Uses and lends' : status.uses ? 'Uses others' : 'Lends';
}

/** A value to copy (an address to type on another computer), with its button. */
function Copyable({ value }: { value: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // (no clipboard in a webview without focus: the address stays there to read)
    }
  };
  return (
    <span className="network-copyable">
      <code>{value}</code>
      <button type="button" className="network-copy" onClick={() => void copy()} aria-label={`Copy ${value}`} title={copied ? 'Copied' : 'Copy'}>
        {copied ? <Check size={12} /> : <Copy size={12} />}
      </button>
    </span>
  );
}

function ThisComputer({ status, busy, onChange }: { status: NetworkStatus; busy: boolean; onChange: (c: Parameters<typeof network.setSettings>[0]) => void }) {
  const [name, setName] = useState(status.settings.name);
  const [port, setPort] = useState(String(status.settings.port));
  // (switched off: using other computers, as most do first)
  const [uses, setUses] = useState(status.enabled ? status.uses : true);
  const [lends, setLends] = useState(status.enabled ? status.lends : false);
  useEffect(() => {
    setName(status.settings.name);
    setPort(String(status.settings.port));
    if (status.enabled) {
      setUses(status.uses);
      setLends(status.lends);
    }
  }, [status.settings.name, status.settings.port, status.enabled, status.uses, status.lends]);

  const portNumber = Number(port);
  const portOk = !lends || (Number.isInteger(portNumber) && portNumber >= 1024 && portNumber <= 65535);
  const some = uses || lends;
  const changed = !status.enabled || uses !== status.uses || lends !== status.lends || name.trim() !== status.settings.name || (lends && portNumber !== status.settings.port);

  const save = (e: FormEvent) => {
    e.preventDefault();
    if (!portOk || !some) return;
    onChange({ enabled: true, uses, lends, name: name.trim(), ...(lends ? { port: portNumber } : {}) });
  };
  const chosen = { uses, lends };
  const toggle = (key: 'uses' | 'lends') => (key === 'uses' ? setUses(!uses) : setLends(!lends));

  return (
    <section className="model-section">
      <div className="section-title-row">
        <h3 className="section-title">
          This computer <span className={`badge ${status.enabled ? 'badge-ok' : 'badge-neutral'}`}>{doesNow(status)}</span>
        </h3>
      </div>
      {/* What OAIY Network is, while it is off (the two choices under it say the rest once it is on). */}
      {!status.enabled && (
        <p className="form-hint">
          Connect computers on your local network to share GPUs, models, flows and OAIY Voice. Each computer can lend resources and use others at the same time.
        </p>
      )}
      {!status.enabled && (
        <ol className="network-steps" data-testid="network-steps">
          <li>
            <Server size={16} aria-hidden />
            <span>
              <strong>On the computer sharing resources</strong>, turn on <em>Lend this computer</em>.
            </span>
          </li>
          <li>
            <Laptop size={16} aria-hidden />
            <span>
              <strong>On this computer</strong>, turn on <em>Use other computers</em>. Choose the other computer or enter its address.
            </span>
          </li>
          <li>
            <Link2 size={16} aria-hidden />
            <span>
              <strong>Compare the codes</strong> on both screens. Approve the pairing only if they match.
            </span>
          </li>
        </ol>
      )}
      <form className="dl-form" onSubmit={save}>
        <div className="network-roles" role="group" aria-label="What this computer does on the network">
          {WAYS.map((w) => {
            const Icon = w.icon;
            const on = chosen[w.key];
            return (
              <button
                key={w.key}
                type="button"
                role="checkbox"
                aria-checked={on}
                className={`network-role${on ? ' is-chosen' : ''}`}
                disabled={busy}
                onClick={() => toggle(w.key)}
              >
                <span className="network-role-icon">
                  <Icon size={17} aria-hidden />
                </span>
                <span className="network-role-text">
                  <strong>{w.label}</strong>
                  <small>{w.hint}</small>
                </span>
                <span className="network-role-check" aria-hidden>
                  {on && <Check size={13} />}
                </span>
              </button>
            );
          })}
        </div>
        <div className="form-row-pair">
          <label className="form-row">
            <span>Name other computers see</span>
            <input value={name} placeholder={status.name} onChange={(e) => setName(e.target.value)} disabled={busy} maxLength={80} />
          </label>
          {lends && (
            <label className="form-row network-port">
              <span>Port</span>
              <input
                value={port}
                onChange={(e) => setPort(e.target.value.replace(/[^0-9]/g, '').slice(0, 5))}
                disabled={busy}
                inputMode="numeric"
                aria-invalid={!portOk}
              />
            </label>
          )}
        </div>
        {!portOk && <span className="form-hint network-invalid">A port from 1024 to 65535.</span>}
        {!some && <span className="form-hint network-invalid">Choose one, or both.</span>}
        <div className="form-actions">
          <button className="btn btn-primary" type="submit" disabled={busy || !portOk || !changed || !some}>
            {status.enabled ? 'Save' : 'Switch on'}
          </button>
          {status.enabled && (
            <button className="btn btn-secondary" type="button" disabled={busy} onClick={() => onChange({ enabled: false })}>
              Switch off
            </button>
          )}
        </div>
      </form>
      {status.enabled && (
        <div className="datadir-note network-identity" data-testid="network-identity">
          <div>
            Shown to other computers as <strong>{status.name}</strong>
            {status.fingerprint && (
              <>
                {' '}
                · certificate <code className="path-code path-code-small">{status.fingerprint}</code>
              </>
            )}
          </div>
          {status.lends &&
            (status.listening ? (
              <div className="network-addresses">
                <span>{status.discovery ? 'Other computers on this network find it, or add it at' : 'Another computer adds it at'}</span>
                {status.addresses.map((a) => (
                  <Copyable key={a} value={a} />
                ))}
              </div>
            ) : (
              <div className="network-invalid">Not listening: switch it on again, or choose another port.</div>
            ))}
          {status.lends && status.listening && (
            <div className="network-reach" data-testid="network-reach">
              The computer that uses this one must reach it at one of these addresses, on port {status.settings.port}.
              {hostOS() === 'windows' && ' On Windows, the network must be set as Private, or the firewall must allow OAIY on Public networks.'}
            </div>
          )}
          {status.lends && (
            <div>
              It lends the computers paired with it its models and GPUs, the flows it shares (<em>Let apps run it</em> in Flows) and OAIY Voice, when set up here.
            </div>
          )}
          {status.lends && (
            <label className="network-share-models">
              <input type="checkbox" checked={status.shareModels !== false} disabled={busy} onChange={(e) => onChange({ shareModels: e.target.checked })} />
              <span>
                Share its model files: a computer using this one that gets a model this one has fetches its files from here, over your network, rather
                than downloading them again.
              </span>
            </label>
          )}
          {!status.discovery && <div>Finding computers on the network (mDNS) is off here: add them by their address.</div>}
        </div>
      )}
    </section>
  );
}

/**
 * Whether the person lets the Agent set up OAIY Network here: its tools then switch Network on, pair and unpair, and
 * choose which other computers' models, flows and OAIY Voice this one uses; and a computer with it on pairs by itself
 * with one that asks so while its window is open, comparing no code itself (the one that asked still compares it before
 * it pairs). Saved as it is ticked.
 */
function AgentMaySetUp({ status, busy, onChange }: { status: NetworkStatus; busy: boolean; onChange: (c: Parameters<typeof network.setSettings>[0]) => void }) {
  const on = status.agent === true;
  return (
    <section className={`model-section network-agent${on ? ' is-on' : ''}`} data-testid="network-agent">
      <label className="network-agent-row">
        <input type="checkbox" checked={on} disabled={busy} onChange={(e) => onChange({ agent: e.target.checked })} />
        <span className="network-agent-text">
          <strong>
            <Bot size={15} aria-hidden /> Let the Agent pair and set up this computer
          </strong>
          <small>
            When you ask, the Agent can turn on networking, pair computers and choose which models, flows and OAIY Voice to use.
            Check any pairing code it shows you.
            {status.lends
              ? ' You or the Agent can open pairing for a few minutes. During that time, only the other computer checks the code. Use this option only on a trusted network.'
              : ' Automatic pairing requires “Lend this computer”.'}
          </small>
        </span>
      </label>
      {on && status.lends && <PairingWindow status={status} busy={busy} onChange={onChange} />}
    </section>
  );
}

/** Pairing by itself, open for a few minutes at a time: a computer that asks meanwhile, its Agent setting it up too,
 * is paired with no codes compared, and the window closes after the first. */
function PairingWindow({ status, busy, onChange }: { status: NetworkStatus; busy: boolean; onChange: (c: Parameters<typeof network.setSettings>[0]) => void }) {
  const until = status.pairingOpenUntilMs ?? 0;
  const open = until > Date.now();
  return (
    <div className={`network-window${open ? ' is-open' : ''}`} data-testid="network-window">
      {open ? (
        <>
          <span>
            <Unlock size={13} aria-hidden /> Pairing by itself is open until{' '}
            <strong>{new Date(until).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</strong>: the first computer to ask is paired.
          </span>
          <button className="btn-tiny" disabled={busy} onClick={() => onChange({ openPairingMinutes: 0 })}>
            Close
          </button>
        </>
      ) : (
        <>
          <span>Closed: computers asking to pair wait for you to compare codes.</span>
          <button className="btn-tiny" disabled={busy} onClick={() => onChange({ openPairingMinutes: 5 })}>
            <Unlock size={12} aria-hidden /> Allow pairing by itself for 5 minutes
          </button>
        </>
      )}
    </div>
  );
}

/** Whether a pairing error says the other computer was not reached (rather than that it expired, declined or
 * differs in version). */
function unreachable(error: string): boolean {
  return /not reach|unreachable|refused|timed? ?out|did not answer|no route|connect|resolve|network is/i.test(error) && !/expired|declin|denied|version/i.test(error);
}

/** The six digits both screens show, large enough to compare at a glance. */
export function PairingCode({ code }: { code: string }) {
  return (
    <div className="network-code" aria-label={`Pairing code ${code}`}>
      {code}
    </div>
  );
}

/**
 * A request whose address asked again and again, each time with a new code (a computer in the way trying for a code
 * that matches the other screen's): said beside its code. Nothing for a request asked once.
 */
export function PairingTries({ request }: { request: NetworkRequest & { tries?: number } }) {
  if ((request.tries ?? 0) <= 1) return null;
  return (
    <div className="card-warn" data-testid="network-request-tries">
      <TriangleAlert size={13} aria-hidden /> Asked {request.tries} times from {request.address} in the last few minutes, each time with a new code. If
      you did not start it again yourself, deny it.
    </div>
  );
}

function WorkerRequests({ requests, onDecide }: { requests: NetworkRequest[]; onDecide: (id: string, approve: boolean) => Promise<void> }) {
  const [deciding, setDeciding] = useState<string | null>(null);
  const decide = async (id: string, approve: boolean) => {
    setDeciding(id);
    try {
      await onDecide(id, approve);
    } finally {
      setDeciding(null);
    }
  };
  return (
    <section className="model-section">
      <div className="section-title-row">
        <h3 className="section-title">
          Asking to use this computer <span className="section-count">({requests.length})</span>
        </h3>
      </div>
      {requests.length === 0 ? (
        <p className="form-hint">When another computer asks to use this one, it shows here. Approve it only if its code matches the one on that computer’s screen.</p>
      ) : (
        <div className="network-list">
          {requests.map((r) => (
            <div className="pairing-card pairing-pending network-pairing" key={r.id} data-testid="network-request" role="alert">
              <div className="pairing-head">
                <Link2 size={16} aria-hidden />
                <strong>{r.name} asks to use this computer</strong>
                <span className="pairing-origin">{r.address}</span>
              </div>
              <PairingCode code={r.code} />
              <div className="form-hint">
                Approve only if {r.name}’s screen shows this same code. Certificate {r.fingerprint} · expires in {Math.max(1, Math.ceil(r.secondsLeft / 60))} min.
              </div>
              <PairingTries request={r} />
              <div className="pairing-actions">
                <button className="btn btn-primary" disabled={deciding !== null} onClick={() => void decide(r.id, true)}>
                  <Check size={14} aria-hidden /> Approve
                </button>
                <button className="btn btn-ghost" disabled={deciding !== null} onClick={() => void decide(r.id, false)}>
                  <X size={14} aria-hidden /> Deny
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

function FindWorkers({
  found,
  discovery,
  inProgress,
  lends,
  onPaired,
}: {
  found: NetworkFound[];
  discovery: boolean;
  /** The pairings this computer is in the middle of: one started before the page was left is shown again. */
  inProgress?: NetworkPairing[];
  /** This computer lends itself too: the computer it pairs with may use it as well, as its person chooses. */
  lends: boolean;
  onPaired: () => void;
}) {
  const [address, setAddress] = useState('');
  /** Paired both ways at once: the other computer may use this one too (a pairing shown again keeps what was asked). */
  const [bothWays, setBothWays] = useState(() => askedFor(inProgress?.[0]?.pairingId) ?? true);
  const [pairing, setPairing] = useState<NetworkPairing | null>(() => inProgress?.[0] ?? null);
  /** The worker approved: this side's person says whether it showed the same code. */
  const [approvedThere, setApprovedThere] = useState(() => inProgress?.[0]?.status === 'approved_there');
  // (an outcome that came while the page was left is said now, and then no more)
  const [outcome, setOutcomeNow] = useState<PairingOutcome | null>(storedOutcome);
  const [error, setError] = useState<string | null>(null);
  const [starting, setStarting] = useState(false);
  const [answering, setAnswering] = useState(false);
  const timer = useRef<number | undefined>(undefined);
  const mounted = useRef(false);
  useEffect(() => {
    mounted.current = true;
    storeOutcome(null);
    return () => {
      mounted.current = false;
    };
  }, []);
  /** Say how a pairing ended: here, or, where the page was left before the answer came, when it is opened again. */
  const setOutcome = (next: PairingOutcome | null) => {
    if (mounted.current) setOutcomeNow(next);
    else storeOutcome(next);
  };
  /** What a pairing that went through says: paired; or paired one way only, and why, where both ways was asked for. */
  const paired = (pairingId: string, name: string, r: { bothWays?: boolean; bothWaysError?: string | null }): PairingOutcome =>
    askedFor(pairingId) === true && r.bothWays === false
      ? {
          text: `Paired with ${name}, one way only: this computer uses ${name}, but ${name} cannot use this one${r.bothWaysError ? `: ${r.bothWaysError.replace(/\.$/, '')}` : ''}. To let it, pair again from ${name}’s Networking page.`,
          paired: true,
          oneWay: true,
        }
      : { text: `Paired with ${name}.`, paired: true };

  // While a pairing waits for the worker's approval, ask every two seconds.
  useEffect(() => {
    if (!pairing || approvedThere || answering) return;
    let stopped = false;
    // (a blip on the way, the worker's Wi-Fi or a slow answer, is asked again: the request still stands on the worker,
    // and the code shown here is what its person compares. A few in a row end it; a request the worker no longer has
    // ends it at once.)
    let misses = 0;
    const tick = async () => {
      try {
        const r = await network.confirmPairing(pairing.pairingId);
        if (stopped) return;
        misses = 0;
        if (r.status === 'pending') {
          timer.current = window.setTimeout(tick, 2000);
          return;
        }
        if (r.status === 'approved_there') {
          setApprovedThere(true);
          return;
        }
        setPairing(null);
        setOutcome(
          r.status === 'approved'
            ? paired(pairing.pairingId, r.node?.name ?? pairing.worker.name, r)
            : r.status === 'denied'
              ? { text: `${pairing.worker.name} declined the pairing.`, paired: false }
              : { text: 'The pairing request expired: start again.', paired: false },
        );
        onPaired();
      } catch (e) {
        if (stopped) return;
        misses += 1;
        if (misses < PAIRING_MISSES && !isNotFound(e)) {
          timer.current = window.setTimeout(tick, 2000);
          return;
        }
        setError(e instanceof Error ? e.message : String(e));
        setPairing(null);
      }
    };
    timer.current = window.setTimeout(tick, 1500);
    return () => {
      stopped = true;
      window.clearTimeout(timer.current);
    };
  }, [pairing, approvedThere, answering, onPaired]);

  /**
   * This side's answer once the worker approved: the codes matched (paired), or they did not (nothing is). A `false`
   * before then withdraws the request, so the worker no longer shows it.
   */
  const answer = async (accept: boolean) => {
    if (!pairing || answering) return;
    const current = pairing;
    const waiting = !approvedThere;
    setAnswering(true);
    setError(null);
    rememberAsked(current.pairingId, accept && lends && bothWays);
    try {
      const r = await network.confirmPairing(current.pairingId, accept, accept && lends && bothWays);
      setPairing(null);
      setApprovedThere(false);
      if (r.status === 'approved') setAddress('');
      setOutcome(
        r.status === 'approved'
          ? paired(current.pairingId, r.node?.name ?? current.worker.name, r)
          : waiting
            ? null
            : { text: 'Not paired: the codes did not match.', paired: false },
      );
      onPaired();
    } catch (e) {
      if (waiting) {
        // (stopping a request that has already expired needs no word)
        setPairing(null);
        setApprovedThere(false);
      } else {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      setAnswering(false);
    }
  };

  const start = async (target: { address?: string; nodeId?: string }) => {
    setStarting(true);
    setError(null);
    setOutcome(null);
    setApprovedThere(false);
    try {
      // (both ways where this computer lends itself and the person leaves it ticked: asked again once the other approves)
      const started = await network.startPairing({ ...target, bothWays: lends && bothWays });
      rememberAsked(started.pairingId, lends && bothWays);
      // (approved there at once, its window to pair by itself open: still paired here only once this person says it
      // shows the same code, which it does with the computers it paired by itself)
      setApprovedThere(started.status === 'approved_there');
      setPairing(started);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setStarting(false);
    }
  };

  const unpaired = found.filter((f) => !f.paired);
  return (
    <section className="model-section">
      <div className="section-title-row">
        <h3 className="section-title">
          Add a computer to use {discovery && <span className="section-count">({unpaired.length} found)</span>}
        </h3>
      </div>
      {error && (
        <div className="banner banner-err" role="alert">
          <div>{error}</div>
          {/* (what to check where the other computer was not reached: not for a pairing that expired or was declined) */}
          {unreachable(error) && <ul className="network-checklist">
            <li>On the other computer, Setup → Networking has Lend this computer switched on, and shows the address to type here.</li>
            <li>Both computers are on the same network (not a guest Wi-Fi that keeps devices apart).</li>
            <li>
              The other computer’s firewall lets OAIY in: a Mac asks the first time; on Windows the network must be set as Private, or the firewall
              must allow OAIY on Public networks.
            </li>
            {hostOS() === 'macos' && (
              <li>This Mac lets OAIY reach the local network: System Settings → Privacy &amp; Security → Local Network, with OAIY switched on.</li>
            )}
          </ul>}
        </div>
      )}
      {outcome && (
        <div className={`banner ${outcome.paired && !outcome.oneWay ? 'banner-ok' : 'banner-pending'}`} role="status">
          {outcome.text}
        </div>
      )}
      {pairing && (
        <div className="pairing-card pairing-pending network-pairing" data-testid="network-pairing">
          <div className="pairing-head">
            <Server size={16} aria-hidden />
            <strong>{pairing.worker.name}</strong>
            <span className="pairing-origin">{pairing.worker.address}</span>
          </div>
          <ol className="network-progress" aria-label="Pairing">
            <li className="is-done">Code shown</li>
            <li className={approvedThere ? 'is-done' : 'is-now'}>Approved on {pairing.worker.name}</li>
            <li className={approvedThere ? 'is-now' : ''}>Codes matched here</li>
          </ol>
          <PairingCode code={pairing.code} />
          <div className="network-pairing-step">
            {approvedThere ? (
              <span>
                <strong>{pairing.worker.name} approved.</strong> Did its screen show this same code? Pair only if it did.
              </span>
            ) : (
              <>
                <Loader2 size={14} className="spin" aria-hidden />
                <span>On {pairing.worker.name}, open Setup → Networking and approve the request if it shows this same code.</span>
              </>
            )}
          </div>
          {approvedThere && lends && (
            <label className="network-both-ways">
              <input type="checkbox" checked={bothWays} disabled={answering} onChange={(e) => setBothWays(e.target.checked)} />
              <span>
                Also let {pairing.worker.name} use this computer <small>(one pairing, both ways)</small>
              </span>
            </label>
          )}
          <div className="pairing-actions">
            {approvedThere ? (
              <>
                <button className="btn btn-primary" disabled={answering} onClick={() => void answer(true)}>
                  <Check size={14} aria-hidden /> Yes, pair
                </button>
                <button className="btn btn-ghost" disabled={answering} onClick={() => void answer(false)}>
                  <X size={14} aria-hidden /> No
                </button>
              </>
            ) : (
              <button className="btn btn-ghost" disabled={answering} onClick={() => void answer(false)}>
                Stop waiting
              </button>
            )}
          </div>
        </div>
      )}
      {discovery &&
        (unpaired.length === 0 ? (
          <p className="form-hint network-looking">
            <Loader2 size={13} className="spin" aria-hidden /> Looking for OAIY computers on this network… One shows here once Lend this computer is on there.
          </p>
        ) : (
          <div className="network-list">
            {unpaired.map((f) => (
              <div className="network-found" key={f.nodeId} data-testid="network-found">
                <Server size={16} aria-hidden />
                <span className="network-found-name">
                  <strong>{f.name || 'An OAIY computer'}</strong>
                  {f.hardware && <span className="network-found-hardware">{f.hardware}</span>}
                  {f.addresses[0] && <span className="pairing-origin">{f.addresses[0]}</span>}
                  {!f.compatible && <span className="card-warn">A different version of OAIY Network: update both computers to pair them.</span>}
                </span>
                <button className="btn-tiny btn-primary" disabled={starting || !!pairing || !f.compatible} onClick={() => void start({ nodeId: f.nodeId })}>
                  Pair
                </button>
              </div>
            ))}
          </div>
        ))}
      <form
        className="network-add"
        onSubmit={(e) => {
          e.preventDefault();
          if (address.trim()) void start({ address: address.trim() });
        }}
      >
        <label className="form-row">
          <span>{discovery ? 'Or add one by its address' : 'Add one by its address'}</span>
          <input className="is-mono" value={address} onChange={(e) => setAddress(e.target.value)} placeholder="192.168.1.20:17975" disabled={starting || !!pairing} aria-label="The other computer’s address" />
        </label>
        <button className="btn btn-primary" type="submit" disabled={starting || !!pairing || !address.trim()}>
          {starting ? <Loader2 size={14} className="spin" aria-hidden /> : <Link2 size={14} aria-hidden />} Pair
        </button>
      </form>
      {lends && !pairing && (
        <label className="network-both-ways">
          <input type="checkbox" checked={bothWays} onChange={(e) => setBothWays(e.target.checked)} />
          <span>
            Also let the computer you pair with use this one <small>(one pairing, both ways)</small>
          </span>
        </label>
      )}
      <span className="form-hint">The address the other computer shows on its own Networking page, for networks where computers can’t find each other.</span>
    </section>
  );
}

/** A worker's own GPU (`this computer`, where its language model runs) is the one that shares its memory. */
export function deviceName(n: NetworkNode, device: string | null): string | null {
  if (!device) return null;
  // (a GPU by its id; else one its engine's own words name, "on WebGPU on Apple M5 Pro (Metal, …)"; else its own GPU)
  const named = n.devices.find((d) => d.id === device) ?? n.devices.find((d) => device.includes(d.name));
  if (named) return named.name;
  if (device === 'this computer' || device.length > 24) return n.devices.find((d) => d.unified)?.name ?? `${n.name}’s own GPU`;
  return device;
}

/** What can be pinned on a worker: its picture models, and its language model once it is the one chosen there (one
 * pinned can be unpinned, loaded or not). */
const pinnable = (m: NetworkModel) => m.kind === 'image' || (m.kind === 'llm' && (m.state !== 'not loaded' || m.pinned));

export const KIND: Record<string, string> = { llm: 'Text', image: 'Picture', video: 'Video', speech: 'Speech', music: 'Music', sound: 'Sound', model3d: '3D', vision: 'Vision', embedding: 'Embedding' };
export const STATE: Record<string, { label: string; tone: 'ok' | 'busy' | 'idle' | 'off' }> = {
  ready: { label: 'Ready', tone: 'ok' },
  kept: { label: 'Loaded', tone: 'ok' },
  in_use: { label: 'Working', tone: 'busy' },
  starting: { label: 'Starting', tone: 'busy' },
  loading: { label: 'Loading', tone: 'busy' },
  lent: { label: 'Lent to pictures', tone: 'idle' },
  'not loaded': { label: 'Not loaded', tone: 'off' },
};
const PIN_STATE: Record<string, string> = { warming: 'Pinned · loading', ready: 'Pinned', failed: 'Pinned · could not load', waiting: 'Pinned · waiting to load' };

/** Why a default on a paired computer is not in effect now, in a sentence; null where it is (or the desktop does not say). */
export function notInEffect(d: NetworkDefault | undefined, name: string): string | null {
  if (!d || d.inEffect !== false) return null;
  const who = d.nodeName || name || 'the paired computer';
  const why =
    d.waiting === 'not_heard'
      ? `${who} has not been heard from since this computer started`
      : d.waiting === 'engines_down'
        ? `${who}’s engines are not running`
        : d.waiting === 'model_gone'
          ? `${who} no longer has this model`
          : `${who} cannot run it now`;
  return `Not in effect: ${why}; this computer’s own model runs meanwhile.`;
}

/**
 * A default on a paired computer that is still in effect while that computer's engines are not answering: nothing of
 * this computer's runs in its place, so what uses it fails until they answer again. In a sentence; null otherwise.
 */
export function defaultDown(d: NetworkDefault | undefined, name: string): string | null {
  if (!d || d.inEffect === false || d.waiting !== 'engines_down') return null;
  const who = d.nodeName || name || 'the paired computer';
  // (a language model's are chats; a picture model's and the rest, whatever asks for one)
  const chats = /^engine:llm:/.test(d.id);
  return `${who}’s engines aren’t answering: ${chats ? 'chats that use it fail' : 'what uses it fails'} until they do.`;
}

/**
 * A model's mark as its kind's default here: "Default"; "Default, not in effect" with why; or "Default, not answering"
 * where it is still the default and its computer's engines are down (Engines → Other computers).
 */
export function DefaultChip({ d, name, size = 12 }: { d: NetworkDefault | undefined; name: string; size?: number }) {
  const waiting = notInEffect(d, name);
  const down = defaultDown(d, name);
  return waiting ? (
    <span className="engine-default-chip is-waiting" title={waiting}>
      <TriangleAlert size={size} aria-hidden /> Default, not in effect
    </span>
  ) : down ? (
    <span className="engine-default-chip is-waiting" title={down}>
      <TriangleAlert size={size} aria-hidden /> Default, not answering
    </span>
  ) : (
    <span className="engine-default-chip" title="This computer's default of its kind (Engines → Other computers)">
      <Check size={size} aria-hidden /> Default
    </span>
  );
}

/** A worker's models: the pinned and loaded ones, then the rest it can load, folded away. Each can be pinned there. */
function NodeModels({ node, onChanged, defaults }: { node: NetworkNode; onChanged: () => void; defaults: NetworkStatus['defaults'] }) {
  /** This computer's default of its kind (Engines → Other computers); a worker's language model, whichever it runs. */
  const isDefault = (m: NetworkModel) => {
    const d = defaults?.[m.kind];
    return !!d && (m.kind === 'llm' ? d.nodeId === node.nodeId : d.id === m.id);
  };
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const loaded = node.models.filter((m) => m.state !== 'not loaded' || m.pinned || isDefault(m));
  const rest = node.models.filter((m) => m.state === 'not loaded' && !m.pinned && !isDefault(m));
  const toggle = async (m: NetworkModel) => {
    setBusy(m.id);
    setError(null);
    try {
      await (m.pinned ? network.unpin(node.nodeId, m.model) : network.pin(node.nodeId, m.id));
      onChanged();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };
  const row = (m: NetworkModel) => {
    const state = STATE[m.state] ?? { label: m.state, tone: 'idle' as const };
    const where = deviceName(node, m.device);
    const pinState = m.pinState ?? 'ready';
    return (
      <div key={m.id} className="network-model">
        <span className="network-kind">{KIND[m.kind] ?? m.kind}</span>
        <span className="network-model-name">
          <code>{m.model}</code>
          {node.online && (m.state !== 'not loaded' || m.pinned) && <span className={`network-state network-state-${state.tone}`}>{state.label}</span>}
          {where && <span className="network-where">on {where}</span>}
          {isDefault(m) && <DefaultChip d={defaults?.[m.kind]} name={node.name} size={11} />}
          {m.pinned && (
            <span className={`network-pinned${pinState === 'failed' ? ' is-failed' : ''}`}>
              <Pin size={11} aria-hidden /> {PIN_STATE[pinState] ?? 'Pinned'}
            </span>
          )}
          {m.pinError && <span className="network-pin-error">{m.pinError}</span>}
        </span>
        {node.online && pinnable(m) && (
          <button
            className={`btn-tiny network-pin${m.pinned ? ' is-pinned' : ''}`}
            disabled={busy !== null}
            title={m.pinned ? 'Let it go as any other model again' : `Keep it loaded on ${node.name}, and load it again when ${node.name} restarts`}
            onClick={() => void toggle(m)}
          >
            {busy === m.id ? <Loader2 size={12} className="spin" aria-hidden /> : m.pinned ? <PinOff size={12} aria-hidden /> : <Pin size={12} aria-hidden />}
            {m.pinned ? 'Unpin' : 'Pin'}
          </button>
        )}
      </div>
    );
  };
  return (
    <div className="network-models">
      <div className="settings-label">Models</div>
      {error && (
        <div className="card-warn" role="alert">
          <TriangleAlert size={13} aria-hidden /> {error}
        </div>
      )}
      {loaded.length > 0 ? (
        loaded.map(row)
      ) : (
        <div className="form-hint">{node.online ? 'No model is loaded on it now.' : 'Which models are loaded on it is not known while it is offline.'}</div>
      )}
      {rest.length > 0 && (
        <details className="network-more">
          <summary>{rest.length} more it can load</summary>
          {rest.map(row)}
        </details>
      )}
    </div>
  );
}

const gb = (mb: number) => `${(mb / 1024).toFixed(1)}`;

/** A GPU of a worker: its memory in use as a meter (VRAM on a card of its own, else the computer's memory it shares),
 * how busy and how warm it is (not while the worker does not answer). */
export function Device({ d, live, temperature }: { d: NetworkDevice; live: boolean; temperature?: number | null }) {
  const total = typeof d.memory_total_mb === 'number' && d.memory_total_mb > 0 ? d.memory_total_mb : null;
  const used = typeof d.memory_used_mb === 'number' ? d.memory_used_mb : null;
  const share = total && used !== null ? Math.min(100, Math.max(0, (used / total) * 100)) : null;
  return (
    <div className="network-device">
      <div className="network-device-head">
        <span className="network-device-name">{d.name}</span>
        {live && (typeof d.load === 'number' || typeof temperature === 'number') && (
          <span className="network-device-load">
            {[typeof d.load === 'number' ? `${Math.round(d.load)}% busy` : null, typeof temperature === 'number' ? `${Math.round(temperature)}°C` : null].filter(Boolean).join(' · ')}
          </span>
        )}
      </div>
      <div className="network-meter" aria-hidden>
        <div className={`network-meter-fill${share !== null && share > 85 ? ' is-full' : ''}`} style={{ width: `${share ?? 0}%` }} />
      </div>
      <div className="network-device-figure">
        {!total
          ? 'memory unknown'
          : used !== null
            ? `${gb(used)} of ${gb(total)} GB ${d.unified ? 'shared memory' : 'VRAM'} in use`
            : `${gb(total)} GB ${d.unified ? 'shared memory' : 'VRAM'}, ${live ? 'in use not known' : 'in use not known while it is offline'}`}
      </div>
    </div>
  );
}

/** A worker's processor and memory, as tiles beside its GPUs. */
export function MachineTiles({ m, live }: { m: NetworkMachine; live: boolean }) {
  const cpu = m.cpu;
  const ram = m.ram;
  const total = typeof ram?.total_mb === 'number' && ram.total_mb > 0 ? ram.total_mb : null;
  const used = total !== null && typeof ram?.available_mb === 'number' ? Math.max(0, total - ram.available_mb) : null;
  return (
    <>
      {cpu && (
        <div className="network-device network-device-cpu">
          <div className="network-device-head">
            <span className="network-device-name">Processor</span>
            {live && typeof cpu.busy === 'number' && <span className="network-device-load">{cpu.busy}% busy</span>}
          </div>
          <div className="network-meter" aria-hidden>
            <div className="network-meter-fill" style={{ width: `${live && typeof cpu.busy === 'number' ? cpu.busy : 0}%` }} />
          </div>
          <div className="network-device-figure">{[cpu.name, cpu.cores ? `${cpu.cores} cores` : null].filter(Boolean).join(' · ')}</div>
        </div>
      )}
      {total !== null && (
        <div className="network-device network-device-ram">
          <div className="network-device-head">
            <span className="network-device-name">Memory (RAM)</span>
          </div>
          <div className="network-meter" aria-hidden>
            <div className={`network-meter-fill${used !== null && used / total > 0.85 ? ' is-full' : ''}`} style={{ width: `${used !== null ? Math.min(100, (used / total) * 100) : 0}%` }} />
          </div>
          <div className="network-device-figure">{used !== null ? `${gb(used)} of ${gb(total)} GB in use` : `${gb(total)} GB`}</div>
        </div>
      )}
    </>
  );
}

const JOB_KIND: Record<string, string> = { image: 'a picture', video: 'a video', speech: 'speech', music: 'music', sound: 'a sound', model3d: 'a 3D model', picture: 'a picture edit', flow: 'a flow run' };

/** A worker's queue: what it is making now and what waits, in the order it runs them. */
export function Queue({ jobs }: { jobs: NetworkJob[] }) {
  if (jobs.length === 0) return <div className="network-queue-empty">Nothing running or waiting.</div>;
  const waiting = jobs.filter((j) => j.status === 'waiting').length;
  return (
    <div className="network-queue" data-testid="network-queue">
      <div className="settings-label">
        Queue <span className="section-count">({jobs.length - waiting} running, {waiting} waiting)</span>
      </div>
      {jobs.slice(0, 8).map((j, i) => (
        <div className={`network-job${j.status === 'running' ? ' is-running' : ''}`} key={`${j.kind}:${j.runId ?? j.model ?? ''}:${i}`}>
          {j.status === 'running' ? <Loader2 size={12} className="spin" aria-hidden /> : <span className="network-job-dot" aria-hidden />}
          <span className="network-job-what">
            {j.status === 'running' ? 'Making' : 'Waiting:'} {JOB_KIND[j.kind] ?? j.kind}
            {j.model ? <code>{j.model}</code> : j.flow ? <code>{j.flow}</code> : null}
            {j.mine && <span className="network-way">this computer’s</span>}
          </span>
          {j.status === 'running' && typeof j.progress === 'number' && j.progress > 0 && <span className="network-job-progress">{Math.round(j.progress)}%</span>}
        </div>
      ))}
      {jobs.length > 8 && <div className="form-hint">and {jobs.length - 8} more</div>}
    </div>
  );
}

/** When a computer paired by itself: its time today, with its day before today (the notice stays until dismissed). */
function pairedWhen(at: number): string {
  const d = new Date(at);
  const time = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  return d.toDateString() === new Date().toDateString() ? `at ${time}` : `on ${d.toLocaleDateString([], { day: 'numeric', month: 'short' })} at ${time}`;
}

/** How long ago, in a person's words ("3 min ago", "2 h ago", then the date). */
export function ago(ms: number): string {
  const minutes = Math.round((Date.now() - ms) / 60000);
  if (minutes < 1) return 'just now';
  if (minutes < 60) return `${minutes} min ago`;
  if (minutes < 24 * 60) return `${Math.round(minutes / 60)} h ago`;
  return new Date(ms).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' });
}

const OS: Record<string, string> = { macos: 'macOS', windows: 'Windows', linux: 'Linux' };
const ARCH: Record<string, string> = { aarch64: 'arm64', x86_64: 'x64' };

/** What a worker is doing now: the job it runs and the ones waiting. */
function queueText(q: NetworkNode['queue']): string | null {
  if (!q) return null;
  const running = q.running && typeof q.running === 'object' ? q.running : null;
  // ("a text job", "an embedding job", "a 3D job")
  const word = running?.kind ? (KIND[running.kind] === '3D' ? '3D' : (KIND[running.kind] ?? running.kind).toLowerCase()) : null;
  const what = running ? `Working on ${word ? `${/^[aeiou]/i.test(word) ? 'an' : 'a'} ${word} job` : 'a job'}${running.model ? ` (${running.model})` : ''}` : null;
  const waiting = q.queued > 0 ? `${q.queued} waiting` : null;
  return [what, waiting].filter(Boolean).join(' · ') || null;
}

function PairedComputers({
  nodes,
  uses,
  lends,
  defaults,
  services,
  onNavigate,
  onUnpair,
  onChanged,
}: {
  nodes: NetworkNode[];
  /** This computer uses other computers now (else its pairings to use others wait). */
  uses: boolean;
  /** This computer lends itself now (else the computers paired to use it wait). */
  lends: boolean;
  defaults: NetworkStatus['defaults'];
  services: NetworkStatus['services'];
  onNavigate?: (view: 'flow-workers' | 'services' | 'engine-workers') => void;
  onUnpair: (n: NetworkNode) => void;
  onChanged: () => void;
}) {
  return (
    <section className="model-section">
      <div className="section-title-row">
        <h3 className="section-title">
          Paired computers <span className="section-count">({nodes.length})</span>
        </h3>
      </div>
      {nodes.length === 0 ? (
        <p className="form-hint">{uses ? 'No computer is paired yet: add one above.' : 'No computer uses this one yet.'}</p>
      ) : (
        <div className="network-list">
          {nodes.map((n) => {
            // (paired one way or both: this computer uses it, and it uses this computer; one this computer is paired
            // to use waits while Use other computers is off here)
            const paired = n.uses ?? n.role === 'worker';
            const usesThis = n.usesThis ?? n.role === 'primary';
            const worker = paired && uses;
            const Icon = paired ? Server : Laptop;
            const busyNow = worker && n.online ? queueText(n.queue) : null;
            // (a worker that does not answer: what it last said, dimmed, its load and models' states left out)
            const stale = worker && !n.online;
            const about = [
              n.address,
              n.node?.os ? `${OS[n.node.os] ?? n.node.os}${n.node.arch ? ` ${ARCH[n.node.arch] ?? n.node.arch}` : ''}` : null,
              n.node?.appVersion ? `OAIY ${n.node.appVersion}` : null,
              `certificate ${n.fingerprint}`,
              n.pairedAtMs ? `paired ${new Date(n.pairedAtMs).toLocaleDateString()}` : null,
            ].filter(Boolean);
            return (
              <div className={`service-card network-node${worker ? (n.online ? ' service-card-running' : ' service-card-errored') : ''}`} key={n.nodeId} data-testid="network-node">
                <div className="card-head">
                  <Icon size={16} aria-hidden />
                  <span className="card-title">{n.name}</span>
                  {worker && <span className={`badge ${n.online ? 'badge-ok' : 'badge-err'}`}>{n.online ? 'Online' : 'Offline'}</span>}
                  {paired && <span className="network-way">{uses ? 'This computer uses it' : 'This computer can use it (Use other computers is off)'}</span>}
                  {usesThis && <span className="network-way">{lends ? 'Uses this computer' : 'Can use this computer (Lend this computer is off)'}</span>}
                  {n.pairedByItself && (
                    <span className="network-way network-way-auto" title="It asked to pair by itself while this computer's window to pair by itself was open, so no code was compared here. Unpair it if you do not know it.">
                      <Bot size={11} aria-hidden /> Paired by itself
                    </span>
                  )}
                  <button className="btn-tiny btn-danger network-unpair" onClick={() => onUnpair(n)}>
                    <Unplug size={12} aria-hidden /> Unpair
                  </button>
                </div>
                <div className="card-meta network-about">{about.join(' · ')}</div>
                {worker && !n.online && n.lastError && (
                  <div className="card-warn">
                    <TriangleAlert size={13} aria-hidden /> {n.lastError}
                  </div>
                )}
                {n.enginesError && (
                  <div className="card-warn">
                    <TriangleAlert size={13} aria-hidden /> Its engines: {n.enginesError}
                  </div>
                )}
                {/* (a default of this computer's on it, still in effect while its engines do not answer: said on its card
                    too, as its models may not be listed meanwhile) */}
                {Object.values(defaults ?? {})
                  .filter((d) => d.nodeId === n.nodeId && defaultDown(d, n.name))
                  .map((d) => (
                    <div className="card-warn" key={d.id} data-testid="network-default-down">
                      <TriangleAlert size={13} aria-hidden /> {d.model} is this computer’s default. {defaultDown(d, n.name)}
                    </div>
                  ))}
                <div className={stale ? 'network-stale' : undefined} hidden={!worker}>
                  {stale && n.lastSeenMs && <div className="network-stale-note">Last report {ago(n.lastSeenMs)}</div>}
                  {(n.devices.length > 0 || n.machine) && (
                    <div className="network-devices">
                      {n.machine && <MachineTiles m={n.machine} live={!stale} />}
                      {n.devices.map((d) => (
                        <Device key={d.id} d={d} live={!stale} temperature={n.machine?.gpus?.find((g) => g.name === d.name)?.temperature} />
                      ))}
                    </div>
                  )}
                  {!stale && (n.jobs ? <Queue jobs={n.jobs} /> : busyNow && <div className="network-busy">{busyNow}</div>)}
                  {n.models.length > 0 && <NodeModels node={n} onChanged={onChanged} defaults={defaults} />}
                </div>
                {worker && ((n.flows ?? []).length > 0 || (n.services ?? []).length > 0) && (
                  <div className="network-extras">
                    {(n.flows ?? []).length > 0 && (
                      <div className="network-extra">
                        <span className="settings-label">Flows it shares</span>
                        <span className="network-extra-what">{(n.flows ?? []).map((f) => f.name).join(', ')}</span>
                        {onNavigate && (
                          <button className="btn-tiny" onClick={() => onNavigate('flow-workers')}>
                            <Workflow size={12} aria-hidden /> Run them
                          </button>
                        )}
                      </div>
                    )}
                    {(n.services ?? []).length > 0 && (
                      <div className="network-extra">
                        <span className="settings-label">Services it lends</span>
                        <span className="network-extra-what">
                          {(n.services ?? []).map((x) => `${x.name}${services?.[x.id]?.nodeId === n.nodeId ? ' (in use here)' : x.installed ? '' : ' (not set up there)'}`).join(', ')}
                        </span>
                        {/* (each one in use here already: Services is where it is given back, not where it is used again) */}
                        {onNavigate && (
                          <button className="btn-tiny" onClick={() => onNavigate('services')}>
                            <AudioLines size={12} aria-hidden />{' '}
                            {(n.services ?? []).every((x) => services?.[x.id]?.nodeId === n.nodeId || !x.installed) ? 'Open Services' : 'Use here'}
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
      {uses && nodes.some((n) => n.uses ?? n.role === 'worker') && (
        <p className="form-hint">
          A paired computer’s models are listed in Flows’ model menus, named with the computer, and run there; Engines → Other computers makes one
          this computer’s default of its kind.
        </p>
      )}
    </section>
  );
}
