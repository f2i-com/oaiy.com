import { useCallback, useEffect, useId, useRef, useState, type FormEvent, type KeyboardEvent } from 'react';
import { Loader2, Plus, RotateCcw, Trash2, TriangleAlert } from 'lucide-react';
import { NOT_ANSWERING, bridge, plugins, statusOf, type FlowTrigger, type PluginRecord } from './api';
import { ask } from './ask';
import { eventWords } from './RunParts';
import { useToast } from './Toasts';
import { peek, put } from './useCached';
import { useVisiblePoll } from './useVisiblePoll';
import { capital } from './words';

/**
 * "What starts your flows", above the run history: each trigger in words ("When a call ends, run Call summary"), a
 * switch (not one made as a button: no event starts it, on or off), and Remove. The Agent makes them, and so can the person here: a flow that runs by itself is one they must be
 * able to see, stop and take away without asking anyone.
 *
 * One is added here with its event and its flow alone. Which events it starts for (its condition) and what the flow is
 * handed (its inputs) are the Agent's to set; what it set is shown, and kept when the switch is used.
 */

/** Slower than the runs above it are asked for: these change when somebody changes them. */
const POLL_MS = 10_000;
/** Past so many, the rest are a click away, so the runs under them stay in reach. */
const FEW = 5;

/** The events a flow's end raises on this desktop (`FLOW_EVENTS` in `control/tools.rs`). */
const FLOW_EVENTS = ['flow.succeeded', 'flow.failed', 'flow.timed_out', 'flow.cancelled'];

// Trigger IDs and event names come from outside the dashboard. Even "constructor" is a valid ID.
const own = <T,>(values: Record<string, T>, key: string): T | undefined =>
  Object.hasOwn(values, key) ? values[key] : undefined;

/** What happened, as `eventWords` says it of a run, and as it is said of every time it happens. */
const EACH_TIME: Record<string, string> = {
  'a call came in': 'a call comes in',
  'the phone rang': 'the phone rings',
  'a call started': 'a call starts',
  'a call was answered': 'a call is answered',
  'a call ended': 'a call ends',
  'a call was turned down': 'a call is turned down',
  'a text arrived': 'a text arrives',
  'a text was sent': 'a text is sent',
  'a text could not be sent': 'a text cannot be sent',
  'an appointment was asked for': 'an appointment is asked for',
  'a flow finished': 'a flow finishes',
  'a flow failed': 'a flow fails',
  'a flow ran out of time': 'a flow runs out of time',
  'a flow was cancelled': 'a flow is cancelled',
};

/** An event as "When …" says it. One with no words of its own is its name in words, quoted: “hardware error” happens. */
function whenWords(event: string): string {
  const said = eventWords(event);
  return own(EACH_TIME, said) ?? `“${said}” happens`;
}

/** A trigger as one sentence, the name of its flow in it. */
const sentence = (t: FlowTrigger, flow: string) => (t.mode === 'manual' ? `A button runs ${flow}` : `When ${whenWords(t.event)}, run ${flow}`);
/** The same inside a longer sentence. */
const inside = (t: FlowTrigger, flow: string) => sentence(t, flow).replace(/^./, (c) => c.toLowerCase());

/** A plugin that reports events, and whether it is switched off (it reports none until it is on). */
interface Source {
  id: string;
  name: string;
  events: string[];
  off: boolean;
}

const sourcesOf = (list: PluginRecord[]): Source[] =>
  list.map((p) => ({ id: p.id, name: p.manifest?.name ?? p.id, events: p.manifest?.events ?? [], off: p.userDisabled })).filter((s) => s.events.length > 0);

/** The id of one made here, as the Agent's tool makes them: from its flow and event, and one no other has. */
function newId(flowId: string, event: string, taken: ReadonlySet<string>): string {
  const base = `${flowId} ${event}`.toLowerCase().replace(/[^a-z0-9]+/g, '-').slice(0, 60).replace(/^-+|-+$/g, '') || 'trigger';
  if (!taken.has(base)) return base;
  for (let n = 2; ; n += 1) if (!taken.has(`${base}-${n}`)) return `${base}-${n}`;
}

const messageOf = (e: unknown) => (e instanceof Error ? e.message : String(e));
const without = <T,>(all: Record<string, T>, id: string): Record<string, T> => {
  const next = { ...all };
  delete next[id];
  return next;
};

interface Props {
  /** The stored flows' names by id, as the page has them; null while they are not known. */
  names: ReadonlyMap<string, string> | null;
  /** Those that are the editor's macros: a part of other flows, not one to start by itself. */
  macros: ReadonlySet<string>;
  /** Read the names again: whether they were read. */
  onReadNames: () => Promise<boolean>;
}

export default function FlowTriggers({ names, macros, onReadNames }: Props) {
  const [triggers, setTriggers] = useState<FlowTrigger[] | null>(() => peek('flowTriggers') ?? null);
  const [error, setError] = useState<string | null>(null);
  const [retrying, setRetrying] = useState(false);
  /** The plugins that report events; null while they are not known, which says nothing about any trigger. */
  const [sources, setSources] = useState<Source[] | null>(null);
  /** What is being asked about each: its switch (and to what), or its removal. */
  const [busy, setBusy] = useState<Record<string, { on: boolean } | 'remove'>>({});
  /** What could not be done to one, and for a switch, the way it was to go. */
  const [failed, setFailed] = useState<Record<string, { on?: boolean; said: string }>>({});
  const [all, setAll] = useState(false);
  const [adding, setAdding] = useState(false);
  /** The ids of flows found missing by names read after the trigger was: only then is a flow said to be gone. */
  const [gone, setGone] = useState<ReadonlySet<string>>(new Set());
  const addRef = useRef<HTMLButtonElement>(null);
  // What had the keyboard went away with what was done (the form, a row's Remove): it goes on from Add, once that shows.
  const toAdd = useRef(false);
  useEffect(() => {
    if (!toAdd.current || !addRef.current) return;
    toAdd.current = false;
    if (!document.activeElement || document.activeElement === document.body) addRef.current.focus();
  });
  const toast = useToast();
  // The latest request's number: a list asked for before a change, answered after it, would undo it on the page.
  const asked = useRef(0);
  const shown = useRef(triggers);

  const keep = (next: FlowTrigger[]) => {
    shown.current = next;
    setTriggers(next);
    put('flowTriggers', next);
  };
  /** One changed here: the rest of the list as it is, any list still on its way put aside. */
  const change = (edit: (was: FlowTrigger[]) => FlowTrigger[]) => {
    asked.current += 1;
    keep(edit(shown.current ?? []));
  };

  const refresh = useCallback(async () => {
    const mine = ++asked.current;
    try {
      const { bindings } = await bridge.triggers();
      if (mine !== asked.current) return;
      keep(bindings);
      setError(null);
    } catch (e) {
      if (mine === asked.current) setError(messageOf(e));
    }
  }, []);
  // (not while the window is hidden in the tray)
  useVisiblePoll(() => void refresh(), POLL_MS);

  const readSources = useCallback(async () => {
    try {
      setSources(sourcesOf((await plugins.list()).plugins));
      return true;
    } catch {
      return false;
    }
  }, []);
  useEffect(() => void readSources(), [readSources]);

  // A flow made since the names were read (the Agent's, a moment ago) is not one that was deleted: for an id not among
  // them they are read once more, and only what is missing then is said to be gone.
  const unknown = names === null ? '' : [...new Set((triggers ?? []).map((t) => t.flowId).filter((id) => !names.has(id)))].sort().join('\n');
  useEffect(() => {
    if (!unknown) return;
    let left = false;
    void onReadNames().then((read) => {
      if (read && !left) setGone(new Set(unknown.split('\n')));
    });
    return () => {
      left = true;
    };
  }, [unknown, onReadNames]);

  const nameOf = (flowId: string) => names?.get(flowId) ?? flowId;

  const flip = async (t: FlowTrigger, on: boolean) => {
    if (own(busy, t.id)) return;
    setBusy((was) => ({ ...was, [t.id]: { on } }));
    setFailed((was) => without(was, t.id));
    try {
      // Read again first: a save replaces the whole trigger, so what the Agent changed of it since this list was read
      // would be undone, and one removed since would be made again.
      const now = (await bridge.triggers()).bindings.find((b) => b.id === t.id);
      if (!now) {
        change((was) => was.filter((b) => b.id !== t.id));
        toast.push({ kind: 'info', title: 'It was removed already', body: `${sentence(t, nameOf(t.flowId))}.` });
        return;
      }
      const wanted = { ...now, enabled: on };
      const saved = (await bridge.saveTrigger(wanted)).bindings.find((b) => b.id === t.id) ?? wanted;
      change((was) => was.map((b) => (b.id === t.id ? saved : b)));
    } catch (e) {
      setFailed((was) => ({ ...was, [t.id]: { on, said: `It could not be switched ${on ? 'on' : 'off'}, so it is still ${on ? 'off' : 'on'}: ${messageOf(e)}` } }));
      // (as OAIY has it: a save whose answer was lost may have been made. The switch is put back without waiting for it.)
      void refresh();
    } finally {
      setBusy((was) => without(was, t.id));
    }
  };

  const remove = async (t: FlowTrigger) => {
    const flow = nameOf(t.flowId);
    if (!(await ask(`Remove “${sentence(t, flow)}”?\n\nThe flow stays, and can still be run. ${t.mode === 'manual' ? 'Its button goes.' : 'It no longer starts by itself for this.'}`))) return;
    setBusy((was) => ({ ...was, [t.id]: 'remove' }));
    setFailed((was) => without(was, t.id));
    try {
      await bridge.deleteTrigger(t.id).catch((e: unknown) => {
        // (removed meanwhile, by the Agent: as asked)
        if (statusOf(e) !== 404) throw e;
      });
      change((was) => was.filter((b) => b.id !== t.id));
      toAdd.current = true;
      toast.push({ kind: 'success', title: 'Removed', body: `${sentence(t, flow)}.` });
    } catch (e) {
      setFailed((was) => ({ ...was, [t.id]: { said: `It could not be removed: ${messageOf(e)}` } }));
      void refresh();
    } finally {
      setBusy((was) => without(was, t.id));
    }
  };

  const closeForm = () => {
    setAdding(false);
    toAdd.current = true;
  };

  /** Store a new one: null, or why it was not. */
  const add = async (event: string, flowId: string): Promise<string | null> => {
    const flow = nameOf(flowId);
    try {
      // (as they are now: an id in use would replace that trigger, and the same one twice runs the flow twice)
      const { bindings } = await bridge.triggers();
      const same = bindings.find((b) => b.event === event && b.flowId === flowId && b.mode !== 'manual');
      if (same) {
        change(() => bindings);
        return same.enabled ? `It is there already: ${inside(same, flow)}.` : `It is there already, switched off: ${inside(same, flow)}. Switch it on in the list.`;
      }
      const id = newId(flowId, event, new Set(bindings.map((b) => b.id)));
      const made: FlowTrigger = { id, event, flowId, mode: 'async', enabled: true, condition: null, inputMap: {} };
      const answer = await bridge.saveTrigger(made);
      change(() => answer.bindings);
      setAll(true);
      toast.push({ kind: 'success', title: 'Added', body: `${sentence(made, flow)}.` });
      closeForm();
      return null;
    } catch (e) {
      return `It could not be added: ${messageOf(e)}`;
    }
  };

  const retry = async () => {
    setRetrying(true);
    void readSources();
    await refresh();
    setRetrying(false);
  };

  // (that OAIY does not answer at all is said once, by the banner above)
  const why = error === null || error === NOT_ANSWERING ? '.' : `: ${error.replace(/[.\s]+$/, '')}.`;
  const folded = triggers !== null && !all && triggers.length > FEW + 1;
  const rows = folded ? triggers.slice(0, FEW) : (triggers ?? []);

  return (
    <section className="service-section flow-triggers" aria-labelledby="flow-triggers-title">
      <div className="section-title-row">
        <h3 id="flow-triggers-title" className="section-title">
          What starts your flows
          {triggers !== null && triggers.length > 0 && <span className="section-count">{triggers.length}</span>}
        </h3>
        {!adding && triggers !== null && (
          <button ref={addRef} type="button" className="btn-tiny" aria-label="Add something that starts a flow" onClick={() => setAdding(true)}>
            <Plus size={13} aria-hidden /> Add
          </button>
        )}
      </div>

      {adding && <AddTrigger names={names} macros={macros} sources={sources} onReadNames={onReadNames} onReadSources={readSources} onAdd={add} onClose={closeForm} />}

      {error !== null && (
        <div className="card-warn trigger-unread" role="alert">
          <TriangleAlert size={13} aria-hidden />
          <span>
            What starts your flows could not be read{why}
            {triggers !== null ? ' Showing what was read last.' : ''}
          </span>
          <button type="button" className="btn-tiny" disabled={retrying} onClick={() => void retry()}>
            {retrying ? <Loader2 size={12} className="spin" aria-hidden /> : <RotateCcw size={12} aria-hidden />} Try again
          </button>
        </div>
      )}

      {triggers === null ? (
        error === null && (
          <div className="empty-state empty-state-sm is-loading">
            <Loader2 size={16} className="spin" aria-hidden />
            <p>Loading what starts your flows…</p>
          </div>
        )
      ) : triggers.length === 0 ? (
        !adding && (
          <div className="empty-state empty-state-sm">
            <p>No flow starts by itself yet. Ask the Agent to start one when something happens, or add it here.</p>
          </div>
        )
      ) : (
        <ul className="run-list">
          {rows.map((t) => (
            <TriggerRow
              key={t.id}
              t={t}
              flow={nameOf(t.flowId)}
              flowGone={names !== null && !names.has(t.flowId) && gone.has(t.flowId)}
              sources={sources}
              busy={own(busy, t.id)}
              failed={own(failed, t.id)}
              onFlip={(on) => void flip(t, on)}
              onRemove={() => void remove(t)}
            />
          ))}
        </ul>
      )}
      {triggers !== null && triggers.length > FEW + 1 && (
        <button type="button" className="btn-tiny trigger-all" aria-expanded={!folded} onClick={() => setAll(folded)}>
          {folded ? `Show all ${triggers.length}` : 'Show fewer'}
        </button>
      )}
    </section>
  );
}

interface RowProps {
  t: FlowTrigger;
  flow: string;
  flowGone: boolean;
  sources: Source[] | null;
  busy?: { on: boolean } | 'remove';
  failed?: { on?: boolean; said: string };
  onFlip: (on: boolean) => void;
  onRemove: () => void;
}

function TriggerRow({ t, flow, flowGone, sources, busy, failed, onFlip, onRemove }: RowProps) {
  const notes = useId();
  const manual = t.mode === 'manual';
  const switching = busy !== undefined && busy !== 'remove' ? busy : null;
  // (shown as it is to be while it is saved; put back when it could not be. A button is neither on nor off.)
  const on = manual || (switching ? switching.on : t.enabled);
  const says = sentence(t, flow);
  const condition = t.condition?.trim();
  const source = sources?.find((s) => s.events.includes(t.event));
  // Why one that is on starts nothing all the same: it reads as one that works.
  let dead = '';
  // (the desktop goes on starting a deleted flow at each event, and keeps each as a failed run)
  if (flowGone) dead = on && !manual ? 'That flow was deleted, so this only adds a failed run each time. Switch it off or remove it.' : 'That flow was deleted, so this starts nothing.';
  else if (!manual && on && sources !== null && !FLOW_EVENTS.includes(t.event)) {
    if (!source) dead = 'No plugin here reports this now, so this starts nothing.';
    else if (source.off) dead = `${source.name} is switched off, so this starts nothing until it is on.`;
  }
  // (a save that failed for want of its answer may have been made: the list read since says so, and nothing failed)
  const trouble = failed && !(failed.on !== undefined && failed.on === t.enabled) ? failed.said : '';
  return (
    <li className={`run-row trigger-row${on ? '' : ' is-off'}`}>
      <div className="trigger-text">
        <p className="trigger-says" title={manual ? undefined : `${t.event}${source ? `, from ${source.name}` : ''}`}>
          {/* (the sentence, its flow's name strong) */}
          {says.slice(0, says.length - flow.length)}
          <strong>{flow}</strong>
        </p>
        <div id={notes} className="trigger-notes">
          {manual && <p className="form-hint">Made as a button: no event starts it.</p>}
          {condition && (
            <p className="form-hint">
              Only if <code>{condition}</code>
            </p>
          )}
          {dead && (
            <p className="card-warn">
              <TriangleAlert size={12} aria-hidden /> {dead}
            </p>
          )}
        </div>
        {trouble && (
          <p className="card-warn trigger-trouble" role="alert">
            <TriangleAlert size={12} aria-hidden /> {trouble}
          </p>
        )}
      </div>
      <div className="trigger-tools">
        {switching && <Loader2 size={13} className="spin" aria-hidden />}
        {/* (not disabled while it is saved: that would drop the keyboard from it. Pressed then, it does nothing.) */}
        {!manual && (
          <input
            type="checkbox"
            role="switch"
            className="switch"
            checked={on}
            disabled={busy === 'remove'}
            aria-label={says}
            aria-describedby={notes}
            aria-busy={switching !== null}
            onChange={(e) => onFlip(e.target.checked)}
          />
        )}
        <button type="button" className="btn-tiny btn-danger" disabled={busy !== undefined} aria-label={`Remove: ${inside(t, flow)}`} title="Remove" onClick={onRemove}>
          {busy === 'remove' ? <Loader2 size={13} className="spin" aria-hidden /> : <Trash2 size={13} aria-hidden />} <span>{busy === 'remove' ? 'Removing…' : 'Remove'}</span>
        </button>
      </div>
    </li>
  );
}

interface AddProps {
  names: ReadonlyMap<string, string> | null;
  macros: ReadonlySet<string>;
  sources: Source[] | null;
  onReadNames: () => Promise<boolean>;
  onReadSources: () => Promise<boolean>;
  onAdd: (event: string, flowId: string) => Promise<string | null>;
  onClose: () => void;
}

/** An event and a flow, and no more: the rest is the Agent's to set, and the form says so. */
function AddTrigger({ names, macros, sources, onReadNames, onReadSources, onAdd, onClose }: AddProps) {
  const [event, setEvent] = useState('');
  const [flowId, setFlowId] = useState('');
  const [saving, setSaving] = useState(false);
  const [refused, setRefused] = useState<string | null>(null);
  /** The flows and the plugins are being read as they are now; then whether each was. */
  const [read, setRead] = useState<{ flows: boolean; plugins: boolean } | null>(null);
  const eventRef = useRef<HTMLSelectElement>(null);

  const readAgain = useCallback(async () => {
    setRead(null);
    const [flows, reported] = await Promise.all([onReadNames(), onReadSources()]);
    setRead({ flows, plugins: reported });
  }, [onReadNames, onReadSources]);
  useEffect(() => {
    eventRef.current?.focus();
    void readAgain();
  }, [readAgain]);

  const flows = [...(names ?? [])].filter(([id]) => !macros.has(id)).sort((a, b) => a[1].localeCompare(b[1]));
  // (two flows of one name: told apart by their ids)
  const called = new Map<string, number>();
  for (const [, name] of flows) called.set(name, (called.get(name) ?? 0) + 1);
  const words = (e: string) => {
    const said = eventWords(e);
    return capital(own(EACH_TIME, said) ?? said);
  };
  // (what a person would start a flow on before the plugin's own workings, which have no words but their names)
  const ordered = (events: string[]) => {
    const plain = (e: string) => Object.hasOwn(EACH_TIME, eventWords(e));
    return [...events.filter(plain), ...events.filter((e) => !plain(e))];
  };

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!event || !flowId || saving) return;
    setSaving(true);
    setRefused(null);
    const said = await onAdd(event, flowId);
    // (added: the form is closed)
    if (said !== null) {
      setRefused(said);
      setSaving(false);
    }
  };
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key !== 'Escape' || saving) return;
    e.preventDefault();
    onClose();
  };

  const missed = read === null ? '' : !read.flows && names === null ? 'This computer’s flows could not be read.' : !read.plugins && sources === null ? 'What the plugins report could not be read, so only the ends of flows are listed.' : '';

  return (
    <form className="dl-form trigger-form" aria-label="Start a flow by itself" onSubmit={(e) => void submit(e)} onKeyDown={onKeyDown}>
      <div className="form-row-pair">
        <label className="form-row">
          <span>When</span>
          <select ref={eventRef} value={event} onChange={(e) => setEvent(e.target.value)}>
            <option value="">Choose what happens</option>
            {(sources ?? []).map((s) => (
              <optgroup key={s.id} label={s.off ? `${s.name} (switched off)` : s.name}>
                {ordered(s.events).map((e) => (
                  <option key={e} value={e}>
                    {words(e)}
                  </option>
                ))}
              </optgroup>
            ))}
            <optgroup label="Flows">
              {FLOW_EVENTS.map((e) => (
                <option key={e} value={e}>
                  {words(e)}
                </option>
              ))}
            </optgroup>
          </select>
        </label>
        <label className="form-row">
          <span>Run</span>
          <select value={flowId} onChange={(e) => setFlowId(e.target.value)}>
            <option value="">{names === null ? (read === null ? 'Loading flows…' : 'No flows read') : flows.length === 0 ? 'No flow here yet' : 'Choose a flow'}</option>
            {flows.map(([id, name]) => (
              <option key={id} value={id}>
                {(called.get(name) ?? 0) > 1 ? `${name} (${id})` : name}
              </option>
            ))}
          </select>
        </label>
      </div>
      {missed && (
        <div className="card-warn trigger-unread" role="alert">
          <TriangleAlert size={13} aria-hidden />
          <span>{missed}</span>
          <button type="button" className="btn-tiny" onClick={() => void readAgain()}>
            <RotateCcw size={12} aria-hidden /> Try again
          </button>
        </div>
      )}
      {names !== null && flows.length === 0 && read !== null && <p className="form-hint">There is no flow to start yet: make one in the Flows tab, or ask the Agent for one.</p>}
      <p className="form-hint">
        {event.startsWith('flow.') ? 'That is any flow on this computer. ' : ''}
        The flow runs by itself each time from then on. To start it only sometimes, or to hand it something from what
        happened (who rang, what a text says), ask the Agent: it can set those on this one once it is added.
      </p>
      {refused && (
        <p className="card-warn trigger-trouble" role="alert">
          <TriangleAlert size={13} aria-hidden /> {refused}
        </p>
      )}
      <div className="form-actions">
        <button type="submit" className="btn btn-primary" disabled={!event || !flowId || saving}>
          {saving ? <Loader2 size={14} className="spin" aria-hidden /> : <Plus size={14} aria-hidden />} {saving ? 'Adding…' : 'Add'}
        </button>
        <button type="button" className="btn btn-secondary" disabled={saving} onClick={onClose}>
          Cancel
        </button>
      </div>
    </form>
  );
}
