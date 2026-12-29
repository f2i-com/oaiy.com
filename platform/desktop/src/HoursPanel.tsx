import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from 'react';
import { ArrowDown, ArrowUp, AudioLines, CalendarDays, Coffee, Copy, Plus, Trash2, Undo2, Volume2, X } from 'lucide-react';
import { bridge, calendar, isNotFound, optional, voices, type CalendarService, type CalendarSettings, type CalendarSpan, type CallVoiceInfo, type VoiceClip } from './api';
import VoiceDevices from './VoiceDevices';
import {
  DAY_NAMES,
  DEFAULT_RECEPTIONIST,
  DURATIONS,
  STEPS,
  checkSettings,
  copyToOpenDays,
  normalSettings,
  openDay,
  receptionistName,
  sameHoursWeekdays,
  sameSettings,
  greetingOf,
  hoursWords,
  sayHours,
  sayMinutes,
  withBreak,
  ymd,
} from './calendarModel';
import { useToast } from './Toasts';
import LoadError from './LoadError';
import { useUnsaved } from './unsavedChanges';
import { moduleOn, useModules } from './useModules';
import { useVisiblePoll } from './useVisiblePoll';

/**
 * Hours & Services: the business the receptionist speaks for. Its name and
 * the receptionist's, when it is open, what callers can book and how long
 * each takes, and the rules the free times follow; then how the phone
 * sounds. The phone reads these when a caller asks what is free, and the
 * setup wizard's "Your business" step is this same form.
 */

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

export default function HoursPanel({
  onOpenCalendar,
  onOpenServices,
  phonePage,
}: {
  onOpenCalendar?: () => void;
  onOpenServices?: () => void;
  /** The phone's own page (the plugin's, under its section: "AI Receptionist → Phone"), where its greeting is set. */
  phonePage?: { where: string; open: () => void } | null;
}) {
  const phoneOn = moduleOn(useModules(), 'phone') === true;
  const toast = useToast();
  const [settings, setSettings] = useState<CalendarSettings | null>(null);
  const [error, setError] = useState<string | null>(null);
  // (each save counted: a reading asked before one, landing after it, says the hours as they were and would put them
  // back on the page)
  const saves = useRef(0);
  const load = useCallback(async () => {
    const asked = saves.current;
    try {
      const today = ymd(new Date());
      const got = await calendar.get(today, today);
      if (asked !== saves.current) return;
      setSettings(got.settings);
      setError(null);
    } catch (e) {
      setError(errText(e));
    }
  }, []);
  // Asked again now and then: the Agent may change them too (an open form keeps its changes).
  useVisiblePoll(() => void load(), 15_000);

  return (
    <div className="panel hours-page">
      {error && <LoadError error={error} what="The business settings" onRetry={load} />}
      {settings ? (
        <SettingsForm
          settings={settings}
          onSaved={(s) => {
            saves.current += 1;
            setSettings(s);
            toast.push({ kind: 'success', title: 'Saved', body: 'The receptionist offers these hours and services from now on.' });
          }}
          after={phoneOn ? <CallVoice phonePage={phonePage} onOpenServices={onOpenServices} /> : null}
          onOpenCalendar={onOpenCalendar}
        />
      ) : (
        !error && <div className="empty-state is-loading">Reading the business settings…</div>
      )}
    </div>
  );
}

// ---- the form ------------------------------------------------------------------------------

let nextKey = 1;
const newKey = () => `svc-${nextKey++}`;

/**
 * The business, its hours, its services and its booking rules, saved
 * together. On the page an unsaved-changes bar stays in view while anything
 * has changed; in the setup wizard (`embedded`) the form sits in the step
 * without cards of its own, and its Save is always there.
 */
export function SettingsForm({
  settings,
  onSaved,
  embedded = false,
  after,
  onOpenCalendar,
}: {
  settings: CalendarSettings;
  onSaved: (s: CalendarSettings) => void;
  embedded?: boolean;
  /** Shown after the form (How the phone sounds), outside what Save sends. */
  after?: ReactNode;
  onOpenCalendar?: () => void;
}) {
  const toast = useToast();
  const [base, setBase] = useState(() => normalSettings(settings));
  const [s, setS] = useState(base);
  const [keys, setKeys] = useState<string[]>(() => base.services.map(newKey));
  const [custom, setCustom] = useState<Set<string>>(() => new Set());
  const [touched, setTouched] = useState<Set<string>>(() => new Set());
  const [attempted, setAttempted] = useState(false);
  const [removed, setRemoved] = useState<{ svc: CalendarService; key: string; index: number } | null>(null);
  const [saving, setSaving] = useState(false);
  const [justSaved, setJustSaved] = useState(false);
  const root = useRef<HTMLDivElement | null>(null);
  const dirty = !sameSettings(s, base);
  // (leaving the page asks first while something here is not saved)
  useUnsaved('hours', dirty, 'the business hours');
  const problems = useMemo(() => checkSettings(s), [s]);
  const invalid = problems.list.length > 0;

  // New settings from the desktop (saved elsewhere, or by the Agent): taken while nothing here has changed.
  const incoming = JSON.stringify(normalSettings(settings));
  useEffect(() => {
    const next = normalSettings(settings);
    if (sameSettings(next, base)) return;
    if (!dirty) {
      setBase(next);
      setS(next);
      setKeys(next.services.map(newKey));
    } else setBase(next);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [incoming]);

  useEffect(() => {
    if (!removed) return;
    const id = window.setTimeout(() => setRemoved(null), 10_000);
    return () => window.clearTimeout(id);
  }, [removed]);
  useEffect(() => {
    if (!justSaved) return;
    const id = window.setTimeout(() => setJustSaved(false), 3000);
    return () => window.clearTimeout(id);
  }, [justSaved]);

  const setHours = (hours: CalendarSpan[][]) => setS((x) => ({ ...x, hours }));
  const setSpan = (day: number, k: number, patch: Partial<CalendarSpan>) =>
    setHours(s.hours.map((d, i) => (i === day ? d.map((sp, j) => (j === k ? { ...sp, ...patch } : sp)) : d)));
  const setService = (i: number, patch: Partial<CalendarService>) => setS((x) => ({ ...x, services: x.services.map((v, k) => (k === i ? { ...v, ...patch } : v)) }));
  const touch = (key: string) => setTouched((t) => (t.has(key) ? t : new Set(t).add(key)));
  const moveService = (i: number, by: -1 | 1) => {
    const j = i + by;
    if (j < 0 || j >= s.services.length) return;
    const swap = <T,>(list: T[]) => {
      const next = [...list];
      [next[i], next[j]] = [next[j], next[i]];
      return next;
    };
    setS((x) => ({ ...x, services: swap(x.services) }));
    setKeys(swap);
    // (the arrow the same way, unless the service is now at that end and its arrow is off: then the other one)
    const arrow = j === 0 ? 'svc-down' : j === s.services.length - 1 ? 'svc-up' : by < 0 ? 'svc-up' : 'svc-down';
    requestAnimationFrame(() => root.current?.querySelector<HTMLButtonElement>(`[data-svc="${keys[i]}"] .${arrow}`)?.focus());
  };
  const removeService = (i: number) => {
    setRemoved({ svc: s.services[i], key: keys[i], index: i });
    setS((x) => ({ ...x, services: x.services.filter((_, k) => k !== i) }));
    setKeys((k) => k.filter((_, n) => n !== i));
  };
  const undoRemove = () => {
    if (!removed) return;
    const at = Math.min(removed.index, s.services.length);
    setS((x) => ({ ...x, services: [...x.services.slice(0, at), removed.svc, ...x.services.slice(at)] }));
    setKeys((k) => [...k.slice(0, at), removed.key, ...k.slice(at)]);
    setRemoved(null);
  };
  const addService = () => {
    const key = newKey();
    setS((x) => ({ ...x, services: [...x.services, { name: '', minutes: 30, price: '', description: '' }] }));
    setKeys((k) => [...k, key]);
    requestAnimationFrame(() => root.current?.querySelector<HTMLInputElement>(`[data-svc="${key}"] .svc-name`)?.focus());
  };

  const discard = () => {
    setS(base);
    setKeys(base.services.map(newKey));
    setCustom(new Set());
    setTouched(new Set());
    setAttempted(false);
    setRemoved(null);
  };

  const save = async () => {
    if (invalid) {
      setAttempted(true);
      // The first problem, brought into view (clear of the save bar) and focused.
      requestAnimationFrame(() => {
        const first = root.current?.querySelector<HTMLElement>('[aria-invalid="true"]');
        first?.scrollIntoView?.({ block: 'center', behavior: 'smooth' });
        first?.focus({ preventScroll: true });
      });
      return;
    }
    setSaving(true);
    try {
      const saved = normalSettings(await calendar.saveSettings(s));
      setBase(saved);
      setS(saved);
      setAttempted(false);
      setTouched(new Set());
      setRemoved(null);
      setJustSaved(true);
      onSaved(saved);
    } catch (e) {
      toast.push({ kind: 'error', title: 'Not saved', body: errText(e) });
    } finally {
      setSaving(false);
    }
  };

  const showSvc = (key: string) => attempted || touched.has(key);
  const openDays = s.hours.filter((d) => d.length).length;
  const firstOpen = s.hours.findIndex((d) => d.length > 0);
  return (
    <div ref={root} className={`hours-form${embedded ? ' is-embedded' : ''}`}>
      <section className="hours-card hours-business" aria-labelledby="hours-business-title">
        <h3 className="section-title" id="hours-business-title">
          Business
        </h3>
        <div className="form-row-pair hours-names">
          <label className="form-row">
            <span>Its name</span>
            <input className="hours-business-name" value={s.business} placeholder="As the receptionist says it" onChange={(e) => setS({ ...s, business: e.target.value })} />
          </label>
          <label className="form-row">
            <span>The receptionist’s name</span>
            <input
              className="hours-receptionist-name"
              value={s.receptionist}
              placeholder={DEFAULT_RECEPTIONIST}
              aria-invalid={!!problems.receptionist}
              aria-describedby="hours-receptionist-hint"
              onChange={(e) => setS({ ...s, receptionist: e.target.value })}
            />
            <small className="form-hint" id="hours-receptionist-hint">
              What the receptionist calls itself on calls and texts.
            </small>
            {problems.receptionist && (
              <small className="hours-error" role="alert">
                {problems.receptionist}
              </small>
            )}
          </label>
        </div>
      </section>

      <section className="hours-card hours-open" aria-labelledby="hours-open-title">
        <div className="hours-card-head">
          <h3 className="section-title" id="hours-open-title">
            Opening hours
          </h3>
          <div className="hours-quick">
            <button type="button" className="btn-tiny" onClick={() => setHours(sameHoursWeekdays(s.hours))} title="Open Monday to Friday, all with the hours of the first weekday that is open">
              Same hours Mon–Fri
            </button>
            {firstOpen >= 0 && openDays > 1 && (
              <button type="button" className="btn-tiny" onClick={() => setHours(copyToOpenDays(s.hours, firstOpen))} title="Every open day takes these hours; closed days stay closed. Each day’s copy button does the same from that day.">
                Copy {DAY_NAMES[firstOpen]} to all open days
              </button>
            )}
          </div>
        </div>
        <p className="form-hint hours-summary">{openDays ? sayHours(s.hours) : 'Closed every day: callers are offered no times.'}</p>
        <ul className="hours-days">
          {DAY_NAMES.map((day, i) => {
            const spans = s.hours[i] ?? [];
            const open = spans.length > 0;
            const dayProblems = problems.hours[i] ?? {};
            const canBreak = open && withBreak(spans) !== null && spans.length < 3;
            return (
              <li key={day} className={`hours-day${open ? '' : ' is-closed'}`}>
                <label className="hours-day-name">
                  <input
                    type="checkbox"
                    role="switch"
                    className="switch"
                    checked={open}
                    aria-label={`Open on ${day}s`}
                    onChange={(e) => setHours(e.target.checked ? openDay(s.hours, i) : s.hours.map((d, k) => (k === i ? [] : d)))}
                  />
                  <span>{day}</span>
                </label>
                <div className="hours-spans">
                  {open ? (
                    spans.map((sp, k) => (
                      <div key={k} className="hours-span">
                        <input
                          type="time"
                          value={sp.open}
                          aria-label={`${day}${k ? ` (${k + 1})` : ''}: opens at`}
                          aria-invalid={!!dayProblems[k]}
                          onChange={(e) => setSpan(i, k, { open: e.target.value })}
                        />
                        <span className="hours-to">to</span>
                        <input
                          type="time"
                          value={sp.close}
                          aria-label={`${day}${k ? ` (${k + 1})` : ''}: closes at`}
                          aria-invalid={!!dayProblems[k]}
                          onChange={(e) => setSpan(i, k, { close: e.target.value })}
                        />
                        {k > 0 && (
                          <button type="button" className="icon-button" aria-label={`Take away ${day}'s hours after the break`} title="Take away these hours" onClick={() => setHours(s.hours.map((d, n) => (n === i ? d.filter((_, j) => j !== k) : d)))}>
                            <X size={14} />
                          </button>
                        )}
                        {dayProblems[k] && (
                          <small className="hours-error" role="alert">
                            {dayProblems[k]}
                          </small>
                        )}
                      </div>
                    ))
                  ) : (
                    <span className="hours-closed">Closed</span>
                  )}
                </div>
                {open && (
                  <div className="hours-day-tools">
                    {canBreak && (
                      <button type="button" className="icon-button" aria-label={`Add a break on ${day}`} title="Add a break (lunch)" onClick={() => setHours(s.hours.map((d, n) => (n === i ? withBreak(d)! : d)))}>
                        <Coffee size={14} />
                      </button>
                    )}
                    <button type="button" className="icon-button" aria-label={`Copy ${day}'s hours to all open days`} title="Copy to all open days" onClick={() => setHours(copyToOpenDays(s.hours, i))}>
                      <Copy size={14} />
                    </button>
                  </div>
                )}
              </li>
            );
          })}
        </ul>
      </section>

      <section className="hours-card hours-services" aria-labelledby="hours-services-title">
        <div className="hours-card-head">
          <h3 className="section-title" id="hours-services-title">
            Services <span className="section-count">{s.services.length}</span>
          </h3>
        </div>
        <p className="form-hint">What callers can book and how long each takes. The receptionist offers times each one fits.</p>
        {s.services.length === 0 && (
          <div className="empty-state empty-state-sm">
            <p>No services yet.</p>
            <p>Callers are offered {sayMinutes(s.slotMinutes || 30)} times until there is one.</p>
          </div>
        )}
        <ol className="svc-list">
          {s.services.map((svc, i) => {
            const key = keys[i] ?? `svc-at-${i}`;
            const p = problems.services[i] ?? {};
            const show = showSvc(key);
            const isCustom = custom.has(key) || !(DURATIONS as readonly number[]).includes(svc.minutes);
            return (
              <li key={key} className="svc-row" data-svc={key}>
                <div className="svc-order">
                  <button type="button" className="icon-button svc-up" aria-label={`Move ${svc.name || 'this service'} up`} disabled={i === 0} onClick={() => moveService(i, -1)}>
                    <ArrowUp size={13} />
                  </button>
                  <button type="button" className="icon-button svc-down" aria-label={`Move ${svc.name || 'this service'} down`} disabled={i === s.services.length - 1} onClick={() => moveService(i, 1)}>
                    <ArrowDown size={13} />
                  </button>
                </div>
                <div className="svc-fields">
                  <label className="svc-field svc-field-name">
                    <span>Name</span>
                    <input
                      className="svc-name"
                      value={svc.name}
                      placeholder="e.g. Lawn mowing"
                      aria-invalid={show && !!p.name}
                      onBlur={() => touch(key)}
                      onChange={(e) => setService(i, { name: e.target.value })}
                    />
                    {show && p.name && <small className="hours-error">{p.name}</small>}
                  </label>
                  <div className="svc-field svc-field-time">
                    <label htmlFor={`${key}-len`}>Takes</label>
                    <div className="svc-length">
                      <select
                        id={`${key}-len`}
                        value={isCustom ? 'custom' : String(svc.minutes)}
                        aria-invalid={show && !!p.minutes}
                        onChange={(e) => {
                          if (e.target.value === 'custom') setCustom((c) => new Set(c).add(key));
                          else {
                            setCustom((c) => {
                              const n = new Set(c);
                              n.delete(key);
                              return n;
                            });
                            setService(i, { minutes: Number(e.target.value) });
                          }
                        }}
                      >
                        {DURATIONS.map((m) => (
                          <option key={m} value={m}>
                            {sayMinutes(m)}
                          </option>
                        ))}
                        <option value="custom">Other…</option>
                      </select>
                      {isCustom && (
                        <span className="svc-minutes">
                          <input
                            type="number"
                            min={1}
                            max={1440}
                            step={5}
                            value={Number.isFinite(svc.minutes) && svc.minutes > 0 ? svc.minutes : ''}
                            aria-label="Minutes"
                            aria-invalid={show && !!p.minutes}
                            onBlur={() => touch(key)}
                            onChange={(e) => setService(i, { minutes: e.target.value === '' ? 0 : Number(e.target.value) })}
                          />
                          <span>min</span>
                        </span>
                      )}
                    </div>
                    {show && p.minutes && <small className="hours-error">{p.minutes}</small>}
                  </div>
                  <label className="svc-field svc-field-price">
                    <span>Price</span>
                    <input value={svc.price ?? ''} placeholder="Optional, e.g. from $60" onChange={(e) => setService(i, { price: e.target.value })} />
                  </label>
                  <label className="svc-field svc-field-about">
                    <span>What it is</span>
                    <input value={svc.description ?? ''} placeholder="Optional: what the receptionist can say about it" onChange={(e) => setService(i, { description: e.target.value })} />
                  </label>
                </div>
                <button type="button" className="icon-button svc-remove" aria-label={`Remove ${svc.name || 'this service'}`} title="Remove" onClick={() => removeService(i)}>
                  <Trash2 size={14} />
                </button>
              </li>
            );
          })}
        </ol>
        {removed && (
          <div className="svc-undo" role="status">
            <span>Removed {removed.svc.name.trim() ? `“${removed.svc.name.trim()}”` : 'a service'}.</span>
            <button type="button" className="btn-tiny" onClick={undoRemove}>
              <Undo2 size={13} /> Undo
            </button>
          </div>
        )}
        <button type="button" className="btn btn-ghost svc-add" onClick={addService}>
          <Plus size={14} /> Add a service
        </button>
      </section>

      <section className="hours-card hours-rules" aria-labelledby="hours-rules-title">
        <h3 className="section-title" id="hours-rules-title">
          Booking rules
        </h3>
        <ul className="rules">
          <li>
            <label htmlFor="rule-step">Offer times every</label>
            <select id="rule-step" value={s.slotMinutes} aria-invalid={!!problems.slotMinutes} onChange={(e) => setS({ ...s, slotMinutes: Number(e.target.value) })}>
              {[...new Set([...STEPS, s.slotMinutes])]
                .filter((m) => Number.isFinite(m) && m > 0)
                .sort((a, b) => a - b)
                .map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
            </select>
            <span>minutes.</span>
          </li>
          <li>
            <label htmlFor="rule-notice">Need at least</label>
            <input
              id="rule-notice"
              type="number"
              min={0}
              step={15}
              value={Number.isFinite(s.noticeMinutes) ? s.noticeMinutes : ''}
              aria-invalid={!!problems.noticeMinutes}
              onChange={(e) => setS({ ...s, noticeMinutes: e.target.value === '' ? Number.NaN : Number(e.target.value) })}
            />
            {/* (an hour or more is said in hours too: "120 minutes’ notice" is read as "2 hours") */}
            <span>
              minutes’ notice{hoursWords(s.noticeMinutes) ? ` (${hoursWords(s.noticeMinutes)})` : ''}.
            </span>
            {problems.noticeMinutes && <small className="hours-error">{problems.noticeMinutes}</small>}
          </li>
          <li>
            <label htmlFor="rule-ahead">Take bookings up to</label>
            <input
              id="rule-ahead"
              type="number"
              min={1}
              max={366}
              value={Number.isFinite(s.horizonDays) ? s.horizonDays : ''}
              aria-invalid={!!problems.horizonDays}
              onChange={(e) => setS({ ...s, horizonDays: e.target.value === '' ? Number.NaN : Number(e.target.value) })}
            />
            <span>days ahead.</span>
            {problems.horizonDays && <small className="hours-error">{problems.horizonDays}</small>}
          </li>
          <li>
            <label className="rules-switch">
              <input type="checkbox" role="switch" className="switch" checked={s.textConfirmations} onChange={(e) => setS({ ...s, textConfirmations: e.target.checked })} />
              <span>Text people when their booking is confirmed.</span>
            </label>
          </li>
        </ul>
        {onOpenCalendar && !embedded && (
          <button type="button" className="btn-link" onClick={onOpenCalendar}>
            <CalendarDays size={13} /> See the calendar
          </button>
        )}
      </section>

      {after}

      {(dirty || embedded || justSaved) && (
        <div className={`hours-savebar${dirty ? ' is-dirty' : ''}${attempted && invalid ? ' is-invalid' : ''}`} role="region" aria-label="Save">
          <div className="hours-savebar-text" aria-live="polite">
            {dirty ? (
              <>
                <strong>
                  <i aria-hidden /> Unsaved changes
                </strong>
                <small>
                  {invalid
                    ? `${problems.list.length === 1 ? 'One thing' : `${problems.list.length} things`} to fix first: ${problems.list.slice(0, 2).join('; ')}${problems.list.length > 2 ? '; …' : ''}`
                    : 'The receptionist keeps the saved ones until you save.'}
                </small>
              </>
            ) : justSaved ? (
              <strong className="setup-ok">Saved</strong>
            ) : (
              <small>These are saved. Change anything above, then save it here.</small>
            )}
          </div>
          {dirty && (
            <button type="button" className="btn btn-ghost" disabled={saving} onClick={discard}>
              Discard
            </button>
          )}
          {(dirty || embedded) && (
            <button type="button" className="btn btn-primary" disabled={saving} onClick={() => void save()}>
              {saving ? 'Saving…' : dirty ? 'Save changes' : 'Save'}
            </button>
          )}
        </div>
      )}
    </div>
  );
}

// ---- how the phone sounds -------------------------------------------------------------------

/**
 * The phone speaks in either the lightweight preset or a voice from the
 * owner's clips. Preview the greeting and set how long to wait after a call
 * connects. Changes here apply immediately.
 */
export function CallVoice({ phonePage, onOpenServices }: {
  phonePage?: { where: string; open: () => void } | null;
  onOpenServices?: () => void;
} = {}) {
  const toast = useToast();
  const [list, setList] = useState<VoiceClip[]>([]);
  const [chosen, setChosen] = useState<string | null>(null);
  const [preset, setPreset] = useState<string | null>(null);
  const [engine, setEngine] = useState<CallVoiceInfo | null>(null);
  const [speaking, setSpeaking] = useState<string | null>(null);
  /** The voice whose Remove was pressed: asked again in its row before it is deleted. */
  const [confirming, setConfirming] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState('');
  const [words, setWords] = useState('');
  const [adding, setAdding] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [voiceError, setVoiceError] = useState<string | null>(null);
  /** How long the greeting waits: unread yet, `null` on a desktop without the setting. */
  const [delay, setDelay] = useState<number | null | undefined>(undefined);
  const player = useRef<HTMLAudioElement | null>(null);
  const fileInput = useRef<HTMLInputElement | null>(null);
  const mounted = useRef(true);
  const hearSeq = useRef(0);
  const fail = (title: string, e: unknown) => toast.push({ kind: 'error', title, body: errText(e) });
  // What a voice is heard saying is the phone's own greeting (Aokie's `greeting` setting, set in the Phone section under
  // Settings, Greeting & brief), read from it, so the sample is what callers hear. The phone's connector is the phone
  // module's provider's: `undefined` while the modules are not known yet, '' when the provider names no connector.
  const modules = useModules();
  const connector = modules ? (modules.modules.find((m) => m.id === 'phone')?.provider?.connector ?? '') : undefined;
  /** The greeting set on the phone ('' for Aokie's own; `null` when the phone could not be asked: Aokie's own is said). */
  const [greeting, setGreeting] = useState<string | null>(null);
  useEffect(() => {
    if (!connector) return;
    let live = true;
    phoneCommand(connector, 'settings.get').then(
      (data) => {
        const set = (data as { settings?: Record<string, unknown> } | undefined)?.settings?.greeting;
        if (live) setGreeting(typeof set === 'string' ? set.trim() : '');
      },
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [connector]);

  const load = useCallback(async () => {
    let delayMs: number | undefined;
    try {
      const r = await voices.list();
      setVoiceError(null);
      setList(r.voices);
      setChosen(r.chosen);
      setPreset(r.cpuVoice ?? null);
      setEngine(r.engine ?? null);
      delayMs = r.greetingDelayMs;
    } catch (e) {
      setVoiceError(errText(e));
    } finally {
      setLoaded(true);
    }
    // Not in the list: asked on its own, and a desktop without it (a 404) has the setting hidden.
    if (!isMs(delayMs)) delayMs = await optional(voices.settings()).then((s) => s?.greetingDelayMs, () => undefined);
    setDelay(isMs(delayMs) ? delayMs : null);
  }, []);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      hearSeq.current += 1;
      player.current?.pause();
      player.current = null;
    };
  }, []);
  useVisiblePoll(() => {
    if (!loaded) { void load(); return; }
    // Device fallback and setup can change while the owner is previewing.
    // Refresh only the route. Never reset the slider or an in-progress edit.
    if (preset) void voices.list().then(r => {
      if (!mounted.current) return;
      setPreset(r.cpuVoice ?? null);
      setEngine(r.engine ?? null);
      if (!r.cpuVoice) {
        setList(r.voices);
        setChosen(r.chosen);
      }
    }, () => {});
  }, 10_000);

  const hear = async (voice: string) => {
    const seq = ++hearSeq.current;
    setSpeaking(voice);
    let url: string | null = null;
    let revoked = false;
    let audio: HTMLAudioElement | null = null;
    const revoke = () => {
      if (url && !revoked) {
        revoked = true;
        URL.revokeObjectURL(url);
      }
    };
    try {
      // What callers hear first: the phone's greeting.
      const blob = await voices.hear(voice, greetingOf(greeting));
      if (!mounted.current || seq !== hearSeq.current) return;
      player.current?.pause();
      url = URL.createObjectURL(blob);
      audio = new Audio(url);
      player.current = audio;
      // "Speaking…" until it has been said (or stopped), and the clip let go then.
      const done = () => {
        revoke();
        if (player.current === audio) {
          player.current = null;
          if (mounted.current && seq === hearSeq.current) setSpeaking(null);
        }
      };
      for (const ev of ['ended', 'pause', 'error']) audio.addEventListener(ev, done, { once: true });
      await audio.play();
    } catch (e) {
      revoke();
      if (audio && player.current === audio) player.current = null;
      if (mounted.current && seq === hearSeq.current) {
        fail('Could not speak', e);
        setSpeaking(null);
      }
    }
  };
  const choose = async (voice: string) => {
    try {
      setChosen((await voices.choose(voice)).chosen);
    } catch (e) {
      fail('Not chosen', e);
    }
  };
  const remove = async (voice: string) => {
    try {
      setChosen((await voices.remove(voice)).chosen);
      setList((l) => l.filter((v) => v.name !== voice));
    } catch (e) {
      fail('Not removed', e);
    }
  };
  // (the name it would be kept under, the clip's own where none is typed: one beginning "from-" is refused by the desktop)
  const reserved = copyName(name.trim() || (file ? file.name.replace(/\.[^.]+$/, '') : ''));
  const add = async () => {
    if (!file || reserved) return;
    setAdding(true);
    try {
      const r = await voices.add(name.trim() || file.name.replace(/\.[^.]+$/, ''), file, words, true);
      toast.push({ kind: 'success', title: 'Voice added', body: `Calls are answered as “${r.voice.name}” now. Hear it to check it sounds right.` });
      setFile(null);
      setName('');
      setWords('');
      if (fileInput.current) fileInput.current.value = '';
      await load();
    } catch (e) {
      fail('Voice not added', e);
    } finally {
      setAdding(false);
    }
  };

  const installing = engine?.status === 'installing';
  const missing = engine?.installed === false;
  const voiceControls = preset ? (
    <div className="voice-preset">
      <div className="voice-preset-info">
        <div className="voice-preset-name">
          <AudioLines size={18} aria-hidden />
          <strong>{preset}</strong>
          <span>English · {engine?.remote ? 'Paired computer' : engine?.backend === 'webgpu' ? 'Lightweight WebGPU · Low VRAM' : 'Lightweight CPU · Low VRAM'}</span>
        </div>
        {engine?.backend === 'webgpu' && engine.status === 'running' && <VoiceDevices devices={engine.devices} />}
        <p className="form-hint">
          {installing ? 'Installing OAIY Voice. Preview the greeting when installation finishes.'
            : missing ? 'Install OAIY Voice in Services to answer calls and preview the greeting.'
            : engine?.status === 'errored' ? 'OAIY Voice stopped unexpectedly. Check its logs in Services.'
            : engine?.remote ? 'Your paired computer supplies the voice and transcription for calls.'
            : 'To use a saved clip, switch to Standard in Services → OAIY Voice.'}
        </p>
      </div>
      <div className="voice-preset-actions">
        <button type="button" className="btn btn-ghost" disabled={speaking !== null || installing || missing} onClick={() => void hear(preset)}>
          <Volume2 size={14} /> {speaking ? 'Speaking…' : 'Hear the greeting'}
        </button>
        {onOpenServices && <button type="button" className="btn-link" onClick={onOpenServices}>Open Services</button>}
        {phonePage && <button type="button" className="btn-link" onClick={phonePage.open}>Edit greeting</button>}
      </div>
    </div>
  ) : (
    <>
      <p className="form-hint">
        The voice callers hear. It is copied, on this computer, from a short clip: 5 to 30 seconds of one person speaking clearly, as an MP3 or WAV.
        “Hear it” says the phone’s greeting, which is set on {phonePage ? <strong>{phonePage.where}</strong> : 'the phone’s own page'}, in its
        Settings tab (Greeting &amp; brief).
        {phonePage && (
          <>
            {' '}
            <button type="button" className="btn-link" onClick={phonePage.open}>
              Open {phonePage.where}
            </button>
          </>
        )}
      </p>
      <ul className="voice-list" role="radiogroup" aria-label="The voice on calls">
        {list.length === 0 ? (
          <li className="form-hint">No voices yet: add a clip below.</li>
        ) : (
          list.map((v) => (
            <li key={v.name} className={v.name === chosen ? 'is-chosen' : undefined}>
              <label className="voice-pick">
                <input type="radio" name="call-voice" checked={v.name === chosen} onChange={() => void choose(v.name)} />
                <span>
                  <strong>{v.name}</strong>
                  <small>{v.name === chosen ? 'Answers calls' : `${Math.max(1, Math.round(v.bytes / 1024))} KB clip`}</small>
                </span>
              </label>
              <button type="button" className="btn btn-ghost" disabled={speaking !== null} onClick={() => void hear(v.name)}>
                <Volume2 size={14} /> {speaking === v.name ? 'Speaking…' : 'Hear it'}
              </button>
              {confirming === v.name ? (
                <span role="group" aria-label={`Remove ${v.name}?`} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <button
                    type="button"
                    className="btn-tiny btn-danger"
                    onClick={() => {
                      setConfirming(null);
                      void remove(v.name);
                    }}
                  >
                    <Trash2 size={13} /> Remove
                  </button>
                  <button type="button" className="btn-tiny" onClick={() => setConfirming(null)}>
                    Keep
                  </button>
                </span>
              ) : (
                <button
                  type="button"
                  className="icon-button"
                  disabled={list.length < 2}
                  title={list.length < 2 ? 'The phone needs one voice' : 'Remove this voice'}
                  aria-label={`Remove ${v.name}`}
                  onClick={() => setConfirming(v.name)}
                >
                  <Trash2 size={14} />
                </button>
              )}
            </li>
          ))
        )}
      </ul>
      <div className="voice-add">
        <label className="form-row">
          <span>A clip</span>
          <input ref={fileInput} type="file" accept="audio/*,.mp3,.wav,.m4a,.ogg,.flac,.opus" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </label>
        <label className="form-row">
          <span>Its name</span>
          <input
            value={name}
            placeholder={file ? file.name.replace(/\.[^.]+$/, '') : 'Front desk'}
            onChange={(e) => setName(e.target.value)}
            aria-invalid={reserved}
          />
          {reserved && (
            <small className="hours-error" role="alert">
              A name beginning with “from-” is how copies of another computer’s voices are named here: choose another.
            </small>
          )}
        </label>
        <label className="form-row voice-words">
          <span>What it says (optional)</span>
          <input value={words} placeholder="Heard from the clip when left empty" onChange={(e) => setWords(e.target.value)} />
        </label>
        <button type="button" className="btn btn-primary" disabled={!file || adding || reserved} onClick={() => void add()}>
          <Plus size={14} /> {adding ? 'Adding…' : 'Add and use it'}
        </button>
      </div>
    </>
  );

  return (
    <section className="hours-card hours-voice" aria-labelledby="hours-voice-title">
      <div className="hours-card-head">
        <h3 className="section-title" id="hours-voice-title">
          How the phone sounds
        </h3>
        <span className="hours-now">Changes here apply at once</span>
      </div>
      {voiceError ? <LoadError error={voiceError} what="Call voices" onRetry={load} />
        : loaded ? voiceControls : <p className="form-hint">Reading the voices…</p>}
      {isMs(delay) && <GreetingDelay saved={delay} onSaved={setDelay} onGone={() => setDelay(null)} onFail={(e) => fail('Not saved', e)} />}
    </section>
  );
}

const isMs = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

/**
 * Whether a voice of this computer's own would be named as the copies of another computer's voices are ("from-…"),
 * which the desktop refuses: the name as it keeps it, spaces made dashes and other characters left out.
 */
export function copyName(name: string): boolean {
  const kept = name.trim().replace(/\s/g, '-').replace(/[^A-Za-z0-9_-]/g, '').slice(0, 48).replace(/^-+|-+$/g, '');
  return /^from-/i.test(kept);
}

/** One of the phone's commands, through the gated route the plugin's own screens use (as Setup's `pluginCommand`), its envelope taken off. */
async function phoneCommand(connector: string, command: string, payload?: unknown): Promise<unknown> {
  const key = `greeting-${command}-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  const res = await bridge.connectorRequest(connector, command, payload, key);
  if (res.ok === false) throw new Error('The desktop could not ask the phone.');
  const r = res.result as { ok?: boolean; data?: unknown; error?: unknown } | undefined;
  if (r?.ok === false) {
    const why = typeof r.error === 'object' && r.error ? (r.error as { message?: unknown }).message : r.error;
    throw new Error(String(why ?? 'The phone could not do that.'));
  }
  return r && typeof r === 'object' && 'data' in r ? r.data : r;
}

/** The most the desktop keeps (`greetingDelayMs`), and the slider's step. */
const MAX_GREETING_DELAY_MS = 5000;
const GREETING_DELAY_STEP_MS = 250;
/** How long the slider rests before what it says is saved. */
const SAVE_AFTER_MS = 400;

/** 1500 → "1.5 s", 0 → "0 s", 1250 → "1.25 s". */
const saySeconds = (ms: number) => `${Number((ms / 1000).toFixed(2))} s`;

/**
 * How long the greeting waits after a call connects, so the caller's phone
 * has its audio before "Hi" is said. Saved when the slider rests (the card's
 * changes apply at once), and shown as the desktop kept it (0 to 5 s).
 */
function GreetingDelay({
  saved,
  onSaved,
  onGone,
  onFail,
}: {
  saved: number;
  onSaved: (ms: number) => void;
  /** A desktop without the setting (a 404). */
  onGone: () => void;
  onFail: (e: unknown) => void;
}) {
  const [ms, setMs] = useState(saved);
  const timer = useRef<number | null>(null);
  /** The value waiting for the slider to rest. */
  const waiting = useRef<number | null>(null);
  /** Each change's number: a save's answer is shown only while no later change came. */
  const seq = useRef(0);
  const answered = useRef(0);
  const savedNow = useRef(saved);
  savedNow.current = saved;

  // A new reading from the desktop: taken while nothing here is waiting to be saved.
  useEffect(() => {
    if (waiting.current === null && answered.current === seq.current) setMs(saved);
  }, [saved]);

  // Leaving the page with a change still waiting: it is saved anyway.
  useEffect(
    () => () => {
      if (timer.current !== null) window.clearTimeout(timer.current);
      if (waiting.current !== null) void voices.saveSettings({ greetingDelayMs: waiting.current }).catch(() => undefined);
    },
    [],
  );

  const save = async (value: number, n: number) => {
    try {
      const kept = (await voices.saveSettings({ greetingDelayMs: value })).greetingDelayMs;
      if (n !== seq.current) return;
      answered.current = n;
      const shown = isMs(kept) ? kept : value;
      setMs(shown);
      onSaved(shown);
    } catch (e) {
      if (isNotFound(e)) return onGone();
      if (n !== seq.current) return;
      answered.current = n;
      setMs(savedNow.current);
      onFail(e);
    }
  };

  const change = (value: number) => {
    const n = ++seq.current;
    setMs(value);
    waiting.current = value;
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => {
      timer.current = null;
      waiting.current = null;
      void save(value, n);
    }, SAVE_AFTER_MS);
  };

  const seconds = Number((ms / 1000).toFixed(2));
  return (
    <div className="voice-delay">
      <div className="voice-delay-text">
        <label htmlFor="greeting-delay">Greet after the call connects</label>
        <p className="form-hint">The greeting starts sooner if the caller speaks first. Calls the agent places wait for the other person’s hello.</p>
      </div>
      <div className="voice-delay-control">
        <input
          id="greeting-delay"
          type="range"
          min={0}
          max={MAX_GREETING_DELAY_MS}
          step={GREETING_DELAY_STEP_MS}
          value={ms}
          style={{ '--fill': `${(Math.min(Math.max(ms, 0), MAX_GREETING_DELAY_MS) / MAX_GREETING_DELAY_MS) * 100}%` } as CSSProperties}
          aria-valuetext={`${seconds} ${seconds === 1 ? 'second' : 'seconds'}`}
          onChange={(e) => change(Number(e.target.value))}
        />
        {/* Said by the slider itself (aria-valuetext), so not read twice. */}
        <span className="voice-delay-value" aria-hidden="true">
          {saySeconds(ms)}
        </span>
      </div>
    </div>
  );
}
