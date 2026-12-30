import { useCallback, useEffect, useId, useRef, useState, type CSSProperties } from 'react';
import { Copy, RotateCcw, Square, Trash2, Volume2 } from 'lucide-react';
import { isNotFound, voices, type CallVoiceInfo, type LightweightVoice as Voice, type LightweightVoices, type VoiceChanges } from './api';
import LoadError from './LoadError';
import { useToast } from './Toasts';
import { usePreview } from './usePreview';

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** How long a slider rests before what it says is saved (and heard, where asked for). */
const SAVE_AFTER_MS = 400;
/** The longest name the desktop keeps. */
const MAX_NAME = 40;

/** Each thing that can be changed: its name, what its two ends are, and what it is counted in. */
const WORDS: Record<string, { label: string; ends: [string, string]; unit: string }> = {
  pitch: { label: 'Pitch', ends: ['Lower', 'Higher'], unit: ' semitones' },
  speed: { label: 'Speed', ends: ['Slower', 'Faster'], unit: '%' },
  expression: { label: 'Expression', ends: ['Calmer', 'Livelier'], unit: '%' },
  size: { label: 'Voice size', ends: ['Smaller', 'Larger'], unit: '%' },
  fullness: { label: 'Fullness', ends: ['Lighter', 'Fuller'], unit: '%' },
  brightness: { label: 'Brightness', ends: ['Softer', 'Brighter'], unit: ' dB' },
  pauses: { label: 'Pauses', ends: ['Shorter', 'Longer'], unit: '%' },
};

/** The kinds of sound the voice makes besides words, in the order they are shown. */
const SOUNDS: Record<string, string> = { laughter: 'Laughs', breath: 'Breaths', reaction: 'Reactions', voice: 'With the voice', mouth: 'With the mouth', body: 'Coughs and so on' };
/** What a way of speaking is heard on, where there is no short line of the person's own. */
const LINE = 'Hi, thanks for calling! How can I help you today?';

/** What a slider says: the change it is ("+10%", "−3 dB", "+1 semitone"). */
function sayChange(key: string, value: number): string {
  const unit = key === 'pitch' && Math.abs(value) === 1 ? ' semitone' : WORDS[key].unit;
  return `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value)}${unit}`;
}

const changed = (voice: Voice) => Object.values(voice.changes).some((by) => by !== 0);

/**
 * The voice the lightweight engines speak in: chosen from the ones OAIY has, heard before it is, and changed (its
 * pitch, its speed and so on) as the person likes, under its own name or as a voice of their own. Everything applies at
 * once, from the next call. Not shown on a desktop without it.
 */
export default function LightweightVoice({ stamp, line, onChosen }: {
  /** Read again when this changes: what speaks on calls can be installed, started or moved while the page is open. */
  stamp?: string;
  /** What a voice is heard saying; the desktop's own line without it. */
  line?: string;
  onChosen?: (name: string) => void;
}) {
  const toast = useToast();
  const id = useId();
  const fail = (title: string, e: unknown) => toast.push({ kind: 'error', title, body: errText(e) });
  const [shown, setShown] = useState<LightweightVoices | null | undefined>(undefined);
  const [error, setError] = useState<string | null>(null);
  /** The chosen voice as its sliders are, until the desktop has kept it so. */
  const [draft, setDraft] = useState<{ name: string; changes: VoiceChanges } | null>(null);
  const [hearEach, setHearEach] = useState(false);
  /** The name a copy is being given, and the voice whose Delete was pressed. */
  const [copy, setCopy] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const { speaking, hear, stop } = usePreview((e) => fail('Could not speak', e));

  const live = useRef(true);
  // Asked one after another, so what the page shows is the last thing that was done.
  const queue = useRef<Promise<unknown>>(Promise.resolve());
  const waiting = useRef<{ timer: number; save: () => void } | null>(null);
  const chosenSaid = useRef(onChosen);
  chosenSaid.current = onChosen;
  const ask = useCallback((what: () => Promise<LightweightVoices>, failed: (e: unknown) => void) => {
    const asked = queue.current.then(what).then(
      (r) => {
        if (!live.current) return true;
        setShown(r);
        setError(null);
        return true;
      },
      (e) => {
        if (live.current) failed(e);
        return false;
      },
    );
    queue.current = asked;
    return asked;
  }, []);

  /** Keep now what a slider is resting on. */
  const flush = useCallback(() => {
    const w = waiting.current;
    if (!w) return;
    window.clearTimeout(w.timer);
    waiting.current = null;
    w.save();
  }, []);
  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
      flush();
    };
  }, [flush]);

  const load = useCallback(
    () => ask(voices.lightweight, (e) => (isNotFound(e) ? setShown(null) : setError(errText(e)))),
    [ask],
  );
  useEffect(() => {
    void load();
  }, [load, stamp]);

  if (error && !shown) return <LoadError error={error} what="Voices" onRetry={() => void load()} />;
  if (!shown) return null;
  if (shown.engine.remote && shown.engine.preset && !shown.engine.voiceChoice) {
    return <p className="form-hint">Your paired computer has an older OAIY, which speaks as Serena alone. Update OAIY there to choose and adjust the voice here.</p>;
  }

  const all = [...shown.presets, ...shown.own];
  const kept = all.find((v) => v.name === shown.chosen) ?? shown.presets[0];
  const voice: Voice = draft?.name === kept.name ? { ...kept, changes: draft.changes } : kept;
  const own = voice.base !== undefined;
  const why = whyNotHeard(shown.engine);

  const say = (v: Voice, as = v.changes) => void hear(v.name, () => voices.hear(v.name, line, as));
  const choose = async (name: string) => {
    flush();
    stop();
    setCopy(null);
    setDeleting(false);
    if (await ask(() => voices.chooseLightweight(name), (e) => fail('Not chosen', e))) chosenSaid.current?.(name);
  };
  const change = (changes: VoiceChanges) => {
    const next = { name: voice.name, changes };
    setDraft(next);
    if (waiting.current) window.clearTimeout(waiting.current.timer);
    const save = () => {
      void ask(() => voices.keepLightweight(next.name, changes), (e) => fail('Not saved', e)).then(() => {
        // (the slider moved again meanwhile: that is saved in its turn)
        if (live.current) setDraft((d) => (d === next ? null : d));
      });
    };
    const timer = window.setTimeout(() => {
      flush();
      if (hearEach && !why) say(voice, changes);
    }, SAVE_AFTER_MS);
    waiting.current = { timer, save };
  };
  const saveCopy = async () => {
    const name = copy?.trim();
    if (!name) return;
    flush();
    if (await ask(() => voices.keepLightweight(name, voice.changes, voice.base ?? voice.name), (e) => fail('Not saved', e))) {
      chosenSaid.current?.(name);
      if (live.current) setCopy(null);
    }
  };
  const remove = async () => {
    // (a change to it still waiting to be saved goes with it)
    if (waiting.current) window.clearTimeout(waiting.current.timer);
    waiting.current = null;
    setDraft(null);
    setDeleting(false);
    stop();
    if (await ask(() => voices.removeLightweight(voice.name), (e) => fail('Not deleted', e))) chosenSaid.current?.(voice.base!);
  };

  // A sound alone, or the line said a certain way, in the voice as its sliders are now.
  const perform = (tag: string, text: string) => (speaking === tag ? stop() : void hear(tag, () => voices.hear(voice.name, text, voice.changes)));
  const effect = (tag: string, label: string, text: string) => (
    <button key={tag} type="button" className={speaking === tag ? 'lw-effect is-playing' : 'lw-effect'} disabled={!!why} title={tag} aria-label={speaking === tag ? `Stop ${label}` : `Hear ${label}`} onClick={() => perform(tag, text)}>
      {label}
    </button>
  );
  const spokenLine = line && line.length <= 300 ? line : LINE;

  const groups: [string, Voice[]][] = [
    ['Your own', shown.own],
    ['Female', shown.presets.filter((v) => v.gender === 'female')],
    ['Male', shown.presets.filter((v) => v.gender === 'male')],
  ];
  return (
    <div className="lw-voice">
      <div className="lw-voices" role="radiogroup" aria-label="Voice">
        {groups.filter(([, list]) => list.length > 0).map(([title, list]) => (
          <div key={title} className="lw-group" role="group" aria-labelledby={`${id}-${title}`}>
            <h4 id={`${id}-${title}`}>{title}</h4>
            <ul>
              {list.map((v) => (
                <li key={v.name} className={v.name === voice.name ? 'is-chosen' : undefined}>
                  <label>
                    <input type="radio" name={`${id}-voice`} checked={v.name === voice.name} onChange={() => void choose(v.name)} />
                    <span>
                      <strong title={v.name}>{v.name}</strong>
                      <small>{v.base ? `From ${v.base}` : changed(v.name === voice.name ? voice : v) ? 'Adjusted' : v.about}</small>
                    </span>
                  </label>
                  <button
                    type="button"
                    className="icon-button"
                    disabled={!!why}
                    title={speaking === v.name ? 'Stop' : `Hear ${v.name}`}
                    aria-label={speaking === v.name ? `Stop ${v.name}` : `Hear ${v.name}`}
                    onClick={() => (speaking === v.name ? stop() : say(v.name === voice.name ? voice : v))}
                  >
                    {speaking === v.name ? <Square size={12} aria-hidden /> : <Volume2 size={14} aria-hidden />}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>

      <div className="lw-adjust" role="group" aria-labelledby={`${id}-adjust`}>
        <div className="lw-adjust-head">
          <h4 id={`${id}-adjust`}>Adjust {voice.name}</h4>
          <label className="lw-each">
            <input type="checkbox" checked={hearEach} disabled={!!why} onChange={(e) => setHearEach(e.target.checked)} />
            Hear each change
          </label>
        </div>
        <div className="lw-sliders">
          {shown.changes.filter((c) => WORDS[c.key]).map((c) => {
            const { label, ends } = WORDS[c.key];
            const value = voice.changes[c.key] ?? 0;
            // (a deep voice reaches the lowest pitch there is before the slider's own end)
            const min = c.key === 'pitch' ? voice.lowestPitch : c.min;
            const at = (v: number) => `${((v - min) / (c.max - min)) * 100}%`;
            const words = sayChange(c.key, value);
            return (
              <div key={c.key} className="lw-slider">
                <label htmlFor={`${id}-${c.key}`}>{label}</label>
                <output htmlFor={`${id}-${c.key}`} aria-hidden="true">{words}</output>
                <input
                  id={`${id}-${c.key}`}
                  type="range"
                  min={min}
                  max={c.max}
                  step={c.step}
                  value={value}
                  aria-valuetext={words.replace('−', 'minus ')}
                  style={{ '--from': at(Math.min(0, value)), '--to': at(Math.max(0, value)) } as CSSProperties}
                  onChange={(e) => change({ ...voice.changes, [c.key]: Number(e.target.value) })}
                />
                <span aria-hidden="true">{ends[0]}</span>
                <span aria-hidden="true">{ends[1]}</span>
              </div>
            );
          })}
        </div>
        <div className="lw-actions">
          <button type="button" className="btn btn-ghost" disabled={!!why} onClick={() => (speaking === voice.name ? stop() : say(voice))}>
            {speaking === voice.name ? <><Square size={12} aria-hidden /> Stop</> : <><Volume2 size={14} aria-hidden /> Hear it</>}
          </button>
          <button type="button" className="btn btn-ghost" disabled={!changed(voice)} onClick={() => change({})}>
            <RotateCcw size={14} aria-hidden /> Reset
          </button>
          {copy === null ? (
            <button type="button" className="btn btn-ghost" onClick={() => setCopy('')}>
              <Copy size={14} aria-hidden /> Save a copy…
            </button>
          ) : (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void saveCopy();
              }}
            >
              <input autoFocus value={copy} maxLength={MAX_NAME} placeholder="Front desk" aria-label="Name of the copy" onChange={(e) => setCopy(e.target.value)} />
              <button type="submit" className="btn btn-primary" disabled={!copy.trim()}>Save</button>
              <button type="button" className="btn btn-ghost" onClick={() => setCopy(null)}>Cancel</button>
            </form>
          )}
          {own && (deleting ? (
            <span role="group" aria-label={`Delete ${voice.name}?`}>
              <button type="button" className="btn-tiny btn-danger" onClick={() => void remove()}><Trash2 size={13} aria-hidden /> Delete</button>
              <button type="button" className="btn-tiny" onClick={() => setDeleting(false)}>Keep</button>
            </span>
          ) : (
            <button type="button" className="btn btn-ghost" onClick={() => setDeleting(true)}><Trash2 size={14} aria-hidden /> Delete…</button>
          ))}
        </div>
        <p className="form-hint">{why ?? 'Saved as you change it, and used from the next call.'}</p>
      </div>

      {shown.effects && (
        <details className="lw-effects">
          <summary>Laughs, sighs and ways to speak</summary>
          <p className="form-hint">On a call, the Agent uses these where a person would, or when the caller asks. To put one in a greeting, write its name in square brackets, like [chuckle].</p>
          {Object.entries(SOUNDS).map(([group, title]) => {
            const sounds = shown.effects!.sounds.filter((s) => s.group === group);
            return sounds.length > 0 && (
              <div key={group} role="group" aria-label={title}>
                <h4>{title}</h4>
                {sounds.map((s) => effect(`[${s.name}]`, s.label, `[${s.name}]`))}
              </div>
            );
          })}
          <div role="group" aria-label="Ways to speak">
            <h4>Ways to speak</h4>
            {shown.effects.deliveries.map((d) => effect(`[${d}]`, d[0].toUpperCase() + d.slice(1), `[${d}] ${spokenLine}`))}
          </div>
        </details>
      )}
    </div>
  );
}

/** Why a voice cannot be heard here now; `null` where it can. */
function whyNotHeard(engine: CallVoiceInfo): string | null {
  if (engine.status === 'installing') return 'You can hear the voices when the install finishes.';
  if (engine.installed === false) return 'Install OAIY Voice to hear the voices.';
  if (engine.remote && !engine.preset) return 'Calls are spoken by your paired computer now, in the voice it has. The one chosen here speaks when that computer is away.';
  return null;
}
