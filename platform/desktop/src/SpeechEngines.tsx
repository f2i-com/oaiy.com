import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { Download, RefreshCw } from 'lucide-react';
import { isNotFound, voices, type SpeechEngine, type SpeechEngines as Engines } from './api';
import { useToast } from './Toasts';

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));
const megabytes = (bytes = 0) => `${Math.max(1, Math.round(bytes / 1e6))} MB`;

/** What each is for. */
const DOES: Record<string, string> = { tinyasr: 'Hears callers', stt: 'Hears callers', tts: 'Speaks replies' };

/**
 * What lightweight speech is made of: who hears callers (TinyASR or STT.computer), and the version of each engine, with
 * newer ones taken from their own repositories, without a new OAIY, and undone. Not shown on a desktop without it.
 */
export default function SpeechEngines({ stamp, onChanged }: {
  /** Read again when this changes. */
  stamp?: string;
  /** OAIY Voice may have started again. */
  onChanged?: () => void;
}) {
  const toast = useToast();
  const id = useId();
  const [shown, setShown] = useState<Engines | null>(null);
  /** What is being done: `check`, `hears`, or the kind of the engine that is changed. */
  const [doing, setDoing] = useState<string | null>(null);
  const [checked, setChecked] = useState(false);
  /** Why they could not be read, and how often that was tried again. */
  const [unread, setUnread] = useState<string | null>(null);
  const [tries, setTries] = useState(0);
  const live = useRef(true);
  useEffect(() => {
    live.current = true;
    return () => { live.current = false; };
  }, []);

  useEffect(() => {
    let current = true;
    voices.engines().then(
      (r) => {
        if (!current) return;
        setUnread(null);
        // (what a check found stays, for what has not been updated since)
        setShown((was) => ({ ...r, engines: r.engines.map((e) => {
          const before = was?.engines.find((b) => b.kind === e.kind && b.version === e.version && !e.missing && !e.older);
          return before?.latest ? { ...e, latest: before.latest, bytes: before.bytes } : e;
        }) }));
      },
      (e) => {
        if (!current) return;
        // (not there on an older desktop: nothing to show, and nothing wrong)
        setUnread(isNotFound(e) ? null : errText(e));
        if (isNotFound(e)) setShown(null);
      },
    );
    return () => { current = false; };
  }, [stamp, tries]);

  const act = useCallback(async (what: string, ask: () => Promise<Engines>, done?: (r: Engines) => string | null) => {
    setDoing(what);
    try {
      const r = await ask();
      if (!live.current) return;
      setShown(r);
      setChecked(what === 'check');
      const said = done?.(r);
      if (said) {
        const next = r.applied === false ? ' A call is on: it is used once OAIY Voice is started again.' : '';
        toast.push({ kind: 'success', title: said, body: next || undefined });
      }
      onChanged?.();
    } catch (e) {
      if (live.current) toast.push({ kind: 'error', title: what === 'check' ? 'Could not check for updates' : 'That did not work', body: errText(e) });
    } finally {
      if (live.current) setDoing(null);
    }
  }, [onChanged, toast]);

  if (!shown) {
    return unread === null ? null : (
      <div className="speech-engines">
        <p className="card-reason" role="alert">Could not read the speech engines: {unread}</p>
        <button type="button" className="btn btn-secondary" onClick={() => setTries((n) => n + 1)}>
          <RefreshCw size={13} aria-hidden /> Try again
        </button>
      </div>
    );
  }
  const { engines, hears } = shown;
  const tinyasr = engines.find((e) => e.kind === 'tinyasr');
  const update = (e: SpeechEngine) => act(e.kind, () => voices.updateEngine(e.kind), (r) => {
    const now = r.engines.find((n) => n.kind === e.kind);
    return e.missing ? `${e.name} is installed` : `${e.name} ${now?.version ?? ''} is in use`;
  });
  const newest = checked && engines.every((e) => !e.latest && !e.error && !e.missing && !e.older);

  return (
    <div className="speech-engines">
      <fieldset className="voice-backend speech-hears" disabled={doing !== null} aria-describedby={`${id}-hears`}>
        <legend>Speech recognition</legend>
        <div>
          <label>
            <input type="radio" name={`${id}-hears`} checked={hears === 'tinyasr'} onChange={() => void act('hears', () => voices.chooseHearing('tinyasr'))} />
            <span>TinyASR<small>Writes capitals, punctuation, times and numbers</small></span>
          </label>
          <label>
            <input type="radio" name={`${id}-hears`} checked={hears === 'stt'} onChange={() => void act('hears', () => voices.chooseHearing('stt'))} />
            <span>STT.computer<small>Smaller · Can use WebGPU</small></span>
          </label>
        </div>
        <p id={`${id}-hears`}>
          {hears === 'stt' ? 'STT.computer hears callers by itself, in lower-case words.'
            : tinyasr?.missing ? `TinyASR is not downloaded yet, so STT.computer hears callers until it is (${megabytes(tinyasr.bytes)}).`
            : 'TinyASR hears callers on the CPU, and STT.computer catches the short words it misses, like a quick “yeah”.'}
        </p>
      </fieldset>
      <section aria-labelledby={`${id}-versions`}>
        <div className="speech-versions-head">
          <h4 id={`${id}-versions`}>Versions</h4>
          <button type="button" className="btn btn-ghost" disabled={doing !== null} onClick={() => void act('check', voices.checkEngines)}>
            <RefreshCw size={13} aria-hidden /> {doing === 'check' ? 'Checking…' : 'Check for updates'}
          </button>
        </div>
        <ul className="speech-versions">
          {engines.map((e) => (
            <li key={e.kind}>
              <span><strong>{e.name}</strong> {e.missing ? 'not downloaded' : e.older ? 'an earlier version' : e.version}<small>{DOES[e.kind]}</small></span>
              <span className="speech-versions-do">
                {e.error && <small className="speech-versions-error">{e.error}</small>}
                {(e.latest || e.missing || e.older) && (
                  <button type="button" className="btn btn-secondary" disabled={doing !== null} onClick={() => void update(e)}>
                    <Download size={13} aria-hidden /> {doing === e.kind ? 'Downloading and testing…' : e.missing ? `Download (${megabytes(e.bytes)})` : `Update to ${e.latest ?? e.version} (${megabytes(e.bytes)})`}
                  </button>
                )}
                {e.updated && (
                  <button
                    type="button"
                    className="btn-link"
                    disabled={doing !== null}
                    aria-label={`Go back to ${e.name} ${e.shipped}`}
                    onClick={() => void act(e.kind, () => voices.restoreEngine(e.kind), () => `${e.name} ${e.shipped} is in use`)}
                  >
                    Go back to {e.shipped}
                  </button>
                )}
              </span>
            </li>
          ))}
        </ul>
        <p className="form-hint" role="status">
          {newest ? 'These are the newest versions. ' : ''}
          Updates come from each project’s own repository. OAIY checks and tests one before using it, and OAIY Voice then starts again.
        </p>
      </section>
    </div>
  );
}
