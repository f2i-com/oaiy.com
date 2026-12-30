import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { optional, voices, type CallSpeakers } from './api';
import { useToast } from './Toasts';
import { useVisiblePoll } from './useVisiblePoll';

const errText = (e: unknown) => (e instanceof Error ? e.message : String(e));

/**
 * What answers calls: OAIY Voice, which writes down what the caller says for the Agent's model and speaks its reply, or
 * a model that hears the caller and speaks itself. It applies from the next call. Not shown on a desktop without it,
 * nor where there is no such model to choose.
 */
export default function CallSpeaker() {
  const toast = useToast();
  const id = useId();
  const [shown, setShown] = useState<CallSpeakers | null>(null);
  const [saving, setSaving] = useState(false);
  // What was asked before a choice says nothing of it: only the newest answer is shown.
  const asked = useRef(0);
  const take = useCallback(async (what: () => Promise<CallSpeakers | null>) => {
    const mine = ++asked.current;
    const r = await what();
    // (an answer that is not one, from a desktop that does not know of it, is none)
    if (mine === asked.current) setShown(Array.isArray(r?.models) ? r : null);
  }, []);
  useEffect(() => () => void (asked.current = -1), []);
  useVisiblePoll(() => {
    if (!saving) void take(() => optional(voices.speakers())).catch(() => {});
  }, 5_000);

  if (!shown || (!shown.models.length && !shown.chosen)) return null;
  const { chosen, models, loading } = shown;
  const choose = async (model: string) => {
    setSaving(true);
    try {
      await take(() => voices.chooseSpeaker(model));
    } catch (e) {
      toast.push({ kind: 'error', title: 'Not chosen', body: errText(e) });
    } finally {
      setSaving(false);
    }
  };
  const here = models.find((m) => m.name === chosen);
  const busy = loading?.model === chosen && !loading.failed;
  const failed = loading?.model === chosen ? loading.failed : null;

  return (
    <fieldset className="voice-backend call-speaker" disabled={saving} aria-describedby={`${id}-help`}>
      <legend>Who talks to callers</legend>
      <div>
        <label>
          <input type="radio" name={id} checked={!chosen} onChange={() => void choose('')} />
          <span>OAIY Voice<small>Your Agent’s model answers, in the voice below</small></span>
        </label>
        {(here || !chosen ? models : [...models, { name: chosen, loaded: false }]).map((m) => (
          <label key={m.name}>
            <input type="radio" name={id} checked={m.name === chosen} onChange={() => void choose(m.name)} />
            <span>{m.name}<small>Listens and speaks itself, in its own voice</small></span>
          </label>
        ))}
      </div>
      <p id={`${id}-help`} role="status">
        {!chosen ? 'A model that listens and speaks itself also hears how things are said. It has one voice of its own, and stays in your graphics card’s memory.'
          : !here ? `${chosen} is not in Engines any more, or the engines are not running: OAIY Voice answers calls.`
          : here.loaded ? 'Ready: it answers from the next call. OAIY Voice still writes down what callers say, and takes over if the model stops.'
          : busy ? 'Loading, which can take a minute or two. Until then OAIY Voice answers calls.'
          : failed ? `It did not load: ${failed.replace(/[.\s]+$/, '')}. OAIY Voice answers calls.`
          : 'It is not loaded, so OAIY Voice answers calls.'}
        {here && !here.loaded && !busy && (
          <>
            {' '}
            <button type="button" className="btn-link" onClick={() => void choose(chosen)}>
              {failed ? 'Try again' : 'Load it now'}
            </button>
          </>
        )}
      </p>
    </fieldset>
  );
}
