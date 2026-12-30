import { useEffect, useId, useRef, useState } from 'react';
import { Square, Volume2 } from 'lucide-react';
import { voices, type CallSpeakers, type SpeakerVoice as Voice } from './api';
import { usePreview } from './usePreview';
import { VoiceList, VoiceSlider } from './VoiceList';

/** How long the slider rests before what it says is saved (and heard, where asked for). */
const SAVE_AFTER_MS = 400;

/**
 * A pitch in words. (Not in semitones: a voice's recording is moved by so many, and the model then speaks nearer to how it
 * would have, a deep voice most of all.)
 */
function sayPitch(by: number, pitches: number[]): string {
  if (by === 0) return 'As it comes';
  const way = by < 0 ? 'lower' : 'higher';
  return by === pitches[0] || by === pitches[pitches.length - 1] ? `Much ${way}` : way[0].toUpperCase() + way.slice(1);
}

/**
 * The voice a model that hears and speaks itself has on calls: chosen, heard before it is, and made lower or higher.
 * What is heard is a recording of the model speaking so: it needs no model loaded, and disturbs no call.
 */
export default function SpeakerVoice({ shown, onChoose, onFail }: {
  shown: CallSpeakers & Required<Pick<CallSpeakers, 'voice' | 'voices' | 'pitches'>>;
  /** Keeps a voice; settles once it is kept, or was not. */
  onChoose: (voice: Voice) => Promise<void>;
  onFail: (title: string, e: unknown) => void;
}) {
  const id = useId();
  const { pitches } = shown;
  // Shown as it was pressed or moved to, until the desktop has kept it so.
  const [draft, setDraft] = useState<Voice | null>(null);
  const [hearEach, setHearEach] = useState(true);
  const { speaking, hear, stop } = usePreview((e) => onFail('Could not be heard', e));
  const waiting = useRef<{ timer: number; save: () => void } | null>(null);
  const voice = draft ?? shown.voice;

  const flush = () => {
    const w = waiting.current;
    waiting.current = null;
    if (w) window.clearTimeout(w.timer);
    w?.save();
  };
  const last = useRef(flush);
  last.current = flush;
  // (what the slider rested on is kept, also when the page is left at once)
  useEffect(() => () => last.current(), []);

  const say = (v: Voice) => void hear(v.name, () => voices.hearSpeaker(v));
  const keep = (next: Voice) => void onChoose(next).finally(() => setDraft((d) => (d === next ? null : d)));
  const choose = (name: string) => {
    if (waiting.current) window.clearTimeout(waiting.current.timer);
    waiting.current = null;
    stop();
    const next = { name, pitch: 0 };
    setDraft(next);
    keep(next);
  };
  const pitch = (by: number) => {
    const next = { name: voice.name, pitch: by };
    setDraft(next);
    if (waiting.current) window.clearTimeout(waiting.current.timer);
    const timer = window.setTimeout(() => {
      flush();
      if (hearEach) say(next);
    }, SAVE_AFTER_MS);
    waiting.current = { timer, save: () => keep(next) };
  };

  return (
    <div className="lw-voice speaker-voice" role="group" aria-label={`How ${shown.chosen} sounds`}>
      <VoiceList
        groups={[
          ['Female', shown.voices.filter((v) => v.gender === 'female')],
          ['Male', shown.voices.filter((v) => v.gender === 'male')],
        ]}
        chosen={voice.name}
        speaking={speaking}
        onChoose={choose}
        onHear={(name) => say(name === voice.name ? voice : { name, pitch: 0 })}
        onStop={stop}
      />
      <div className="lw-adjust" role="group" aria-labelledby={`${id}-adjust`}>
        <div className="lw-adjust-head">
          <h4 id={`${id}-adjust`}>Adjust {voice.name}</h4>
          <label className="lw-each">
            <input type="checkbox" checked={hearEach} onChange={(e) => setHearEach(e.target.checked)} />
            Hear each change
          </label>
        </div>
        <VoiceSlider
          label="Pitch"
          ends={['Lower', 'Higher']}
          says={sayPitch(voice.pitch, pitches)}
          min={pitches[0]}
          max={pitches[pitches.length - 1]}
          step={pitches[1] - pitches[0]}
          value={voice.pitch}
          onChange={pitch}
        />
        <div className="lw-actions">
          <button type="button" className="btn btn-ghost" onClick={() => (speaking === voice.name ? stop() : say(voice))}>
            {speaking === voice.name ? <><Square size={12} aria-hidden /> Stop</> : <><Volume2 size={14} aria-hidden /> Hear it</>}
          </button>
        </div>
        <p className="form-hint">Saved as you change it, and used from the next call. How fast it speaks, and with how much feeling, is up to the model.</p>
      </div>
    </div>
  );
}
