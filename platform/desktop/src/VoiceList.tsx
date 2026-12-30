import { useId, type CSSProperties } from 'react';
import { Square, Volume2 } from 'lucide-react';

export interface ListedVoice {
  name: string;
  about?: string;
}

/** Voices to choose one of, in titled groups, each with a button that has it heard. */
export function VoiceList({ groups, chosen, speaking, mute, onChoose, onHear, onStop }: {
  groups: [title: string, voices: ListedVoice[]][];
  chosen: string;
  /** What is being heard (`usePreview`). */
  speaking: string | null;
  /** None can be heard now. */
  mute?: boolean;
  onChoose: (name: string) => void;
  onHear: (name: string) => void;
  onStop: () => void;
}) {
  const id = useId();
  return (
    <div className="lw-voices" role="radiogroup" aria-label="Voice">
      {groups.filter(([, list]) => list.length > 0).map(([title, list]) => (
        <div key={title} className="lw-group" role="group" aria-labelledby={`${id}-${title}`}>
          <h4 id={`${id}-${title}`}>{title}</h4>
          <ul>
            {list.map((v) => (
              <li key={v.name} className={v.name === chosen ? 'is-chosen' : undefined}>
                <label>
                  <input type="radio" name={`${id}-voice`} checked={v.name === chosen} onChange={() => onChoose(v.name)} />
                  <span>
                    <strong title={v.name}>{v.name}</strong>
                    <small>{v.about}</small>
                  </span>
                </label>
                <button
                  type="button"
                  className="icon-button"
                  disabled={mute}
                  title={speaking === v.name ? 'Stop' : `Hear ${v.name}`}
                  aria-label={speaking === v.name ? `Stop ${v.name}` : `Hear ${v.name}`}
                  onClick={() => (speaking === v.name ? onStop() : onHear(v.name))}
                >
                  {speaking === v.name ? <Square size={12} aria-hidden /> : <Volume2 size={14} aria-hidden />}
                </button>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </div>
  );
}

/** One thing about a voice that can be changed. The line is filled from 0, the voice as it comes, to where it is. */
export function VoiceSlider({ label, ends, says, min, max, step, value, onChange }: {
  label: string;
  /** What its two ends are. */
  ends: [string, string];
  /** What it says of where it is. */
  says: string;
  min: number;
  max: number;
  step: number;
  value: number;
  onChange: (value: number) => void;
}) {
  const id = useId();
  const at = (v: number) => `${((v - min) / (max - min)) * 100}%`;
  return (
    <div className="lw-slider">
      <label htmlFor={id}>{label}</label>
      <output htmlFor={id} aria-hidden="true">{says}</output>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        aria-valuetext={says.replace('−', 'minus ')}
        style={{ '--from': at(Math.min(0, value)), '--to': at(Math.max(0, value)) } as CSSProperties}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      <span aria-hidden="true">{ends[0]}</span>
      <span aria-hidden="true">{ends[1]}</span>
    </div>
  );
}
