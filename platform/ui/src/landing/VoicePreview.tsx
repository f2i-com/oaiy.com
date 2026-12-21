import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, AudioLines, Pause, Play, RotateCcw } from 'lucide-react';
import './voice-preview.css';

// Rendered by the lightweight Serena model at 24 kHz. The word offsets
// come from transcribing this same recording with the small Conformer.
const sample = new URL('./serena-booking.wav', import.meta.url).href;
const duration = 4.165;
const caption = 'Thanks for calling. I can help you book an appointment. What day works for you?'.split(' ');
const starts = [0.08, 0.4, 0.56, 1.2, 1.32, 1.52, 1.72, 1.88, 2.08, 2.16, 2.96, 3.2, 3.44, 3.76, 3.92];
const peaks = [6, 30, 56, 56, 44, 23, 25, 11, 26, 27, 11, 17, 33, 60, 56, 45, 38, 32, 21, 18, 9, 6, 6, 6, 6, 6, 43, 54, 15, 42, 64, 37, 28, 69, 54, 10, 10, 51, 50, 23, 56, 48, 14, 38, 47, 38, 8, 11, 30, 53, 54, 44, 19, 35, 35, 24, 15, 15, 6, 6, 6, 6, 6, 13, 52, 60, 21, 6, 27, 69, 65, 48, 39, 66, 54, 14, 21, 27, 13, 23, 48, 45, 39, 54, 49, 34, 18, 6];

function Greeting() {
  const audio = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [captions, setCaptions] = useState(false);
  const position = useRef(0);

  const seek = (seconds: number) => {
    position.current = seconds;
    setTime(seconds);
    if (audio.current && !captions) audio.current.currentTime = seconds;
  };

  useEffect(() => {
    if (!playing) return;
    const player = audio.current!;
    let frame = 0;
    let last = performance.now();
    let progress = last;
    let cancelled = false;
    // Some webviews never settle play() when there's no sound device.
    // Keep the greeting readable and let the visitor seek in either mode.
    if (!captions) {
      void player.play().catch(() => { if (!cancelled) setCaptions(true); });
    }
    const tick = (now: number) => {
      const next = captions ? position.current + (now - last) / 1000 : player.currentTime;
      last = now;
      if (!captions && next !== position.current) progress = now;
      if (!captions && now - progress > 3000) {
        setCaptions(true);
        return;
      }
      const end = next >= duration || (!captions && player.ended);
      position.current = end ? duration : next;
      setTime(position.current);
      if (end) setPlaying(false);
      else frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      cancelAnimationFrame(frame);
      player.pause();
    };
  }, [playing, captions]);

  const toggle = () => {
    if (!playing && position.current >= duration) seek(0);
    setPlaying(value => !value);
  };
  const ended = time >= duration - 0.001 && !playing;
  return (
    <div className="voice-sample">
      <audio src={sample} ref={audio} preload="none" onError={() => setCaptions(true)} />
      <div className="voice-meta"><AudioLines size={19} aria-hidden /> Serena <span>English · 24 kHz</span></div>
      <div className="voice-player">
        <button type="button" aria-label={playing ? 'Pause greeting' : ended ? 'Replay greeting' : 'Play greeting'} onClick={toggle}>
          {playing ? <Pause fill="currentColor" size={19} /> : ended ? <RotateCcw size={20} /> : <Play fill="currentColor" size={19} />}
        </button>
        <div className="voice-wave">
          {peaks.map((height, index) => (
            <i key={index} aria-hidden style={{height: height + '%'}} className={index / peaks.length < time / duration ? 'heard' : ''} />
          ))}
          <input type="range" min="0" max={duration} step="0.005" value={time} aria-label="Greeting position"
            aria-valuetext={time.toFixed(1) + ' of 4.2 seconds'}
            onChange={e => seek(+e.target.value)} />
        </div>
        <span>{Math.min(time, duration).toFixed(1)}s</span>
      </div>
      <blockquote>
        {caption.map((word, index) => (
          <span key={index} className={playing && starts[index] <= time && time < (starts[index + 1] ?? duration) ? 'current' : ''}>{word} </span>
        ))}
      </blockquote>
      {captions && <p role="status" className="voice-silent">Captions only · <a href={sample} download>Download the recording</a></p>}
    </div>
  );
}

export default function VoicePreview() {
  return (
    <section id="voice" className="site-width voice-preview" aria-labelledby="voice-heading">
      <div className="voice-intro">
        <p className="oaiy-kicker">OAIY Voice</p>
        <h2 id="voice-heading">Hear your receptionist.</h2>
        <p>Pair your phone with <a href="https://aokie.com/">Aokie</a> and let OAIY answer in English. Lightweight speech runs locally on WebGPU and switches to CPU if needed. Choose CPU only to keep your GPU free.</p>
        <div className="voice-links">
          <a href="/tts/">Try text to speech <ArrowUpRight size={15} /></a>
          <a href="/stt/">Try transcription <ArrowUpRight size={15} /></a>
        </div>
      </div>
      <Greeting />
    </section>
  );
}
