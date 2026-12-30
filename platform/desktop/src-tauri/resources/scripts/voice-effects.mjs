// What the voice does besides say words: "[laugh]", "[sigh=long]", "[whisper] It
// is a surprise.", "[pause=300ms]", a song. tts.computer performs these tags in
// the voice that is speaking (its README, "Laughter & Vocal Sounds"). Text comes
// from people and models, so only the tags known here reach the engine, each
// within limits. The engine reads out a tag it does not know, so those go, and so
// do its tags for other speakers: the voice is the person's choice.
import { readFileSync } from 'node:fs';

const effects = JSON.parse(readFileSync(new URL('./voice-effects.json', import.meta.url), 'utf8'));
const bare = name => name.toLowerCase().replace(/[^a-z0-9]/g, '');
const named = list => new Map(list.flatMap(({ name, also }) => [name, ...also].map(other => [bare(other), name])));
const sounds = named(effects.sounds);
const deliveries = named(effects.deliveries);
const laughing = ['laughing', 'chuckling', 'giggling'];

const strengths = /^(?:faint|tiny|soft|gentle|quiet|small|light|medium|strong|loud|big|hard|max|full|huge|\d*\.?\d+%?)$/;
const lengths = /^(?:short|brief|quick|long|verylong|x?\d*\.?\d+x?)$/;
const adverbs = { softly: 'soft', quietly: 'quiet', lightly: 'light', gently: 'gentle', loudly: 'loud', briefly: 'brief' };
const dials = /^(speed|rate|tempo|pitch|expr|expressiveness|laughter|vibrato|creak|breathiness|roughness|warmth|pauses)=([+-]?\d*\.?\d+(?:st|hz|%)?)$/;

const longestSound = 6000, longestPause = 2000, longestSong = 64, mostEffects = 40;

function milliseconds(value, most) {
  const [, number, unit] = /^(\d*\.?\d+)(ms|s|sec)$/.exec(value) ?? [];
  return number && Math.min(most, Math.max(50, Math.round(number * (unit === 'ms' ? 1 : 1000))));
}

// "strong", "long" or "2s" after a sound's name, as the engine takes it.
function manner(part) {
  const [, key, given] = /^(?:([a-z]+)[=:])?(.+)$/.exec(part);
  const value = adverbs[given] ?? given;
  const kind = { intensity: 'intensity', strength: 'intensity', level: 'intensity', length: 'length', len: 'length',
    x: 'length', duration: 'duration', dur: 'duration', for: 'duration', time: 'duration' }[key];
  if (key && !kind) return;
  const ms = milliseconds(kind === 'duration' && !Number.isNaN(Number(value)) ? value + 's' : value, longestSound);
  if (ms) return kind && kind !== 'duration' ? undefined : 'duration=' + ms + 'ms';
  if (kind !== 'length' && kind !== 'duration' && strengths.test(value)) return 'intensity=' + value;
  if (kind !== 'intensity' && kind !== 'duration' && lengths.test(value)) return 'length=' + value;
}

// One tag's words as the engine takes them, and the deliveries it leaves on:
// undefined where any of them is not known.
function tag(words, on) {
  const inner = words.trim().toLowerCase();
  const whole = sounds.get(bare(inner));
  if (whole && !inner.startsWith('/')) return { text: '[' + whole + ']', on };
  const parts = inner.replace(/\s*([=:])\s*/g, '$1').split(/[\s,;]+/).filter(Boolean);
  const out = [];
  for (let at = 0; at < parts.length; at++) {
    const part = parts[at];
    const [, name, value] = /^([^=:]+)(?:[=:](.+))?$/.exec(part) ?? [];
    if (!name) return;
    if (part.startsWith('/')) {
      // One delivery ended. The engine knows an end for two kinds, so begin again with what is left.
      const ended = deliveries.get(bare(part));
      on = on.filter(style => style !== ended && !(laughing.includes(ended) && (laughing.includes(style) || style.startsWith('laughter='))));
      if (!ended) on = [];
      out.push('reset', ...on);
    } else if (['reset', 'normal', 'default'].includes(part)) {
      on = [];
      out.push('reset');
    } else if (['pause', 'break', 'wait', 'silence'].includes(name)) {
      const given = value ?? (/^\d/.test(parts[at + 1] ?? '') ? parts[++at] : '300ms');
      const ms = milliseconds(/^[\d.]+$/.test(given) ? given + (Number(given) <= 15 ? 's' : 'ms') : given, longestPause);
      if (!ms) return;
      out.push('pause=' + ms + 'ms');
    } else if (sounds.has(bare(name))) {
      const how = value === undefined ? [] : [manner(value)];
      while (at + 1 < parts.length && manner(adverbs[parts[at + 1]] ?? parts[at + 1])) how.push(manner(parts[++at]));
      if (how.includes(undefined)) return;
      const sound = sounds.get(bare(name));
      // ("inhale" alone is the engine's small breath between phrases, which takes no manner)
      out.push(sound === 'inhale' && how.length ? 'breathin' : sound, ...how);
    } else if (!value && deliveries.has(bare(name))) {
      const style = deliveries.get(bare(name));
      on = [...on.filter(other => other !== style), style];
      out.push(style);
    } else if (dials.test(part.replace(':', '='))) {
      const dial = part.replace(':', '=');
      on = [...on.filter(other => !other.startsWith(name + '=')), dial];
      out.push(dial);
    } else return;
  }
  // (joined without spaces, so that no phrase is cut inside a tag)
  return out.length ? { text: '[' + out.join(',') + ']', on } : undefined;
}

// A song's notes ("C4:1=Hap- C4:0.5=py"), no more and no longer than a verse.
// Where one is not a note the engine drops the whole song.
function song(how, notes) {
  const bpm = Math.min(240, Math.max(60, Number(/(?:bpm|tempo)\s*=\s*(\d+)/i.exec(how)?.[1] ?? 100)));
  const kept = [];
  let beats = 0;
  for (const note of notes.trim().split(/\s+/)) {
    const [, pitch, length = '1', word] = /^([A-Ga-gR][#b]?-?\d?):?(\d*\.?\d+)?(=[\p{L}'’~+-]*[.,!?]*)?$/u.exec(note) ?? [];
    if (!pitch) return '';
    const held = Math.min(8, Number(length));
    if ((beats += held) > longestSong) break;
    kept.push(pitch + ':' + held + (word ?? ''));
  }
  return kept.length ? '[sing,bpm=' + bpm + '] ' + kept.join(' ') + ' [/sing]' : '';
}

/**
 * `text` as what is spoken one after another: `{ text, script }`, `script` where
 * the engine is to perform its tags. Each is short, which bounds the work left
 * when a caller interrupts. The first sentence goes on its own, to be heard while
 * the rest is made (not at the dot of "Dr." or "p.m."). A delivery lasts until
 * "[reset]", across phrases, and no longer than the text.
 */
export function phrases(text) {
  const said = [];
  let on = [], count = 0;
  const within = () => ++count <= mostEffects;
  const say = phrase => {
    const line = phrase.trim();
    const before = on;
    let script = before.length > 0;
    for (const [, words] of line.matchAll(/\[([^\]]*)\]/g)) {
      script = true;
      on = tag(words, on)?.on ?? on;
    }
    // (tags that only change the delivery of nothing are not a phrase)
    if (/[\p{L}\p{N}]/u.test(line.replace(/\[([^\]]*)\]/g, (_, words) => words.split(/[,=]/).some(word => sounds.has(bare(word))) ? 'x' : ''))) {
      said.push({ text: (before.length ? '[' + before.join(',') + '] ' : '') + line, script });
    }
  };
  for (const part of text.split(/(\[sing\b[^\]]*\][^[]*(?:\[\/sing\]|$))/i)) {
    const [, how, notes] = /^\[(sing\b[^\]]*)\]([^[]*)/i.exec(part) ?? [];
    if (how) {
      const sung = within() && song(how, notes);
      if (sung) said.push({ text: sung, script: true });
      continue;
    }
    let state = on;
    let line = part.replace(/\[([^\]]*)\]/g, (_, words) => {
      const known = tag(words, state);
      if (!known || !within()) return ' ';
      state = known.on;
      return ' ' + known.text + ' ';
    }).replace(/\s+/g, ' ').trim();
    const opening = !said.length && /^.{20,235}?[a-z]{4}[.?!](?= [A-Z[])/.exec(line)?.[0];
    if (opening) {
      say(opening);
      line = line.slice(opening.length).trimStart();
    }
    while (line.length > 240) {
      const first = line.slice(0, 240);
      const end = Math.max(first.lastIndexOf('. '), first.lastIndexOf('? '), first.lastIndexOf('! '));
      const cut = end >= 40 ? end + 1 : first.lastIndexOf(' ') > 0 ? first.lastIndexOf(' ') : 240;
      say(line.slice(0, cut));
      line = line.slice(cut).trimStart();
    }
    if (line) say(line);
  }
  return said;
}

// The engine levels a script by its loudest moment, up to this gain, and plain
// speech not at all: a sentence with a laugh came out 5 dB louder than the ones
// around it. Made this quietly it always has the whole gain, which is undone.
const quiet = 0.2, fullGain = 3.2;
// A whisper is much quieter than the voice it belongs to, and lost on a phone line.
const whispered = 0.04;

/** The engine `w`'s voice performing a phrase with tags: 16-bit samples as loud as its plain speech. Both hosts use it (on the CPU: a line takes 0.1 s). */
export function performer(w, handle, put, check) {
  const volume = level => check(w.tts_configure(handle, ...put(Buffer.from(JSON.stringify({ volume: level })))));
  return text => {
    volume(quiet);
    try {
      check(w.tts_speak_script(handle, ...put(Buffer.from(text))));
    } finally {
      volume(1);
    }
    const samples = new Float32Array(w.memory.buffer, w.tts_samples_ptr(), w.tts_samples_len());
    let gain = 1 / (quiet * fullGain);
    if (/^\[[^\]]*\bwhisper\b/.test(text)) {
      let power = 0, peak = 0;
      for (const sample of samples) {
        power += sample * sample;
        peak = Math.max(peak, Math.abs(sample));
      }
      const loudness = Math.sqrt(power / samples.length) * gain;
      if (loudness > 0) gain *= Math.max(1, Math.min(whispered / loudness, 0.9 / (peak * gain)));
    }
    const pcm = Buffer.alloc(samples.length * 2);
    for (let i = 0; i < samples.length; i++) {
      const sample = samples[i] * gain, over = Math.abs(sample) - 0.9;
      pcm.writeInt16LE(Math.round(32767 * (over > 0 ? Math.sign(sample) * (0.9 + 0.1 * Math.tanh(over / 0.1)) : sample) || 0), i * 2);
    }
    return pcm;
  };
}
