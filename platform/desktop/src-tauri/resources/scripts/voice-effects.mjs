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

// In milliseconds; `longest` is all the effects of one text together.
const longestSound = 6000, longestPause = 2000, longest = 30000;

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

// About how long a sound lasts, asked for in that manner.
function lasts(how) {
  const asked = Object.fromEntries(how.map(part => part.split('=')));
  if (asked.duration) return parseInt(asked.duration);
  const times = { short: 0.6, brief: 0.6, quick: 0.6, long: 1.6, verylong: 2.4 }[asked.length] ?? Number(asked.length?.replace(/x/g, '') ?? 1);
  return 1500 * Math.min(4, Math.max(0.25, times));
}

// One tag's words as the engine takes them, the deliveries it leaves on and how
// long it lasts: undefined where any of them is not known.
function tag(words, on) {
  const inner = words.trim().toLowerCase();
  const whole = sounds.get(bare(inner));
  if (whole && !inner.startsWith('/')) return { text: '[' + whole + ']', on, ms: lasts([]) };
  if (bare(inner) === 'sing') return;
  let length = 0;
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
      length += ms;
      out.push('pause=' + ms + 'ms');
    } else if (sounds.has(bare(name))) {
      const how = value === undefined ? [] : [manner(value)];
      while (at + 1 < parts.length && manner(adverbs[parts[at + 1]] ?? parts[at + 1])) how.push(manner(parts[++at]));
      if (how.includes(undefined)) return;
      length += lasts(how);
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
  const text = '[' + out.join(',') + ']';
  return out.length && text.length <= 200 ? { text, on, ms: length } : undefined;
}

const singing = /\[\s*sing(?:[\s,;]+[a-z]+\s*[=:]\s*[^\s,;\]]+)*\s*\]/i, sung = /\[\s*\/\s*sing\s*\]/i;
const aNote = /^([A-Ga-gR][#b]?-?\d?):?(\d*\.?\d+)?(?:=(\S*))?$/;
// A note's syllable as the engine takes it: letters, and what ends a phrase.
const syllable = word => word.replace(/[^\p{L}'’~+.,!?-]/gu, '').replace(/[.,!?]+(?=.*\p{L})/gu, '');

// A song's notes ("C4:1=Hap- C4:0.5=py") at the start of `words`, no more than
// fit, and what comes after them. Where one is not a note the engine drops the
// whole song, so it ends there, and words that are no song are said.
function song(how, words) {
  const bpm = Math.min(240, Math.max(60, Number(/(?:bpm|tempo)\s*[=:]\s*(\d+)/i.exec(how)?.[1] ?? 100)));
  const kept = [];
  let ms = 0, end = 0, full = false, letters = [];
  for (const { 0: part, index } of words.matchAll(/\[[^\]]*\]|[^\s[]+/g)) {
    const said = part.replace(/["“”*_`|]+/g, '');
    // (a tag, a bar "|" or a dash between the notes does not end them)
    if (part.startsWith('[')) continue;
    if (!/[\p{L}\p{N}]/u.test(said)) {
      if (kept.length) end = index + part.length;
      continue;
    }
    const [, pitch, length = '1', word = ''] = aNote.exec(said) ?? [];
    if (!pitch) break;
    // ("A" is a note between notes, and a word before words)
    if (!/[\d=]/.test(said)) {
      letters.push(pitch + ':1');
      continue;
    }
    for (const note of [...letters, pitch + ':' + Math.min(8, Number(length)) + (syllable(word) && '=' + syllable(word))]) {
      const beats = Number(/:([\d.]+)/.exec(note)[1]);
      full ||= ms + beats * 60000 / bpm > longest;
      if (full) break;
      ms += beats * 60000 / bpm;
      kept.push(note);
    }
    letters = [];
    end = index + part.length;
  }
  return {
    text: kept.length ? '[sing,bpm=' + bpm + '] ' + kept.join(' ') + ' [/sing]' : '',
    ms,
    // (a note further on is not read out either)
    rest: words.slice(end).replace(/\[[^\]]*\]|[^\s[]+/g, part => (/=|:.*\d/.test(part) && aNote.test(part) ? '' : part)),
  };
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
  let on = [], lasted = 0;
  const within = ms => lasted + ms <= longest && ((lasted += ms), true);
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
  const speak = part => {
    let state = on;
    let line = part.replace(/\[([^\]]*)\]/g, (_, words) => {
      const known = tag(words, state);
      if (!known || !within(known.ms)) return ' ';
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
  };
  for (let left = text; ;) {
    const begun = singing.exec(left);
    speak(begun ? left.slice(0, begun.index) : left);
    if (!begun) return said;
    const after = left.slice(begun.index + begun[0].length);
    const next = singing.exec(after)?.index ?? after.length;
    const ended = sung.exec(after.slice(0, next));
    const { text: notes, ms, rest } = song(begun[0], after.slice(0, ended?.index ?? next));
    if (notes && within(ms)) said.push({ text: notes, script: true });
    left = rest + ' ' + after.slice(ended ? ended.index + ended[0].length : next);
  }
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
