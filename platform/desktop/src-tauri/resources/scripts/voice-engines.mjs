// The lightweight engines on the CPU, each a WebAssembly module that can reach nothing but what it is handed: no file,
// no network, no part of this program. That is what lets a newer one be taken from its repository without a new OAIY.
import { gunzipSync } from 'node:zlib';
import { made } from './voice-assets.mjs';
import { performer } from './voice-effects.mjs';

export const rate = 24000;

// The short words of a conversation, said alone, are the hardest to hear: with
// nothing around them the recogniser tries eight more ways, up to a second or
// two, and a caller's "yeah" over a reply waits for it. Told to expect them it
// settles at once (typically 0.1 s). Words that sound like others a caller may
// say ("right" and "wait", "great" and "three") are left out on purpose.
const expected = ['okay', 'yeah', 'yep', 'yup', 'oh', 'mhm', 'mm', 'hmm', 'uhhuh', 'um', 'uh', 'wait', 'stop',
  'no', 'hello', 'hang', 'hold', 'sorry', 'actually', 'what', 'excuse'];
// An expected word heard less surely than this may be another one ("stop" on a
// noisy line): the recording is heard again without the list.
const unsure = 0.1;

// The recogniser spells by sound: "o okay great", "o k", "m mm", "uhhuh". Write
// these as people do. A call goes on over an "okay" or "mm-hmm", and OAIY, the
// phone plugin and the transcript all know them by their usual spelling.
export function spelled(text) {
  if (/^m+(?: m+)+$/.test(text)) return 'mm-hmm';
  return text.replace(/\bo o?k(?:ay)?\b/g, 'okay').replace(/\b(?:uhhuh|uh huh)(?: huh)?\b/g, 'uh-huh');
}

// stt.computer's recogniser, or tts.computer's voice.
async function computer(kind, [bytes, overlay]) {
  const stt = kind === 'stt';
  const { instance: { exports: w } } = await WebAssembly.instantiate(bytes, {});
  const put = data => {
    const ptr = w[kind + '_alloc'](data.length);
    new Uint8Array(w.memory.buffer, ptr, data.length).set(data);
    return [ptr, data.length];
  };
  const take = field => Buffer.from(new Uint8Array(w.memory.buffer, w[field + '_ptr'](), w[field + '_len']()));
  const check = result => {
    if (result < 0) throw new Error(kind + ' could not process the input');
    return result;
  };
  if (stt) {
    const plain = check(w.stt_new(0, 0, 0, 0));
    const told = check(w.stt_new(0, 0, 0, 0));
    check(w.stt_set_word_hints(told, ...put(Buffer.from(JSON.stringify(expected)))));
    const hear = (handle, wav) => {
      check(w.stt_transcribe_wav(handle, ...put(wav)));
      const heard = JSON.parse(take('stt_json').toString('utf8'));
      if (typeof heard.text !== 'string') throw new Error('Invalid transcript');
      return heard;
    };
    return wav => {
      const heard = hear(told, wav);
      const doubtful = heard.words?.some(({ word, confidence }) => confidence < unsure && expected.includes(word));
      return spelled((doubtful ? hear(plain, wav) : heard).text);
    };
  }
  const handle = check(w.tts_new(...put(Buffer.from(JSON.stringify('female')))));
  check(w.tts_load_overlay(handle, ...put(overlay)));
  const perform = performer(w, handle, put, check);
  let voice;
  return ({ text, script, settings }) => {
    if (settings !== voice) {
      check(w.tts_configure(handle, ...put(Buffer.from(settings))));
      voice = settings;
    }
    if (script) return perform(text);
    check(w.tts_speak_wav(handle, ...put(Buffer.from(text))));
    const wav = take('tts_bytes');
    if (wav.length <= 44 || wav.readUInt32LE(24) !== rate || wav.toString('ascii', 36, 40) !== 'data') {
      throw new Error('Invalid speech audio');
    }
    return wav.subarray(44);
  };
}

// Silence before and after what TinyASR is given: without it a "yes" alone, cut close, was heard as nothing.
const around = 0.3 * 16000;
// The short answers it hears as nothing all the same ("yeah" 11 times of 13, "stop" 7), and stt.computer hears. Only
// these are taken from there: it makes a word of a hum or a breath, which TinyASR rightly leaves out.
const answers = new Set(['yeah', 'yes', 'yep', 'yup', 'okay', 'no', 'stop', 'wait', 'hello', 'sorry', 'what', 'hang on', 'hold on']);

// The samples of a WAV that isRecording let through: 16 kHz, mono, 16 bits.
function samples(bytes) {
  // (a Buffer arrives in a worker as the plain bytes it is made of)
  const wav = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.length);
  let at = 12;
  while (wav.toString('ascii', at, at + 4) !== 'data') at += 8 + wav.readUInt32LE(at + 4) + (wav.readUInt32LE(at + 4) & 1);
  const length = wav.readUInt32LE(at + 4) >> 1;
  const sound = new Float32Array(length + 2 * around);
  for (let i = 0; i < length; i++) sound[around + i] = wav.readInt16LE(at + 8 + 2 * i) / 32768;
  return sound;
}

async function tinyasr([wasm, model, voices]) {
  const { instance: { exports: w } } = await WebAssembly.instantiate(wasm, { env: { now: () => performance.now() / 1000 } });
  const put = data => {
    const ptr = w.tinyasr_alloc(data.length);
    new Uint8Array(w.memory.buffer, ptr, data.length).set(data);
    return [ptr, data.length];
  };
  const text = ptr => {
    const bytes = new Uint8Array(w.memory.buffer, ptr);
    return Buffer.from(bytes.subarray(0, bytes.indexOf(0))).toString('utf8');
  };
  const why = w.tinyasr_alloc(512);
  const files = [model, voices].map(file => put(gunzipSync(file)));
  const loaded = w.tinyasr_load(...files.flat(), why, 512);
  for (const file of files) w.tinyasr_dealloc(...file);
  if (!loaded) throw new Error('TinyASR: ' + text(why));
  const [english] = put(Buffer.from('en\0'));
  return wav => {
    const heard = w.tinyasr_file_new(loaded, english, 0, why, 512);
    if (!heard) throw new Error('TinyASR: ' + text(why));
    const sound = samples(wav);
    const [ptr, length] = put(new Uint8Array(sound.buffer));
    w.tinyasr_file_push(heard, ptr, sound.length);
    w.tinyasr_file_finish(heard);
    w.tinyasr_dealloc(ptr, length);
    const words = [];
    try {
      for (let next; (next = w.tinyasr_file_next(heard));) words.push(...JSON.parse(text(next)).map(word => word.text.trim()));
    } finally { w.tinyasr_file_free(heard); }
    // (an utterance it takes to be unfinished ends in "...": where it ends is the call's to say)
    return words.join(' ').replace(/\s*(?:\.\.\.|…)$/, '');
  };
}

const plain = heard => heard.toLowerCase().replace(/[^a-z' ]/g, '').trim();

// An engine by its kind: 'stt', 'tts', or 'tinyasr' with stt.computer behind it for the short answers.
export async function engine(dir, kind) {
  if (kind !== 'tinyasr') return made(dir, kind, files => computer(kind, files), { cpu: true });
  const [first, second] = [await made(dir, kind, tinyasr), await engine(dir, 'stt')];
  return wav => {
    const heard = first(wav);
    if (heard) return heard;
    const short = second(wav);
    return answers.has(plain(short)) ? short : '';
  };
}
