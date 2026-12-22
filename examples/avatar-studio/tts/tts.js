// Auto-generated ES module loader for tts.wasm (tts.computer).
// Note: tts.wasm is also 100% self-contained (zero imports, JS glue embedded inside tts_glue_ptr/tts_glue_len).

// Embedded JavaScript SDK for TTS (tts.computer).
// Compiled directly inside `tts.wasm` (`tts_glue_ptr` / `tts_glue_len`) so a single `.wasm`
// file contains its own complete JS bindings with zero external glue dependencies.
//
// Evaluated via `Function("wasm", code)(instance.exports)` -> `{ TTS, SpeechStream, encodeWav }`.

const enc = new TextEncoder();
const dec = new TextDecoder();

function bindTTS(w) {
  if (!w || !w.memory || typeof w.tts_new !== "function") {
    throw new Error("Invalid TTS WebAssembly exports object");
  }

  const writeUtf8 = (str) => {
    const bytes = enc.encode(String(str));
    if (bytes.length === 0) return [0, 0];
    const ptr = w.tts_alloc(bytes.length);
    new Uint8Array(w.memory.buffer, ptr, bytes.length).set(bytes);
    return [ptr, bytes.length];
  };

  const readJsonText = () => {
    const len = w.tts_json_len();
    if (!len) return "";
    const ptr = w.tts_json_ptr();
    return dec.decode(new Uint8Array(w.memory.buffer, ptr, len));
  };

  const readJson = () => JSON.parse(readJsonText());

  const copyF32 = (ptrFn, lenFn) => {
    const len = lenFn();
    if (!len) return new Float32Array(0);
    const ptr = ptrFn();
    return new Float32Array(w.memory.buffer, ptr, len).slice();
  };

  const copyBytes = () => {
    const len = w.tts_bytes_len();
    if (!len) return new Uint8Array(0);
    const ptr = w.tts_bytes_ptr();
    return new Uint8Array(w.memory.buffer, ptr, len).slice();
  };

  // Preserve non-finite numbers as sentinel strings so Rust can report "<key> must be a finite number"
  // instead of JSON.stringify silently turning NaN/Infinity into null.
  const serializePayload = (val) =>
    JSON.stringify(val, (_k, v) =>
      typeof v === "number" && !Number.isFinite(v) ? "__TTS_NONFINITE__" : v
    );

  w.tts_meta_json();
  const META = readJson();

  let sharedAudioCtx = null;
  let rngCounter = ((Date.now ? Date.now() : 123456789) ^ 0x5f3759df) >>> 0;
  const nextSeed = () => {
    if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
      const a = new Uint32Array(1);
      crypto.getRandomValues(a);
      return a[0] >>> 0;
    }
    rngCounter = (Math.imul(rngCounter, 1664525) + 1013904223) >>> 0;
    return rngCounter;
  };

  const buildSpeechObject = () => {
    const meta = readJson();
    const out = {
      samples: copyF32(w.tts_samples_ptr, w.tts_samples_len),
      sampleRate: meta.sampleRate,
      duration: meta.duration,
      text: meta.text,
      ipa: meta.ipa,
      words: meta.words,
      phones: meta.phones,
      visemes: copyF32(w.tts_visemes_ptr, w.tts_visemes_len),
      visemeRate: META.visemeRate,
      visemeFields: META.visemeFields.slice(),
      acoustics: copyF32(w.tts_acoustics_ptr, w.tts_acoustics_len),
      acousticFields: META.acousticFields.slice(),
    };
    if (meta.segments) out.segments = meta.segments;
    return out;
  };

  const playSpeechInBrowser = async (speech, audioContext) => {
    const Ctx =
      audioContext ? null : (globalThis.AudioContext || globalThis.webkitAudioContext);
    const ctx = audioContext || (sharedAudioCtx ??= Ctx ? new Ctx() : null);
    if (!ctx) {
      throw new Error("Web Audio API (AudioContext) is not available in this environment");
    }
    if (ctx.state === "suspended") await ctx.resume();
    if (!speech || !speech.samples || speech.samples.length === 0) {
      return { speech, stop() {}, done: Promise.resolve(speech) };
    }
    const buffer = ctx.createBuffer(1, speech.samples.length, speech.sampleRate);
    buffer.copyToChannel(speech.samples, 0);
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    const done = new Promise((resolve) => {
      source.onended = () => resolve(speech);
    });
    source.start();
    return {
      speech,
      source,
      stop() {
        try {
          source.stop();
        } catch {}
      },
      done,
    };
  };

  const instRegistry =
    typeof FinalizationRegistry !== "undefined"
      ? new FinalizationRegistry((h) => {
          if (h > 0) w.tts_drop(h);
        })
      : null;

  const streamRegistry =
    typeof FinalizationRegistry !== "undefined"
      ? new FinalizationRegistry((h) => {
          if (h > 0) w.tts_stream_drop(h);
        })
      : null;

  class SpeechStream {
    #handle;
    #meta;
    #visemes;

    constructor(handle, meta, visemes) {
      this.#handle = handle;
      this.#meta = meta;
      this.#visemes = visemes;
      if (streamRegistry) streamRegistry.register(this, handle, this);
    }

    read(maxSamples = 4800) {
      if (!this.#handle) return new Float32Array(0);
      const n = w.tts_stream_read(this.#handle, Math.max(0, Math.floor(Number(maxSamples) || 0)));
      if (n < 0) throw new Error(readJsonText());
      return copyF32(w.tts_samples_ptr, w.tts_samples_len);
    }

    get done() {
      return !this.#handle || w.tts_stream_done(this.#handle) !== 0;
    }

    get duration() {
      return this.#meta.duration;
    }

    get position() {
      return this.#handle ? w.tts_stream_position(this.#handle) : this.#meta.duration;
    }

    get sampleRate() {
      return this.#meta.sampleRate;
    }

    get text() {
      return this.#meta.text;
    }

    get ipa() {
      return this.#meta.ipa;
    }

    get words() {
      return this.#meta.words.map((x) => ({ ...x }));
    }

    get visemes() {
      return this.#visemes.slice();
    }

    free() {
      if (this.#handle) {
        if (streamRegistry) streamRegistry.unregister(this);
        w.tts_stream_drop(this.#handle);
        this.#handle = 0;
      }
    }
  }

  class TTS {
    #handle;

    constructor(options) {
      let ptr = 0;
      let len = 0;
      if (options !== undefined && options !== null) {
        [ptr, len] = writeUtf8(serializePayload(options));
      }
      const h = w.tts_new(ptr, len);
      if (h < 0) throw new Error(readJsonText());
      this.#handle = h;
      if (instRegistry) instRegistry.register(this, h, this);
    }

    #checkHandle() {
      if (!this.#handle) throw new Error("TTS instance has been freed");
      return this.#handle;
    }

    static presets() {
      return structuredClone(META.presets);
    }

    static vowelNames() {
      return META.vowelNames.slice();
    }

    static toneBandsHz() {
      return Float64Array.from(META.toneBandsHz);
    }

    static voiceIds() {
      return META.voiceIds.slice();
    }

    static styleNames() {
      return META.styleNames.slice();
    }

    /**
     * The sounds that are not words — laughs, sighs, coughs, "mm-hm", whistles … — as
     * `[{ id, label, group, about }]`. Each `id` is a script tag (`[laugh]`) and a name for
     * `voice.sound(id)`.
     */
    static sounds() {
      return structuredClone(META.sounds);
    }

    static soundNames() {
      return META.sounds.map((s) => s.id);
    }

    static noteToHz(note) {
      const [ptr, len] = writeUtf8(String(note));
      const hz = w.tts_note_to_hz(ptr, len);
      if (hz < 0) throw new Error(readJsonText());
      return hz;
    }

    /**
     * Generates a brand-new, physically coherent voice profile object.
     * Any parameters passed in `options` (e.g. `{ gender: "female", speed: 1.1, seed: 42 }`)
     * are locked; all remaining voice parameters are randomized within natural human ranges.
     * Pass the returned object to `new TTS(profile)`, `voice.configure(profile)`, or
     * `voice.registerVoice("alice", profile)` to reuse it anywhere!
     */
    static randomVoice(options) {
      const seed =
        options && typeof options === "object" && Number.isFinite(options.seed)
          ? (Math.abs(Math.trunc(options.seed)) >>> 0)
          : nextSeed();
      let ptr = 0;
      let len = 0;
      if (options !== undefined && options !== null) {
        [ptr, len] = writeUtf8(serializePayload(options));
      }
      if (w.tts_random_voice(seed, ptr, len) < 0) {
        throw new Error(readJsonText());
      }
      return readJson();
    }

    configure(options) {
      const h = this.#checkHandle();
      if (options === undefined || options === null) return this.settings;
      const [ptr, len] = writeUtf8(serializePayload(options));
      if (w.tts_configure(h, ptr, len) < 0) {
        throw new Error(readJsonText());
      }
      return readJson();
    }

    /**
     * Randomizes this instance's voice while respecting any locked parameters in `options`
     * (e.g. `voice.randomize({ gender: "female", warmth: 0.7 })` or
     * `voice.randomize({ name: "alice", gender: "female" })` to also register `[alice]`).
     * Returns the resulting reusable `VoiceSettings` profile object.
     */
    randomize(options) {
      const h = this.#checkHandle();
      const seed =
        options && typeof options === "object" && Number.isFinite(options.seed)
          ? (Math.abs(Math.trunc(options.seed)) >>> 0)
          : nextSeed();
      let ptr = 0;
      let len = 0;
      if (options !== undefined && options !== null) {
        [ptr, len] = writeUtf8(serializePayload(options));
      }
      if (w.tts_randomize(h, seed, ptr, len) < 0) {
        throw new Error(readJsonText());
      }
      return readJson();
    }

    /**
     * Registers a named custom voice (e.g. from `TTS.randomVoice()` or custom settings) so it
     * can be referenced by `[name]` in `speakScript`, `sing`, `singChorus`, and `configure(name)`.
     */
    registerVoice(name, profile) {
      const h = this.#checkHandle();
      if (typeof name !== "string" || !name.trim()) {
        throw new Error("voice name must be a non-empty string");
      }
      const payload = serializePayload({
        name,
        voice: profile === undefined ? this.settings : profile,
      });
      const [ptr, len] = writeUtf8(payload);
      if (w.tts_register_voice(h, ptr, len) < 0) {
        throw new Error(readJsonText());
      }
      return readJson();
    }

    /** Returns a map `{ [name]: VoiceSettings }` of custom voices registered on this instance. */
    voices() {
      const h = this.#checkHandle();
      if (w.tts_list_voices(h) < 0) throw new Error(readJsonText());
      return readJson();
    }

    setGender(gender) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(String(gender));
      if (w.tts_set_gender(h, ptr, len) < 0) {
        throw new Error(readJsonText());
      }
    }

    get gender() {
      return this.settings.gender;
    }

    get settings() {
      const h = this.#checkHandle();
      if (w.tts_get_settings(h) < 0) throw new Error(readJsonText());
      return readJson();
    }

    get sampleRate() {
      return META.sampleRate;
    }

    speak(text) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(String(text));
      if (w.tts_speak(h, ptr, len) < 0) throw new Error(readJsonText());
      return buildSpeechObject();
    }

    speakWav(text) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(String(text));
      if (w.tts_speak_wav(h, ptr, len) < 0) throw new Error(readJsonText());
      return copyBytes();
    }

    speakScript(script) {
      const h = this.#checkHandle();
      const payload =
        typeof script === "string"
          ? script
          : Array.isArray(script)
            ? serializePayload({ __cues: script })
            : null;
      if (payload === null) {
        throw new Error("speakScript expects a script string or an array of cue objects");
      }
      const [ptr, len] = writeUtf8(payload);
      if (w.tts_speak_script(h, ptr, len) < 0) throw new Error(readJsonText());
      return buildSpeechObject();
    }

    speakScriptWav(script) {
      const h = this.#checkHandle();
      const payload =
        typeof script === "string"
          ? script
          : Array.isArray(script)
            ? serializePayload({ __cues: script })
            : null;
      if (payload === null) {
        throw new Error("speakScriptWav expects a script string or an array of cue objects");
      }
      const [ptr, len] = writeUtf8(payload);
      if (w.tts_speak_script_wav(h, ptr, len) < 0) throw new Error(readJsonText());
      return copyBytes();
    }

    #packSound(name, options) {
      if (typeof name !== "string" || !name.trim()) {
        throw new Error("sound expects the name of a vocal sound, e.g. \"laugh\"");
      }
      const cue = { sound: name };
      if (options && typeof options === "object") {
        if (options.intensity !== undefined) cue.intensity = options.intensity;
        if (options.length !== undefined) cue.length = options.length;
        if (options.durationMs !== undefined) cue.durationMs = options.durationMs;
      }
      return [cue];
    }

    /**
     * A sound that is not a word, in this voice: `voice.sound("laugh")`,
     * `voice.sound("giggle", { intensity: 0.9, length: 1.5 })`, `voice.sound("sigh", { durationMs: 1500 })`.
     * `intensity` is 0..1 (0.6 is the usual) or "gentle" / "strong"; `length` is a factor
     * (1 = usual) or "short" / "long"; `durationMs` asks for a duration instead.
     * See `TTS.sounds()` for the list. In a script the same sounds are tags: `[laugh]`.
     */
    sound(name, options) {
      return this.speakScript(this.#packSound(name, options));
    }

    soundWav(name, options) {
      return this.speakScriptWav(this.#packSound(name, options));
    }

    #packSingArgs(score, lyrics, bpm) {
      if (typeof score === "string") {
        if (lyrics === undefined && bpm === undefined) return score;
        const o = { notes: score };
        if (lyrics !== undefined && String(lyrics).trim() !== "") o.lyrics = String(lyrics);
        else {
          delete o.notes;
          o.score = score;
        }
        if (bpm !== undefined) o.bpm = bpm;
        return serializePayload(o);
      }
      if (score && typeof score === "object" && !Array.isArray(score)) {
        const merged = { ...score };
        if (lyrics !== undefined && merged.lyrics === undefined) merged.lyrics = lyrics;
        if (bpm !== undefined && merged.bpm === undefined) merged.bpm = bpm;
        return serializePayload(merged);
      }
      throw new Error("sing expects a score string or an options object { bpm, notes, lyrics, … }");
    }

    sing(score, lyrics, bpm) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(this.#packSingArgs(score, lyrics, bpm));
      if (w.tts_sing(h, ptr, len) < 0) throw new Error(readJsonText());
      return buildSpeechObject();
    }

    singWav(score, lyrics, bpm) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(this.#packSingArgs(score, lyrics, bpm));
      if (w.tts_sing_wav(h, ptr, len) < 0) throw new Error(readJsonText());
      return copyBytes();
    }

    #packChorusArg(chorus) {
      if (typeof chorus === "string") return chorus;
      if (Array.isArray(chorus)) return serializePayload({ parts: chorus });
      if (chorus && typeof chorus === "object") return serializePayload(chorus);
      throw new Error("singChorus expects a chorus score string or `{ bpm, parts: [...] }`");
    }

    singChorus(chorus) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(this.#packChorusArg(chorus));
      if (w.tts_sing_chorus(h, ptr, len) < 0) throw new Error(readJsonText());
      return buildSpeechObject();
    }

    singChorusWav(chorus) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(this.#packChorusArg(chorus));
      if (w.tts_sing_chorus_wav(h, ptr, len) < 0) throw new Error(readJsonText());
      return copyBytes();
    }

    /** Speaks `text` directly through Web Audio in the browser. */
    async play(text, audioContext) {
      const speech = /\[[a-zA-Z_/]/.test(String(text))
        ? this.speakScript(String(text))
        : this.speak(String(text));
      return playSpeechInBrowser(speech, audioContext);
    }

    /** Performs a multi-voice / inline-controlled script directly through Web Audio. */
    async playScript(script, audioContext) {
      return playSpeechInBrowser(this.speakScript(script), audioContext);
    }

    /** Makes a vocal sound (a laugh, a sigh …) directly through Web Audio. */
    async playSound(name, options, audioContext) {
      return playSpeechInBrowser(this.sound(name, options), audioContext);
    }

    /** Sings a solo melody directly through Web Audio. */
    async playSong(score, lyrics, bpm, audioContext) {
      return playSpeechInBrowser(this.sing(score, lyrics, bpm), audioContext);
    }

    /** Sings a multi-voice chorus directly through Web Audio. */
    async playChorus(chorus, audioContext) {
      return playSpeechInBrowser(this.singChorus(chorus), audioContext);
    }

    stream(text) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(String(text));
      const sh = w.tts_stream_new(h, ptr, len);
      if (sh < 0) throw new Error(readJsonText());
      const meta = readJson();
      const vis = copyF32(w.tts_visemes_ptr, w.tts_visemes_len);
      return new SpeechStream(sh, meta, vis);
    }

    phonemize(text) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(String(text));
      if (w.tts_phonemize(h, ptr, len) < 0) throw new Error(readJsonText());
      return readJsonText();
    }

    arpabet(text) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(String(text));
      if (w.tts_arpabet(h, ptr, len) < 0) throw new Error(readJsonText());
      return readJsonText();
    }

    normalize(text) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(String(text));
      if (w.tts_normalize(h, ptr, len) < 0) throw new Error(readJsonText());
      return readJsonText();
    }

    addWord(word, phones) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(`${word}\t${phones}`);
      if (w.tts_add_word(h, ptr, len) < 0) throw new Error(readJsonText());
    }

    loadDictionary(text) {
      const h = this.#checkHandle();
      const [ptr, len] = writeUtf8(String(text));
      const n = w.tts_load_dictionary(h, ptr, len);
      if (n < 0) throw new Error(readJsonText());
      return n;
    }

    /**
     * Loads an optional client-CPU voice overlay binary (`Uint8Array` / `ArrayBuffer`):
     * - `.ttsn` (`neural.ttsn`): both neural voices on CPU, optionally with the vocal SFX bank.
     * - `tract.ttso` loads a shared spectral filter for both physical speech voices.
     * - `.ttso` (`male.ttso` / `female.ttso`, ~185 KB): lightweight Bark spectral polish pass on top of DSP.
     * Returns `"male"`, `"female"`, or `"any"`.
     */
    loadOverlay(bytes) {
      const h = this.#checkHandle();
      const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes || []);
      if (!arr.length) throw new Error("overlay bytes cannot be empty");
      const ptr = w.tts_alloc(arr.length);
      new Uint8Array(w.memory.buffer, ptr, arr.length).set(arr);
      const res = w.tts_load_overlay(h, ptr, arr.length);
      if (res < 0) throw new Error(readJsonText());
      return res === 0 ? "male" : res === 1 ? "female" : "any";
    }

    /** Unloads any loaded voice overlay (`.ttsn` or `.ttso`), keeping the current tract settings. */
    clearOverlay() {
      const h = this.#checkHandle();
      if (w.tts_clear_overlay(h) < 0) throw new Error(readJsonText());
    }

    /** Sets the `.ttso` overlay blend strength (`0..1`), or `null`/`undefined` for the model's default. */
    setOverlayStrength(strength) {
      const h = this.#checkHandle();
      const v = strength === null || strength === undefined ? -1 : Number(strength);
      if (!Number.isFinite(v)) throw new Error("overlay strength must be a finite number");
      if (w.tts_set_overlay_strength(h, v) < 0) throw new Error(readJsonText());
    }

    /** True if a neural voice (`.ttsn`) or Bark polish (`.ttso`) overlay is currently loaded. */
    hasOverlay() {
      const h = this.#checkHandle();
      return w.tts_has_overlay(h) !== 0;
    }

    free() {
      if (this.#handle) {
        if (instRegistry) instRegistry.unregister(this);
        w.tts_drop(this.#handle);
        this.#handle = 0;
      }
    }
  }

  function encodeWav(samples, sampleRate = META.sampleRate) {
    const arr = samples instanceof Float32Array ? samples : Float32Array.from(samples || []);
    const ptr = arr.length ? w.tts_alloc_f32(arr.length) : 0;
    if (arr.length) {
      new Float32Array(w.memory.buffer, ptr, arr.length).set(arr);
    }
    w.tts_encode_wav(ptr, arr.length, Math.max(1000, Math.floor(Number(sampleRate) || META.sampleRate)));
    return copyBytes();
  }

  return { TTS, SpeechStream, encodeWav };
}

let _bound = null;

function requireBound() {
  if (!_bound) {
    throw new Error("TTS WebAssembly is not initialized yet: call await init() or initSync(wasmBytes) first.");
  }
  return _bound;
}

function resolveModuleInput(input) {
  if (input && typeof input === "object" && "module_or_path" in input) return input.module_or_path;
  if (input && typeof input === "object" && "module" in input) return input.module;
  return input;
}

/** Synchronously initializes TTS from a `WebAssembly.Module` or `BufferSource` (`Uint8Array` / `ArrayBuffer`). */
export function initSync(moduleOrBytes) {
  const raw = resolveModuleInput(moduleOrBytes);
  const mod = raw instanceof WebAssembly.Module ? raw : new WebAssembly.Module(raw);
  const instance = new WebAssembly.Instance(mod, {});
  _bound = bindTTS(instance.exports);
  return _bound;
}

/**
 * Loads `tts.wasm` (defaults to `new URL("./tts.wasm", import.meta.url)`) and initializes `TTS`.
 * Returns `{ TTS, SpeechStream, encodeWav, exports }`.
 */
export default async function init(moduleOrPath) {
  let src = resolveModuleInput(moduleOrPath);
  if (src === undefined) {
    src = new URL("./tts.wasm", import.meta.url);
  }
  let instance;
  if (src instanceof WebAssembly.Instance) {
    instance = src;
  } else if (src instanceof WebAssembly.Module) {
    instance = await WebAssembly.instantiate(src, {});
  } else if (ArrayBuffer.isView(src) || src instanceof ArrayBuffer) {
    ({ instance } = await WebAssembly.instantiate(src, {}));
  } else {
    const resp = src instanceof Response ? src : fetch(src);
    if (typeof WebAssembly.instantiateStreaming === "function") {
      try {
        ({ instance } = await WebAssembly.instantiateStreaming(resp, {}));
      } catch {
        const r = await (src instanceof Response ? src : fetch(src));
        ({ instance } = await WebAssembly.instantiate(await r.arrayBuffer(), {}));
      }
    } else {
      const r = await resp;
      ({ instance } = await WebAssembly.instantiate(await r.arrayBuffer(), {}));
    }
  }
  _bound = bindTTS(instance.exports);
  return { ..._bound, exports: instance.exports };
}

/** One-step helper: loads `tts.wasm` and returns `{ TTS, SpeechStream, encodeWav, exports }`. */
export const loadTTS = init;

export class TTS {
  #inner;
  constructor(options) {
    const { TTS: BoundTTS } = requireBound();
    this.#inner = new BoundTTS(options);
  }
  static presets() { return requireBound().TTS.presets(); }
  static vowelNames() { return requireBound().TTS.vowelNames(); }
  static toneBandsHz() { return requireBound().TTS.toneBandsHz(); }
  static voiceIds() { return requireBound().TTS.voiceIds(); }
  static styleNames() { return requireBound().TTS.styleNames(); }
  static sounds() { return requireBound().TTS.sounds(); }
  static soundNames() { return requireBound().TTS.soundNames(); }
  static noteToHz(note) { return requireBound().TTS.noteToHz(note); }
  static randomVoice(options) { return requireBound().TTS.randomVoice(options); }

  configure(options) { return this.#inner.configure(options); }
  randomize(options) { return this.#inner.randomize(options); }
  registerVoice(name, profile) { return this.#inner.registerVoice(name, profile); }
  voices() { return this.#inner.voices(); }
  setGender(gender) { return this.#inner.setGender(gender); }
  get gender() { return this.#inner.gender; }
  get settings() { return this.#inner.settings; }
  get sampleRate() { return this.#inner.sampleRate; }

  speak(text) { return this.#inner.speak(text); }
  speakWav(text) { return this.#inner.speakWav(text); }
  speakScript(script) { return this.#inner.speakScript(script); }
  speakScriptWav(script) { return this.#inner.speakScriptWav(script); }
  sound(name, options) { return this.#inner.sound(name, options); }
  soundWav(name, options) { return this.#inner.soundWav(name, options); }
  sing(score, lyrics, bpm) { return this.#inner.sing(score, lyrics, bpm); }
  singWav(score, lyrics, bpm) { return this.#inner.singWav(score, lyrics, bpm); }
  singChorus(chorus) { return this.#inner.singChorus(chorus); }
  singChorusWav(chorus) { return this.#inner.singChorusWav(chorus); }

  play(text, audioContext) { return this.#inner.play(text, audioContext); }
  playScript(script, audioContext) { return this.#inner.playScript(script, audioContext); }
  playSound(name, options, audioContext) { return this.#inner.playSound(name, options, audioContext); }
  playSong(score, lyrics, bpm, audioContext) { return this.#inner.playSong(score, lyrics, bpm, audioContext); }
  playChorus(chorus, audioContext) { return this.#inner.playChorus(chorus, audioContext); }

  stream(text) { return this.#inner.stream(text); }
  phonemize(text) { return this.#inner.phonemize(text); }
  arpabet(text) { return this.#inner.arpabet(text); }
  normalize(text) { return this.#inner.normalize(text); }
  addWord(word, phones) { return this.#inner.addWord(word, phones); }
  loadDictionary(text) { return this.#inner.loadDictionary(text); }
  loadOverlay(bytes) { return this.#inner.loadOverlay(bytes); }
  clearOverlay() { return this.#inner.clearOverlay(); }
  setOverlayStrength(strength) { return this.#inner.setOverlayStrength(strength); }
  hasOverlay() { return this.#inner.hasOverlay(); }
  free() { return this.#inner.free(); }
}

export function encodeWav(samples, sampleRate) {
  return requireBound().encodeWav(samples, sampleRate);
}
