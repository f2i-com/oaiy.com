/**
 * OAIY Talking Avatar Web Embed SDK (`<oaiy-avatar>` Web Component).
 *
 * Drop a 100% client-CPU talking avatar powered by `tts.computer` v1.6.0 (`tts.wasm` + `neural.ttsn`)
 * onto ANY static website with 0% server GPU and zero backend calls!
 *
 * Supports all 3 OAIY client avatar formats:
 *   1. `pack="./avatar.avpack"`        — Full-frame HD multi-pose transparent pack (`OAIYAVP4`, ~1.6 MB)
 *   2. `micro-model="./avatar.avm"` — Continuous animation from a compact model (`OAIYAVM1`)
 *   3. `image="./portrait.png"`        — Instant 0-GPU photo avatar (any PNG/JPG/WebP image)
 *
 * Example:
 *   <script type="module" src="./oaiy-avatar-embed.js"></script>
 *   <oaiy-avatar
 *     pack="./avatar.avpack"
 *     tts-base="./tts"
 *     background="transparent"
 *     voice-gender="female"
 *     voice-mode="neural"
 *     controls="true">
 *   </oaiy-avatar>
 */

import { ClientAvatarPackPlayer, BACKGROUND_PRESETS } from "../pack-player.js";
import { ClientAvatarMicroPlayer } from "../avatar-micro-player.js";
import { ClientNeuralTtsEngine } from "../tts-engine.js";

function parseBackgroundInput(input) {
  if (!input) return { kind: "original", id: "studio-dark", color: "#0f172a", blurPx: 0 };
  if (typeof input === "object") return input;
  const raw = String(input).trim();
  const low = raw.toLowerCase();
  if (low === "transparent" || low === "alpha" || low === "none") {
    return { kind: "transparent" };
  }
  if (low === "original" || low === "default") {
    return { kind: "original" };
  }
  if (BACKGROUND_PRESETS[low]) {
    return { kind: "preset", id: low };
  }
  if (low.startsWith("#") || low.startsWith("rgb")) {
    return { kind: "color", color: raw };
  }
  const urlMatch = raw.match(/^url\((['"]?)(.+?)\1\)$/i);
  if (urlMatch) {
    return { kind: "image", imageSrc: urlMatch[2], blurPx: 2 };
  }
  if (/^(https?:|data:image\/|\.?\/)/i.test(raw)) {
    return { kind: "image", imageSrc: raw, blurPx: 2 };
  }
  return { kind: "preset", id: "studio-dark" };
}

function defaultTtsBase() {
  try {
    const u = new URL(import.meta.url);
    if (u.pathname.includes("/embed/")) {
      return new URL("../tts", u).toString().replace(/\/+$/, "");
    }
    return new URL("./tts", u).toString().replace(/\/+$/, "");
  } catch {
    return "./tts";
  }
}

const SHADOW_CSS = `
:host {
  display: inline-block;
  position: relative;
  width: 448px;
  max-width: 100%;
  aspect-ratio: 448 / 256;
  overflow: hidden;
  border-radius: 14px;
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  user-select: none;
  background: transparent;
}
.wrap {
  position: relative;
  width: 100%;
  height: 100%;
  display: grid;
  place-items: center;
  overflow: hidden;
  background: transparent;
}
canvas {
  width: 100%;
  height: 100%;
  object-fit: contain;
  display: block;
}
.status {
  position: absolute;
  top: 10px;
  left: 10px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
  color: #e2e8f0;
  background: rgba(9, 13, 22, 0.72);
  backdrop-filter: blur(8px);
  border: 1px solid rgba(148, 163, 184, 0.25);
  pointer-events: none;
  transition: opacity 0.2s;
}
.status.hidden { opacity: 0; }
.status.speaking {
  background: rgba(14, 165, 233, 0.88);
  color: #04131e;
  border-color: rgba(56, 189, 248, 0.9);
}
.controls {
  position: absolute;
  left: 10px;
  right: 10px;
  bottom: 10px;
  display: flex;
  gap: 6px;
  align-items: center;
  padding: 6px 8px;
  border-radius: 11px;
  background: rgba(9, 13, 22, 0.76);
  backdrop-filter: blur(10px);
  border: 1px solid rgba(148, 163, 184, 0.24);
}
.controls[hidden] { display: none; }
.controls input {
  flex: 1;
  min-width: 0;
  background: rgba(15, 23, 42, 0.85);
  color: #f8fafc;
  border: 1px solid rgba(148, 163, 184, 0.28);
  border-radius: 7px;
  padding: 6px 9px;
  font: 12.5px/1.2 inherit;
  outline: none;
}
.controls input:focus { border-color: #38bdf8; }
.controls button {
  border: 0;
  border-radius: 7px;
  padding: 6px 11px;
  font: 600 12px/1.1 inherit;
  cursor: pointer;
  background: #0ea5e9;
  color: #04131e;
  white-space: nowrap;
}
.controls button.ghost {
  background: rgba(30, 41, 59, 0.85);
  color: #e2e8f0;
  border: 1px solid rgba(148, 163, 184, 0.28);
}
.controls button:disabled { opacity: 0.45; cursor: not-allowed; }
`;

export class OaiyAvatarElement extends HTMLElement {
  static get observedAttributes() {
    return [
      "pack",
      "micro-model",
      "image",
      "tts-base",
      "background",
      "voice-gender",
      "voice-mode",
      "voice-speed",
      "voice-expressiveness",
      "controls",
      "greeting",
    ];
  }

  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._packPlayer = new ClientAvatarPackPlayer();
    this._microPlayer = new ClientAvatarMicroPlayer();
    this._activeKind = "none"; // "avpack" | "avm1" | "instant" | "none"
    this._tts = new ClientNeuralTtsEngine();
    this._ready = false;
    this._speaking = false;
    this._muted = false;
    this._loadSeq = 0;
    this._voice = {
      gender: "female",
      mode: "neural",
      speed: 1.0,
      expressiveness: 1.05,
    };

    const style = document.createElement("style");
    style.textContent = SHADOW_CSS;

    this._wrap = document.createElement("div");
    this._wrap.className = "wrap";

    this._canvas = document.createElement("canvas");
    this._canvas.setAttribute("aria-label", "Interactive talking avatar");

    this._statusEl = document.createElement("div");
    this._statusEl.className = "status";
    this._statusEl.textContent = "Loading avatar…";

    this._controlsEl = document.createElement("form");
    this._controlsEl.className = "controls";
    this._controlsEl.hidden = true;

    this._inputEl = document.createElement("input");
    this._inputEl.type = "text";
    this._inputEl.placeholder = "Type something to say…";

    this._speakBtn = document.createElement("button");
    this._speakBtn.type = "submit";
    this._speakBtn.textContent = "Speak";

    this._muteBtn = document.createElement("button");
    this._muteBtn.type = "button";
    this._muteBtn.className = "ghost";
    this._muteBtn.textContent = "Mute";

    this._controlsEl.append(this._inputEl, this._speakBtn, this._muteBtn);
    this._wrap.append(this._canvas, this._statusEl, this._controlsEl);
    this.shadowRoot.append(style, this._wrap);

    this._controlsEl.addEventListener("submit", (e) => {
      e.preventDefault();
      const txt = (this._inputEl.value || this.getAttribute("greeting") || "").trim();
      if (txt) this.speak(txt);
    });
    this._muteBtn.addEventListener("click", () => {
      this.setMuted(!this._muted);
    });
  }

  connectedCallback() {
    this._syncVoiceAttrs();
    this._syncControlsAttr();
    this._tts.setBasePath(this.getAttribute("tts-base") || defaultTtsBase());
    const greeting = this.getAttribute("greeting");
    if (greeting && !this._inputEl.value) this._inputEl.value = greeting;
    this._reloadSourceFromAttributes();
  }

  disconnectedCallback() {
    this._loadSeq++;
    this._ready = false;
    this.stop();
    this._packPlayer.unload();
    this._microPlayer.unload();
  }

  attributeChangedCallback(name, oldVal, newVal) {
    if (oldVal === newVal) return;
    if (name === "tts-base" && newVal) {
      this._tts.setBasePath(newVal);
    } else if (name === "background") {
      this.setBackground(newVal);
    } else if (name.startsWith("voice-")) {
      this._syncVoiceAttrs();
    } else if (name === "controls") {
      this._syncControlsAttr();
    } else if (name === "greeting" && newVal) {
      this._inputEl.value = newVal;
    } else if (this.isConnected && (name === "pack" || name === "micro-model" || name === "image")) {
      this._reloadSourceFromAttributes();
    }
  }

  _syncVoiceAttrs() {
    const g = this.getAttribute("voice-gender");
    const m = this.getAttribute("voice-mode");
    const sp = this.getAttribute("voice-speed");
    const ex = this.getAttribute("voice-expressiveness");
    if (g === "male" || g === "female") this._voice.gender = g;
    if (m === "neural" || m === "polish" || m === "dsp") this._voice.mode = m;
    if (sp && Number.isFinite(Number(sp))) this._voice.speed = Number(sp);
    if (ex && Number.isFinite(Number(ex))) this._voice.expressiveness = Number(ex);
  }

  _syncControlsAttr() {
    const raw = (this.getAttribute("controls") || "false").toLowerCase();
    this._controlsEl.hidden = !(raw === "true" || raw === "1" || raw === "yes");
  }

  _setStatus(text, { speaking = false, hide = false } = {}) {
    this._statusEl.textContent = text || "";
    this._statusEl.classList.toggle("speaking", Boolean(speaking));
    this._statusEl.classList.toggle("hidden", Boolean(hide));
  }

  _activePlayer() {
    if (this._activeKind === "avpack") return this._packPlayer;
    if (this._activeKind === "avm1" || this._activeKind === "instant") return this._microPlayer;
    return null;
  }

  async _reloadSourceFromAttributes() {
    const micro = this.getAttribute("micro-model");
    const pack = this.getAttribute("pack");
    const image = this.getAttribute("image");
    try {
      if (micro) {
        await this.loadMicroModel(micro);
      } else if (pack) {
        await this.loadPack(pack);
      } else if (image) {
        await this.loadImage(image);
      } else {
        this._setStatus("No avatar source set", { hide: false });
      }
    } catch (err) {
      this._setStatus(`Error: ${err.message}`, { hide: false });
      this.dispatchEvent(new CustomEvent("oaiy-error", { detail: { message: err.message } }));
    }
  }

  async loadPack(urlOrBuffer) {
    const seq = ++this._loadSeq;
    this.stop();
    this._microPlayer.unload();
    this._setStatus("Loading avatar pack…");
    let buf = urlOrBuffer;
    if (typeof urlOrBuffer === "string") {
      const res = await fetch(urlOrBuffer);
      if (!res.ok) throw new Error(`Pack fetch HTTP ${res.status}`);
      buf = await res.arrayBuffer();
    }
    if (seq !== this._loadSeq) return null;
    const parsed = await this._packPlayer.loadBuffer(buf, this._canvas);
    if (seq !== this._loadSeq) return null;
    this._activeKind = "avpack";
    this.style.aspectRatio = `${parsed.width} / ${parsed.height}`;
    await this.setBackground(this.getAttribute("background") || (parsed.transparent ? "transparent" : "original"));
    this._packPlayer.startIdle();
    this._ready = true;
    this._setStatus("", { hide: true });
    this.dispatchEvent(new CustomEvent("oaiy-ready", { detail: this.getStats() }));
    return parsed;
  }

  async loadMicroModel(urlOrBuffer) {
    const seq = ++this._loadSeq;
    this.stop();
    this._packPlayer.unload();
    this._setStatus("Loading micro-model…");
    let buf = urlOrBuffer;
    if (typeof urlOrBuffer === "string") {
      const res = await fetch(urlOrBuffer);
      if (!res.ok) throw new Error(`Micro-model fetch HTTP ${res.status}`);
      buf = await res.arrayBuffer();
    }
    if (seq !== this._loadSeq) return null;
    const parsed = await this._microPlayer.loadAvmBuffer(buf, this._canvas);
    if (seq !== this._loadSeq) return null;
    this._activeKind = "avm1";
    this.style.aspectRatio = `${parsed.width} / ${parsed.height}`;
    await this.setBackground(this.getAttribute("background") || (parsed.transparent ? "transparent" : "original"));
    this._microPlayer.startIdle();
    this._ready = true;
    this._setStatus("", { hide: true });
    this.dispatchEvent(new CustomEvent("oaiy-ready", { detail: this.getStats() }));
    return parsed;
  }

  async loadImage(urlOrDataUrl, customAnchors = null) {
    const seq = ++this._loadSeq;
    this.stop();
    this._packPlayer.unload();
    this._setStatus("Preparing instant photo avatar…");
    const info = await this._microPlayer.loadInstantPortrait(urlOrDataUrl, this._canvas, customAnchors);
    if (seq !== this._loadSeq) return null;
    this._activeKind = "instant";
    this.style.aspectRatio = `${info.width} / ${info.height}`;
    await this.setBackground(this.getAttribute("background") || "transparent");
    this._microPlayer.startIdle();
    this._ready = true;
    this._setStatus("", { hide: true });
    this.dispatchEvent(new CustomEvent("oaiy-ready", { detail: this.getStats() }));
    return info;
  }

  async setBackground(bg) {
    const cfg = parseBackgroundInput(bg);
    const p = this._activePlayer();
    if (p) await p.setBackground(cfg);
  }

  setVoice(opts = {}) {
    if (opts.gender === "male" || opts.gender === "female") this._voice.gender = opts.gender;
    if (opts.mode === "neural" || opts.mode === "polish" || opts.mode === "dsp") this._voice.mode = opts.mode;
    if (typeof opts.speed === "number" && Number.isFinite(opts.speed)) this._voice.speed = opts.speed;
    if (typeof opts.expressiveness === "number" && Number.isFinite(opts.expressiveness)) {
      this._voice.expressiveness = opts.expressiveness;
    }
  }

  setMuted(muted) {
    this._muted = Boolean(muted);
    this._tts.setMuted(this._muted);
    this._muteBtn.textContent = this._muted ? "Unmute" : "Mute";
  }

  async speak(text, voiceOverrides = {}) {
    const clean = String(text || "").trim();
    if (!clean) return null;
    const player = this._activePlayer();
    if (!player || !player.loaded) {
      throw new Error("Avatar is not loaded yet");
    }
    this._tts.setBasePath(this.getAttribute("tts-base") || defaultTtsBase());
    this._tts.setMuted(this._muted);
    try { this._tts.ensureAudioContext(); } catch {}

    const opts = { ...this._voice, ...voiceOverrides };
    const pack = this._activeKind === "avpack" ? this._packPlayer.pack : null;
    const fps = pack?.fps || 25;
    this._speakBtn.disabled = true;
    try {
      const { speech, timeline, synthMs } = await this._tts.synthesize(clean, {
        ...opts,
        fps,
        variants: pack?.variantsPerViseme || 5,
        onStatus: (msg) => this._setStatus(msg, { hide: false }),
      });

      const dur = speech.duration || speech.samples.length / (speech.sampleRate || 24000);
      const playback = this._tts.enqueueSpeechPlayback(speech, timeline, {
        fps,
        onMotion: pack ? (track, seconds) => {
          if (this._activeKind === "avpack") {
            this._packPlayer.renderSpeechAt(track, seconds);
          }
        } : null,
        onFrame: (v, vr) => {
          this.dispatchEvent(new CustomEvent("oaiy-viseme", { detail: { viseme: v, variant: vr } }));
        },
        onArticulator: pack ? null : (art) => {
          if (this._activeKind === "avm1" || this._activeKind === "instant") {
            this._microPlayer.setArticulatoryState(art);
          }
        },
        onStateChange: (speaking) => {
          this._speaking = speaking;
          if (speaking) {
            player.enterSpeaking();
            this._setStatus("Speaking", { speaking: true, hide: false });
            this.dispatchEvent(new CustomEvent("oaiy-speakstart", { detail: { text: clean, duration: dur, synthMs } }));
          } else {
            player.exitSpeaking();
            this._setStatus("", { hide: true });
            this.dispatchEvent(new CustomEvent("oaiy-speakend", { detail: { text: clean } }));
          }
        },
      });
      if (!playback.queued) throw new Error("Audio playback is unavailable");
      return { duration: dur, synthMs, phones: speech.phones?.length || 0 };
    } catch (err) {
      if (err.name === "AbortError") return null;
      this._setStatus(`Voice error: ${err.message}`, { hide: false });
      this.dispatchEvent(new CustomEvent("oaiy-error", { detail: { message: err.message } }));
      throw err;
    } finally {
      this._speakBtn.disabled = false;
    }
  }

  stop() {
    this._tts.interrupt();
    const p = this._activePlayer();
    if (p && p.loaded) p.exitSpeaking();
    this._speaking = false;
    this._setStatus("", { hide: true });
  }

  getStats() {
    if (this._activeKind === "avpack" && this._packPlayer.pack) {
      const p = this._packPlayer.pack;
      return {
        kind: "avpack",
        ready: this._ready,
        speaking: this._speaking,
        width: p.width,
        height: p.height,
        fps: p.fps,
        transparent: p.transparent,
        sizeBytes: p.sizeBytes,
        frames: p.poolFrameCount,
      };
    }
    if (this._activeKind === "avm1" && this._microPlayer.model) {
      const m = this._microPlayer.model;
      return {
        kind: "avm1",
        ready: this._ready,
        speaking: this._speaking,
        width: m.width,
        height: m.height,
        fps: 60,
        transparent: m.transparent,
        sizeBytes: m.sizeBytes,
        avgRenderMs: Number(this._microPlayer.avgRenderMs.toFixed(3)),
      };
    }
    if (this._activeKind === "instant") {
      return {
        kind: "instant",
        ready: this._ready,
        speaking: this._speaking,
        width: this._microPlayer.instantW,
        height: this._microPlayer.instantH,
        fps: 60,
        transparent: false,
        avgRenderMs: Number(this._microPlayer.avgRenderMs.toFixed(3)),
      };
    }
    return { kind: "none", ready: false, speaking: false };
  }
}

if (typeof customElements !== "undefined" && !customElements.get("oaiy-avatar")) {
  customElements.define("oaiy-avatar", OaiyAvatarElement);
}

/** Convenience imperative factory for non-Web-Component integrations. */
export function createOaiyAvatar(container, options = {}) {
  const el = document.createElement("oaiy-avatar");
  if (options.pack) el.setAttribute("pack", options.pack);
  if (options.microModel) el.setAttribute("micro-model", options.microModel);
  if (options.image) el.setAttribute("image", options.image);
  if (options.ttsBase) el.setAttribute("tts-base", options.ttsBase);
  if (options.background) el.setAttribute("background", options.background);
  if (options.voiceGender) el.setAttribute("voice-gender", options.voiceGender);
  if (options.voiceMode) el.setAttribute("voice-mode", options.voiceMode);
  if (options.greeting) el.setAttribute("greeting", options.greeting);
  if (options.controls !== undefined) el.setAttribute("controls", String(Boolean(options.controls)));
  if (container) container.appendChild(el);
  return el;
}
