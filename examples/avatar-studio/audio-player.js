/**
 * Gapless 48 kHz Stereo PCM16 Web Audio player for ultra-low-latency MJPEG + SSE Avatar streaming.
 * Schedules each 0.5-second PCM chunk back-to-back with automatic jitter recovery and instant flush on interrupt.
 */

export class PcmStreamPlayer {
  constructor({ sampleRate = 48000, channels = 2 } = {}) {
    this.sampleRate = sampleRate;
    this.channels = channels;
    this.ctx = null;
    this.gain = null;
    this.nextTime = 0;
    this.muted = false;
    this.sources = new Set();
    // SoftN v2 container host audio stream bridge (when running in isolated worker sandbox)
    this.softnStreamId = null;
    this.softnReady = false;
  }

  hasSoftnBridge() {
    return (
      typeof globalThis.__softnAudioStreamOpen === "function" &&
      typeof globalThis.__softnAudioStreamCmd === "function"
    );
  }

  ensureContext() {
    if (this.hasSoftnBridge()) {
      if (!this.softnStreamId) {
        this.softnStreamId = `avatar-pcm-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
        this.softnReady = false;
        globalThis
          .__softnAudioStreamOpen(this.softnStreamId, {
            sampleRate: this.sampleRate,
            channels: this.channels,
            format: "i16",
            bufferMs: 40,
            muted: this.muted,
            volume: 1,
          })
          .then((res) => {
            if (res && res.ok) this.softnReady = true;
          })
          .catch(() => {});
      } else {
        globalThis.__softnAudioStreamCmd(this.softnStreamId, "update", {
          muted: this.muted,
          resume: true,
        });
      }
      return null;
    }

    if (!this.ctx) {
      const AudioCtx = globalThis.AudioContext || globalThis.webkitAudioContext;
      if (!AudioCtx) throw new Error("Web Audio API is unavailable in this environment");
      this.ctx = new AudioCtx({ sampleRate: this.sampleRate });
      this.gain = this.ctx.createGain();
      this.gain.gain.value = this.muted ? 0 : 1;
      this.gain.connect(this.ctx.destination);
      this.nextTime = this.ctx.currentTime + 0.05;
    }
    if (this.ctx.state === "suspended") {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  setMuted(muted) {
    this.muted = !!muted;
    if (this.softnStreamId && this.hasSoftnBridge()) {
      globalThis.__softnAudioStreamCmd(this.softnStreamId, "update", {
        muted: this.muted,
      });
    }
    if (this.gain) {
      this.gain.gain.value = this.muted ? 0 : 1;
    }
  }

  /**
   * Enqueue a base64-encoded interleaved signed-16-bit LE PCM chunk (`96,000` bytes = 0.5 s @ 48 kHz stereo).
   * Returns `{ startDelayMs, durationMs }` anchored to the hardware audio clock so visual lip-sync
   * stays locked within <15 ms even across long multi-sentence replies.
   */
  enqueueBase64Pcm16(b64, sampleRate = this.sampleRate, channels = this.channels) {
    if (!b64) return null;
    if (this.hasSoftnBridge()) {
      this.ensureContext();
      if (this.softnStreamId) {
        globalThis.__softnAudioStreamCmd(this.softnStreamId, "push", {
          rate: sampleRate,
          channels: Math.max(1, Math.min(2, channels)),
          format: "i16",
          pcm: b64,
        });
      }
      return { startDelayMs: 40, durationMs: 500, outputLatencyMs: 0 };
    }
    const ctx = this.ensureContext();
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

    const ch = Math.max(1, Math.min(2, channels));
    const frames = Math.floor(bytes.byteLength / (ch * 2));
    if (frames === 0) return null;

    const buffer = ctx.createBuffer(ch, frames, sampleRate);
    const left = buffer.getChannelData(0);
    const right = ch === 2 ? buffer.getChannelData(1) : null;
    for (let i = 0; i < frames; i++) {
      const off = i * ch * 2;
      left[i] = view.getInt16(off, true) / 32768;
      if (right) right[i] = view.getInt16(off + 2, true) / 32768;
    }

    const now = ctx.currentTime;
    // Prevent runaway drift if tab was backgrounded or stream hiccupped, while allowing
    // up to 3.5 s of queued speaking chunks for glitch-free gapless playback.
    if (this.nextTime < now + 0.008 || this.nextTime > now + 3.5) {
      this.nextTime = now + 0.04;
    }

    const scheduledStart = this.nextTime;
    const src = ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(this.gain);
    src.onended = () => this.sources.delete(src);
    this.sources.add(src);
    src.start(scheduledStart);
    this.nextTime += buffer.duration;
    const hwLatSec = (typeof ctx.outputLatency === "number" && ctx.outputLatency > 0)
      ? ctx.outputLatency
      : (typeof ctx.baseLatency === "number" && ctx.baseLatency > 0 ? ctx.baseLatency : 0);
    return {
      startDelayMs: Math.max(0, (scheduledStart - now) * 1000),
      durationMs: buffer.duration * 1000,
      outputLatencyMs: Math.min(60, Math.max(0, hwLatSec * 1000)),
    };
  }

  flush() {
    if (this.softnStreamId && this.hasSoftnBridge()) {
      globalThis.__softnAudioStreamCmd(this.softnStreamId, "close", {});
      this.softnStreamId = null;
      this.softnReady = false;
      this.ensureContext();
    }
    for (const src of this.sources) {
      try {
        src.stop();
      } catch {
        // already stopped
      }
    }
    this.sources.clear();
    if (this.ctx) {
      this.nextTime = this.ctx.currentTime + 0.04;
    }
  }

  close() {
    if (this.softnStreamId && this.hasSoftnBridge()) {
      globalThis.__softnAudioStreamCmd(this.softnStreamId, "close", {});
      this.softnStreamId = null;
      this.softnReady = false;
    }
    for (const src of this.sources) {
      try {
        src.stop();
      } catch {
        // already stopped
      }
    }
    this.sources.clear();
    if (this.ctx) {
      this.ctx.close().catch(() => {});
      this.ctx = null;
      this.gain = null;
    }
  }
}

/**
 * Encode mono Float32 samples into a standard RIFF PCM16 WAV Blob (for microphone capture).
 */
export function encodeWavMonoPcm16(samples, sampleRate) {
  const dataLen = samples.length * 2;
  const buf = new ArrayBuffer(44 + dataLen);
  const v = new DataView(buf);
  const writeStr = (off, s) => {
    for (let i = 0; i < s.length; i++) v.setUint8(off + i, s.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  v.setUint32(4, 36 + dataLen, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); // PCM
  v.setUint16(22, 1, true); // mono
  v.setUint32(24, sampleRate, true);
  v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true);
  v.setUint16(34, 16, true);
  writeStr(36, "data");
  v.setUint32(40, dataLen, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, Math.round(s * 32767), true);
  }
  return new Uint8Array(buf);
}

export function bytesToBase64(bytes) {
  let bin = "";
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode(...bytes.subarray(i, i + step));
  }
  return btoa(bin);
}
