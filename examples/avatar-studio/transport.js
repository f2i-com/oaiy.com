/**
 * AvatarTransport abstraction for OAIY Avatar Studio (SoftN v2).
 *
 * Today: `LocalOaiyTransport` talks directly to a local OAIY Studio Gateway
 * (default `http://127.0.0.1:8080`) using standard HTTP/1.1 JSON + chunked
 * streaming (fMP4 / WebM / MJPEG / SSE) — no WebSocket upgrade required.
 *
 * Future: `FormLogicRelayTransport` uses the exact same HTTP/1.1 contract
 * through a FormLogic relay endpoint (`/relay/{nodeId}/v1/...`) so the app UI
 * stays identical when hosted remotely.
 */

export class LocalOaiyTransport {
  constructor({ baseUrl = "http://127.0.0.1:8080", apiKey = "" } = {}) {
    this.kind = "local";
    this.baseUrl = String(baseUrl || "http://127.0.0.1:8080").replace(/\/+$/, "");
    this.apiKey = String(apiKey || "").trim();
  }

  headers(extra = {}) {
    const h = { ...extra };
    if (this.apiKey) h["Authorization"] = `Bearer ${this.apiKey}`;
    return h;
  }

  url(path, query = {}, includeKey = true) {
    const u = new URL(`${this.baseUrl}${path}`);
    for (const [k, v] of Object.entries(query)) {
      if (v !== undefined && v !== null && v !== "") u.searchParams.set(k, String(v));
    }
    if (includeKey && this.apiKey) u.searchParams.set("key", this.apiKey);
    return u.toString();
  }

  async requestJson(path, { method = "GET", body, signal } = {}) {
    const opts = {
      method,
      headers: this.headers(body !== undefined ? { "Content-Type": "application/json" } : {}),
      signal,
    };
    if (body !== undefined) opts.body = JSON.stringify(body);
    const res = await fetch(`${this.baseUrl}${path}`, opts);
    const text = await res.text();
    let data = {};
    try {
      data = text ? JSON.parse(text) : {};
    } catch {
      data = { raw: text };
    }
    if (!res.ok) {
      const msg = data?.error?.message || data?.message || `HTTP ${res.status}`;
      throw Object.assign(new Error(msg), { status: res.status });
    }
    return data;
  }

  async discover() {
    return this.requestJson("/v1/discovery");
  }

  async startSession(params) {
    return this.requestJson("/v1/avatars/sessions", { method: "POST", body: params });
  }

  async getSession(id) {
    return this.requestJson(`/v1/avatars/sessions/${encodeURIComponent(id)}`);
  }

  async endSession(id) {
    return this.requestJson(`/v1/avatars/sessions/${encodeURIComponent(id)}`, { method: "DELETE" });
  }

  async speak(id, payload) {
    return this.requestJson(`/v1/avatars/sessions/${encodeURIComponent(id)}/speak`, {
      method: "POST",
      body: payload,
    });
  }

  /**
   * Stream an LLM response through the selected voice and avatar renderer.
   * Streams `chat_delta` and `chat_done` over the session's SSE stream while speaking Sentence 1
   * in parallel with LLM generation (100% compatible with SoftN v2's sandboxed `fetch()`).
   */
  async chat(id, payload, { signal } = {}) {
    return this.requestJson(`/v1/avatars/sessions/${encodeURIComponent(id)}/chat`, {
      method: "POST",
      body: payload,
      signal,
    });
  }

  async setPrompt(id, prompt) {
    return this.requestJson(`/v1/avatars/sessions/${encodeURIComponent(id)}/prompt`, {
      method: "POST",
      body: { prompt },
    });
  }

  async setReferences(id, references) {
    return this.requestJson(`/v1/avatars/sessions/${encodeURIComponent(id)}/references`, {
      method: "POST",
      body: { references },
    });
  }

  async interrupt(id) {
    return this.requestJson(`/v1/avatars/sessions/${encodeURIComponent(id)}/interrupt`, {
      method: "POST",
      body: {},
    });
  }

  async setMode(id, render_mode) {
    return this.requestJson(`/v1/avatars/sessions/${encodeURIComponent(id)}/mode`, {
      method: "POST",
      body: { render_mode },
    });
  }

  async listPacks() {
    return this.requestJson("/v1/avatars/packs");
  }

  async bakePack(params) {
    return this.requestJson("/v1/avatars/packs", {
      method: "POST",
      body: params,
    });
  }

  async bakePackAsync(params) {
    return this.requestJson("/v1/avatars/packs?async=1", {
      method: "POST",
      body: { ...params, async: true },
    });
  }

  async getPackJob(jobId) {
    return this.requestJson(`/v1/avatars/packs/jobs/${encodeURIComponent(jobId)}`);
  }

  async listPackJobs() {
    return this.requestJson("/v1/avatars/packs/jobs");
  }

  async cancelPackJob(jobId) {
    return this.requestJson(`/v1/avatars/packs/jobs/${encodeURIComponent(jobId)}`, { method: "DELETE" });
  }

  async importPack(payload) {
    return this.requestJson("/v1/avatars/packs/import", {
      method: "POST",
      body: payload,
    });
  }

  async deletePack(id) {
    return this.requestJson(`/v1/avatars/packs/${encodeURIComponent(id)}`, {
      method: "DELETE",
    });
  }

  async unloadGpu() {
    return this.requestJson("/v1/avatars/unload", {
      method: "POST",
      body: {},
    });
  }

  packThumbnailUrl(id) {
    return this.url(`/v1/avatars/packs/${encodeURIComponent(id)}/thumbnail`);
  }

  packVisemesUrl(id) {
    return this.url(`/v1/avatars/packs/${encodeURIComponent(id)}/visemes`);
  }

  packBundleUrl(id, { download = false } = {}) {
    return this.url(`/v1/avatars/packs/${encodeURIComponent(id)}/bundle`, download ? { download: 1 } : {});
  }

  packMicroModelUrl(id, { download = false, info = false } = {}) {
    const q = { v: 3 };
    if (download) q.download = 1;
    if (info) q.info = 1;
    return this.url(`/v1/avatars/packs/${encodeURIComponent(id)}/micro-model`, q);
  }

  packEmbedBundleUrl(id, { format = "avpack", voice_mode = "neural", gender = "female", bg = "", greeting = "" } = {}) {
    return this.url(`/v1/avatars/packs/${encodeURIComponent(id)}/embed-bundle`, {
      format,
      voice_mode,
      gender,
      bg,
      greeting,
    });
  }

  embedIframeUrl(query = {}) {
    return this.url("/v1/avatars/ui/embed/index.html", query, false);
  }

  async fetchPackBundle(id) {
    const res = await fetch(`${this.baseUrl}/v1/avatars/packs/${encodeURIComponent(id)}/bundle`, { headers: this.headers() });
    if (!res.ok) throw new Error(`Pack download failed (HTTP ${res.status})`);
    return res.arrayBuffer();
  }

  async fetchPackMicroModel(id) {
    const res = await fetch(`${this.baseUrl}/v1/avatars/packs/${encodeURIComponent(id)}/micro-model?v=3`, { headers: this.headers() });
    if (!res.ok) throw new Error(`Micro-model download failed (HTTP ${res.status})`);
    return res.arrayBuffer();
  }

  async fetchPackMicroModelInfo(id) {
    return this.requestJson(`/v1/avatars/packs/${encodeURIComponent(id)}/micro-model?info=1`);
  }

  streamUrl(id, format = "mp4", extraQuery = {}) {
    return this.url(`/v1/avatars/sessions/${encodeURIComponent(id)}/stream`, {
      format,
      ...extraQuery,
    });
  }

  snapshotUrl(id) {
    return this.url(`/v1/avatars/sessions/${encodeURIComponent(id)}/snapshot`);
  }

  /**
   * Call OAIY's OpenAI-compatible chat endpoint (non-streaming for crisp TTS turn delivery,
   * with AbortSignal support for instant barge-in interrupt).
   * When `model` is omitted/empty, OAIY automatically routes to its configured default LLM.
   */
  async chatCompletion({ model, messages, max_tokens = 256, temperature = 0.7, signal }) {
    const body = { messages, max_tokens, temperature, stream: false };
    if (model) body.model = model;
    return this.requestJson("/v1/chat/completions", {
      method: "POST",
      body,
      signal,
    });
  }

  /**
   * Stream LLM text deltas directly from `/v1/chat/completions` (`stream: true`) so client-side
   * `tts.computer` WASM can synthesize & speak each sentence on client CPU at 0% TTS/Avatar GPU!
   */
  async streamChatCompletion({ model, messages, max_tokens = 220, temperature = 0.7, signal, onDelta }) {
    const body = { messages, max_tokens, temperature, stream: true };
    if (model) body.model = model;
    const res = await fetch(`${this.baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: this.headers({ "Content-Type": "application/json" }),
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok) {
      const txt = await res.text().catch(() => "");
      throw new Error(txt || `Chat completion failed (HTTP ${res.status})`);
    }
    if (!res.body || typeof res.body.getReader !== "function") {
      // Fallback for runtimes without ReadableStream
      const data = await res.json();
      const content = data?.choices?.[0]?.message?.content || "";
      if (content && onDelta) onDelta(content);
      return content;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    let full = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === "[DONE]") continue;
        try {
          const obj = JSON.parse(payload);
          const delta = obj?.choices?.[0]?.delta?.content || "";
          if (delta) {
            full += delta;
            if (onDelta) onDelta(delta);
          }
        } catch {}
      }
    }
    return full;
  }

  /**
   * Generate an avatar portrait using OAIY's configured default image model.
   * - Prompt-only: `POST /v1/images/generations` (uses `media.image.default_model`)
   * - With reference photo(s) for likeness: `POST /v1/images/edits` (uses `default_edit_model`
   *   or `default_model` when edit-capable).
   * Always omits `model` so OAIY's configured default is respected, and passes `release: true`
   * so image weights free VRAM immediately afterward.
   */
  async generateImage({ prompt, size, images = [], seed, release = true, signal } = {}) {
    const refs = (Array.isArray(images) ? images : []).filter(Boolean);
    const body = {
      prompt,
      response_format: "b64_json",
      release,
    };
    if (size) body.size = size;
    if (Number.isInteger(seed) && seed >= 0) body.seed = seed;
    if (refs.length > 0) {
      body.images = refs.map((url) => ({ image_url: url }));
      return this.requestJson("/v1/images/edits", { method: "POST", body, signal });
    }
    return this.requestJson("/v1/images/generations", { method: "POST", body, signal });
  }
}

/**
 * FormLogic relay transport (drop-in replacement for remote hosting).
 * Relays the exact same `/v1/avatars/*` and `/v1/chat/completions` endpoints
 * through a FormLogic relay base URL such as `https://app.formlogic.dev/relay/<nodeId>`.
 */
export class FormLogicRelayTransport extends LocalOaiyTransport {
  constructor({ relayUrl, nodeId = "", token = "" } = {}) {
    const cleanBase = String(relayUrl || "").replace(/\/+$/, "");
    const prefix = nodeId ? `${cleanBase}/relay/${encodeURIComponent(nodeId)}` : cleanBase;
    super({ baseUrl: prefix, apiKey: token });
    this.kind = "formlogic-relay";
    this.nodeId = nodeId;
  }
}

export function createTransport(config) {
  if (config.mode === "formlogic-relay") {
    return new FormLogicRelayTransport({
      relayUrl: config.baseUrl,
      nodeId: config.nodeId,
      token: config.apiKey,
    });
  }
  return new LocalOaiyTransport({
    baseUrl: config.baseUrl,
    apiKey: config.apiKey,
  });
}
