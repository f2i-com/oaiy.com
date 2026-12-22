import { createTransport } from "./transport.js";
import { confirmByPressingTwice, followPackJob, formatElapsed, unfinishedPackJob } from "./pack-actions.js";
import { PcmStreamPlayer, encodeWavMonoPcm16, bytesToBase64 } from "./audio-player.js";
import { ClientAvatarPackPlayer } from "./pack-player.js";
import { ClientAvatarMicroPlayer } from "./avatar-micro-player.js";
import { ClientNeuralTtsEngine } from "./tts-engine.js";

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];

const state = {
  transport: null,
  discovery: null,
  session: null,
  hasLlm: false,
  defaultLlm: "",
  defaultImage: "",
  defaultImageEdit: "",
  imageStep: 64,
  imageEditStep: 64,
  uploadedPhotoDataUrl: "",
  uploadedPhotoName: "",
  rawPortraitDataUrl: "",
  rawPortraitLabel: "",
  portraitDataUrl: "",
  portraitWidth: 0,
  portraitHeight: 0,
  createMode: "prompt",
  renderMode: "avatar_pack",
  packs: [],
  selectedPackId: "",
  bakingPack: false,
  bakeJobId: "", // the pack job shown beside its Cancel button
  background: { kind: "original", id: "studio-dark", color: "#1e293b", imageSrc: "", blurPx: 4 },
  generatingBg: false,
  cropFocus: 0.25,
  cropAxis: "none",
  cropSeq: 0,
  generatingPortrait: false,
  refDataUrls: [],
  voiceCloneDataUrl: "",
  voiceCloneName: "",
  ttsBackend: "tts_computer", // "tts_computer" (client CPU) | "qwen3_tts" (server GPU)
  localTts: new ClientNeuralTtsEngine(),
  sse: null,
  clientPack: new ClientAvatarPackPlayer(),
  clientPackMode: false,
  microPlayer: new ClientAvatarMicroPlayer(),
  microMode: false, // false | "avm1" | "instant"
  activePackId: "",
  localPackFile: null,
  autoLoadedInitial: false,
  sourceTab: "upload",
  pcmPlayer: new PcmStreamPlayer({ sampleRate: 48000, channels: 2 }),
  av: {
    speechQueue: [],
    playingSpeech: false,
    waitingChunk: false,
    anchorMs: 0,
    chunksPlayed: 0,
    genMs: 495,
    frameTimers: [],
    idleTimers: [],
    nextChunkTimer: null,
    blendRaf: null,
    blendSeq: 0,
    prevImg: null,
  },
  muted: false,
  chatHistory: [],
  chatAbort: null,
  activeChatBubble: null,
  activeChatText: "",
  micRecording: false,
  micCtx: null,
  micStream: null,
  micSamples: [],
};

const VOICE_PRESETS = {
  warm: "A warm, friendly adult host voice, clear and expressive with a natural conversational pace.",
  energetic: "An upbeat, lively, cheerful voice with bright energy and crisp articulation.",
  calm: "A deep, calm, steady voice with reassuring warmth and relaxed pacing.",
  british: "A lively, expressive storyteller voice with a refined British accent and warm delivery.",
  clear: "",
};

const STYLE_PRESETS = {
  photoreal: {
    prompt: "Photorealistic studio portrait of a friendly creative host, shoulders up, looking naturally into the camera, soft key lighting, clean shallow depth-of-field studio background",
    likeness: "Preserve the exact facial likeness of the person in the reference photo. Clean photorealistic studio portrait from shoulders up, looking naturally into the camera, soft balanced studio lighting, clean shallow depth-of-field background",
  },
  cyberpunk: {
    prompt: "Cinematic cyberpunk character portrait, futuristic techwear jacket, subtle cyan and magenta neon rim lighting, shoulders up, looking naturally into the camera, crisp facial detail",
    likeness: "Preserve the exact facial likeness of the person in the reference photo. Transform into a cinematic cyberpunk portrait wearing futuristic techwear, subtle cyan and magenta neon rim lighting, shoulders up, looking naturally into the camera",
  },
  anime: {
    prompt: "High-detail modern anime character portrait, warm expressive eyes, crisp cel-shaded lighting, shoulders up, looking directly at the camera, clean stylized studio backdrop",
    likeness: "Preserve the recognizable facial likeness, hair, and features of the person in the reference photo in a high-detail modern anime portrait style, shoulders up, looking directly at the camera, clean stylized backdrop",
  },
  "3d": {
    prompt: "Stylized 3D animated character portrait with soft Pixar-like subsurface lighting, expressive friendly face, shoulders up, looking into the camera, warm clean backdrop",
    likeness: "Preserve the recognizable facial likeness of the person in the reference photo as a stylized 3D animated character portrait, soft cinematic lighting, shoulders up, looking into the camera, clean backdrop",
  },
  fantasy: {
    prompt: "Fantasy RPG adventurer portrait in finely detailed cloak and armor trim, warm golden hour lighting, shoulders up, looking naturally into the camera, painterly realism",
    likeness: "Preserve the exact facial likeness of the person in the reference photo. Reimagine as a fantasy RPG character in finely detailed medieval traveler attire, warm golden lighting, shoulders up, looking naturally into the camera",
  },
};

let toastTimer = null;
function toast(msg, isError = false) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.toggle("err", isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4200);
}

function setPill(el, text, cls) {
  el.textContent = text;
  el.className = `pill ${cls}`;
}

function readAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result || ""));
    r.onerror = () => reject(new Error("Could not read file"));
    r.readAsDataURL(file);
  });
}

// ---------- Tabs ----------
function switchTab(tab) {
  $$(".tabs button").forEach((b) => b.setAttribute("aria-selected", String(b.dataset.tab === tab)));
  $$(".panel").forEach((p) => { p.hidden = p.dataset.panel !== tab; });
  if (tab === "embed") refreshEmbedUi();
}
$$(".tabs button").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// Source tab inside Create New Avatar wizard ("Upload Photo" vs "Generate with AI")
function setSourceTab(which) {
  state.sourceTab = which === "ai" ? "ai" : "upload";
  $$("[data-source-tab]").forEach((b) => {
    b.setAttribute("aria-selected", String(b.dataset.sourceTab === state.sourceTab));
  });
  if ($("#source-upload-pane")) $("#source-upload-pane").hidden = state.sourceTab !== "upload";
  if ($("#source-ai-pane")) $("#source-ai-pane").hidden = state.sourceTab !== "ai";
}
$$("[data-source-tab]").forEach((btn) => {
  btn.addEventListener("click", () => setSourceTab(btn.dataset.sourceTab));
});

// ---------- Transport selector ----------
$("#transport-mode").addEventListener("change", () => {
  const relay = $("#transport-mode").value === "formlogic-relay";
  $("#relay-node").hidden = !relay;
  $("#oaiy-url").placeholder = relay ? "https://your-formlogic-relay" : "http://127.0.0.1:8080";
});

// ---------- Connect & Discover OAIY ----------
async function connect() {
  const mode = $("#transport-mode").value;
  const baseUrl = $("#oaiy-url").value.trim() || "http://127.0.0.1:8080";
  const nodeId = $("#relay-node").value.trim();
  const apiKey = $("#oaiy-key").value.trim();
  state.transport = createTransport({ mode, baseUrl, nodeId, apiKey });

  setPill($("#conn-pill"), "Connecting…", "busy");
  try {
    const doc = await state.transport.discover();
    state.discovery = doc;
    if (doc?.auth?.required && !doc.models) {
      setPill($("#conn-pill"), "API key needed", "err");
      toast("This OAIY gateway requires an API key.", true);
      return;
    }

    // The plugin can discover a newly downloaded model before the next host rescan.
    const fresh = await state.transport.requestJson("/v1/avatars/models").catch(() => null);
    const avatars = Array.isArray(fresh?.data) ? fresh.data : doc?.models?.avatar || [];
    state.discovery = { ...doc, models: { ...doc.models, avatar: avatars } };
    const llms = doc?.models?.llm || [];
    const images = doc?.models?.image || [];
    const savedVoices = (doc?.voices?.saved || []).map((v) => v.name).filter(Boolean);
    const stockVoices = doc?.voices?.openai_names || ["alloy", "nova", "echo", "shimmer"];
    const allVoices = [...new Set([...savedVoices, ...stockVoices])];

    state.hasLlm = llms.length > 0;
    state.defaultLlm = doc?.defaults?.llm || llms.find((m) => m.default)?.id || llms[0]?.id || "";
    state.defaultImage = doc?.defaults?.image || images.find((m) => m.default)?.id || images[0]?.id || "";
    state.defaultImageEdit = doc?.defaults?.image_edit || images.find((m) => m.edit_default)?.id || images.find((m) => m.edits)?.id || "";
    const defImgObj = images.find((m) => m.id === state.defaultImage);
    const defEditObj = images.find((m) => m.id === state.defaultImageEdit);
    state.imageStep = Number(defImgObj?.size_step) || 64;
    state.imageEditStep = Number(defEditObj?.size_step) || state.imageStep || 64;

    renderGeneratorModels();

    $("#chat-model").innerHTML = llms.length
      ? [
          `<option value="" selected>OAIY Default (${escapeHtml(state.defaultLlm)})</option>`,
          ...llms.map((m) => `<option value="${escapeAttr(m.id)}">${escapeHtml(m.id)}</option>`),
        ].join("")
      : `<option value="">No LLM configured</option>`;

    const voiceHtml = allVoices.map((v) => `<option value="${escapeAttr(v)}">${escapeHtml(v)}</option>`).join("");
    $("#tts-voice").innerHTML = voiceHtml;
    $("#chat-voice").innerHTML = voiceHtml;
    updateVoiceUi();

    const hasAvatar = avatars.length > 0;
    await refreshPacks({ silent: true });
    $("#setup-note").textContent = hasAvatar
      ? `Connected to OAIY Studio v${doc.version || "?"} · ${avatars.length} avatar, ${images.length} image, ${llms.length} LLM, ${(doc?.models?.speech || []).length} speech model(s)${state.packs.length ? ` · ${state.packs.length} saved pack(s)` : ""}.`
      : state.packs.length
        ? `Connected to OAIY Studio · ${state.packs.length} Zero-GPU Avatar Pack(s) ready (no GPU avatar model required).`
        : "Connected to OAIY, but no Avatar model is installed yet. Open OAIY Studio -> Get models -> Avatars -> Vidu-S3 or LongCat 1.6.";

    updateRenderModeUi();
    updateCreateUi();
    refreshEmbedUi();
    setPill($("#conn-pill"), "Connected", "on");
    toast("Connected to OAIY Studio");

    // An avatar being made goes on in the plugin when the page is closed or loaded again.
    resumePackJobs();

    // Auto-load the newest saved Zero-GPU avatar pack on first connect so the stage is immediately alive!
    if (!state.autoLoadedInitial && !isStageReady() && state.packs.length > 0) {
      state.autoLoadedInitial = true;
      const preferred = state.packs.find((p) => p.transparent) || state.packs[0];
      if (preferred) {
        launchSavedPack(preferred.id, { silent: true }).catch(() => {});
      }
    }
  } catch (err) {
    state.discovery = null;
    renderGeneratorModels();
    state.hasLlm = false;
    state.defaultLlm = "";
    state.defaultImage = "";
    state.defaultImageEdit = "";
    state.packs = [];
    renderPacksList();
    updateRenderModeUi();
    updateCreateUi();
    setPill($("#conn-pill"), "Offline", "err");
    $("#setup-note").textContent = `Could not reach ${baseUrl}: ${err.message}`;
    toast(`Connection failed: ${err.message}`, true);
  }
}

$("#connect-btn").addEventListener("click", connect);

function selectedAvatarModelObj() {
  const id = $("#avatar-model")?.value || "";
  const list = state.discovery?.models?.avatar || [];
  return list.find((m) => m.id === id) || null;
}

function generatorFor(model) {
  return model?.generator || (model?.family === "longcat-avatar-1.6" ? "longcat" : "vidu");
}

function renderGeneratorModels() {
  const generator = $("#avatar-generator").value;
  const select = $("#avatar-model");
  const models = (state.discovery?.models?.avatar || [])
    .filter(m => generator === "auto" || generatorFor(m) === generator);
  const preferred = models.find(m => m.id === select.value && m.files_present !== false)
    || models.find(m => m.default && m.files_present !== false)
    || models.find(m => m.files_present !== false);
  select.innerHTML = models.map(m => {
    const family = generatorFor(m) === "longcat" ? "LongCat Avatar" : "Vidu-S3";
    const info = m.files_present === false ? "missing files" : family;
    return `<option value="${escapeAttr(m.id)}" ${m === preferred ? "selected" : ""} ${m.files_present === false ? "disabled" : ""}>${escapeHtml(m.id)} · ${info}</option>`;
  }).join("") || '<option value="">No model installed</option>';
  select.disabled = !preferred;
  syncAvatarModelUi();
}

function syncAvatarModelUi() {
  const m = selectedAvatarModelObj();
  const isLongCat = generatorFor(m) === "longcat";
  const available = m && m.files_present !== false;
  $("#generator-note").textContent = available
    ? `${isLongCat ? "LongCat Avatar" : "Vidu-S3"} uses a GPU to bake the pack. The browser plays phoneme frames and speech on the CPU.`
    : "Install this generator’s model in OAIY’s Get models panel to bake a pack. Saved packs still play locally.";
  $("#refiner-row").hidden = !available || isLongCat || !m.refiner_available;
  if ($("#refiner-row").hidden && $("#use-refiner").checked) {
    $("#use-refiner").checked = false;
    if (state.rawPortraitDataUrl) cropPortraitToSelectedResolution();
  }
  $("#longcat-opts").hidden = !available || !isLongCat;
  $("#live-references").hidden = state.session?.has_gpu_session
    ? state.session.generator === "longcat" : isLongCat;
  updateRenderModeUi();
}

function generationOptions() {
  const model = selectedAvatarModelObj();
  if (!model || model.files_present === false) throw new Error("Choose an installed avatar model");
  const options = {
    generator: $("#avatar-generator").value,
    model: model.id,
    portrait: state.portraitDataUrl,
    prompt: $("#init-prompt").value.trim() || undefined,
    seed: Number.parseInt($("#seed").value || "42", 10),
  };
  const size = $("#resolution").value;
  if (size !== "auto") options.size = size;
  if (generatorFor(model) === "longcat") {
    options.steps = Number($("#longcat-steps").value);
    options.low_vram = $("#longcat-low-vram").checked;
  } else {
    options.use_refiner = $("#use-refiner").checked;
    if (state.refDataUrls.length) options.references = state.refDataUrls;
  }
  return options;
}

$("#avatar-generator").addEventListener("change", renderGeneratorModels);
$("#avatar-model").addEventListener("change", syncAvatarModelUi);

// ---------- Render Efficiency Modes & Saved Zero-GPU Avatar Packs ----------
const RENDER_MODE_INFO = {
  smart_idle: {
    badge: "0% GPU Idle",
    note: "Pre-renders 6 subtle choreographed idle loops, runs at 0% GPU while silent, and wakes the GPU only while speaking.",
  },
  avatar_pack: {
    badge: "0% GPU Browser",
    note: "Save idle motion and five frames per mouth shape for each pose. The browser uses speech timing to play them on the CPU.",
  },
  live: {
    badge: "Live GPU",
    note: "Continuous live GPU rendering every 0.5s. Supports continuous live mid-stream direction steering.",
  },
};

function setRenderMode(mode) {
  if (!RENDER_MODE_INFO[mode]) mode = "smart_idle";
  state.renderMode = mode;
  $$(".mode-btn").forEach((b) => {
    b.setAttribute("aria-selected", String(b.dataset.renderMode === mode));
  });
  updateRenderModeUi();
}

function updateRenderModeUi() {
  const info = RENDER_MODE_INFO[state.renderMode] || RENDER_MODE_INFO.smart_idle;
  $("#mode-summary-badge").textContent = info.badge;
  $("#render-mode-note").textContent = info.note;

  const hasAvatarModel = Boolean(selectedAvatarModelObj() && !$("#avatar-model").disabled);
  const selectedPack = state.packs.find((p) => p.id === state.selectedPackId) || null;
  const packsCard = $("#packs-card");
  if (packsCard) packsCard.hidden = false;
  $("#packs-count-badge").textContent = `${state.packs.length} saved`;
  $("#import-local-pack").hidden = !(state.localPackFile && state.discovery);
  const wantAlpha = Boolean($("#bake-transparent")?.checked ?? true);
  $("#bake-pack-btn").disabled = !state.transport || !hasAvatarModel || !state.portraitDataUrl || state.bakingPack;
  if ($("#instant-photo-btn")) {
    $("#instant-photo-btn").disabled = !state.portraitDataUrl || state.bakingPack;
  }
  if (!state.bakingPack) {
    $("#bake-pack-btn").textContent = wantAlpha ? "Create Transparent Avatar Pack & Micro-Model" : "Create Avatar Pack & Micro-Model";
  }

  const startBtn = $("#start-btn");
  if (state.renderMode === "avatar_pack") {
    if (selectedPack) {
      startBtn.textContent = `Launch "${selectedPack.name}" (0% GPU)`;
      startBtn.disabled = !state.transport || state.bakingPack;
    } else {
      startBtn.textContent = "Bake & Launch Full-Frame Pack";
      startBtn.disabled = !hasAvatarModel || !state.portraitDataUrl || state.bakingPack;
    }
  } else if (state.renderMode === "live") {
    startBtn.textContent = "Start Live GPU Avatar Session";
    startBtn.disabled = !hasAvatarModel || !state.portraitDataUrl || state.bakingPack;
  } else {
    startBtn.textContent = "Start Avatar (Smart Idle · 0% GPU Idle)";
    startBtn.disabled = !hasAvatarModel || !state.portraitDataUrl || state.bakingPack;
  }
}

async function refreshPacks({ silent = false } = {}) {
  if (!state.transport) {
    state.packs = [];
    renderPacksList();
    return;
  }
  try {
    const res = await state.transport.listPacks();
    state.packs = Array.isArray(res?.data) ? res.data : [];
    if (state.selectedPackId && !state.packs.some((p) => p.id === state.selectedPackId)) {
      state.selectedPackId = "";
    }
    renderPacksList();
    updateRenderModeUi();
    refreshEmbedUi();
  } catch (err) {
    if (!silent) toast(`Could not load Avatar Packs: ${err.message}`, true);
  }
}

function renderPacksList() {
  const box = $("#packs-list");
  if (!box) return;
  if (!state.packs.length) {
    box.innerHTML = `<p class="note">No saved avatars yet. Open a local .avpack with Load File, or create one from a portrait below.</p>`;
    return;
  }
  box.innerHTML = state.packs
    .map((p) => {
      const sel = p.id === state.selectedPackId ? " selected" : "";
      const thumb = state.transport ? state.transport.packThumbnailUrl(p.id) : "";
      const vCount = p.viseme_count || 6;
      const vVars = p.variants_per_viseme || 1;
      const isV4 = (p.format_version || 0) >= 4 || (p.pose_count || 0) > 0;
      const isAlpha = Boolean(p.transparent || p.codec === "webp_alpha");
      const totalPos = 1 + Math.max(0, vCount - 1) * vVars;
      const posShort = isV4
        ? `${p.pose_count || 1} ${p.pose_count === 1 ? "pose" : "poses"} · ${p.pool_frame_count ?? "?"} frames · ${p.size_mb ?? "?"} MB`
        : vVars > 1
          ? `${totalPos} pos · v3`
          : `${vCount} visemes`;
      const source = p.generator === "longcat" ? "LongCat · " : p.generator === "vidu" ? "Vidu-S3 · " : "";
      const details = isV4 ? `${source}${p.width}×${p.height} · ${posShort}` : `${p.width}×${p.height} · ${p.idle_loops} loops · ${posShort}`;
      const detailsFull = isV4
        ? `${p.width}×${p.height} ${isAlpha ? "Transparent RGBA " : ""}Full-Frame Pose Pack (OAIYAVP4 · ${(p.codec || "webp").toUpperCase()}) · ${p.idle_loops} idle loops · ${p.pose_count} sway poses × ${totalPos} mouth frames · ${p.pool_frame_count} stored frames · ${p.size_mb ?? "?"} MB`
        : `${p.width}×${p.height} · ${p.idle_loops} idle loops · ${totalPos} mouth positions (${vCount} visemes × ${vVars}) · ${p.size_mb ?? "?"} MB`;
      const dlUrl = state.transport ? state.transport.packBundleUrl(p.id, { download: true }) : "";
      const alphaBadge = isAlpha ? `<span class="alpha-tag" title="True transparent RGBA alpha channel — instant changeable backgrounds">Alpha</span>` : "";
      return `<div class="pack-row${sel}" data-pack-id="${escapeAttr(p.id)}">
        <img class="pack-thumb" src="${escapeAttr(thumb)}" alt="${escapeAttr(p.name)}">
        <div class="pack-info" title="${escapeAttr(detailsFull)}">
          <strong>${escapeHtml(p.name)}${alphaBadge}${p.frame_matching === "landmarks" ? '<span class="alpha-tag" title="Lip shapes measured on generated frames">Lip matched</span>' : ""}</strong>
          <span>${escapeHtml(details)}</span>
        </div>
        <div class="pack-actions">
          <button type="button" class="btn primary small" data-pack-launch="${escapeAttr(p.id)}" title="Play this frame pack on the CPU">Use</button>
          ${isV4 ? `<button type="button" class="btn ghost small" data-pack-micro="${escapeAttr(p.id)}" title="Run ultra-tiny ~220 KB continuous 60fps client-CPU Micro-Model">Micro</button>` : ""}
          ${isV4 ? `<button type="button" class="btn ghost small" data-pack-embed="${escapeAttr(p.id)}" title="Embed this avatar on any website with tts.computer">Embed</button>` : ""}
          <button type="button" class="btn ghost small" data-pack-visemes="${escapeAttr(p.id)}" title="${isV4 ? "Inspect multi-pose full-frame contact sheet" : `Inspect all ${totalPos} baked mouth positions`}">${isV4 ? "Poses" : "Visemes"}</button>
          <a class="btn ghost small" href="${escapeAttr(dlUrl)}" download="${escapeAttr(p.id)}.avpack" data-pack-download="${escapeAttr(p.id)}" title="Download compact .avpack (${escapeAttr(String(p.size_mb ?? "?"))} MB)" style="text-decoration:none;display:inline-flex;align-items:center">↓</a>
          <button type="button" class="btn ghost small" data-pack-delete="${escapeAttr(p.id)}" title="Delete pack" aria-label="Delete ${escapeAttr(p.name)}">×</button>
        </div>
      </div>`;
    })
    .join("");

  box.querySelectorAll(".pack-row").forEach((row) => {
    row.addEventListener("click", (e) => {
      if (e?.target?.tagName === "BUTTON" || (typeof e?.target?.closest === "function" && e.target.closest("button"))) {
        return;
      }
      const pid = row.dataset.packId;
      state.selectedPackId = state.selectedPackId === pid ? "" : pid;
      if (state.selectedPackId && state.renderMode !== "avatar_pack") {
        setRenderMode("avatar_pack");
      } else {
        updateRenderModeUi();
      }
      renderPacksList();
    });
  });
  box.querySelectorAll("[data-pack-launch]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      if (typeof e?.stopPropagation === "function") e.stopPropagation();
      launchSavedPack(btn.dataset.packLaunch);
    });
  });
  box.querySelectorAll("[data-pack-micro]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      if (typeof e?.stopPropagation === "function") e.stopPropagation();
      launchMicroModel(btn.dataset.packMicro);
    });
  });
  box.querySelectorAll("[data-pack-embed]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      if (typeof e?.stopPropagation === "function") e.stopPropagation();
      openEmbedForPack(btn.dataset.packEmbed);
    });
  });
  box.querySelectorAll("[data-pack-visemes]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      if (typeof e?.stopPropagation === "function") e.stopPropagation();
      const pid = btn.dataset.packVisemes;
      const pack = state.packs.find((x) => x.id === pid);
      if (!pack || !state.transport) return;
      showPackVisemesPreview(pack);
    });
  });
  box.querySelectorAll("[data-pack-download]").forEach((link) => {
    link.addEventListener("click", (e) => {
      if (typeof e?.stopPropagation === "function") e.stopPropagation();
    });
  });
  box.querySelectorAll("[data-pack-delete]").forEach((btn) => {
    confirmByPressingTwice(btn, async () => {
      const pid = btn.dataset.packDelete;
      if (!state.transport) return;
      try {
        await state.transport.deletePack(pid);
        if (state.selectedPackId === pid) state.selectedPackId = "";
        $("#pack-visemes-wrap").hidden = true;
        await refreshPacks();
        toast("Deleted Avatar Pack");
      } catch (err) {
        toast(`Delete failed: ${err.message}`, true);
      }
    });
  });
}

$$(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => setRenderMode(btn.dataset.renderMode));
});

$("#pack-visemes-close")?.addEventListener("click", () => {
  $("#pack-visemes-wrap").hidden = true;
});

function showPackVisemesPreview(pack) {
  if (!pack || !state.transport) return;
  const vCount = pack.viseme_count || 6;
  const vVars = pack.variants_per_viseme || 1;
  const isV4 = (pack.format_version || 0) >= 4 || (pack.pose_count || 0) > 0;
  const totalPos = 1 + Math.max(0, vCount - 1) * vVars;
  if (isV4) {
    $("#pack-visemes-label").textContent = `${pack.pose_count || 1}-pose pack (${pack.pool_frame_count ?? "?"} ${(pack.codec || "webp").toUpperCase()} frames · ${pack.size_mb ?? "?"} MB) · ${pack.name}`;
  } else {
    const ver = pack.format_version >= 3 || vVars > 1
      ? ` (${totalPos} positions · OAIYAVP3 Approach/Peak/Release)`
      : pack.format_version >= 2 || vCount >= 12
        ? " (4×3 OAIYAVP2)"
        : " (6-strip v1)";
    $("#pack-visemes-label").textContent = `${totalPos}-Position Mouth Bank${ver} · ${pack.name}`;
  }
  $("#pack-visemes-img").src = state.transport.packVisemesUrl(pack.id);
  const legend = $("#pack-visemes-legend");
  if (legend) {
    const names = Array.isArray(pack.viseme_names) && pack.viseme_names.length
      ? pack.viseme_names
      : vCount >= 12
        ? ["sil", "PP", "FF", "TH", "DD", "SS", "CH", "IY", "EH", "AA", "OH", "OO"]
        : ["closed", "narrow", "mid_open", "wide_open", "rounded", "sibilant"];
    legend.textContent = isV4
      ? `Each row shows one pose at rest, then PP · FF · SS · IY · EH · AA · OH · OO. ${pack.frame_matching === "landmarks" ? "The worker matched lip shapes in the generated frames." : pack.frame_matching === "mixed" ? "Some poses use audio and image cues because the face was hard to track." : pack.frame_matching === "audiovisual" ? "The worker matched these poses using audio and image cues." : ""}`
      : vVars > 1 && names.length === 12
        ? `34 positions (6×6 grid): sil + 11 visemes × 3 real motion states [Approach · Peak · Release] (${names.slice(1).join(" · ")})`
        : vCount >= 12 && names.length === 12
          ? `R1: ${names.slice(0, 4).join(" · ")}  |  R2: ${names.slice(4, 8).join(" · ")}  |  R3: ${names.slice(8, 12).join(" · ")}`
          : names.join(" · ");
  }
  $("#pack-visemes-wrap").hidden = false;
}

function isStageReady() {
  return Boolean(
    state.session ||
    (state.clientPackMode && state.clientPack.loaded) ||
    (state.microMode && state.microPlayer.loaded)
  );
}

// Switching to CPU playback should also release any live inference session.
function closePreviousStage() {
  const id = state.session?.id;
  cleanupSessionUi();
  if (id) state.transport.endSession(id).catch(() => {});
}

function playLocalPack(parsed, name) {
  state.clientPackMode = true;
  state.clientPack.startIdle();
  $("#stage-placeholder").hidden = true;
  $("#meta-badge").textContent = `${name} · ${parsed.width}×${parsed.height} at ${parsed.fps} fps · ${parsed.poolFrameCount} frames`;
  setPill($("#session-pill"), "Local Pack", "on");
  setPill($("#gpu-pill"), "Browser CPU", "eco");
  $("#gpu-pill").hidden = false;
  $("#t-src").textContent = "Phoneme frames";
  $("#t-bb").textContent = "Off";
  $("#t-vae").textContent = "Off";
  $("#t-tot").textContent = "Local playback";
  setSessionControls(true);
  updateRenderModeUi();
}

// File playback is private. Upload the file only on an explicit library save.
$("#import-local-pack").addEventListener("click", async () => {
  const file = state.localPackFile;
  if (!state.transport || !file) return;
  const btn = $("#import-local-pack");
  btn.disabled = true;
  try {
    const name = file.name.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").trim() || "Imported Avatar";
    const imported = await state.transport.importPack({ name, data_b64: bytesToBase64(new Uint8Array(await file.arrayBuffer())) });
    if (file === state.localPackFile && imported?.id) {
      state.activePackId = state.selectedPackId = imported.id;
      state.localPackFile = null;
      updateStageEmbedButton();
      setSessionControls(true);
    }
    await refreshPacks();
  } catch (err) {
    toast(`Could not save this pack: ${err.message}`, true);
  } finally {
    btn.disabled = false;
  }
});

async function loadLocalAvatarFile(file) {
  if (!file) return;
  try {
    closePreviousStage();
    state.selectedPackId = "";
    const buf = await file.arrayBuffer();
    const bytes = new Uint8Array(buf);
    const magic = bytes.length >= 8 ? String.fromCharCode(...bytes.subarray(0, 8)) : "";
    $("#stage-placeholder").hidden = true;
    const canvas = $("#avatar-canvas");
    if (magic === "OAIYAVM1") {
      const parsed = await state.microPlayer.loadAvmBuffer(buf, canvas);
      await state.microPlayer.setBackground(state.background);
      state.microMode = "avm1";
      state.clientPackMode = false;
      state.activePackId = "";
      state.microPlayer.startIdle();
      const kb = (parsed.sizeBytes / 1024).toFixed(1);
      $("#meta-badge").textContent = `${file.name} · ${parsed.width}×${parsed.height} · ${kb} KB Micro-Model (60 fps CPU)`;
      setPill($("#session-pill"), "Micro-Model", "on");
      setPill($("#gpu-pill"), "0% GPU · 60fps CPU", "eco");
      $("#gpu-pill").hidden = false;
      $("#t-src").textContent = `OAIYAVM1 (${kb} KB)`;
      $("#t-bb").textContent = "0 ms (off)";
      $("#t-vae").textContent = "0 ms (off)";
      $("#t-tot").textContent = `${state.microPlayer.avgRenderMs.toFixed(2)} ms · CPU`;
      setSessionControls(true);
      toast(`Loaded ${file.name} (${kb} KB · 60fps continuous CPU Micro-Model)`);
      return;
    }

    const parsed = await state.clientPack.loadBuffer(buf, canvas);
    await state.clientPack.setBackground(state.background);
    state.localPackFile = file;
    setTtsBackend("tts_computer");
    playLocalPack(parsed, file.name);
    toast(`Loaded ${file.name} (${(parsed.sizeBytes / 1048576).toFixed(2)} MB, ${parsed.poolFrameCount} frames) — ready to speak!`);
  } catch (err) {
    cleanupSessionUi();
    toast(`Could not load avatar file: ${err.message}`, true);
  }
}

$("#local-pack-file")?.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  e.target.value = "";
  loadLocalAvatarFile(file);
});
$("#hero-pack-pick")?.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  e.target.value = "";
  loadLocalAvatarFile(file);
});
$("#hero-photo-pick")?.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  e.target.value = "";
  if (!file) return;
  await setPortraitFile(file);
  if (state.portraitDataUrl) {
    await launchInstantPhoto(state.portraitDataUrl, file.name);
  }
});

async function launchMicroModel(packId) {
  if (!state.transport) return toast("Connect to OAIY first", true);
  try { state.localTts.ensureAudioContext(); } catch {}
  state.selectedPackId = packId;
  state.activePackId = packId;
  renderPacksList();

  const meta = state.packs.find((p) => p.id === packId) || null;
  setPill($("#session-pill"), "Compiling Micro-Model…", "busy");
  $("#setup-note").textContent = "Loading compact OAIYAVM1 client-CPU continuous micro-model (~220 KB, 0% GPU)…";

  try {
    closePreviousStage();
    state.activePackId = packId;
    const t0 = performance.now();
    const buf = await state.transport.fetchPackMicroModel(packId);
    $("#stage-placeholder").hidden = true;
    const parsed = await state.microPlayer.loadAvmBuffer(buf, $("#avatar-canvas"));
    await state.microPlayer.setBackground(state.background);
    state.microMode = "avm1";
    state.clientPackMode = false;
    state.microPlayer.startIdle();

    const kb = (parsed.sizeBytes / 1024).toFixed(1);
    const loadMs = Math.round(performance.now() - t0);
    $("#meta-badge").textContent = `${meta?.name || packId} · ${parsed.width}×${parsed.height} · ${kb} KB Micro-Model (60 fps CPU)`;
    setPill($("#session-pill"), "Micro-Model", "on");
    setPill($("#gpu-pill"), "0% GPU · 60fps CPU", "eco");
    $("#gpu-pill").hidden = false;
    $("#t-src").textContent = `OAIYAVM1 (${kb} KB)`;
    $("#t-bb").textContent = "0 ms (off)";
    $("#t-vae").textContent = "0 ms (off)";
    $("#t-tot").textContent = `${state.microPlayer.avgRenderMs.toFixed(2)} ms/f · CPU`;
    setSessionControls(true);
    updateStageEmbedButton();
    $("#setup-note").textContent = `Tiny Micro-Model "${meta?.name || packId}" ready (${kb} KB, loaded in ${loadMs}ms, 60 fps continuous articulatory lip-sync at 0% GPU)!`;
    toast(`Micro-Model live (${kb} KB · 60fps Client CPU · 0% GPU)`);
  } catch (err) {
    setPill($("#session-pill"), "Error", "err");
    $("#setup-note").textContent = `Micro-model failed: ${err.message}`;
    toast(`Micro-model failed: ${err.message}`, true);
  }
}

async function launchInstantPhoto(dataUrl, label = "Instant Photo") {
  if (!dataUrl) return toast("Upload or generate a portrait photo first", true);
  try { state.localTts.ensureAudioContext(); } catch {}
  try {
    closePreviousStage();
    $("#stage-placeholder").hidden = true;
    const info = await state.microPlayer.loadInstantPortrait(dataUrl, $("#avatar-canvas"));
    await state.microPlayer.setBackground(state.background);
    state.microMode = "instant";
    state.clientPackMode = false;
    state.activePackId = "";
    state.microPlayer.startIdle();

    $("#meta-badge").textContent = `${label} · ${info.width}×${info.height} · Instant 0-GPU Preview (60 fps CPU)`;
    setPill($("#session-pill"), "Instant Photo", "on");
    setPill($("#gpu-pill"), "0% GPU · Instant CPU", "eco");
    $("#gpu-pill").hidden = false;
    $("#t-src").textContent = "Instant Photo Rig (CPU)";
    $("#t-bb").textContent = "0 ms (off)";
    $("#t-vae").textContent = "0 ms (off)";
    $("#t-tot").textContent = `${state.microPlayer.avgRenderMs.toFixed(2)} ms/f · CPU`;
    setSessionControls(true);
    updateStageEmbedButton();
    $("#setup-note").textContent = `Instant 0-GPU preview live for "${label}" — type below to hear it speak with tts.computer, or click "Create Transparent Avatar Pack" for full HD teeth/lighting & transparency!`;
    toast(`Instant 0-GPU photo preview live — type below to speak!`);
  } catch (err) {
    toast(`Instant preview failed: ${err.message}`, true);
  }
}

$("#instant-photo-btn")?.addEventListener("click", () => {
  launchInstantPhoto(state.portraitDataUrl, state.rawPortraitLabel || "Portrait");
});

$("#bake-transparent")?.addEventListener("change", () => updateRenderModeUi());

/** How a pack job goes, beside its Cancel button; `null`: nothing is being made any more. */
function showBakeProgress(job, { stage = job?.stage || "Creating avatar…" } = {}) {
  const wrap = $("#bake-progress-wrap");
  const elapsed = job ? formatElapsed(job.elapsed_secs) : "";
  state.bakeJobId = job?.id || "";
  wrap.classList.toggle("working", Boolean(job));
  $("#bake-cancel-btn").hidden = !state.bakeJobId;
  $("#bake-elapsed-text").textContent = elapsed;
  if (!job) return;
  wrap.hidden = false;
  // (written only as it changes: a screen reader says it each time it is)
  if ($("#bake-stage-text").textContent !== stage) $("#bake-stage-text").textContent = stage;
  $("#bake-progress-fill").style.width = `${Math.max(0, Math.min(100, Math.round(job.progress || 0)))}%`;
  $("#bake-pack-btn").textContent = `Creating avatar… ${elapsed}`;
}

/** Follow `job` to its end with its progress shown: the pack it made, or null where it was cancelled. */
async function packFromJob(transport, job) {
  $("#bake-cancel-btn").disabled = false;
  const ended = await followPackJob(transport, job, {
    onProgress: (now) => showBakeProgress(now),
    onReconnecting: (last) => showBakeProgress(last, { stage: "Reconnecting to OAIY…" }),
  });
  if (ended.status === "cancelled") return null;
  if (ended.status !== "completed" || !ended.pack) throw new Error(ended.error || "Avatar Pack job failed");
  return ended.pack;
}

/** The bar's last word, and the page ready for another pack. */
function endBake(words, { full = false } = {}) {
  showBakeProgress(null);
  $("#bake-stage-text").textContent = words;
  $("#bake-progress-fill").style.width = full ? "100%" : "0%";
  state.bakingPack = false;
  updateRenderModeUi();
  setTimeout(() => { if (!state.bakingPack) $("#bake-progress-wrap").hidden = true; }, 3500);
}

function showBakeError(err) {
  const words = err.lost ? err.message : `Pack creation failed: ${err.message}`;
  $("#setup-note").textContent = words;
  endBake(words);
  toast(words, true);
}

function showBakeCancelled() {
  $("#setup-note").textContent = "Avatar cancelled. Nothing was saved.";
  endBake("Cancelled");
}

$("#bake-cancel-btn").addEventListener("click", async () => {
  if (!state.bakeJobId || !state.transport) return;
  $("#bake-cancel-btn").disabled = true;
  try {
    // (the job's next check finds it cancelled)
    await state.transport.cancelPackJob(state.bakeJobId);
  } catch (err) {
    $("#bake-cancel-btn").disabled = false;
    toast(`Could not cancel: ${err.message}`, true);
  }
});

/** Show the packs the plugin is still making, one after another, as the page connects. */
async function resumePackJobs() {
  const transport = state.transport;
  if (state.bakingPack) return;
  let job = await unfinishedPackJob(transport);
  // (one may have been started here meanwhile)
  while (job && !state.bakingPack) {
    state.bakingPack = true;
    updateRenderModeUi();
    try {
      const pack = await packFromJob(transport, job);
      if (!pack) {
        showBakeCancelled();
      } else {
        await refreshPacks();
        endBake("Avatar Pack ready!", { full: true });
        $("#setup-note").textContent = `"${pack.name}" is ready. Select Use on it to talk to it.`;
        toast(`Avatar "${pack.name}" is ready`);
      }
    } catch (err) {
      showBakeError(err);
      if (err.lost) return;
    }
    job = await unfinishedPackJob(transport);
  }
}

$("#bake-pack-btn")?.addEventListener("click", async () => {
  if (!state.transport) return toast("Connect to OAIY first", true);
  if (!state.portraitDataUrl) return toast("Upload or generate a portrait image first", true);
  const transport = state.transport;

  const payload = {
    ...generationOptions(),
    name: $("#pack-name").value.trim() || state.rawPortraitLabel.replace(/\.[^.]+$/, "") || undefined,
    transparent: $("#bake-transparent").checked,
    unload_gpu_after_bake: $("#unload-after-bake").checked,
    voice: getLocalTtsOptions().gender,
    use_tts_calibration: true,
  };

  state.bakingPack = true;
  updateRenderModeUi();
  showBakeProgress({ elapsed_secs: 0, progress: 0 }, { stage: "Sending the portrait…" });

  try {
    // Use async job queue (`POST /v1/avatars/packs?async=1`) with live stage progress (zero timeout risk!).
    const job = await transport.bakePackAsync(payload);
    const pack = job?.object === "avatar.pack.job" ? await packFromJob(transport, job) : job;
    if (!pack) return showBakeCancelled();

    $("#pack-name").value = "";
    state.selectedPackId = pack.id;
    state.activePackId = pack.id;
    setRenderMode("avatar_pack");
    await refreshPacks();
    showPackVisemesPreview(pack);
    const isAlpha = Boolean(pack.transparent || pack.codec === "webp_alpha");
    endBake("Avatar Pack & Micro-Model ready!", { full: true });
    $("#setup-note").textContent = `Created "${pack.name}" (${pack.width}×${pack.height}, ${isAlpha ? "Transparent RGBA " : ""}${pack.pose_count} poses, ${pack.pool_frame_count} frames, ${pack.size_mb} MB in ${(pack.bake_ms / 1000).toFixed(1)}s) — ready to talk or embed!`;
    toast(`Avatar "${pack.name}" ready (${pack.size_mb} MB) — ready to use or embed!`);
    await launchSavedPack(pack.id);
  } catch (err) {
    showBakeError(err);
  }
});

async function launchSavedPack(packId, { silent = false } = {}) {
  if (!state.transport) return toast("Connect to OAIY first", true);
  closePreviousStage();
  state.selectedPackId = packId;
  state.activePackId = packId;
  setRenderMode("avatar_pack");
  renderPacksList();

  const meta = state.packs.find((p) => p.id === packId) || null;
  const isV4 = Boolean(meta && ((meta.format_version || 0) >= 4 || (meta.pose_count || 0) > 0));

  setPill($("#session-pill"), isV4 ? "Loading Pack…" : "Launching…", "busy");
  $("#start-btn").disabled = true;
  $("#setup-note").textContent = isV4
    ? `Loading full-frame .avpack (${meta?.size_mb ?? "?"} MB) into browser memory…`
    : "Launching Zero-GPU Avatar Pack from disk (< 20 ms, 0% GPU)…";
  try {
    let preloadedV4 = false;
    if (isV4) {
      const t0 = performance.now();
      const buf = await state.transport.fetchPackBundle(packId);
      const parsed = await state.clientPack.loadBuffer(buf, $("#avatar-canvas"));
      await state.clientPack.setBackground(state.background);
      preloadedV4 = true;
      if (canRunWasmTtsInBrowser() && state.localTts.canPlayLocally() && state.ttsBackend === "tts_computer") {
        playLocalPack(parsed, meta.name || packId);
        $("#setup-note").textContent = "Ready to speak locally. Audio and phoneme frames play in this browser.";
        return;
      }
      const ms = Math.round(performance.now() - t0);
      $("#setup-note").textContent = `Loaded ${parsed.poolFrameCount} ${parsed.codec.toUpperCase()} frames (${(parsed.sizeBytes / 1048576).toFixed(2)} MB) in ${ms} ms. Starting local playback…`;
    }
    const session = await state.transport.startSession({
      render_mode: "avatar_pack",
      pack_id: packId,
    });
    if (!preloadedV4 && (session.pack_format_version || 0) >= 4) {
      const buf = await state.transport.fetchPackBundle(packId);
      await state.clientPack.loadBuffer(buf, $("#avatar-canvas"));
      await state.clientPack.setBackground(state.background);
      preloadedV4 = true;
    }
    state.clientPackMode = preloadedV4;
    onSessionStarted(session, session.prompt || "");
    updateStageEmbedButton();
    $("#setup-note").textContent = preloadedV4
      ? `Browser Full-Frame Pose Pack "${meta?.name || packId}" live (0% GPU · ready to talk or embed)!`
      : `Zero-GPU Pack "${packId}" running at 0% GPU!`;
    if (!silent) {
      toast(preloadedV4 ? `Avatar "${meta?.name || packId}" ready (0% GPU)` : "Zero-GPU Avatar Pack launched (0% GPU)");
    }
  } catch (err) {
    state.clientPackMode = false;
    state.clientPack.stop();
    setPill($("#session-pill"), "Error", "err");
    $("#setup-note").textContent = `Launch failed: ${err.message}`;
    if (!silent) toast(err.message, true);
  } finally {
    updateRenderModeUi();
  }
}

// ---------- Portrait Cropping & Avatar Portrait Generator ----------
function align16(v) {
  return Math.max(160, Math.min(1024, Math.round(v / 16) * 16));
}

function resolveTargetResolution(resVal, srcW, srcH) {
  if (resVal && resVal !== "auto" && resVal.includes("x")) {
    const [ws, hs] = resVal.split("x");
    const w = Number.parseInt(ws, 10);
    const h = Number.parseInt(hs, 10);
    if (w > 0 && h > 0) return { w, h, isAuto: false };
  }
  const aspect = Math.max(0.25, Math.min(4.0, (srcW || 480) / Math.max(1, srcH || 288)));
  const targetArea = 480 * 288;
  const h = Math.sqrt(targetArea / aspect);
  const w = h * aspect;
  return { w: align16(w), h: align16(h), isAuto: true };
}

function pickGenerationSize(resVal, isLikeness) {
  const step = Math.max(16, (isLikeness ? state.imageEditStep : state.imageStep) || 64);
  if (!resVal || resVal === "auto" || !resVal.includes("x")) {
    // In likeness mode, omit size so OAIY keeps the uploaded photo's aspect at ~1 MP.
    // In prompt-only mode, generate a 5:3 portrait frame matching Vidu-S3's native 480x288.
    return isLikeness ? undefined : "1280x768";
  }
  const [ws, hs] = resVal.split("x");
  const tw = Number.parseInt(ws, 10);
  const th = Number.parseInt(hs, 10);
  if (!(tw > 0 && th > 0)) return isLikeness ? undefined : "1280x768";
  const aspect = tw / th;
  const targetArea = 1024 * 1024;
  const roundStep = (n) => Math.max(256, Math.min(2048, Math.round(n / step) * step));
  const gh = roundStep(Math.sqrt(targetArea / aspect));
  const gw = roundStep(gh * aspect);
  return `${gw}x${gh}`;
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    let settled = false;
    const done = (ok) => {
      if (settled) return;
      settled = true;
      if (ok && (img.naturalWidth > 0 || img.width > 0)) resolve(img);
      else reject(new Error("Could not decode image for cropping"));
    };
    img.addEventListener("load", () => done(true), { once: true });
    img.addEventListener("error", () => done(false), { once: true });
    img.src = src;
    if (img.complete && img.naturalWidth > 0) done(true);
  });
}

function canvasToDataUrl(canvas, mime = "image/jpeg", quality = 0.92) {
  return new Promise((resolve) => {
    const fallback = () => {
      try {
        const u = canvas.toDataURL(mime, quality);
        resolve(u && u !== "data:," ? u : "");
      } catch {
        resolve("");
      }
    };
    if (typeof canvas.toBlob === "function") {
      try {
        canvas.toBlob(async (blob) => {
          if (!blob) return fallback();
          try {
            resolve(await readAsDataUrl(blob));
          } catch {
            fallback();
          }
        }, mime, quality);
        return;
      } catch {
        // fall through
      }
    }
    fallback();
  });
}

async function cropPortraitToSelectedResolution() {
  const seq = ++state.cropSeq;
  if (!state.rawPortraitDataUrl) {
    state.portraitDataUrl = "";
    state.portraitWidth = 0;
    state.portraitHeight = 0;
    state.cropAxis = "none";
    $("#portrait-preview").hidden = true;
    $("#portrait-preview").removeAttribute("src");
    $("#portrait-label").textContent = "Click or drop a photo (use directly, or as likeness reference below)";
    $("#crop-badge").hidden = true;
    $("#crop-controls").hidden = true;
    $("#portrait-actions").hidden = true;
    updateRenderModeUi();
    return;
  }

  try {
    const img = await loadImageElement(state.rawPortraitDataUrl);
    if (seq !== state.cropSeq) return;
    const ow = img.naturalWidth || img.width || 480;
    const oh = img.naturalHeight || img.height || 288;
    const resVal = $("#resolution").value;
    const { w: tw, h: th, isAuto } = resolveTargetResolution(resVal, ow, oh);
    const scale = $("#use-refiner").checked ? 2 : 1;
    const outW = tw * scale;
    const outH = th * scale;

    const srcAspect = ow / Math.max(1, oh);
    const dstAspect = tw / Math.max(1, th);
    let sx = 0;
    let sy = 0;
    let sw = ow;
    let sh = oh;
    let axis = "none";

    if (srcAspect > dstAspect + 0.004) {
      axis = "x";
      if (state.cropAxis !== "x") {
        state.cropFocus = 0.5;
        $("#crop-focus").value = "50";
      }
      sw = Math.min(ow, Math.round(oh * dstAspect));
      sx = Math.max(0, Math.min(ow - sw, Math.round((ow - sw) * state.cropFocus)));
    } else if (srcAspect < dstAspect - 0.004) {
      axis = "y";
      if (state.cropAxis !== "y") {
        state.cropFocus = 0.25;
        $("#crop-focus").value = "25";
      }
      sh = Math.min(oh, Math.round(ow / dstAspect));
      sy = Math.max(0, Math.min(oh - sh, Math.round((oh - sh) * state.cropFocus)));
    }
    state.cropAxis = axis;

    const canvas = $("#crop-canvas") || document.createElement("canvas");
    canvas.width = outW;
    canvas.height = outH;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.clearRect(0, 0, outW, outH);
      ctx.drawImage(img, sx, sy, sw, sh, 0, 0, outW, outH);
    }
    const cropped = await canvasToDataUrl(canvas, "image/jpeg", 0.92);
    if (seq !== state.cropSeq) return;

    state.portraitDataUrl = cropped || state.rawPortraitDataUrl;
    state.portraitWidth = outW;
    state.portraitHeight = outH;

    $("#portrait-preview").src = state.portraitDataUrl;
    $("#portrait-preview").hidden = false;
    $("#portrait-label").textContent = `${state.rawPortraitLabel} (${ow}×${oh} → ${outW}×${outH})`;
    $("#crop-badge").textContent = `${isAuto ? "Auto " : "Cropped "}${outW}×${outH}`;
    $("#crop-badge").hidden = false;
    $("#crop-controls").hidden = axis === "none";
    if (axis !== "none") {
      $("#crop-axis-label").textContent = axis === "y" ? "Vertical framing" : "Horizontal framing";
    }
    $("#portrait-actions").hidden = false;
    const canRestore = Boolean(state.uploadedPhotoDataUrl && state.rawPortraitDataUrl !== state.uploadedPhotoDataUrl);
    $("#restore-upload-btn").hidden = !canRestore;
    updateRenderModeUi();
  } catch (err) {
    if (seq !== state.cropSeq) return;
    // Fallback gracefully to the uncropped image (Vidu-S3 still crops server-side).
    state.portraitDataUrl = state.rawPortraitDataUrl;
    $("#portrait-preview").src = state.portraitDataUrl;
    $("#portrait-preview").hidden = false;
    $("#portrait-label").textContent = state.rawPortraitLabel;
    $("#portrait-actions").hidden = false;
    toast(`Preview crop fallback: ${err.message}`, true);
  }
}

async function setPortraitSource(dataUrl, label, { isUpload = false } = {}) {
  state.rawPortraitDataUrl = dataUrl;
  state.rawPortraitLabel = label;
  state.cropAxis = "none";
  if (isUpload) {
    state.uploadedPhotoDataUrl = dataUrl;
    state.uploadedPhotoName = label;
    // Auto-fill a friendly pack name from the uploaded photo filename so creating a pack is 1 click!
    const packNameEl = $("#pack-name");
    if (packNameEl && !packNameEl.value.trim() && label) {
      const clean = label
        .replace(/\.[^.]+$/, "")
        .replace(/[_-]+/g, " ")
        .replace(/\b\w/g, (c) => c.toUpperCase())
        .trim()
        .slice(0, 40);
      if (clean) packNameEl.value = clean;
    }
    // Uploading a photo automatically enables "From Photo Likeness" mode so users can
    // either start directly or stylize an avatar from their likeness in one click.
    if (state.defaultImageEdit) {
      setCreateMode("likeness");
    } else {
      updateCreateUi();
    }
  } else {
    updateCreateUi();
  }
  await cropPortraitToSelectedResolution();
}

function setCreateMode(mode) {
  state.createMode = mode === "likeness" ? "likeness" : "prompt";
  $$(".seg-btn[data-create-mode]").forEach((b) => {
    b.setAttribute("aria-selected", String(b.dataset.createMode === state.createMode));
  });
  updateCreateUi();
}

function updateCreateUi({ preserveNote = false } = {}) {
  const isLikeness = state.createMode === "likeness";
  const activeModel = isLikeness ? state.defaultImageEdit : state.defaultImage;
  const badge = $("#image-model-badge");
  const btn = $("#create-avatar-btn");
  const promptEl = $("#create-prompt");
  const noteEl = $("#create-note");

  if (!state.discovery) {
    badge.textContent = "Connect first";
    badge.classList.add("warn");
    btn.disabled = true;
    return;
  }

  if (activeModel) {
    badge.textContent = activeModel;
    badge.classList.remove("warn");
  } else {
    badge.textContent = isLikeness ? "No edit image model" : "No image model";
    badge.classList.add("warn");
  }

  promptEl.placeholder = isLikeness
    ? "Optional style/character prompt preserving your uploaded photo's likeness (e.g. Cyberpunk portrait, neon rim lighting, shoulders up)…"
    : "Describe a character portrait (e.g. Friendly sci-fi pilot, shoulders up, looking at camera, soft studio lighting)…";

  if (state.generatingPortrait) {
    btn.disabled = true;
    btn.textContent = isLikeness ? "Generating from Photo Likeness…" : "Generating Character Portrait…";
    return;
  }

  btn.textContent = isLikeness ? "Generate Avatar from Photo Likeness" : "Generate Character Portrait";

  if (!activeModel) {
    btn.disabled = true;
    if (!preserveNote) {
      noteEl.textContent = isLikeness
        ? "Configure an edit-capable default image model (e.g. Ideogram 4.6, FLUX 3, or Qwen Image) in OAIY Models."
        : "Configure a default image model in OAIY Studio -> Models to generate avatar portraits.";
    }
  } else if (isLikeness && !state.uploadedPhotoDataUrl) {
    btn.disabled = true;
    if (!preserveNote) {
      noteEl.textContent = "Upload a photo above first to create an avatar using its likeness.";
    }
  } else {
    btn.disabled = false;
    if (!preserveNote) {
      const resVal = $("#resolution").value;
      const targetDesc = resVal === "auto" ? "auto aspect" : resVal.replace("x", "×");
      noteEl.textContent = isLikeness
        ? `Uses OAIY default image model (${activeModel}) with "${state.uploadedPhotoName}" likeness, then crops to ${targetDesc}.`
        : `Uses OAIY default image model (${activeModel}) and auto-crops to ${targetDesc}.`;
    }
  }
}

$$(".seg-btn[data-create-mode]").forEach((btn) => {
  btn.addEventListener("click", () => setCreateMode(btn.dataset.createMode));
});

$$(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    const preset = STYLE_PRESETS[chip.dataset.style];
    if (!preset) return;
    $("#create-prompt").value = state.createMode === "likeness" ? preset.likeness : preset.prompt;
  });
});

$("#resolution").addEventListener("change", () => {
  updateCreateUi();
  if (state.rawPortraitDataUrl) cropPortraitToSelectedResolution();
});

$("#use-refiner").addEventListener("change", () => {
  if (state.rawPortraitDataUrl) cropPortraitToSelectedResolution();
});

$("#crop-focus").addEventListener("input", (e) => {
  state.cropFocus = Math.max(0, Math.min(1, Number(e.target.value) / 100));
  if (state.rawPortraitDataUrl) cropPortraitToSelectedResolution();
});

$("#restore-upload-btn").addEventListener("click", () => {
  if (!state.uploadedPhotoDataUrl) return;
  setPortraitSource(state.uploadedPhotoDataUrl, state.uploadedPhotoName, { isUpload: false });
  toast("Restored original uploaded photo");
});

$("#clear-portrait-btn").addEventListener("click", () => {
  state.uploadedPhotoDataUrl = "";
  state.uploadedPhotoName = "";
  state.rawPortraitDataUrl = "";
  state.rawPortraitLabel = "";
  $("#portrait-file").value = "";
  cropPortraitToSelectedResolution();
  updateCreateUi();
});

async function prepareLikenessReference(dataUrl, maxPixels = 1024 * 1024, maxSide = 1280) {
  if (!dataUrl) return dataUrl;
  try {
    const img = await loadImageElement(dataUrl);
    const ow = img.naturalWidth || img.width || 0;
    const oh = img.naturalHeight || img.height || 0;
    if (!(ow > 0 && oh > 0)) return dataUrl;
    const areaScale = Math.sqrt(maxPixels / Math.max(1, ow * oh));
    const sideScale = maxSide / Math.max(ow, oh);
    const scale = Math.min(1, areaScale, sideScale);
    if (scale >= 0.99) return dataUrl;
    const nw = Math.max(64, Math.round((ow * scale) / 16) * 16);
    const nh = Math.max(64, Math.round((oh * scale) / 16) * 16);
    const canvas = $("#crop-canvas") || document.createElement("canvas");
    canvas.width = nw;
    canvas.height = nh;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.clearRect(0, 0, nw, nh);
      ctx.drawImage(img, 0, 0, ow, oh, 0, 0, nw, nh);
    }
    const resized = await canvasToDataUrl(canvas, "image/jpeg", 0.92);
    return resized || dataUrl;
  } catch {
    return dataUrl;
  }
}

$("#create-avatar-btn").addEventListener("click", async () => {
  if (!state.transport) return toast("Connect to OAIY first", true);
  const isLikeness = state.createMode === "likeness";
  if (isLikeness && !state.uploadedPhotoDataUrl) {
    return toast("Upload a photo first for likeness generation", true);
  }
  let prompt = $("#create-prompt").value.trim();
  if (!prompt) {
    if (isLikeness) {
      prompt = STYLE_PRESETS.photoreal.likeness;
    } else {
      return toast("Enter a character prompt (or click a style preset)", true);
    }
  }

  const resVal = $("#resolution").value;
  const genSize = pickGenerationSize(resVal, isLikeness);
  const activeModel = (isLikeness ? state.defaultImageEdit : state.defaultImage) || "OAIY default";

  state.generatingPortrait = true;
  updateCreateUi();
  $("#create-note").textContent = `Generating ${genSize ? genSize.replace("x", "×") : "aspect-matched"} avatar with ${activeModel}…`;

  try {
    const refUrl = isLikeness ? await prepareLikenessReference(state.uploadedPhotoDataUrl) : "";
    const res = await state.transport.generateImage({
      prompt,
      size: genSize,
      images: refUrl ? [refUrl] : [],
      release: true,
    });
    const item = res?.data?.[0];
    let imgDataUrl = "";
    if (item?.b64_json) {
      imgDataUrl = `data:image/png;base64,${item.b64_json}`;
    } else if (item?.url) {
      const r = await fetch(item.url);
      imgDataUrl = await readAsDataUrl(await r.blob());
    }
    if (!imgDataUrl) throw new Error("OAIY image generation returned no image");

    const usedModel = res?.model || activeModel;
    const label = isLikeness ? `Likeness avatar (${usedModel})` : `Generated (${usedModel})`;
    await setPortraitSource(imgDataUrl, label, { isUpload: false });
    const packNameEl = $("#pack-name");
    if (packNameEl && !packNameEl.value.trim()) {
      const slugName = prompt
        .replace(/[^\w\s-]/g, "")
        .split(/\s+/)
        .slice(0, 4)
        .join(" ")
        .trim();
      if (slugName) packNameEl.value = slugName.slice(0, 36);
    }
    setSourceTab("upload");
    $("#create-note").textContent = `Created with ${usedModel} · cropped to ${state.portraitWidth}×${state.portraitHeight}. Ready to preview or bake!`;
    toast(`Portrait ready (${usedModel}, ${state.portraitWidth}×${state.portraitHeight}) — preview or create pack below!`);
  } catch (err) {
    $("#create-note").textContent = `Generation failed: ${err.message}`;
    toast(`Avatar generation failed: ${err.message}`, true);
  } finally {
    state.generatingPortrait = false;
    updateCreateUi({ preserveNote: true });
  }
});

// ---------- Portrait & References ----------
async function setPortraitFile(file) {
  if (!file) return;
  try {
    const dataUrl = await readAsDataUrl(file);
    await setPortraitSource(dataUrl, file.name, { isUpload: true });
  } catch (err) {
    toast(err.message, true);
  }
}

$("#portrait-file").addEventListener("change", (e) => setPortraitFile(e.target.files?.[0]));
const drop = $("#portrait-drop");
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("drag"); });
drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("drag");
  setPortraitFile(e.dataTransfer?.files?.[0]);
});

$("#refs-files").addEventListener("change", async (e) => {
  const files = [...(e.target.files || [])].slice(0, 3);
  state.refDataUrls = [];
  const box = $("#refs-thumbs");
  box.innerHTML = "";
  for (const f of files) {
    const url = await readAsDataUrl(f);
    state.refDataUrls.push(url);
    const img = document.createElement("img");
    img.src = url;
    img.title = f.name;
    box.appendChild(img);
  }
});

// ---------- Live Session & Streaming ----------
function clearAvPlayback(flushAudio = true) {
  const av = state.av;
  for (const t of av.frameTimers) clearTimeout(t);
  for (const t of av.idleTimers) clearTimeout(t);
  if (av.nextChunkTimer) clearTimeout(av.nextChunkTimer);
  if (av.blendRaf) {
    cancelAnimationFrame(av.blendRaf);
    av.blendRaf = null;
  }
  av.blendSeq += 1;
  av.prevImg = null;
  av.frameTimers = [];
  av.idleTimers = [];
  av.nextChunkTimer = null;
  av.speechQueue = [];
  av.playingSpeech = false;
  av.waitingChunk = false;
  av.chunksPlayed = 0;
  av.genMs = 495;
  if (flushAudio) state.pcmPlayer.flush();
}

function showStageFrame(b64, { crossfadeMs = 0 } = {}) {
  if (!b64) return;
  const canvas = $("#avatar-canvas");
  const imgEl = $("#avatar-img");
  const ctx = canvas && typeof canvas.getContext === "function" ? canvas.getContext("2d") : null;
  if (!ctx) {
    if (!imgEl) return;
    imgEl.src = `data:image/jpeg;base64,${b64}`;
    imgEl.hidden = false;
    return;
  }

  const av = state.av;
  const seq = ++av.blendSeq;
  const nextImg = new Image();
  nextImg.onload = () => {
    if (seq !== av.blendSeq) return;
    const nw = nextImg.naturalWidth || nextImg.width || 384;
    const nh = nextImg.naturalHeight || nextImg.height || 224;
    if (canvas.width !== nw || canvas.height !== nh) {
      canvas.width = nw;
      canvas.height = nh;
      av.prevImg = null;
    }
    if (imgEl) imgEl.hidden = true;
    canvas.hidden = false;

    if (av.blendRaf) {
      cancelAnimationFrame(av.blendRaf);
      av.blendRaf = null;
    }
    const prev = av.prevImg;
    if (crossfadeMs > 4 && prev && (prev.naturalWidth || prev.width) === nw && (prev.naturalHeight || prev.height) === nh) {
      const t0 = performance.now();
      const step = (now) => {
        if (seq !== av.blendSeq) return;
        const u = Math.min(1, (now - t0) / crossfadeMs);
        // Smoothstep ease so lip transitions glide organically without harsh 25 Hz snapping.
        const alpha = u * u * (3 - 2 * u);
        ctx.globalAlpha = 1;
        ctx.drawImage(prev, 0, 0, nw, nh);
        ctx.globalAlpha = alpha;
        ctx.drawImage(nextImg, 0, 0, nw, nh);
        ctx.globalAlpha = 1;
        if (u < 1) {
          av.blendRaf = requestAnimationFrame(step);
        } else {
          av.blendRaf = null;
          av.prevImg = nextImg;
        }
      };
      av.blendRaf = requestAnimationFrame(step);
    } else {
      ctx.globalAlpha = 1;
      ctx.drawImage(nextImg, 0, 0, nw, nh);
      av.prevImg = nextImg;
    }
  };
  nextImg.src = `data:image/jpeg;base64,${b64}`;
}

function playIdleFrames(frames) {
  const av = state.av;
  for (const t of av.idleTimers) clearTimeout(t);
  av.idleTimers = [];
  if (!frames || frames.length === 0) return;
  const n = frames.length;
  showStageFrame(frames[0], { crossfadeMs: 0 });
  for (let k = 1; k < n; k++) {
    const delay = Math.round((k * 500) / n);
    const tid = setTimeout(() => {
      if (!av.playingSpeech) showStageFrame(frames[k], { crossfadeMs: 0 });
    }, delay);
    av.idleTimers.push(tid);
  }
}

function startSpeechPlayback() {
  const av = state.av;
  for (const t of av.idleTimers) clearTimeout(t);
  av.idleTimers = [];
  av.playingSpeech = true;
  av.waitingChunk = false;
  if (state.clientPackMode && state.clientPack.loaded) {
    state.clientPack.enterSpeaking();
  }
  // Match the exact 40 ms Web Audio scheduling lead-in of PcmStreamPlayer & SoftN AudioStream.
  av.anchorMs = performance.now() + 40;
  av.chunksPlayed = 0;
  $("#speaking-badge").hidden = false;
  setPill($("#session-pill"), "Speaking", "on");
  scheduleNextSpeechChunk();
}

function scheduleNextSpeechChunk() {
  const av = state.av;
  if (av.nextChunkTimer) {
    clearTimeout(av.nextChunkTimer);
    av.nextChunkTimer = null;
  }
  if (av.speechQueue.length === 0) {
    av.waitingChunk = true;
    return;
  }
  av.waitingChunk = false;
  const item = av.speechQueue.shift();
  const now = performance.now();
  let chunkStart = av.anchorMs + av.chunksPlayed * 500;
  let chunkDurMs = 500;
  av.chunksPlayed += 1;

  if (item.pcm) {
    const audioInfo = state.pcmPlayer.enqueueBase64Pcm16(item.pcm, item.sampleRate, item.channels);
    if (audioInfo && typeof audioInfo.startDelayMs === "number") {
      // Lock visual lip-sync directly to Web Audio's real hardware output timestamp + outputLatency
      // minus a 22 ms optical blend midpoint lead so peak mouth shapes land on the exact beat!
      const hwLat = typeof audioInfo.outputLatencyMs === "number" ? audioInfo.outputLatencyMs : 0;
      chunkStart = now + Math.max(0, audioInfo.startDelayMs + hwLat - 22);
      if (audioInfo.durationMs > 50) chunkDurMs = audioInfo.durationMs;
      av.anchorMs = chunkStart - (av.chunksPlayed - 1) * 500;
    }
  }

  const useClientPack = state.clientPackMode && state.clientPack.loaded && Array.isArray(item.timeline) && item.timeline.length > 0;
  const frames = item.frames || [];
  const timeline = item.timeline || [];
  const n = useClientPack ? timeline.length : frames.length;
  const crossfadeMs = 0;
  for (let k = 0; k < n; k++) {
    const targetMs = chunkStart + (k * chunkDurMs) / Math.max(1, n);
    const delay = Math.max(0, Math.round(targetMs - now));
    const tid = setTimeout(() => {
      if (useClientPack) {
        const pair = timeline[k];
        const v = Array.isArray(pair) ? pair[0] : 0;
        const vr = Array.isArray(pair) ? pair[1] : 1;
        state.clientPack.renderSpeakingFrame(v, vr);
      } else {
        showStageFrame(frames[k], { crossfadeMs });
      }
    }, delay);
    av.frameTimers.push(tid);
  }
  // Trim finished timer IDs periodically.
  if (av.frameTimers.length > 64) {
    av.frameTimers.splice(0, av.frameTimers.length - 32);
  }

  // Hand the next 0.5 s chunk to Web Audio 35 ms before the current chunk finishes so
  // consecutive chunks stitch with exact zero-sample gapless playback.
  const nextDelay = Math.max(20, Math.round(chunkStart + 465 - performance.now()));
  av.nextChunkTimer = setTimeout(() => {
    av.nextChunkTimer = null;
    if (av.speechQueue.length > 0) {
      scheduleNextSpeechChunk();
    } else {
      av.waitingChunk = true;
      // If the utterance finished (queue_remaining was 0), wait the last 35 ms then return to Live.
      if (item.queueRemaining === 0) {
        const endTid = setTimeout(() => {
          if (av.waitingChunk && av.speechQueue.length === 0) {
            av.playingSpeech = false;
            av.waitingChunk = false;
            if (state.clientPackMode && state.clientPack.loaded) {
              state.clientPack.exitSpeaking();
            }
            $("#speaking-badge").hidden = true;
            if (state.session) setPill($("#session-pill"), "Live", "on");
          }
        }, 55);
        av.frameTimers.push(endTid);
      }
    }
  }, nextDelay);
}

function onSyncedAvChunk(c) {
  const av = state.av;
  const frames = Array.isArray(c.frames_jpeg) ? c.frames_jpeg : [];
  const timeline = Array.isArray(c.viseme_timeline) ? c.viseme_timeline : [];
  if (c.speaking) {
    if (c.render_source === "avatar_pack") {
      av.genMs = 20;
    } else if (typeof c.total_ms === "number" && c.total_ms > 50) {
      av.genMs = av.genMs * 0.65 + c.total_ms * 0.35;
    }
    const rem = Math.max(0, Number(c.queue_remaining) || 0);
    av.speechQueue.push({
      frames,
      timeline,
      pcm: c.pcm_i16_48k_stereo_b64 || "",
      sampleRate: c.sample_rate || 48000,
      channels: c.channels || 2,
      queueRemaining: rem,
      isPack: c.render_source === "avatar_pack",
    });
    if (av.waitingChunk) {
      // Re-anchor clock cleanly so lip-sync stays locked even after any transient GPU hiccup.
      av.waitingChunk = false;
      av.anchorMs = performance.now() + 40;
      av.chunksPlayed = 0;
      scheduleNextSpeechChunk();
    } else if (!av.playingSpeech) {
      const excess = Math.max(0, av.genMs - 485);
      const need = excess <= 25
        ? 1
        : Math.min(4, Math.max(2, Math.ceil((rem * excess) / 490)));
      if (av.speechQueue.length >= need || rem === 0) {
        startSpeechPlayback();
      }
    }
  } else {
    // Never enqueue silent idle PCM (prevents Web Audio cursor drift!).
    if (state.localTts.isSpeaking) {
      // Client-CPU `tts.computer` is currently driving local speaking playback — don't overwrite badges!
      return;
    }
    if (!av.playingSpeech) {
      $("#speaking-badge").hidden = true;
      setPill($("#session-pill"), "Live", "on");
      if (!(state.clientPackMode && state.clientPack.loaded)) {
        playIdleFrames(frames);
      }
    } else if (av.waitingChunk && av.speechQueue.length === 0) {
      av.playingSpeech = false;
      av.waitingChunk = false;
      $("#speaking-badge").hidden = true;
      setPill($("#session-pill"), "Live", "on");
      if (state.clientPackMode && state.clientPack.loaded) {
        state.clientPack.exitSpeaking();
      } else {
        playIdleFrames(frames);
      }
    }
  }
}

function detachStreams({ keepClientPack = false } = {}) {
  if (state.sse) {
    state.sse.close();
    state.sse = null;
  }
  if (!keepClientPack) {
    state.clientPackMode = false;
    state.clientPack.stop();
    state.microMode = false;
    state.microPlayer.stop();
  }
  clearAvPlayback(true);
  const vid = $("#avatar-video");
  if (vid) {
    if (typeof vid.pause === "function") {
      try { vid.pause(); } catch {}
    }
    vid.removeAttribute("src");
    vid.removeAttribute("poster");
    if (typeof vid.load === "function") {
      try { vid.load(); } catch {}
    }
    vid.hidden = true;
  }
  const img = $("#avatar-img");
  if (img) {
    img.removeAttribute("src");
    img.hidden = true;
  }
  const canvas = $("#avatar-canvas");
  if (canvas && !keepClientPack) {
    canvas.hidden = true;
  }
  if (!keepClientPack) {
    $("#stage-placeholder").hidden = false;
  }
  $("#speaking-badge").hidden = true;
}

function attachStreams(session) {
  const useClientPack = Boolean(state.clientPackMode && state.clientPack.loaded && session.render_mode === "avatar_pack");
  detachStreams({ keepClientPack: useClientPack });
  const mode = $("#stream-mode").value;
  $("#stage-placeholder").hidden = true;

  if (useClientPack) {
    // The server supplies speech and a timed sequence of mouth shapes. The client draws the pack.
    const canvas = $("#avatar-canvas");
    if (canvas) canvas.hidden = false;
    try { state.pcmPlayer.ensureContext(); } catch {}
    state.clientPack.startIdle();
    openSseStream(session.id, { mode: "synced", clientPack: true });
    return;
  }

  if (mode === "synced") {
    const img = $("#avatar-img");
    img.hidden = false;
    try { state.pcmPlayer.ensureContext(); } catch {}
    openSseStream(session.id, { mode: "synced" });
  } else if (mode === "mjpeg") {
    const img = $("#avatar-img");
    img.src = state.transport.streamUrl(session.id, "mjpeg");
    img.hidden = false;
    try { state.pcmPlayer.ensureContext(); } catch {}
    openSseStream(session.id, { mode: "mjpeg" });
  } else {
    const vid = $("#avatar-video");
    vid.muted = state.muted;
    if (state.muted) vid.setAttribute("muted", ""); else vid.removeAttribute("muted");
    vid.setAttribute("poster", state.transport.snapshotUrl(session.id));
    vid.src = state.transport.streamUrl(session.id, mode);
    vid.hidden = false;
    if (typeof vid.play === "function") {
      vid.play().catch(() => {
        vid.muted = true;
        state.muted = true;
        $("#mute-btn").textContent = "Unmute";
        vid.play().catch(() => {});
      });
    }
    openSseStream(session.id, { mode: "video" });
  }
}

function updateGpuStatusUi({ render_mode, render_source, gpu_active, speaking, idle_loops_ready, idle_loops_target }) {
  const pill = $("#gpu-pill");
  const srcEl = $("#t-src");
  if (!pill) return;
  pill.hidden = false;
  if (render_source === "avatar_pack" || render_mode === "avatar_pack") {
    const p = state.packs.find((x) => x.id === state.session?.pack_id);
    const isV4 = Boolean(state.clientPackMode || (p && ((p.format_version || 0) >= 4 || (p.pose_count || 0) > 0)));
    const vCount = p?.viseme_count || 12;
    const vVars = p?.variants_per_viseme || 1;
    const totalPos = 1 + Math.max(0, vCount - 1) * vVars;
    setPill(pill, isV4 ? "0% GPU · Browser Pack" : "0% GPU · Pack", "eco");
    if (srcEl) {
      if (state.localTts.isSpeaking) {
        srcEl.textContent = "tts.computer Neural (0% GPU)";
      } else {
        srcEl.textContent = isV4
          ? (speaking ? "Full-Frame Pose Pack (Browser)" : "Full-Frame Idle (Browser)")
          : (speaking ? (vVars > 1 ? `${totalPos}-Pos Pack (0% GPU)` : `${vCount}-Viseme Pack (0% GPU)`) : "Pack Idle (0% GPU)");
      }
    }
  } else if (render_source === "cached_idle" || (!gpu_active && render_mode === "smart_idle")) {
    setPill(pill, "0% GPU · Idle Loop", "eco");
    if (srcEl) srcEl.textContent = "Cached Idle (0% GPU)";
  } else if (
    render_mode === "smart_idle" &&
    !speaking &&
    typeof idle_loops_target === "number" &&
    idle_loops_target > 0 &&
    (idle_loops_ready ?? 0) < idle_loops_target
  ) {
    setPill(pill, `Baking Idle (${idle_loops_ready ?? 0}/${idle_loops_target})`, "busy");
    if (srcEl) srcEl.textContent = `Baking Idle ${idle_loops_ready ?? 0}/${idle_loops_target}`;
  } else {
    setPill(pill, speaking ? "GPU Active · Speech" : "GPU Active · Live", "gpu");
    if (srcEl) srcEl.textContent = speaking ? "Live GPU (Speech)" : "Live GPU";
  }
}

function openSseStream(sessionId, { mode = "synced", clientPack = false } = {}) {
  if (state.sse) state.sse.close();
  const extra = clientPack ? { client_pack: 1 } : (mode === "synced" ? { frames: 1 } : {});
  const url = state.transport.streamUrl(sessionId, "sse", extra);
  const es = new EventSource(url);
  state.sse = es;

  es.addEventListener("ready", (ev) => {
    try {
      const r = JSON.parse(ev.data);
      if (mode === "synced" && !clientPack && r.head_jpeg) showStageFrame(r.head_jpeg);
    } catch {}
  });

  es.addEventListener("chunk", (ev) => {
    try {
      const c = JSON.parse(ev.data);
      $("#t-chunks").textContent = String((c.chunk_index ?? 0) + 1);
      const isZeroGpu = c.render_source === "cached_idle" || c.render_source === "avatar_pack" || c.gpu_active === false;
      $("#t-bb").textContent = isZeroGpu ? "0 ms (off)" : `${c.backbone_ms ?? 0} ms`;
      $("#t-vae").textContent = isZeroGpu ? "0 ms (off)" : `${c.vae_ms ?? 0} ms`;
      $("#t-tot").textContent = clientPack ? "0 ms · Local Browser" : (isZeroGpu ? `${c.total_ms ?? 0} ms · 0% GPU` : `${c.total_ms ?? 0} ms`);
      updateGpuStatusUi(c);

      if (mode === "synced") {
        onSyncedAvChunk(c);
      } else {
        $("#speaking-badge").hidden = !c.speaking;
        setPill($("#session-pill"), c.speaking ? "Speaking" : "Live", "on");
        if (mode === "mjpeg" && c.speaking && c.pcm_i16_48k_stereo_b64) {
          state.pcmPlayer.enqueueBase64Pcm16(
            c.pcm_i16_48k_stereo_b64,
            c.sample_rate || 48000,
            c.channels || 2
          );
        }
      }
    } catch {
      // ignore malformed telemetry event
    }
  });

  es.addEventListener("mode", (ev) => {
    try {
      const m = JSON.parse(ev.data);
      if (state.session && m.render_mode) {
        state.session.render_mode = m.render_mode;
        if ($("#live-mode-select") && (m.render_mode === "smart_idle" || m.render_mode === "live")) {
          $("#live-mode-select").value = m.render_mode;
        }
        updateGpuStatusUi({
          render_mode: m.render_mode,
          render_source: m.render_mode === "avatar_pack" ? "avatar_pack" : (m.gpu_active ? "gpu" : "cached_idle"),
          gpu_active: Boolean(m.gpu_active),
          speaking: false,
        });
      }
    } catch {}
  });

  es.addEventListener("chat_delta", (ev) => {
    try {
      const d = JSON.parse(ev.data);
      if (typeof d.text === "string" && d.text.length > 0 && state.activeChatBubble) {
        state.activeChatText += d.text;
        state.activeChatBubble.textContent = state.activeChatText;
        const log = $("#chat-log");
        if (log) log.scrollTop = log.scrollHeight;
      }
    } catch {}
  });

  es.addEventListener("chat_done", (ev) => {
    try {
      const d = JSON.parse(ev.data);
      if (state.activeChatBubble && typeof d.text === "string" && d.text.length > 0) {
        state.activeChatText = d.text;
        state.activeChatBubble.textContent = d.text;
        const log = $("#chat-log");
        if (log) log.scrollTop = log.scrollHeight;
      }
    } catch {}
  });

  es.addEventListener("ended", (ev) => {
    let reason = "ended";
    try { reason = JSON.parse(ev.data).reason || reason; } catch {}
    toast(`Avatar session ended: ${reason}`);
    cleanupSessionUi();
  });

  es.onerror = () => {
    // Browser auto-reconnects SSE while session stays live.
  };
}

function updateStageEmbedButton() {
  const btn = $("#stage-embed-btn");
  if (!btn) return;
  const pid = state.activePackId || state.session?.pack_id || "";
  btn.hidden = !pid;
}

$("#stage-embed-btn")?.addEventListener("click", () => {
  const pid = state.activePackId || state.session?.pack_id || state.selectedPackId || state.packs[0]?.id;
  if (pid) openEmbedForPack(pid);
  else switchTab("embed");
});

function setSessionControls(active) {
  const ready = Boolean(active || isStageReady());
  const hasServer = Boolean(state.session);
  const serverAudio = hasServer || Boolean(state.clientPackMode && state.activePackId);
  if (ready && !serverAudio) setTtsBackend("tts_computer");
  $('[data-tts-backend="qwen3_tts"]').disabled = ready && !serverAudio;
  $("#mute-btn").disabled = !ready;
  $("#interrupt-btn").disabled = !ready;
  $("#end-btn").disabled = !ready;
  const live = Boolean(state.session?.has_gpu_session);
  const canUseRefs = live && state.session.generator !== "longcat";
  $("#apply-prompt-btn").disabled = !live;
  $("#live-references").hidden = live ? !canUseRefs : generatorFor(selectedAvatarModelObj()) === "longcat";
  $("#speak-text-btn").disabled = !ready;
  if ($("#quick-speak-btn")) $("#quick-speak-btn").disabled = !ready;
  $("#mic-btn").disabled = !serverAudio;
  $("#audio-file").disabled = !serverAudio;
  $("#apply-refs-btn").disabled = !canUseRefs;
  $("#clear-refs-btn").disabled = !canUseRefs;
  $("#chat-send").disabled = !(ready && state.hasLlm);
  updateStageEmbedButton();
}

function cleanupSessionUi() {
  state.chatAbort?.abort();
  state.localPackFile = null;
  $("#import-local-pack").hidden = true;
  state.session = null;
  state.activePackId = "";
  state.localTts.interrupt();
  detachStreams();
  state.clientPack.unload();
  state.microPlayer.unload();
  setSessionControls(false);
  setPill($("#session-pill"), "Idle", "off");
  $("#gpu-pill").hidden = true;
  $("#live-mode-select").hidden = true;
  $("#meta-badge").textContent = "Pick or create an avatar on the right";
  $("#t-src").textContent = "—";
  updateStageEmbedButton();
}

function onSessionStarted(session, fallbackPrompt) {
  state.session = session;
  $("#live-prompt").value = session.prompt || fallbackPrompt;
  const modeLabel = session.render_mode === "avatar_pack"
    ? "Zero-GPU Pack"
    : session.render_mode === "smart_idle"
      ? "Smart Idle"
      : "Live GPU";
  $("#meta-badge").textContent = `${session.model} · ${session.width}×${session.height} @ ${session.fps} fps · ${modeLabel}${session.refined ? " (2× HD)" : ""}`;
  setPill($("#session-pill"), "Live", "on");
  updateGpuStatusUi(session);
  const canToggleLive = Boolean(session.has_gpu_session);
  $("#live-mode-select").hidden = !canToggleLive;
  if (canToggleLive && (session.render_mode === "smart_idle" || session.render_mode === "live")) {
    $("#live-mode-select").value = session.render_mode;
  }
  setSessionControls(true);
  attachStreams(session);
}

$("#live-mode-select")?.addEventListener("change", async () => {
  if (!state.session || !state.transport) return;
  const nextMode = $("#live-mode-select").value;
  try {
    const r = await state.transport.setMode(state.session.id, nextMode);
    state.session.render_mode = r.render_mode;
    toast(`Switched live mode to ${r.render_mode === "smart_idle" ? "Smart Idle (0% GPU idle)" : "Live GPU"}`);
  } catch (err) {
    toast(`Mode switch failed: ${err.message}`, true);
  }
});

$("#stream-mode").addEventListener("change", () => {
  if (state.session) attachStreams(state.session);
});

$("#start-btn").addEventListener("click", async () => {
  if (!state.transport) return toast("Connect to OAIY first", true);
  // Unlock Web Audio / SoftN AudioStream synchronously inside user click gesture!
  try { state.pcmPlayer.ensureContext(); } catch {}

  if (state.renderMode === "avatar_pack") {
    if (state.selectedPackId) return launchSavedPack(state.selectedPackId);
    $("#bake-pack-btn").click();
    return;
  }
  if (!state.portraitDataUrl) return toast("Choose or generate a portrait image first", true);

  setPill($("#session-pill"), "Starting…", "busy");
  $("#start-btn").disabled = true;
  $("#setup-note").textContent = "Loading the avatar generator and preparing the portrait…";
  try {
    const payload = { ...generationOptions(), render_mode: state.renderMode };
    const session = await state.transport.startSession(payload);
    state.localTts.interrupt();
    state.activePackId = "";
    state.localPackFile = null;
    onSessionStarted(session, payload.prompt || "");
    $("#setup-note").textContent = session.render_mode === "smart_idle"
      ? "Smart Idle is ready. The GPU wakes for speech."
      : "Live GPU session is ready.";
    toast($("#setup-note").textContent);
  } catch (err) {
    setPill($("#session-pill"), "Error", "err");
    $("#setup-note").textContent = `Start failed: ${err.message}`;
    toast(err.message, true);
  } finally {
    updateRenderModeUi();
  }
});

$("#end-btn").addEventListener("click", async () => {
  if (!isStageReady()) return;
  const id = state.session?.id || "";
  cleanupSessionUi();
  if (!id || !state.transport) {
    toast("Closed local avatar");
    return;
  }
  try {
    await state.transport.endSession(id);
    toast("Session ended");
  } catch {
    // already closed
  }
});

$("#mute-btn").addEventListener("click", () => {
  state.muted = !state.muted;
  const vid = $("#avatar-video");
  if (vid) {
    vid.muted = state.muted;
    if (state.muted) vid.setAttribute("muted", ""); else vid.removeAttribute("muted");
  }
  state.pcmPlayer.setMuted(state.muted);
  state.localTts.setMuted(state.muted);
  $("#mute-btn").textContent = state.muted ? "Unmute" : "Mute";
});

$("#interrupt-btn").addEventListener("click", async () => {
  if (state.chatAbort) {
    state.chatAbort.abort();
    state.chatAbort = null;
  }
  state.localTts.interrupt();
  clearAvPlayback(true);
  if (state.clientPackMode && state.clientPack.loaded) {
    state.clientPack.exitSpeaking();
  }
  if (state.microMode && state.microPlayer.loaded) {
    state.microPlayer.exitSpeaking();
  }
  $("#speaking-badge").hidden = true;
  if (state.session) setPill($("#session-pill"), "Live", "on");
  else if (state.microMode === "avm1") setPill($("#session-pill"), "Micro-Model", "on");
  else if (state.microMode === "instant") setPill($("#session-pill"), "Instant Photo", "on");
  else if (state.clientPackMode) setPill($("#session-pill"), "Local Pack", "on");
  if (!state.session) return;
  try {
    await state.transport.interrupt(state.session.id);
    toast("Interrupted speech queue");
  } catch (err) {
    toast(err.message, true);
  }
});

// ---------- Shared Speech Engine & Voice Profile (`tts.computer` Client CPU or `Qwen3-TTS` Server) ----------
function getLocalTtsOptions() {
  return {
    mode: $("#local-tts-mode")?.value || "neural",
    gender: $("#local-tts-gender")?.value || "female",
    speed: Number($("#local-tts-speed")?.value || 1.0),
    expressiveness: Number($("#local-tts-expr")?.value || 1.05),
  };
}

function setTtsBackend(backend) {
  state.ttsBackend = backend === "qwen3_tts" ? "qwen3_tts" : "tts_computer";
  $$(".tts-engine-btn").forEach((b) => {
    b.setAttribute("aria-selected", String(b.dataset.ttsBackend === state.ttsBackend));
  });
  const isLocal = state.ttsBackend === "tts_computer";
  const localBox = $("#tts-computer-controls");
  const qwenBox = $("#qwen-tts-controls");
  const sfxChips = $("#sfx-chips");
  if (localBox) localBox.hidden = !isLocal;
  if (qwenBox) qwenBox.hidden = isLocal;
  if (sfxChips) sfxChips.hidden = !isLocal;
  if ($("#chat-qwen-voice-wrap")) $("#chat-qwen-voice-wrap").hidden = isLocal;
  if ($("#chat-qwen-prompt-wrap")) $("#chat-qwen-prompt-wrap").hidden = isLocal;
  if ($("#chat-local-voice-wrap")) $("#chat-local-voice-wrap").hidden = !isLocal;
  const lbl = $("#speak-label");
  if (lbl) {
    lbl.textContent = isLocal
      ? "Speak Text (tts.computer Neural · Exact 200 Hz Lip-Sync)"
      : "Speak Text (Qwen3-TTS Realtime → Avatar)";
  }
  const btn = $("#speak-text-btn");
  if (btn) {
    btn.textContent = isLocal ? "Speak Text (Client Neural TTS)" : "Speak Text (Realtime Qwen3-TTS)";
  }
  updateVoiceUi();
}

function updateVoiceUi() {
  if (state.ttsBackend === "tts_computer") {
    const opts = getLocalTtsOptions();
    const modeLabel = opts.mode === "neural" ? "Neural 4.74 MiB" : opts.mode === "polish" ? "Polish 185KB" : "DSP 0B";
    const gLabel = opts.gender === "male" ? "Male" : "Female";
    const badgeText = `tts.computer · ${gLabel} · ${modeLabel}`;
    if ($("#voice-mode-badge")) $("#voice-mode-badge").textContent = badgeText;
    if ($("#chat-voice-badge")) $("#chat-voice-badge").textContent = badgeText;
    if ($("#local-tts-speed-val")) $("#local-tts-speed-val").textContent = `${opts.speed.toFixed(2)}×`;
    if ($("#local-tts-expr-val")) $("#local-tts-expr-val").textContent = opts.expressiveness.toFixed(2);
    return;
  }
  const voice = $("#tts-voice").value || "alloy";
  const prompt = $("#tts-instructions").value.trim();
  const hasClone = Boolean(state.voiceCloneDataUrl);
  let badgeText = `Stock: ${voice}`;
  if (hasClone) {
    badgeText = `Clone: ${state.voiceCloneName}`;
  } else if (prompt) {
    badgeText = "Voice Prompt";
  } else if ((state.discovery?.voices?.saved || []).some((v) => v.name === voice)) {
    badgeText = `Saved: ${voice}`;
  }
  $("#voice-mode-badge").textContent = badgeText;
  $("#chat-voice-badge").textContent = badgeText;
  $("#voice-clone-status").textContent = hasClone
    ? `Cloning "${state.voiceCloneName}"`
    : "No clone clip attached";
  $("#voice-clone-clear").hidden = !hasClone;
  $("#chat-voice-clone-clear").hidden = !hasClone;
  $("#voice-clone-transcript").hidden = !hasClone;
}

$$(".tts-engine-btn").forEach((btn) => {
  btn.addEventListener("click", () => setTtsBackend(btn.dataset.ttsBackend));
});
$("#local-tts-gender")?.addEventListener("change", updateVoiceUi);
$("#local-tts-mode")?.addEventListener("change", updateVoiceUi);
$("#local-tts-speed")?.addEventListener("input", updateVoiceUi);
$("#local-tts-expr")?.addEventListener("input", updateVoiceUi);
$$("[data-insert-sfx]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const ta = $("#speak-text");
    if (!ta) return;
    ta.value = `${ta.value}${btn.dataset.insertSfx || ""}`;
    ta.focus();
  });
});

function buildSpeakVoicePayload(text) {
  const payload = { text, tts_engine: "qwen3_tts" };
  if (state.voiceCloneDataUrl) {
    payload.voice_audio = state.voiceCloneDataUrl;
    const refText = $("#voice-clone-transcript").value.trim();
    if (refText) payload.voice_ref_text = refText;
  } else {
    const voice = $("#tts-voice").value || undefined;
    const instructions = $("#tts-instructions").value.trim() || undefined;
    if (voice) payload.voice = voice;
    if (instructions) payload.instructions = instructions;
  }
  return payload;
}

async function setVoiceCloneFile(file) {
  if (!file) return;
  try {
    state.voiceCloneDataUrl = await readAsDataUrl(file);
    state.voiceCloneName = file.name;
    updateVoiceUi();
    toast(`Voice clone clip attached: ${file.name}`);
  } catch (err) {
    toast(err.message, true);
  }
}

function clearVoiceClone() {
  state.voiceCloneDataUrl = "";
  state.voiceCloneName = "";
  $("#voice-clone-file").value = "";
  $("#chat-voice-clone-file").value = "";
  $("#voice-clone-transcript").value = "";
  updateVoiceUi();
  toast("Cleared voice clone clip");
}

$("#tts-voice").addEventListener("change", () => {
  $("#chat-voice").value = $("#tts-voice").value;
  updateVoiceUi();
});
$("#chat-voice").addEventListener("change", () => {
  $("#tts-voice").value = $("#chat-voice").value;
  updateVoiceUi();
});
$("#tts-instructions").addEventListener("input", () => {
  $("#chat-voice-prompt").value = $("#tts-instructions").value;
  updateVoiceUi();
});
$("#chat-voice-prompt").addEventListener("input", () => {
  $("#tts-instructions").value = $("#chat-voice-prompt").value;
  updateVoiceUi();
});
$$("[data-voice-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const text = VOICE_PRESETS[btn.dataset.voicePreset] ?? "";
    $("#tts-instructions").value = text;
    $("#chat-voice-prompt").value = text;
    updateVoiceUi();
  });
});
$("#voice-clone-file").addEventListener("change", (e) => setVoiceCloneFile(e.target.files?.[0]));
$("#chat-voice-clone-file").addEventListener("change", (e) => setVoiceCloneFile(e.target.files?.[0]));
$("#voice-clone-clear").addEventListener("click", clearVoiceClone);
$("#chat-voice-clone-clear").addEventListener("click", clearVoiceClone);

// ---------- Live Direct & Speak ----------
$("#apply-prompt-btn").addEventListener("click", async () => {
  if (!state.session) return;
  const prompt = $("#live-prompt").value.trim();
  if (!prompt) return;
  try {
    await state.transport.setPrompt(state.session.id, prompt);
    toast("Live direction prompt updated");
  } catch (err) {
    toast(err.message, true);
  }
});

function canRunWasmTtsInBrowser() {
  return Boolean(
    typeof WebAssembly === "object" &&
    WebAssembly !== null &&
    typeof WebAssembly.instantiate === "function"
  );
}

function canUseDirectLocalAudio() {
  const localCanvasReady = Boolean(
    (state.clientPackMode && state.clientPack.loaded) ||
    (state.microMode && state.microPlayer.loaded)
  );
  return Boolean(localCanvasReady && canRunWasmTtsInBrowser() && state.localTts.canPlayLocally());
}

// Server audio is opt-in for a saved pack. Ordinary local speech never
// creates a session or opens a persistent HTTP stream.
async function ensureServerAudioSession() {
  if (state.session) return;
  const packId = state.activePackId;
  if (!packId || !state.clientPackMode || !state.transport) {
    throw new Error("Save this pack to OAIY before using server audio");
  }
  const session = await state.transport.startSession({ render_mode: "avatar_pack", pack_id: packId });
  if (packId !== state.activePackId || !state.clientPackMode) {
    await state.transport.endSession(session.id);
    throw new Error("Avatar changed");
  }
  onSessionStarted(session, "");
}

async function speakViaLocalTts(text) {
  const opts = getLocalTtsOptions();
  const noteEl = $("#local-tts-note");

  // Inside SoftN v2's `zipp-javascript-lite` sandbox (no `WebAssembly` global), run the exact same
  // pure-Rust `tts.computer` v1.6.0 (`neural.ttsn`) engine on the local plugin host CPU at 0% GPU!
  if (!canRunWasmTtsInBrowser()) {
    await ensureServerAudioSession();
    const r = await state.transport.speak(state.session.id, {
      text,
      tts_engine: "tts_computer",
      voice_gender: opts.gender,
      voice_mode: opts.mode,
      speed: opts.speed,
      expressiveness: opts.expressiveness,
    });
    const dur = Number(r?.duration_seconds) || 0;
    const synthMs = Number(r?.synth_ms ?? r?.first_chunk_ms) || 1;
    const rtf = synthMs > 0 ? (dur * 1000 / synthMs).toFixed(1) : "∞";
    if (noteEl) {
      noteEl.textContent = `Synthesized ${dur.toFixed(2)}s in ${synthMs}ms (${rtf}× RT · tts.computer Host CPU · 0% GPU).`;
    }
    return { duration: dur, synthMs, rtf, direct: false, hostCpu: true };
  }

  state.localTts.setBasePath("./tts");
  state.localTts.setMuted(state.muted);
  const pack = state.clientPackMode ? state.clientPack.pack : null;
  const fps = pack?.fps || 25;
  const { speech, timeline, synthMs } = await state.localTts.synthesize(text, {
    ...opts,
    fps,
    variants: pack?.variantsPerViseme || 5,
    onStatus: (msg) => {
      if (noteEl) noteEl.textContent = msg;
    },
  });
  const dur = speech.duration || (speech.samples.length / (speech.sampleRate || 24000));
  const rtf = synthMs > 0 ? (dur * 1000 / synthMs).toFixed(1) : "∞";
  if (noteEl) {
    noteEl.textContent = `Synthesized ${dur.toFixed(2)}s in ${synthMs}ms (${rtf}× RT · 0% GPU · ${speech.phones?.length || 0} exact phones).`;
  }

  if (canUseDirectLocalAudio()) {
    const idleLabel = state.microMode === "avm1"
      ? `OAIYAVM1 (${(state.microPlayer.model.sizeBytes / 1024).toFixed(1)} KB)`
      : state.microMode === "instant"
        ? "Instant Photo Rig (CPU)"
        : "Full-Frame Idle (Browser)";
    const pillIdle = state.session
      ? "Live"
      : state.microMode === "avm1"
        ? "Micro-Model"
        : state.microMode === "instant"
          ? "Instant Photo"
          : "Local Pack";

    state.localTts.enqueueSpeechPlayback(speech, timeline, {
      fps,
      onMotion: state.microMode ? null : (track, seconds) => {
        if (state.clientPackMode && state.clientPack.loaded) {
          state.clientPack.renderSpeechAt(track, seconds);
        }
      },
      onArticulator: state.microMode ? (art) => {
        if (state.microMode && state.microPlayer.loaded) {
          state.microPlayer.setArticulatoryState(art);
        }
      } : null,
      onStateChange: (speaking) => {
        if (speaking) {
          if (state.clientPackMode && state.clientPack.loaded) state.clientPack.enterSpeaking();
          if (state.microMode && state.microPlayer.loaded) state.microPlayer.enterSpeaking();
          $("#speaking-badge").hidden = false;
          setPill($("#session-pill"), "Speaking", "on");
          if ($("#t-src")) {
            $("#t-src").textContent = state.microMode === "avm1"
              ? "OAIYAVM1 + tts.computer (60fps)"
              : state.microMode === "instant"
                ? "Instant Photo + tts.computer"
                : "tts.computer Neural (0% GPU)";
          }
          if ($("#t-tot")) {
            $("#t-tot").textContent = state.microMode
              ? `${state.microPlayer.avgRenderMs.toFixed(2)} ms/f · ${synthMs}ms TTS`
              : `${synthMs} ms · Client CPU`;
          }
        } else {
          if (state.clientPackMode && state.clientPack.loaded) state.clientPack.exitSpeaking();
          if (state.microMode && state.microPlayer.loaded) state.microPlayer.exitSpeaking();
          $("#speaking-badge").hidden = true;
          setPill($("#session-pill"), pillIdle, "on");
          if ($("#t-src")) $("#t-src").textContent = idleLabel;
        }
      },
    });
    return { duration: dur, synthMs, rtf, direct: true };
  }

  // Fallback for Smart Idle / Live GPU server video modes: send generated WAV to session!
  await ensureServerAudioSession();
  const wav = state.localTts.encodeWav(speech);
  await state.transport.speak(state.session.id, { wav_b64: bytesToBase64(wav), text });
  return { duration: dur, synthMs, rtf, direct: false };
}

async function handleSpeakAction(rawText) {
  if (!isStageReady()) return toast("Load or create an avatar first", true);
  const text = String(rawText || "").trim();
  if (!text) return toast("Type text to speak", true);
  $("#speak-text-btn").disabled = true;
  if ($("#quick-speak-btn")) $("#quick-speak-btn").disabled = true;
  try {
    if (state.ttsBackend === "tts_computer") {
      try { state.localTts.ensureAudioContext(); } catch {}
      const info = await speakViaLocalTts(text);
      const voiceHost = info.hostCpu ? "OAIY CPU" : "Client CPU";
      toast(`Speaking ${info.duration.toFixed(2)}s · ${info.synthMs}ms (${info.rtf}× RT · ${voiceHost})`);
    } else {
      try { state.pcmPlayer.ensureContext(); } catch {}
      await ensureServerAudioSession();
      const payload = buildSpeakVoicePayload(text);
      const r = await state.transport.speak(state.session.id, payload);
      const meta = r.first_chunk_ms ? ` · first audio ${r.first_chunk_ms}ms` : "";
      toast(`Speaking ${r.duration_seconds}s (${r.chunks_queued} chunks${meta})`);
    }
  } catch (err) {
    if (err.name !== "AbortError") toast(err.message, true);
  } finally {
    setSessionControls(isStageReady());
  }
}

$("#speak-text-btn").addEventListener("click", () => handleSpeakAction($("#speak-text").value));

$("#quick-laugh-btn")?.addEventListener("click", () => {
  const inp = $("#quick-speak-input");
  if (!inp) return;
  inp.value = `${inp.value} [laugh]`.trimStart();
  inp.focus();
});

$("#quick-speak-form")?.addEventListener("submit", async (e) => {
  e.preventDefault();
  const inp = $("#quick-speak-input");
  if (!inp) return;
  const txt = inp.value.trim();
  if (!txt) return;
  await handleSpeakAction(txt);
});

$("#audio-file").addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  e.target.value = "";
  if (!file) return;
  try {
    await ensureServerAudioSession();
    const audio = await readAsDataUrl(file);
    const r = await state.transport.speak(state.session.id, { audio });
    $("#audio-note").textContent = `Queued ${file.name} (${r.duration_seconds}s, ${r.chunks_queued} chunks).`;
    toast(`Audio queued (${r.duration_seconds}s)`);
  } catch (err) {
    toast(err.message, true);
  }
});

$("#mic-btn").addEventListener("click", async () => {
  if (!state.micRecording) {
    try {
      await ensureServerAudioSession();
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      state.micSamples = [];
      proc.onaudioprocess = (ev) => {
        if (!state.micRecording) return;
        state.micSamples.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
      };
      src.connect(proc);
      proc.connect(ctx.destination);
      state.micCtx = ctx;
      state.micStream = stream;
      state.micRecording = true;
      $("#mic-btn").textContent = "Stop & Send Mic";
      $("#mic-btn").classList.add("danger");
      $("#audio-note").textContent = "Recording microphone… click again to send to avatar.";
    } catch (err) {
      toast(`Microphone error: ${err.message}`, true);
    }
  } else {
    state.micRecording = false;
    $("#mic-btn").textContent = "Record Mic";
    $("#mic-btn").classList.remove("danger");
    const sr = state.micCtx?.sampleRate || 48000;
    state.micStream?.getTracks().forEach((t) => t.stop());
    state.micCtx?.close().catch(() => {});
    const total = state.micSamples.reduce((a, b) => a + b.length, 0);
    const merged = new Float32Array(total);
    let off = 0;
    for (const chunk of state.micSamples) {
      merged.set(chunk, off);
      off += chunk.length;
    }
    if (total < sr * 0.1) return toast("Recording too short", true);
    const wav = encodeWavMonoPcm16(merged, sr);
    try {
      const r = await state.transport.speak(state.session.id, { wav_b64: bytesToBase64(wav) });
      $("#audio-note").textContent = `Sent mic recording (${r.duration_seconds}s) to avatar.`;
      toast(`Sent mic clip (${r.duration_seconds}s)`);
    } catch (err) {
      toast(err.message, true);
    }
  }
});

$("#apply-refs-btn").addEventListener("click", async () => {
  if (!state.session) return;
  try {
    const r = await state.transport.setReferences(state.session.id, state.refDataUrls);
    toast(`Updated ${r.count} live reference image(s)`);
  } catch (err) {
    toast(err.message, true);
  }
});

$("#clear-refs-btn").addEventListener("click", async () => {
  state.refDataUrls = [];
  $("#refs-thumbs").innerHTML = "";
  if (!state.session) return;
  try {
    await state.transport.setReferences(state.session.id, []);
    toast("Cleared reference images");
  } catch (err) {
    toast(err.message, true);
  }
});

// ---------- Conversational AI Chat (OAIY LLM -> OAIY TTS -> Vidu-S3 Avatar) ----------
function appendChat(role, text) {
  const log = $("#chat-log");
  log.querySelector(".chat-empty")?.remove();
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
  return div;
}

$("#chat-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!isStageReady() || !state.transport) return toast("Load an avatar and connect to OAIY first", true);
  const input = $("#chat-input");
  const text = input.value.trim();
  if (!text) return;
  if (!state.hasLlm) return toast("No OAIY LLM is configured for AI Chat", true);
  const model = $("#chat-model").value || undefined;

  input.value = "";
  appendChat("user", text);
  state.chatHistory.push({ role: "user", content: text });
  const bubble = appendChat("assistant", "Thinking…");

  const controller = new AbortController();
  state.chatAbort = controller;
  $("#chat-send").disabled = true;

  try {
    state.activeChatBubble = bubble;
    state.activeChatText = "";
    try { state.pcmPlayer.ensureContext(); } catch {}
    const sys = $("#chat-system").value.trim();
    const messages = [
      ...(sys ? [{ role: "system", content: sys }] : []),
      ...state.chatHistory.slice(-12),
    ];
    if (state.ttsBackend === "tts_computer" && canUseDirectLocalAudio()) {
      // Zero-GPU client-CPU pipeline: stream LLM text tokens from OAIY -> split sentences ->
      // synthesize & speak each sentence locally in `tts.wasm` + `neural.ttsn` (~100 ms, 0% TTS/Avatar GPU)!
      try { state.localTts.ensureAudioContext(); } catch {}
      let pendingSentence = "";
      let spokenCount = 0;
      let speechError = null;
      let speakChain = Promise.resolve();
      const queueSentence = (s) => {
        const clean = s.replace(/[*_`#]/g, "").trim();
        if (!clean) return;
        spokenCount += 1;
        speakChain = speakChain.then(() => {
          if (controller.signal.aborted) return;
          return speakViaLocalTts(clean).catch(err => { speechError = err; });
        });
      };
      const answer = (
        await state.transport.streamChatCompletion({
          model,
          messages,
          max_tokens: 220,
          temperature: 0.7,
          signal: controller.signal,
          onDelta: (delta) => {
            state.activeChatText += delta;
            bubble.textContent = state.activeChatText;
            const log = $("#chat-log");
            if (log) log.scrollTop = log.scrollHeight;
            pendingSentence += delta;
            const m = pendingSentence.match(/^([\s\S]*?[.!?\n]+)(\s+[\s\S]*)?$/);
            if (m && m[1].trim().length >= 8) {
              queueSentence(m[1]);
              pendingSentence = m[2] || "";
            }
          },
        })
      ).trim() || "(empty response)";
      if (pendingSentence.trim()) queueSentence(pendingSentence);
      bubble.textContent = answer;
      state.chatHistory.push({ role: "assistant", content: answer });
      await speakChain;
      if (speechError) throw speechError;
      toast(`Spoke ${Math.max(1, spokenCount)} sentence(s) via tts.computer Neural (0% GPU)`);
    } else {
      await ensureServerAudioSession();
      const voicePayload = buildSpeakVoicePayload("");
      delete voicePayload.text;
      const body = state.ttsBackend === "tts_computer"
        ? {
            tts_engine: "tts_computer",
            voice_gender: getLocalTtsOptions().gender,
            voice_mode: getLocalTtsOptions().mode,
            speed: getLocalTtsOptions().speed,
            expressiveness: getLocalTtsOptions().expressiveness,
            messages,
            max_tokens: 220,
            temperature: 0.7,
          }
        : {
            ...voicePayload,
            messages,
            max_tokens: 220,
            temperature: 0.7,
          };
      if (model) body.model = model;
      const reply = await state.transport.chat(state.session.id, body, {
        signal: controller.signal,
      });
      const answer = (reply?.reply || state.activeChatText || "").trim() || "(empty response)";
      bubble.textContent = answer;
      state.chatHistory.push({ role: "assistant", content: answer });
      if (reply?.first_audio_ms) {
        toast(`Spoke ${reply.sentences || 1} sentence(s) · first audio ${reply.first_audio_ms}ms`);
      }
    }
  } catch (err) {
    if (err.name === "AbortError") {
      bubble.textContent = state.activeChatText ? `${state.activeChatText} (interrupted)` : "(interrupted)";
    } else {
      bubble.textContent = `Error: ${err.message}`;
      toast(err.message, true);
    }
  } finally {
    state.activeChatBubble = null;
    state.activeChatText = "";
    if (state.chatAbort === controller) state.chatAbort = null;
    $("#chat-send").disabled = !(isStageReady() && state.hasLlm);
  }
});

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function escapeAttr(s) {
  return escapeHtml(s);
}

// ---------- Interactive Stage Background Studio (0% GPU) ----------
async function applyStageBackground(patch) {
  state.background = { ...state.background, ...patch };
  const bg = state.background;

  // Highlight active swatch button cleanly.
  $$(".bg-swatch").forEach((el) => {
    const isPreset = el.dataset.bgKind === "preset" && bg.kind === "preset" && el.dataset.bgId === bg.id;
    const isKind = el.dataset.bgKind && el.dataset.bgKind !== "preset" && el.dataset.bgKind === bg.kind;
    const isColor = el.classList.contains("sw-color") && bg.kind === "color";
    el.classList.toggle("active", Boolean(isPreset || isKind || isColor));
  });

  const vp = $("#viewport");
  if (vp) vp.classList.toggle("checkerboard", bg.kind === "transparent");
  const blurWrap = $("#bg-blur-wrap");
  if (blurWrap) blurWrap.hidden = bg.kind !== "image";

  await state.clientPack.setBackground(bg);
  await state.microPlayer.setBackground(bg);
}

// ---------- Website Embed Builder (<oaiy-avatar> + <iframe> + Static ZIP Bundle) ----------
function openEmbedForPack(packId) {
  switchTab("embed");
  const sel = $("#embed-pack-select");
  if (sel && packId) {
    sel.value = packId;
  }
  refreshEmbedUi();
}

function refreshEmbedUi() {
  const sel = $("#embed-pack-select");
  if (!sel) return;
  const prev = sel.value || state.activePackId || state.selectedPackId || "";
  if (!state.packs.length) {
    sel.innerHTML = `<option value="">Create or save an avatar first…</option>`;
    if ($("#embed-snippet")) $("#embed-snippet").value = "<!-- Create or import an Avatar Pack first to generate website embed code. -->";
    if ($("#embed-download-zip")) $("#embed-download-zip").setAttribute("href", "#");
    return;
  }
  sel.innerHTML = state.packs
    .map((p) => `<option value="${escapeAttr(p.id)}">${escapeHtml(p.name)} (${p.width}×${p.height}${p.transparent ? " · Alpha" : ""})</option>`)
    .join("");
  if (prev && state.packs.some((p) => p.id === prev)) {
    sel.value = prev;
  } else {
    sel.value = state.packs[0].id;
  }

  const packId = sel.value;
  const pack = state.packs.find((p) => p.id === packId) || state.packs[0];
  const kind = $("#embed-kind")?.value || "webcomponent";
  const format = $("#embed-format")?.value || "avpack";
  const voiceMode = $("#embed-voice-mode")?.value || "neural";
  const gender = $("#embed-voice-gender")?.value || "female";
  const chosenBg = $("#embed-bg")?.value || "auto";
  const bg = chosenBg === "auto" ? (pack?.transparent ? "transparent" : "original") : chosenBg;
  const controls = Boolean($("#embed-controls")?.checked ?? true);
  const greeting = ($("#embed-greeting")?.value || "Hi! Welcome to our website!").trim();

  const base = state.transport?.baseUrl || "http://127.0.0.1:8080";
  const transport = state.transport;
  const privatePreview = Boolean(transport?.apiKey);
  const iframeUrl = state.transport
    ? state.transport.embedIframeUrl({
        pack_id: privatePreview ? null : packId,
        preview_id: privatePreview ? packId : null,
        format,
        bg,
        gender,
        mode: voiceMode,
        controls: controls ? "true" : "false",
        greeting,
      })
    : `${base}/v1/avatars/ui/embed/index.html?pack_id=${encodeURIComponent(packId)}`;

  const zipUrl = state.transport
    ? state.transport.packEmbedBundleUrl(packId, {
        format,
        voice_mode: voiceMode,
        gender,
        bg,
        greeting,
      })
    : "#";

  const dlEl = $("#embed-download-zip");
  if (dlEl) {
    dlEl.href = zipUrl;
    const estSize = (format === "avm" ? 0.25 : (pack?.size_mb || 1.6))
      + (voiceMode === "neural" ? 7.4 : voiceMode === "polish" ? 2.8 : 2.4);
    dlEl.textContent = `Download Static Bundle (~${estSize.toFixed(1)} MB .zip)`;
  }

  const openTab = $("#embed-open-tab");
  if (openTab) {
    openTab.hidden = privatePreview;
    openTab.href = iframeUrl;
  }

  const assetAttr = format === "avm"
    ? `micro-model="/avatar/avatar.avm"`
    : `pack="/avatar/avatar.avpack"`;

  const snippet = kind === "iframe" && state.transport?.apiKey
    ? "<!-- This gateway requires a private key. Use the static website bundle for public embeds. -->"
    : kind === "iframe"
    ? `<iframe\n  src="${iframeUrl}"\n  width="${pack?.width || 448}"\n  height="${pack?.height || 256}"\n  style="border:0;border-radius:14px;background:transparent"\n  allow="autoplay">\n</iframe>\n\n<!-- Trigger speech from your page JavaScript: -->\n<script>\n  // iframe.contentWindow.postMessage({ type: "oaiy:speak", text: "Hello! [laugh]" }, "*");\n</script>`
    : `<!-- 1. Unzip the downloaded Website Bundle into /avatar/ on your site -->\n<script type="module" src="/avatar/oaiy-avatar-embed.js"></script>\n\n<!-- 2. Drop the talking avatar anywhere on your page (0% server GPU!) -->\n<oaiy-avatar\n  id="my-avatar"\n  ${assetAttr}\n  tts-base="/avatar/tts"\n  background="${bg}"\n  voice-gender="${gender}"\n  voice-mode="${voiceMode}"\n  controls="${controls ? "true" : "false"}"\n  greeting="${greeting.replace(/"/g, "&quot;")}"\n  style="width:${pack?.width || 448}px;max-width:100%">\n</oaiy-avatar>\n\n<script type="module">\n  // Control programmatically from your website:\n  const avatar = document.getElementById("my-avatar");\n  // await avatar.speak("Welcome to our site! [laugh]");\n  // avatar.setBackground("transparent");\n</script>`;

  if ($("#embed-snippet")) $("#embed-snippet").value = snippet;

  const previewCard = $("#embed-preview-card");
  const frame = $("#embed-preview-frame");
  if (previewCard && !previewCard.hidden && frame && frame.dataset.lastSrc !== iframeUrl) {
    // A private preview receives only the selected asset, never a gateway key.
    frame.onload = privatePreview ? async () => {
      try {
        const bytes = format === "avm"
          ? await transport.fetchPackMicroModel(packId)
          : await transport.fetchPackBundle(packId);
        if (frame.dataset.lastSrc !== iframeUrl || transport !== state.transport) return;
        frame.contentWindow.postMessage({ type: "oaiy:preview", bytes }, new URL(iframeUrl).origin, [bytes]);
      } catch (err) {
        toast(err.message, true);
      }
    } : null;
    frame.src = iframeUrl;
    frame.dataset.lastSrc = iframeUrl;
  }
}

for (const id of ["#embed-pack-select", "#embed-kind", "#embed-format", "#embed-voice-mode", "#embed-voice-gender", "#embed-bg", "#embed-controls", "#embed-greeting"]) {
  $(id)?.addEventListener("change", refreshEmbedUi);
  $(id)?.addEventListener("input", refreshEmbedUi);
}

$("#embed-copy-btn")?.addEventListener("click", async () => {
  const txt = $("#embed-snippet")?.value || "";
  if (!txt) return;
  try {
    await navigator.clipboard.writeText(txt);
    toast("Copied embed HTML to clipboard!");
  } catch {
    $("#embed-snippet")?.select();
    document.execCommand?.("copy");
    toast("Copied embed HTML!");
  }
});

$("#embed-preview-toggle")?.addEventListener("click", () => {
  const card = $("#embed-preview-card");
  if (!card) return;
  card.hidden = !card.hidden;
  if (!card.hidden) {
    const frame = $("#embed-preview-frame");
    if (frame) frame.dataset.lastSrc = "";
    refreshEmbedUi();
  }
});

$("#embed-test-speak")?.addEventListener("click", () => {
  const frame = $("#embed-preview-frame");
  const greeting = ($("#embed-greeting")?.value || "Hello from the embedded avatar! [laugh]").trim();
  if (frame?.contentWindow) {
    frame.contentWindow.postMessage({ type: "oaiy:speak", text: greeting }, "*");
    toast("Sent postMessage speak command to embedded avatar!");
  }
});

$$(".bg-swatch[data-bg-kind]").forEach((btn) => {
  btn.addEventListener("click", () => {
    applyStageBackground({
      kind: btn.dataset.bgKind,
      id: btn.dataset.bgId || state.background.id,
    });
  });
});

$("#bg-color-picker")?.addEventListener("input", (e) => {
  applyStageBackground({ kind: "color", color: e.target.value });
});

$("#bg-blur")?.addEventListener("input", (e) => {
  applyStageBackground({ blurPx: Number(e.target.value) || 0 });
});

$("#bg-image-file")?.addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  e.target.value = "";
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    if (typeof reader.result === "string") {
      applyStageBackground({ kind: "image", imageSrc: reader.result });
      toast(`Background photo "${file.name}" applied`);
    }
  };
  reader.readAsDataURL(file);
});

$("#bg-ai-toggle")?.addEventListener("click", () => {
  const bar = $("#bg-ai-bar");
  if (!bar) return;
  bar.hidden = !bar.hidden;
  if (!bar.hidden) $("#bg-ai-prompt")?.focus();
});

$("#bg-ai-gen-btn")?.addEventListener("click", async () => {
  if (!state.transport) return toast("Connect to OAIY first", true);
  if (!state.defaultImage) return toast("Configure a default image model in OAIY Studio -> Models first", true);
  if (state.generatingBg) return;
  const prompt = ($("#bg-ai-prompt")?.value || "").trim() || "Modern sunlit minimalist home office with green plants and soft warm bokeh, photography background, no people";
  state.generatingBg = true;
  const btn = $("#bg-ai-gen-btn");
  if (btn) {
    btn.disabled = true;
    btn.textContent = "Generating…";
  }
  try {
    const res = await state.transport.generateImage({
      model: state.defaultImage,
      prompt: `${prompt}. Empty background scene only, no person, soft shallow depth of field.`,
      size: "1024x576",
      response_format: "b64_json",
    });
    const b64 = res?.data?.[0]?.b64_json;
    const url = res?.data?.[0]?.url;
    const src = b64 ? `data:image/png;base64,${b64}` : url;
    if (!src) throw new Error("Image model returned no background image");
    await applyStageBackground({ kind: "image", imageSrc: src, blurPx: Number($("#bg-blur")?.value || 4) });
    toast("AI background generated & applied!");
  } catch (err) {
    toast(`AI background failed: ${err.message}`, true);
  } finally {
    state.generatingBg = false;
    if (btn) {
      btn.disabled = false;
      btn.textContent = "Generate BG";
    }
  }
});

// When served directly from the self-contained plugin at `<gateway>/v1/avatars/ui/`,
// default the gateway URL to the current origin and point the `.softn` download link right at the plugin.
try {
  if (typeof location !== "undefined" && location.pathname && location.pathname.startsWith("/v1/avatars/ui") && location.origin && location.origin.startsWith("http")) {
    const inp = $("#oaiy-url");
    if (inp) inp.value = location.origin;
    const dl = $("#download-softn-link");
    if (dl) dl.href = `${location.origin}/v1/avatars/ui/avatar-studio.softn`;
  } else {
    const dl = $("#download-softn-link");
    if (dl) dl.href = "/bundles/avatar-studio.softn";
  }
} catch {}

// Initialize default TTS engine UI state and auto-connect to local OAIY Studio on load.
setTtsBackend("tts_computer");
connect();
