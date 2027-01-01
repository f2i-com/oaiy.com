//! What this studio offers, as one JSON document for companion apps:
//! `GET /v1/discovery` (a configurable route) and `GET /.well-known/oaiy.json`
//! (fixed, so an app can probe any host:port).
//!
//! It lists every enabled route with its full URL, method, dialect and the
//! paths below it, the models each serves (with defaults and capabilities), and
//! how to authenticate. Without the API key (when one is set) it says only that
//! a key is needed, so model names do not leak to whoever can reach the port.

use crate::util::{bool_or, int_or, str_or};
use crate::Studio;
use oaiy_engine::json::Json;

fn sub(method: &str, path: String, what: &str) -> Json {
    Json::obj([("method", Json::str(method)), ("path", Json::str(path)), ("description", Json::str(what))])
}

/// The operations a route serves, beyond its primary path.
fn operations(target: &str, spec: &str, path: &str) -> Vec<Json> {
    match (target, spec) {
        ("videos", "openai") => vec![
            sub("POST", path.into(), "create a video job (JSON: prompt, model, seconds, size, input_reference (start frame), end_image, speech {text, voice}: on a model with lip_sync the speech is generated with the picture in that voice, lips in sync; input_audio (with its transcript) is kept exactly and followed (soundtrack_mode inpaint or frozen; lip_sync: voice to speak it again in that voice instead, off to follow speech as a soundtrack))"),
            sub("POST", format!("{path}/upscale"), "upscale a video 2× or 4× with Real-ESRGAN (JSON: video (data URL or {data, format}) or video_id, scale 2|4 (default 2), optional crf 0-51 (default 16)); returns a standard video job polled at /{id} and downloaded at /{id}/content"),
            sub("GET", path.into(), "list video jobs"),
            sub("GET", format!("{path}/{{id}}"), "poll a job: status queued | in_progress | completed | failed, progress 0-100"),
            sub("GET", format!("{path}/{{id}}/content"), "download the MP4; ?variant=thumbnail for its first frame (PNG)"),
            sub("DELETE", format!("{path}/{{id}}"), "forget a job (files stay on disk)"),
        ],
        ("images" | "videos", "oaiy") => vec![
            sub("POST", path.into(), "queue a job: 202 {id, status_url}"),
            sub("GET", format!("{path}/status"), "the latest job, or ?id="),
            sub("POST", format!("{path}/cancel"), "cancel the running job"),
        ],
        ("files", _) => vec![sub("GET", format!("{path}/{{file}}"), "a generated image or video (URLs come back from image and video replies)")],
        ("speech", _) => vec![sub(
            "POST",
            path.into(),
            "JSON: input, voice (a saved voice's name, or an OpenAI voice name), instructions (describe any voice), response_format mp3|opus|aac|flac|wav|pcm, speed 0.25-4, language, seed; returns the audio. With a music model: input is the lyrics and instructions the style (a whole song comes back)",
        )],
        ("omni", _) => vec![
            sub("POST", path.into(), "begin a conversation (JSON: model, instructions, tools): an event stream of what the model does (session, listening | speaking, text, audio, turn_end, tool_call, done); closing it ends the conversation"),
            sub("POST", format!("{path}/{{id}}/units"), "a second of it (JSON: audio: 16 kHz mono PCM16 in base64, results: [{id, content}] of tool calls, notes, say: lines to be said word for word, hush)"),
            sub("DELETE", format!("{path}/{{id}}"), "end it"),
        ],
        ("music", _) => vec![
            sub("POST", path.into(), "create a song job (JSON: prompt (the style), lyrics or instrumental: true, duration 1-360 s, seed, steps)"),
            sub("GET", path.into(), "list song jobs"),
            sub("GET", format!("{path}/{{id}}"), "poll a job: status queued | in_progress | completed | failed, progress 0-100"),
            sub("GET", format!("{path}/{{id}}/content"), "download the song: 44.1 kHz stereo WAV, or ?format=mp3|opus|aac|flac|pcm"),
            sub("POST", format!("{path}/{{id}}/cancel"), "stop a job"),
            sub("DELETE", format!("{path}/{{id}}"), "forget a job (files stay on disk)"),
        ],
        ("sound", _) => vec![
            sub("POST", path.into(), "create a sound effect job (JSON: prompt (describe the sound), seconds 0.5-30 (default 10), seed, steps, cfg_scale)"),
            sub("GET", path.into(), "list sound effect jobs"),
            sub("GET", format!("{path}/{{id}}"), "poll a job: status queued | in_progress | completed | failed, progress 0-100"),
            sub("GET", format!("{path}/{{id}}/content"), "download the sound: 48 kHz mono WAV, or ?format=mp3|opus|aac|flac|pcm"),
            sub("POST", format!("{path}/{{id}}/cancel"), "stop a job"),
            sub("DELETE", format!("{path}/{{id}}"), "forget a job (files stay on disk)"),
        ],
        ("model3d", _) => vec![
            sub("POST", path.into(), "create a 3D model job from a picture (JSON: image (a data: URL of an object on a plain or transparent background), resolution 1024 | 1536, faces 1000-2000000 (default 200000), fov_degrees, seed)"),
            sub("GET", path.into(), "list 3D model jobs"),
            sub("GET", format!("{path}/{{id}}"), "poll a job: status queued | in_progress | completed | failed, progress 0-100"),
            sub("GET", format!("{path}/{{id}}/content"), "download the model: a GLB (glTF 2.0) with PBR materials"),
            sub("GET", format!("{path}/{{id}}/input"), "the picture as it was cut out (PNG)"),
            sub("POST", format!("{path}/{{id}}/cancel"), "stop a job"),
            sub("DELETE", format!("{path}/{{id}}"), "forget a job (files stay on disk)"),
        ],
        ("background", _) => vec![sub(
            "POST",
            path.into(),
            "remove a picture's background (JSON: image (a data: URL), response_format b64_json | url): {data: [{b64_json}]}, an RGBA PNG at the picture's size",
        )],
        ("upscale", _) => vec![sub(
            "POST",
            path.into(),
            "make a picture larger (JSON: image (a data: URL, up to 4 megapixels), scale 2 | 4 (default 4), response_format b64_json | url): {data: [{b64_json}]}, a PNG",
        )],
        ("voices", _) => vec![
            sub("GET", path.into(), "list saved voices"),
            sub("POST", path.into(), "design and save a voice (JSON: name, description, sample_text?, language?, seed?)"),
            sub("GET", format!("{path}/{{name}}"), "one voice"),
            sub("GET", format!("{path}/{{name}}/sample"), "the voice's sample clip (WAV)"),
            sub("DELETE", format!("{path}/{{name}}"), "delete a voice"),
        ],
        _ => Vec::new(),
    }
}

fn describe(target: &str) -> &'static str {
    match target {
        "chat" => "chat completions, streamed as server-sent events with stream: true",
        "completions" => "raw text completions",
        "omni" => "a live conversation, in sound both ways, with a model that hears and speaks itself (MiniCPM-o): an event stream as long as the conversation",
        "models" => "model list; each entry has type llm | image | video | speech | music | sound | model3d (plus any active inference plugin kinds)",
        "background" => "a picture's background removed (BiRefNet): the object on a transparent background, synchronous",
        "upscale" => "a picture made two or four times larger with its detail restored (Real-ESRGAN), synchronous",
        "images" => "text-to-image; add images: [{image_url}] to edit",
        "edits" => "image edits: multipart (image, prompt) or JSON with images",
        "videos" => "text/image-to-video",
        "speech" => "text to speech in a saved or described voice (OpenAI audio.speech)",
        "voices" => "saved voices: design one from a description, then speak in it by name",
        "music" => "songs with vocals and instruments from lyrics and a description, as asynchronous jobs",
        "sound" => "sound effects (ambience, creatures, machines, actions) from a description, up to 30 seconds, as asynchronous jobs",
        "model3d" => "3D models (GLB, with PBR materials) from a picture of an object, as asynchronous jobs",
        "files" => "generated media",
        "health" => "liveness, no key needed",
        "discovery" => "this document",
        _ => "",
    }
}

fn names(section: Option<&Json>) -> Vec<(String, Json)> {
    section
        .and_then(|s| s.get("models"))
        .map(|m| m.members().filter(|(_, v)| bool_or(v, "enabled", true)).map(|(k, v)| (k.to_string(), v.clone())).collect())
        .unwrap_or_default()
}

/// The files each kind of model names, by field (what `missing_files` checks).
const LLM_FILES: [&str; 3] = ["path", "vision_projector", "lora"];
const IMAGE_FILES: [&str; 13] = ["base", "transformer", "safetensors_transformer", "adapter", "text_encoder", "vision", "mmproj", "connector", "pdd_heads", "checkpoint", "tokenizer", "vae", "distill"];
const VIDEO_FILES: [&str; 11] = ["base", "transformer", "text_encoder", "vae", "tokenizer", "audio_vae", "mmproj", "connector", "dev_transformer", "spatial_upscaler", "id_lora"];
const SPEECH_FILES: [&str; 3] = ["design", "base", "breeze"];
const MUSIC_FILES: [&str; 2] = ["path", "language_model"];
const SOUND_FILES: [&str; 1] = ["path"];
const MODEL3D_FILES: [&str; 5] = ["path", "dino", "naf", "matte", "upscaler"];

/// The fields of `m` among `keys` naming a file or folder that is not on this
/// machine (relative paths are beside the studio), and its LoRAs' as `loras[i]`.
/// A model whose files are gone (moved, a drive unplugged, a download not
/// finished) is still configured, but cannot run.
pub fn missing_files(root: &std::path::Path, m: &Json, keys: &[&str]) -> Vec<String> {
    let absent = |v: &str| !v.trim().is_empty() && !crate::config::resolve(root, v).exists();
    let mut out: Vec<String> = keys.iter().filter(|k| absent(str_or(m, k, ""))).map(|k| k.to_string()).collect();
    for (i, lora) in m.get("loras").and_then(Json::as_array).unwrap_or(&[]).iter().enumerate() {
        if absent(str_or(lora, "path", "")) {
            out.push(format!("loras[{i}]"));
        }
    }
    out
}

/// `entry` with `files_present` and `missing_files` added.
fn with_files(entry: Json, missing: Vec<String>) -> Json {
    let mut e = match entry {
        Json::Obj(v) => v,
        other => return other,
    };
    e.push(("files_present".into(), Json::Bool(missing.is_empty())));
    e.push(("missing_files".into(), Json::Arr(missing.into_iter().map(Json::Str).collect())));
    Json::Obj(e)
}

/// The document. `authorized`: the caller may see models and routes.
pub fn document(studio: &Studio, base: &str, authorized: bool) -> Json {
    let cfg = studio.config();
    let gateway = cfg.get("gateway").cloned().unwrap_or(Json::Null);
    let key_required = !str_or(&gateway, "api_key", "").is_empty();
    let base = base.trim_end_matches('/');
    let mut doc = vec![
        ("service".to_string(), Json::str("oaiy-studio")),
        ("version".into(), Json::str(env!("CARGO_PKG_VERSION"))),
        ("base_url".into(), Json::str(base)),
        ("openai_base_url".into(), Json::str(format!("{base}/v1"))),
        (
            "auth".into(),
            Json::obj([
                ("type", Json::str(if key_required { "bearer" } else { "none" })),
                ("required", Json::Bool(key_required)),
                ("header", Json::str("Authorization: Bearer <key>")),
            ]),
        ),
    ];
    if key_required && !authorized {
        doc.push(("note".into(), Json::str("send the API key to see the endpoints and models")));
        return Json::Obj(doc);
    }

    let llm = cfg.get("llm").cloned().unwrap_or(Json::Null);
    let media = cfg.get("media").cloned().unwrap_or(Json::Null);
    let status = studio.llm.status();
    let loaded: Vec<String> = if status.get("state").and_then(Json::as_str) == Some("ready") {
        if let Some(resident) = status.get("resident").and_then(Json::as_str) {
            vec![resident.to_string()]
        } else {
            status.get("models").and_then(Json::as_array).unwrap_or(&[]).iter().take(1).filter_map(Json::as_str).map(String::from).collect()
        }
    } else {
        Vec::new()
    };
    let enabled_llms: Vec<&Json> = llm
        .get("models")
        .and_then(Json::as_array)
        .unwrap_or(&[])
        .iter()
        .filter(|m| bool_or(m, "enabled", true))
        .collect();
    let mut llm_default = {
        let d = str_or(&llm, "default_model", "");
        if !d.is_empty() && enabled_llms.iter().any(|m| str_or(m, "name", "") == d) {
            d.to_string()
        } else {
            enabled_llms.first().map(|m| str_or(m, "name", "").to_string()).unwrap_or_default()
        }
    };
    let mut llm_models: Vec<Json> = enabled_llms
        .into_iter()
        .map(|m| {
            let name = str_or(m, "name", "");
            let fermion = crate::llm::is_neutrino(m);
            let has_vision = !fermion && (!str_or(m, "vision_projector", "").is_empty()
                || has_builtin_llm_vision(&studio.root, m));
            let mut entry = with_files(
                Json::obj([
                    ("id", Json::str(name)),
                    ("default", Json::Bool(name == llm_default)),
                    ("loaded", Json::Bool(loaded.iter().any(|l| l == name))),
                    ("vision", Json::Bool(has_vision)),
                    ("runtime", Json::str(if fermion { "fermion" } else { "oaiy" })),
                    // hears and speaks itself: it can hold a live conversation (the `omni` endpoint)
                    ("speech", Json::Bool(!fermion && crate::models::detect::speaks(&crate::config::resolve(&studio.root, str_or(m, "path", ""))))),
                    // set to run on the eGPU (a Mac's card in a Thunderbolt enclosure, `crate::llm::egpu`), where it is on
                    ("egpu", Json::Bool(crate::llm::egpu::assigned(&llm, name))),
                ]),
                missing_files(&studio.root, m, &LLM_FILES),
            );
            // the tools it was trained with, where its owner or its weights' folder says (the Agent offers it those)
            let tools = crate::models::toolset::of(&studio.root, m);
            if tools != Json::Null {
                crate::util::set(&mut entry, "tool_set", tools);
            }
            // (the model its owner chose to answer in its place where the card does not: the card away, or a picture that
            // tinygrad's server does not read. The answer names that one: `gateway::proxy`)
            let stands_in = crate::llm::egpu::fallback(&llm, name);
            if crate::llm::egpu::assigned(&llm, name) && stands_in != name {
                crate::util::set(&mut entry, "stands_in", Json::str(stands_in));
            }
            entry
        })
        .collect();
    // Dynamically include models served by active schemaVersion 5 inference plugins (both `llm`
    // and any custom plugin-defined kinds).
    let plugin_models = studio.plugins.public_models(&cfg);
    for pm in plugin_models.iter().filter(|m| m.kind == "llm") {
        if !llm_models.iter().any(|e| str_or(e, "id", "") == pm.id) {
            let is_def = llm_default.is_empty();
            if is_def {
                llm_default = pm.id.clone();
            }
            llm_models.push(plugin_discovery_model(pm, is_def));
        }
    }
    let section = |kind: &str| media.get(kind).filter(|s| bool_or(s, "enabled", true));
    let image = section("image");
    // What a request without `model` gets: the default when enabled, else the first enabled.
    let effective = |section: Option<&Json>| {
        let enabled = names(section);
        let d = section.map_or("", |s| str_or(s, "default_model", ""));
        if !d.is_empty() && enabled.iter().any(|(n, _)| n == d) {
            d.to_string()
        } else {
            enabled.first().map(|(n, _)| n.clone()).unwrap_or_default()
        }
    };
    let image_default = effective(image);
    let image_edit_default = crate::media::effective_image_edit_default(image);
    let image_models: Vec<Json> = names(image)
        .into_iter()
        .map(|(name, m)| {
            let arch = str_or(&m, "architecture", "qwen-image");
            let sdxl = arch == "sdxl";
            let edits = crate::media::image_arch_supports_edits(arch);
            let entry = Json::obj([
                ("id", Json::str(&name)),
                ("default", Json::Bool(name == image_default)),
                ("edit_default", Json::Bool(edits && name == image_edit_default)),
                ("architecture", Json::str(arch)),
                ("edits", Json::Bool(edits)),
                ("max_references", Json::Int(if matches!(arch, "minimax-h3-image" | "ideogram-4.6") { 16 } else if arch == "flux3-klein" { 10 } else if arch == "ming-image" { 4 } else if edits { 3 } else { 0 })),
                ("size_step", Json::Int(if sdxl { 64 } else if matches!(arch, "flux2-klein-4b" | "flux3-klein" | "moss-image" | "ming-image" | "ideogram-4.6") { 16 } else { 32 })),
                ("default_size", Json::str(format!("{}x{}", int_or(&m, "width", 1024), int_or(&m, "height", 1024)))),
                // (a MOSS-Image distillation's passes take none)
                ("negative_prompt", Json::Bool(sdxl || (arch == "moss-image" && str_or(&m, "distill", "").trim().is_empty()))),
            ]);
            with_files(entry, missing_files(&studio.root, &m, &IMAGE_FILES))
        })
        .collect();
    let video = section("video");
    let video_default = effective(video);
    let fps = video.map_or(24, |s| int_or(s, "fps", 24));
    let video_models: Vec<Json> = names(video)
        .into_iter()
        .map(|(name, m)| {
            let fam = str_or(&m, "family", &name);
            let is_h3 = fam == "minimax-h3";
            let model_fps = if is_h3 { 24 } else { fps };
            let entry = Json::obj([
                ("id", Json::str(&name)),
                ("default", Json::Bool(name == video_default)),
                ("family", Json::str(fam)),
                ("fps", Json::Int(model_fps)),
                ("max_frames", Json::Int(if is_h3 { 379 } else { 121 })),
                ("max_seconds", Json::Num(if is_h3 { 379.0 / 24.0 } else { 120.0 / model_fps as f64 })),
                ("max_side", Json::Int(if is_h3 { 1920 } else { 1024 })),
                ("start_image", Json::Bool(true)),
                ("end_image", Json::Bool(true)),
                // Speech/audio followed with lips in sync (ID-LoRA for LTX; native audio VAE latent conditioning for MiniMax-H3).
                ("lip_sync", Json::Bool(if is_h3 {
                    !str_or(&m, "audio_vae", "").trim().is_empty()
                        || (!str_or(&m, "base", "").trim().is_empty()
                            && crate::config::resolve(&studio.root, str_or(&m, "base", "")).join("audio_vae").exists())
                } else {
                    !str_or(&m, "id_lora", "").trim().is_empty()
                })),
            ]);
            with_files(entry, missing_files(&studio.root, &m, &VIDEO_FILES))
        })
        .collect();
    let speech = section("speech");
    let speech_default = effective(speech);
    let voices = crate::media::speech::list(&crate::media::speech::voices_dir(&cfg, &studio.root));
    let speech_models: Vec<Json> = names(speech)
        .into_iter()
        .map(|(name, m)| {
            let breeze = !str_or(&m, "breeze", "").is_empty();
            let entry = Json::obj([
                ("id", Json::str(&name)),
                ("default", Json::Bool(name == speech_default)),
                ("engine", Json::str(if breeze { "breeze-tts-2" } else { "qwen3-tts" })),
                ("described_voices", Json::Bool(breeze || !str_or(&m, "design", "").is_empty())),
                ("saved_voices", Json::Bool(breeze || !str_or(&m, "base", "").is_empty())),
                // Breeze TTS 2's weights and what they make are for research and non-commercial use.
                ("license", Json::str(if breeze { "research and non-commercial" } else { "apache-2.0" })),
                ("sample_rate", Json::Int(24_000)),
            ]);
            with_files(entry, missing_files(&studio.root, &m, &SPEECH_FILES))
        })
        .collect();
    let music = section("music");
    let music_default = effective(music);
    let music_models: Vec<Json> = names(music)
        .into_iter()
        .map(|(name, m)| {
            let entry = Json::obj([
                ("id", Json::str(&name)),
                ("default", Json::Bool(name == music_default)),
                ("max_seconds", Json::Num(crate::media::music::MAX_SECONDS)),
                ("sample_rate", Json::Int(44_100)),
                ("channels", Json::Int(2)),
                ("quantized", Json::Bool(!str_or(&m, "language_model", "").is_empty())),
            ]);
            with_files(entry, missing_files(&studio.root, &m, &MUSIC_FILES))
        })
        .collect();
    let sound = section("sound");
    let sound_default = effective(sound);
    let sound_models: Vec<Json> = names(sound)
        .into_iter()
        .map(|(name, m)| {
            let entry = Json::obj([
                ("id", Json::str(&name)),
                ("default", Json::Bool(name == sound_default)),
                ("max_seconds", Json::Num(crate::media::sound::MAX_SECONDS)),
                ("sample_rate", Json::Int(crate::media::sound::SAMPLE_RATE)),
                ("channels", Json::Int(1)),
            ]);
            with_files(entry, missing_files(&studio.root, &m, &SOUND_FILES))
        })
        .collect();
    let model3d = section("model3d");
    let model3d_default = effective(model3d);
    let model3d_models: Vec<Json> = names(model3d)
        .into_iter()
        .map(|(name, m)| {
            let has = |k: &str| !str_or(&m, k, "").trim().is_empty();
            let needs_naf = crate::models::registry::model3d_needs_naf(&m);
            let entry = Json::obj([
                ("id", Json::str(&name)),
                ("default", Json::Bool(name == model3d_default)),
                ("format", Json::str("glb")),
                ("resolutions", Json::Arr(vec![Json::Int(1024), Json::Int(1536)])),
                ("faces", Json::Int(int_or(&m, "faces", crate::media::model3d::DEFAULT_FACES))),
                ("input", Json::str(if has("matte") { "a picture of one object; its background is removed" } else { "a picture of one object on a plain or transparent background" })),
                ("removes_background", Json::Bool(has("matte"))),
                ("upscales", Json::Bool(has("upscaler"))),
                ("ready", Json::Bool(has("path") && has("dino") && (!needs_naf || has("naf")))),
                ("license", Json::str(if needs_naf { "MIT (Pixal3D); DINOv3 under Meta's DINOv3 License" } else { "MIT (TRELLIS.2); DINOv3 under Meta's DINOv3 License" })),
            ]);
            with_files(entry, missing_files(&studio.root, &m, &MODEL3D_FILES))
        })
        .collect();
    // The picture tools: one model each, when configured.
    let picture = media.get("picture").cloned().unwrap_or(Json::Null);
    let background_models: Vec<Json> = if crate::media::picture::ready(&cfg, crate::media::picture::Op::RemoveBackground) {
        vec![with_files(Json::obj([
            ("id", Json::str(crate::media::picture::Op::RemoveBackground.model())),
            ("default", Json::Bool(true)),
            ("format", Json::str("png")),
            ("output", Json::str("the picture at its own size, its background transparent (RGBA)")),
            ("ready", Json::Bool(true)),
            ("license", Json::str("MIT")),
        ]), missing_files(&studio.root, &picture, &["background"]))]
    } else {
        Vec::new()
    };
    let upscale_models: Vec<Json> = if crate::media::picture::ready(&cfg, crate::media::picture::Op::Upscale) {
        vec![with_files(Json::obj([
            ("id", Json::str(crate::media::picture::Op::Upscale.model())),
            ("default", Json::Bool(true)),
            ("format", Json::str("png")),
            ("scales", Json::Arr(vec![Json::Int(2), Json::Int(4)])),
            ("max_pixels", Json::Int(crate::media::picture::MAX_UPSCALE_PIXELS as i64)),
            ("ready", Json::Bool(true)),
            ("license", Json::str("BSD-3-Clause")),
        ]), missing_files(&studio.root, &picture, &["upscaler"]))]
    } else {
        Vec::new()
    };
    let models_for = |target: &str| -> Vec<Json> {
        let ids = |list: &[Json]| list.iter().filter_map(|m| m.get("id").cloned()).collect::<Vec<_>>();
        match target {
            "chat" | "completions" => ids(&llm_models),
            "omni" => ids(&llm_models.iter().filter(|m| bool_or(m, "speech", false)).cloned().collect::<Vec<_>>()),
            "images" => ids(&image_models),
            "edits" => image_models.iter().filter(|m| m.get("edits") == Some(&Json::Bool(true))).filter_map(|m| m.get("id").cloned()).collect(),
            "videos" => ids(&video_models),
            // The speech endpoint also sings, given a music model.
            "speech" => ids(&speech_models).into_iter().chain(ids(&music_models)).collect(),
            "voices" => ids(&speech_models),
            "music" => ids(&music_models),
            "sound" => ids(&sound_models),
            "model3d" => ids(&model3d_models),
            "background" => ids(&background_models),
            "upscale" => ids(&upscale_models),
            _ => Vec::new(),
        }
    };

    let routes = gateway.get("routes").and_then(Json::as_array).unwrap_or(&[]);
    let plugin_endpoints = studio.plugins.discovery_endpoints(base);
    let plugin_paths: std::collections::HashSet<&str> = plugin_endpoints.iter().map(|(p, _)| p.as_str()).collect();
    let mut endpoints: Vec<Json> = routes
        .iter()
        .filter(|r| bool_or(r, "enabled", true))
        .filter(|r| !plugin_paths.contains(str_or(r, "path", "").trim_end_matches('/')))
        .map(|r| {
            let (path, target, spec) = (str_or(r, "path", ""), str_or(r, "target", ""), str_or(r, "spec", "openai"));
            let method = if target == "videos" && spec == "openai" { "POST" } else { str_or(r, "method", "POST") };
            let mut e = vec![
                ("name".to_string(), Json::str(target)),
                ("method".into(), Json::str(method.to_ascii_uppercase())),
                ("path".into(), Json::str(path)),
                ("url".into(), Json::str(format!("{base}{path}"))),
                ("spec".into(), Json::str(spec)),
                ("description".into(), Json::str(describe(target))),
            ];
            if target == "chat" {
                e.push(("streaming".into(), Json::Bool(true)));
            }
            let ops = operations(target, spec, path);
            if !ops.is_empty() {
                e.push(("operations".into(), Json::Arr(ops)));
            }
            let models = models_for(target);
            if target == "speech" || target == "voices" {
                e.push(("voices".into(), Json::Arr(voices.iter().filter_map(|v| v.get("name").cloned()).collect())));
            }
            if !models.is_empty() || matches!(target, "chat" | "completions" | "images" | "edits" | "videos" | "speech" | "music" | "sound" | "model3d" | "background" | "upscale") {
                e.push(("models".into(), Json::Arr(models)));
            }
            Json::Obj(e)
        })
        .collect();
    for (_, mut pe) in plugin_endpoints {
        let id = str_or(&pe, "plugin_id", "");
        let models: Vec<_> = plugin_models.iter().filter(|m| m.plugin_id == id).map(|m| Json::str(&m.id)).collect();
        if !models.is_empty() {
            crate::util::set(&mut pe, "models", Json::Arr(models));
        }
        endpoints.push(pe);
    }

    // Group any non-core plugin-defined inference kinds dynamically into `models.<kind>` and `defaults.<kind>`.
    let mut models_fields: Vec<(String, Json)> = vec![
        ("llm".into(), Json::Arr(llm_models)),
        ("image".into(), Json::Arr(image_models)),
        ("video".into(), Json::Arr(video_models)),
        ("speech".into(), Json::Arr(speech_models)),
        ("music".into(), Json::Arr(music_models)),
        ("sound".into(), Json::Arr(sound_models)),
        ("model3d".into(), Json::Arr(model3d_models)),
        ("background".into(), Json::Arr(background_models.clone())),
        ("upscale".into(), Json::Arr(upscale_models.clone())),
    ];
    let mut defaults_fields: Vec<(String, Json)> = vec![
        ("llm".into(), Json::str(&llm_default)),
        ("image".into(), Json::str(&image_default)),
        ("image_edit".into(), Json::str(&image_edit_default)),
        ("video".into(), Json::str(&video_default)),
        ("speech".into(), Json::str(&speech_default)),
        ("music".into(), Json::str(&music_default)),
        ("sound".into(), Json::str(&sound_default)),
        ("model3d".into(), Json::str(&model3d_default)),
        ("background".into(), background_models.first().and_then(|m| m.get("id").cloned()).unwrap_or(Json::str(""))),
        ("upscale".into(), upscale_models.first().and_then(|m| m.get("id").cloned()).unwrap_or(Json::str(""))),
    ];
    let mut extra_kinds: std::collections::BTreeMap<String, Vec<Json>> = std::collections::BTreeMap::new();
    let mut extra_defaults: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    for pm in &plugin_models {
        if pm.kind.is_empty() || pm.kind == "llm" {
            continue;
        }
        if let Some((_, Json::Arr(existing))) = models_fields.iter_mut().find(|(k, _)| k == &pm.kind) {
            if !existing.iter().any(|e| str_or(e, "id", "") == pm.id) {
                let is_def = existing.is_empty();
                existing.push(plugin_discovery_model(pm, is_def));
                if is_def {
                    if let Some((_, d)) = defaults_fields.iter_mut().find(|(k, _)| k == &pm.kind) {
                        if d.as_str().unwrap_or("").is_empty() {
                            *d = Json::str(&pm.id);
                        }
                    }
                }
            }
            continue;
        }
        let list = extra_kinds.entry(pm.kind.clone()).or_default();
        if !list.iter().any(|e| str_or(e, "id", "") == pm.id) {
            let is_def = list.is_empty();
            if is_def {
                extra_defaults.insert(pm.kind.clone(), pm.id.clone());
            }
            list.push(plugin_discovery_model(pm, is_def));
        }
    }
    for (kind, list) in extra_kinds {
        let def = extra_defaults.remove(&kind).unwrap_or_default();
        models_fields.push((kind.clone(), Json::Arr(list)));
        defaults_fields.push((kind, Json::str(def)));
    }

    doc.extend([
        ("endpoints".into(), Json::Arr(endpoints)),
        ("plugins".into(), without_reasons(studio.plugins.status_json())),
        ("models".into(), Json::Obj(models_fields)),
        ("defaults".into(), Json::Obj(defaults_fields)),
        (
            "voices".into(),
            Json::obj([
                ("saved", Json::Arr(voices.clone())),
                ("openai_names", Json::Arr(crate::media::speech::STOCK_VOICES.iter().map(|(n, _)| Json::str(*n)).collect())),
            ]),
        ),
        (
            "llm".into(),
            Json::obj([
                ("state", status.get("state").cloned().unwrap_or(Json::Null)),
                ("runs_on", status.get("runs_on").cloned().unwrap_or(Json::Null)),
                // What the loaded model was opened with; else, where the eGPU holds a model (it answers that model's
                // requests), that one's; before either loads, the setting (0, the model's maximum, is not known until then).
                ("context_tokens", status.get("context_tokens").filter(|c| !matches!(c, Json::Null)).cloned()
                    .or_else(|| egpu_context(studio, &llm))
                    .unwrap_or_else(|| match int_or(&llm, "ctx", 0) { 0 => Json::Null, n => Json::Int(n) })),
                ("starts_on_demand", Json::Bool(true)),
            ]),
        ),
        // The eGPU, where a Mac offers it: switched on or not, which engine, and the model it holds or is loading
        // (no paths: what a chat's picker shows)
        (
            "egpu".into(),
            if crate::llm::egpu::available() {
                let e = studio.egpu.status(&llm);
                Json::obj([
                    ("available", Json::Bool(true)),
                    ("enabled", e.get("enabled").cloned().unwrap_or(Json::Bool(false))),
                    ("engine", Json::str(if crate::llm::egpu::webgpu(&llm) { "webgpu" } else { "tinygrad" })),
                    ("state", e.get("state").cloned().unwrap_or(Json::Null)),
                    ("model", e.get("model").cloned().unwrap_or(Json::Null)),
                    ("models", e.get("models").cloned().unwrap_or(Json::Arr(Vec::new()))),
                    // making a picture (the card lent to the image worker), and its model paused
                    ("lent", e.get("lent").cloned().unwrap_or(Json::Bool(false))),
                    ("paused", e.get("paused").cloned().unwrap_or(Json::Bool(false))),
                ])
            } else {
                Json::obj([("available", Json::Bool(false))])
            },
        ),
        ("media".into(), Json::obj([("busy", Json::Bool(studio.media.busy()))])),
        (
            "incognito".into(),
            Json::obj([
                ("always", Json::Bool(cfg.get("privacy").is_some_and(|p| bool_or(p, "incognito", false)))),
                ("per_request_header", Json::str("X-OAIY-Incognito: 1")),
                ("per_request_body_field", Json::str("incognito")),
                ("keeps", Json::str("nothing: no prompt cache, no job history or logs; media files are deleted once returned inline, or after 10 minutes (images) / 30 minutes (videos) when fetched by URL")),
            ]),
        ),
    ]);
    Json::Obj(doc)
}

/// The plugins' status without why one does not run: that names this computer's folders and quotes the plugin's log, for
/// the control UI, not for every client of the gateway. (That it does not run is its `state`.)
fn without_reasons(plugins: Json) -> Json {
    match plugins {
        Json::Arr(list) => Json::Arr(list.into_iter().map(|p| match p {
            Json::Obj(fields) => Json::Obj(fields.into_iter().filter(|(k, _)| k != "error").collect()),
            other => other,
        }).collect()),
        other => other,
    }
}

/// Convert a [`crate::plugins::PluginModel`] into a `/v1/discovery` model entry, preserving any
/// extra capabilities/fields reported by the plugin (e.g. `family`, `fps`, `default_size`,
/// `streaming`, `files_present`, `missing_files`) while guaranteeing standard fields exist.
fn plugin_discovery_model(pm: &crate::plugins::PluginModel, fallback_default: bool) -> Json {
    let mut fields: Vec<(String, Json)> = match &pm.raw {
        Json::Obj(f) => f
            .iter()
            .filter(|(k, _)| !matches!(k.as_str(), "object" | "created" | "owned_by" | "type" | "id" | "plugin" | "default" | "loaded"))
            .cloned()
            .collect(),
        _ => Vec::new(),
    };
    let ensure = |fields: &mut Vec<(String, Json)>, key: &str, val: Json| {
        if !fields.iter().any(|(k, _)| k == key) {
            fields.push((key.to_string(), val));
        }
    };
    ensure(&mut fields, "id", Json::str(&pm.id));
    ensure(&mut fields, "default", Json::Bool(fallback_default));
    ensure(&mut fields, "loaded", Json::Bool(pm.loaded));
    ensure(&mut fields, "plugin", Json::str(&pm.plugin_id));
    ensure(&mut fields, "files_present", Json::Bool(true));
    ensure(&mut fields, "missing_files", Json::Arr(Vec::new()));
    Json::Obj(fields)
}

/// The context of the model the eGPU holds or is loading (a Mac's): its engine's once it has said it, else the
/// model's setting. None where there is no eGPU, it is off, or it holds nothing.
fn egpu_context(studio: &Studio, llm: &Json) -> Option<Json> {
    if !crate::llm::egpu::available() || !crate::llm::egpu::enabled(llm) {
        return None;
    }
    let e = studio.egpu.status(llm);
    matches!(e.get("state").and_then(Json::as_str), Some("ready" | "starting")).then(|| e.get("context_tokens").cloned()).flatten()
}

fn has_builtin_llm_vision(root: &std::path::Path, model: &Json) -> bool {
    let raw = str_or(model, "path", "");
    if raw.is_empty() {
        return false;
    }
    let path = {
        let p = std::path::Path::new(raw);
        if p.is_absolute() { p.to_path_buf() } else { root.join(p) }
    };
    if !path.is_dir() {
        return false;
    }
    let Ok(bytes) = std::fs::read(path.join("config.json")) else {
        return false;
    };
    let Ok(cfg) = Json::parse(&bytes) else {
        return false;
    };
    let model_type = cfg.get("model_type").and_then(Json::as_str).unwrap_or("");
    let arch_has = |needle: &str| {
        cfg.get("architectures")
            .and_then(Json::as_array)
            .is_some_and(|a| a.iter().any(|v| v.as_str().is_some_and(|s| s.contains(needle))))
    };
    if model_type == "deepseek_vl_v2" || arch_has("DeepseekOCR") || arch_has("UnlimitedSVG") || model_type == "inkling2" {
        return true;
    }
    path.join("preprocessor_config.json").is_file() && cfg.get("vision_config").is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_and_job_routes_list_their_operations() {
        let ops = operations("videos", "openai", "/v1/videos");
        assert_eq!(ops.len(), 6);
        assert_eq!(ops[1].get("path").and_then(Json::as_str), Some("/v1/videos/upscale"));
        assert_eq!(ops[4].get("path").and_then(Json::as_str), Some("/v1/videos/{id}/content"));
        assert_eq!(operations("images", "oaiy", "/oaiy/images")[1].get("path").and_then(Json::as_str), Some("/oaiy/images/status"));
        assert!(operations("chat", "openai", "/v1/chat/completions").is_empty());
        let ops = operations("model3d", "openai", "/v1/3d/models");
        let paths: Vec<&str> = ops.iter().filter_map(|o| o.get("path").and_then(Json::as_str)).collect();
        assert!(paths.contains(&"/v1/3d/models/{id}/content") && paths.contains(&"/v1/3d/models/{id}/input"));
    }

    /// A Studio with `cfg` (nothing started, nothing saved).
    fn studio_with(root: &std::path::Path, cfg: Json) -> crate::Studio {
        crate::Studio::for_test(root, cfg)
    }

    #[test]
    fn a_3d_model_is_listed_with_its_endpoint_and_default() {
        let root = std::env::temp_dir().join(format!("oaiy-studio-discovery-{}", std::process::id()));
        let mut cfg = crate::config::default_json();
        let model3d = crate::models::registry::obj_mut(&mut cfg, &["media", "model3d"]).unwrap();
        crate::util::set(model3d, "models", Json::parse(br#"{"pixal3d":{"path":"P","dino":"D","naf":"N.pth"},"half":{"path":"P"}}"#).unwrap());
        crate::util::set(model3d, "default_model", Json::str("pixal3d"));
        let studio = studio_with(&root, cfg);
        let doc = document(&studio, "http://127.0.0.1:8080", true);
        let listed = doc.get("models").and_then(|m| m.get("model3d")).and_then(Json::as_array).unwrap();
        let by_id = |id: &str| listed.iter().find(|m| m.get("id").and_then(Json::as_str) == Some(id)).unwrap();
        assert_eq!(by_id("pixal3d").get("ready"), Some(&Json::Bool(true)));
        assert_eq!(by_id("pixal3d").get("default"), Some(&Json::Bool(true)));
        assert_eq!(by_id("pixal3d").get("format").and_then(Json::as_str), Some("glb"));
        assert_eq!(by_id("half").get("ready"), Some(&Json::Bool(false)), "no DINOv3 or NAF yet");
        assert_eq!(doc.get("defaults").and_then(|d| d.get("model3d")).and_then(Json::as_str), Some("pixal3d"));
        let endpoint = doc.get("endpoints").and_then(Json::as_array).unwrap().iter().find(|e| e.get("name").and_then(Json::as_str) == Some("model3d")).unwrap();
        assert_eq!(endpoint.get("method").and_then(Json::as_str), Some("POST"));
        assert_eq!(endpoint.get("url").and_then(Json::as_str), Some("http://127.0.0.1:8080/v1/3d/models"));
        assert_eq!(endpoint.get("models").map(Json::len), Some(2));
        assert_eq!(endpoint.get("operations").map(Json::len), Some(7));
    }

    /// An app that asks for the model on a Mac's eGPU is told which other its owner chose to answer in its place, so that it
    /// can tell that answer from a wrong one.
    #[test]
    fn a_model_on_the_egpu_says_which_one_stands_in_for_it() {
        let stands_in = |egpu: &str| {
            let models = r#"[{"name": "big", "path": "big.gguf", "egpu": true}, {"name": "small", "path": "small.gguf"}]"#;
            let cfg = format!(r#"{{"llm": {{"enabled": true, "egpu": {egpu}, "models": {models}}}}}"#);
            let doc = document(&studio_with(&std::env::temp_dir(), Json::parse(cfg.as_bytes()).unwrap()), "http://127.0.0.1:8080", true);
            let listed = doc.get("models").and_then(|m| m.get("llm")).and_then(Json::as_array).unwrap();
            ["big", "small"].map(|id| listed.iter().find(|m| str_or(m, "id", "") == id).unwrap().get("stands_in").and_then(Json::as_str).map(String::from))
        };
        assert_eq!(stands_in(r#"{"enabled": true, "fallback_model": "small"}"#), [Some("small".into()), None]);
        // The model itself answers here, or the card is switched off and it always does.
        assert_eq!(stands_in(r#"{"enabled": true}"#), [None, None]);
        assert_eq!(stands_in(r#"{"enabled": false, "fallback_model": "small"}"#), [None, None]);
    }

    #[test]
    fn each_model_says_whether_its_files_are_on_this_machine() {
        let root = std::env::temp_dir().join(format!("oaiy-studio-files-{}", std::process::id()));
        std::fs::create_dir_all(root.join("moss")).unwrap();
        std::fs::write(root.join("song.gguf"), b"x").unwrap();
        let mut cfg = crate::config::default_json();
        let sound = crate::models::registry::obj_mut(&mut cfg, &["media", "sound"]).unwrap();
        // One relative to the studio and present, one absolute and gone.
        crate::util::set(sound, "models", Json::parse(br#"{"here":{"path":"moss"},"gone":{"path":"Z:/nowhere/moss-soundeffect"}}"#).unwrap());
        let music = crate::models::registry::obj_mut(&mut cfg, &["media", "music"]).unwrap();
        crate::util::set(music, "models", Json::parse(br#"{"song":{"path":"moss","language_model":"song.gguf","loras":[{"path":"no-such.safetensors"}]}}"#).unwrap());
        let image = crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap();
        crate::util::set(image, "models", Json::parse(br#"{"qi":{"base":"moss","transformer":"song.gguf","vision":"no-such-mmproj.gguf"}}"#).unwrap());
        let doc = document(&studio_with(&root, cfg), "http://127.0.0.1:8080", true);
        let model = |kind: &str, id: &str| {
            doc.get("models").and_then(|m| m.get(kind)).and_then(Json::as_array).unwrap().iter().find(|m| str_or(m, "id", "") == id).cloned().unwrap()
        };
        assert_eq!(model("sound", "here").get("files_present"), Some(&Json::Bool(true)));
        assert_eq!(model("sound", "here").get("missing_files").map(Json::len), Some(0));
        assert_eq!(model("sound", "gone").get("files_present"), Some(&Json::Bool(false)));
        assert_eq!(model("sound", "gone").get("missing_files").and_then(Json::as_array).unwrap()[0].as_str(), Some("path"));
        // A LoRA counts: the model would not run without it.
        assert_eq!(model("music", "song").get("missing_files").and_then(Json::as_array).unwrap()[0].as_str(), Some("loras[0]"));
        // A Qwen Image vision projector (mmproj) counts too.
        assert_eq!(model("image", "qi").get("files_present"), Some(&Json::Bool(false)));
        assert_eq!(model("image", "qi").get("missing_files").and_then(Json::as_array).unwrap()[0].as_str(), Some("vision"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_language_models_say_which_runs_on_the_egpu_and_the_egpu_says_no_paths() {
        let root = std::env::temp_dir().join(format!("oaiy-studio-egpu-{}", std::process::id()));
        let mut cfg = crate::config::default_json();
        let llm = crate::models::registry::obj_mut(&mut cfg, &["llm"]).unwrap();
        crate::util::set(llm, "egpu", Json::parse(br#"{"enabled": true, "engine": "webgpu", "python": "/Users/someone/tinygrad/.venv/bin/python"}"#).unwrap());
        crate::util::set(llm, "models", Json::parse(br#"[{"name": "big", "path": "big.gguf", "egpu": true}, {"name": "small", "path": "small.gguf"}]"#).unwrap());
        crate::util::set(llm, "default_model", Json::str("small"));
        let doc = document(&studio_with(&root, cfg), "http://127.0.0.1:8080", true);
        let listed = doc.get("models").and_then(|m| m.get("llm")).and_then(Json::as_array).unwrap();
        let egpu = |id: &str| listed.iter().find(|m| str_or(m, "id", "") == id).and_then(|m| m.get("egpu")).cloned();
        assert_eq!(egpu("big"), Some(Json::Bool(true)));
        assert_eq!(egpu("small"), Some(Json::Bool(false)));
        let card = doc.get("egpu").unwrap();
        assert_eq!(card.get("available"), Some(&Json::Bool(true)));
        assert_eq!(card.get("enabled"), Some(&Json::Bool(true)));
        assert_eq!(card.get("engine").and_then(Json::as_str), Some("webgpu"));
        assert_eq!(card.get("state").and_then(Json::as_str), Some("stopped"));
        assert_eq!(card.get("models").and_then(Json::as_array).map(|m| m.len()), Some(1));
        // what a chat's picker shows, and nothing of the computer's folders
        assert!(card.get("python").is_none() && card.get("command").is_none());
        assert!(!card.to_json().contains("/Users/"), "{}", card.to_json());
    }

    #[test]
    fn the_picture_tools_are_listed_when_configured() {
        let root = std::env::temp_dir();
        let doc = document(&studio_with(&root, crate::config::default_json()), "http://127.0.0.1:8080", true);
        assert_eq!(doc.get("models").and_then(|m| m.get("background")).and_then(Json::as_array).map(|a| a.len()), Some(0));
        let mut cfg = crate::config::default_json();
        let picture = crate::models::registry::obj_mut(&mut cfg, &["media", "picture"]).unwrap();
        crate::util::set(picture, "background", Json::str("B"));
        crate::util::set(picture, "upscaler", Json::str("U.pth"));
        let doc = document(&studio_with(&root, cfg), "http://127.0.0.1:8080", true);
        let model = |kind: &str| doc.get("models").and_then(|m| m.get(kind)).and_then(Json::as_array).and_then(|a| a.first()).cloned().unwrap();
        assert_eq!(str_or(&model("background"), "id", ""), "birefnet");
        assert_eq!(str_or(&model("upscale"), "id", ""), "real-esrgan-x4plus");
        for (name, path) in [("background", "/v1/images/background_removal"), ("upscale", "/v1/images/upscale")] {
            let e = doc.get("endpoints").and_then(Json::as_array).unwrap().iter().find(|e| e.get("name").and_then(Json::as_str) == Some(name)).cloned().unwrap();
            assert_eq!(str_or(&e, "url", ""), format!("http://127.0.0.1:8080{path}"));
            assert_eq!(e.get("models").and_then(Json::as_array).map(|a| a.len()), Some(1));
        }
        assert_eq!(doc.get("defaults").and_then(|d| d.get("upscale")).and_then(Json::as_str), Some("real-esrgan-x4plus"));
    }

    #[test]
    fn disabled_default_falls_back_to_first_enabled_model() {
        let root = std::env::temp_dir();
        let mut cfg = crate::config::default_json();
        let llm = crate::models::registry::obj_mut(&mut cfg, &["llm"]).unwrap();
        crate::util::set(llm, "models", Json::parse(br#"[{"name":"off","path":"off.gguf","enabled":false},{"name":"on","path":"on.gguf"}]"#).unwrap());
        crate::util::set(llm, "default_model", Json::str("off"));
        let image = crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap();
        crate::util::set(image, "models", Json::parse(br#"{"old":{"architecture":"sdxl","enabled":false},"fresh":{"architecture":"moss-image"}}"#).unwrap());
        crate::util::set(image, "default_model", Json::str("old"));
        let doc = document(&studio_with(&root, cfg), "http://127.0.0.1:8080", true);
        assert_eq!(doc.get("defaults").and_then(|d| d.get("llm")).and_then(Json::as_str), Some("on"));
        assert_eq!(doc.get("defaults").and_then(|d| d.get("image")).and_then(Json::as_str), Some("fresh"));
        let imgs = doc.get("models").and_then(|m| m.get("image")).and_then(Json::as_array).unwrap();
        assert_eq!(imgs.len(), 1);
        assert_eq!(imgs[0].get("default"), Some(&Json::Bool(true)));
        let llms = doc.get("models").and_then(|m| m.get("llm")).and_then(Json::as_array).unwrap();
        assert_eq!(llms.len(), 1);
        assert_eq!(llms[0].get("default"), Some(&Json::Bool(true)));
        assert_eq!(doc.get("defaults").and_then(|d| d.get("image_edit")).and_then(Json::as_str), Some(""));
        assert_eq!(imgs[0].get("edit_default"), Some(&Json::Bool(false)));
    }

    #[test]
    fn discovery_reports_separate_image_and_image_edit_defaults() {
        let root = std::env::temp_dir();
        let mut cfg = crate::config::default_json();
        let image = crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap();
        crate::util::set(image, "models", Json::parse(br#"{
            "moss":{"architecture":"moss-image"},
            "qwen":{"architecture":"qwen-image"},
            "ming":{"architecture":"ming-image"}
        }"#).unwrap());
        crate::util::set(image, "default_model", Json::str("moss"));
        crate::util::set(image, "default_edit_model", Json::str("ming"));
        let doc = document(&studio_with(&root, cfg.clone()), "http://127.0.0.1:8080", true);
        assert_eq!(doc.get("defaults").and_then(|d| d.get("image")).and_then(Json::as_str), Some("moss"));
        assert_eq!(doc.get("defaults").and_then(|d| d.get("image_edit")).and_then(Json::as_str), Some("ming"));
        let imgs = doc.get("models").and_then(|m| m.get("image")).and_then(Json::as_array).unwrap();
        let flag = |id: &str, k: &str| imgs.iter().find(|m| str_or(m, "id", "") == id).and_then(|m| m.get(k)).cloned();
        assert_eq!(flag("moss", "default"), Some(Json::Bool(true)));
        assert_eq!(flag("moss", "edit_default"), Some(Json::Bool(false)));
        assert_eq!(flag("ming", "edit_default"), Some(Json::Bool(true)));
        assert_eq!(flag("qwen", "edit_default"), Some(Json::Bool(false)));
        // When default_edit_model is unset and default_model is T2I-only, falls back to first enabled editable model.
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap(), "default_edit_model", Json::str(""));
        let doc2 = document(&studio_with(&root, cfg), "http://127.0.0.1:8080", true);
        assert_eq!(doc2.get("defaults").and_then(|d| d.get("image_edit")).and_then(Json::as_str), Some("qwen"));
    }

    #[test]
    fn discovery_lists_dynamic_plugin_inference_models_and_routes() {
        let root = std::env::temp_dir();
        let cfg = crate::config::default_json();
        let studio = studio_with(&root, cfg);
        studio.plugins.provide_external(vec![crate::plugins::ExternalPlugin {
            id: "test-custom-inference".into(),
            name: "Custom Inference Plugin".into(),
            version: "1.0.0".into(),
            dir: root.clone(),
            addr: "127.0.0.1:19123".into(),
            http_token: "tok".into(),
            capabilities: vec![
                "oaiy.inference.custom_gen".into(),
                "oaiy.api.route".into(),
            ],
            inference: Some(crate::plugins::PluginInference {
                kinds: vec!["custom_gen".into()],
                model_catalog: None,
                gpu: crate::plugins::PluginGpu::default(),
                endpoints: crate::plugins::PluginEndpoints::default(),
            }),
            initial_models: vec![crate::plugins::PluginModel {
                id: "custom-model-v1".into(),
                kind: "custom_gen".into(),
                plugin_id: "test-custom-inference".into(),
                owned_by: "plugin:test-custom-inference".into(),
                loaded: true,
                raw: Json::parse(br#"{"id":"custom-model-v1","streaming":true,"extra_flag":true}"#).unwrap(),
            }],
            routes: vec![crate::plugins::PluginRoute {
                prefix: "/v1/custom_gen".into(),
                methods: vec!["GET".into(), "POST".into()],
                streaming: true,
                auth: "gateway".into(),
                query_key_auth: false,
                description: "Custom dynamically loaded inference API".into(),
                operations: vec![
                    crate::plugins::PluginRouteOp {
                        method: "POST".into(),
                        path: "/v1/custom_gen/jobs".into(),
                        description: "Start custom job".into(),
                    },
                    crate::plugins::PluginRouteOp {
                        method: "GET".into(),
                        path: "/v1/custom_gen/jobs/{id}/stream".into(),
                        description: "Stream custom job".into(),
                    },
                ],
            }],
        }]);
        let doc = document(&studio, "http://127.0.0.1:8080", true);
        assert_eq!(
            doc.get("defaults").and_then(|d| d.get("custom_gen")).and_then(Json::as_str),
            Some("custom-model-v1")
        );
        let models = doc
            .get("models")
            .and_then(|m| m.get("custom_gen"))
            .and_then(Json::as_array)
            .unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].get("id").and_then(Json::as_str), Some("custom-model-v1"));
        assert_eq!(models[0].get("streaming"), Some(&Json::Bool(true)));
        assert_eq!(models[0].get("extra_flag"), Some(&Json::Bool(true)));
        assert_eq!(models[0].get("plugin").and_then(Json::as_str), Some("test-custom-inference"));
        let ep = doc
            .get("endpoints")
            .and_then(Json::as_array)
            .unwrap()
            .iter()
            .find(|e| str_or(e, "path", "") == "/v1/custom_gen")
            .expect("custom plugin endpoint listed");
        assert_eq!(ep.get("streaming"), Some(&Json::Bool(true)));
        let ops = ep.get("operations").and_then(Json::as_array).unwrap();
        assert!(ops.iter().any(|o| str_or(o, "path", "").ends_with("/jobs/{id}/stream")));
    }
}
