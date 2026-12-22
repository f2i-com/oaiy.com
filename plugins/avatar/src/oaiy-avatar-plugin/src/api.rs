//! Private loopback HTTP/1.1 API handler for `oaiy-avatar-plugin`.
//!
//! Serves `/health`, `/v1/models`, `/internal/unload`, and all `/v1/avatars/*` endpoints
//! (live streaming sessions, Zero-GPU `OAIYAVP4` full-frame packs, real-time TTS `/speak`,
//! pipelined LLM->TTS `/chat` via `OAIY_GATEWAY_URL`, and offline MP4 `/generations`).

use crate::detect;
use crate::engine::{self, AvatarManager};
use crate::pack::RenderMode;
use crate::util::{base64_decode, bool_or, error_json, int_or, str_or};
use oaiy_engine::http::{fetch_while, respond, respond_with, Request};
use oaiy_engine::json::Json;
use std::io;
use std::net::TcpStream;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

const UPSTREAM_READ: Duration = Duration::from_secs(30 * 60);
/// How long an unload waits for a short command to end. A bake runs for minutes, and OAIY asks this on its way
/// to starting something else, so a longer wait only delays the same answer.
pub const UNLOAD_WAIT: Duration = Duration::from_millis(300);

struct Reply {
    status: u16,
    body: Json,
}

fn ok(body: Json) -> Result<Reply, Reply> {
    Ok(Reply { status: 200, body })
}

fn fail(status: u16, message: impl AsRef<str>) -> Reply {
    let (kind, code) = match status {
        401 => ("authentication_error", "invalid_api_key"),
        404 => ("invalid_request_error", "not_found"),
        405 => ("invalid_request_error", "method_not_allowed"),
        503 => ("server_error", "unavailable"),
        s if s >= 500 => ("server_error", "internal_error"),
        _ => ("invalid_request_error", "invalid_request"),
    };
    Reply {
        status,
        body: error_json(message.as_ref(), kind, code),
    }
}

fn json_reply(w: &mut TcpStream, status: u16, v: &Json) -> io::Result<bool> {
    respond(w, status, "application/json", v.to_json().as_bytes(), true)?;
    Ok(true)
}

fn send(w: &mut TcpStream, r: Result<Reply, Reply>) -> io::Result<bool> {
    let r = r.unwrap_or_else(|e| e);
    json_reply(w, r.status, &r.body)
}

fn parse_body(req: &Request) -> Result<Json, Reply> {
    if req
        .header("content-type")
        .is_some_and(|c| c.to_ascii_lowercase().starts_with("multipart/"))
    {
        return Err(fail(
            400,
            "multipart bodies are not supported; send JSON (images and references as data: URLs)",
        ));
    }
    let v = Json::parse(&req.body).map_err(|e| fail(400, format!("request body: {e}")))?;
    if v.as_object().is_none() {
        return Err(fail(400, "request body must be a JSON object"));
    }
    Ok(v)
}

fn public_base(req: &Request) -> String {
    if let Some(b) = req
        .header("x-oaiy-public-base")
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return b.trim_end_matches('/').to_string();
    }
    let host = req.header("host").unwrap_or("127.0.0.1:8080");
    let proto = req.header("x-forwarded-proto").unwrap_or("http");
    format!("{proto}://{host}")
}

fn caller_gone(s: &TcpStream) -> bool {
    let _ = s.set_nonblocking(true);
    let mut b = [0u8; 1];
    let gone = matches!(s.peek(&mut b), Ok(0));
    let _ = s.set_nonblocking(false);
    gone
}

pub fn handle_request(
    mgr: &Arc<AvatarManager>,
    req: &Request,
    w: &mut TcpStream,
) -> io::Result<bool> {
    let route = req.route();
    let method = req.method.as_str();
    match (method, route) {
        ("GET", "/health") => json_reply(
            w,
            200,
            &Json::obj([
                ("status", Json::str("ok")),
                ("plugin", Json::str("avatar")),
                ("avatar", mgr.status()),
            ]),
        ),
        ("GET", "/v1/models" | "/v1/avatars/models") => {
            let status = mgr.status();
            let loaded = status.get("worker").and_then(|w| w.get("model")).and_then(Json::as_str);
            let (models, default_id) = detect::discover_models(&mgr.env);
            let data: Vec<Json> = models
                .iter()
                .map(|m| m.to_api_model(m.id == default_id, loaded == Some(m.id.as_str())))
                .collect();
            json_reply(
                w,
                200,
                &Json::obj([("object", Json::str("list")), ("data", Json::Arr(data))]),
            )
        }
        ("POST", "/internal/unload") => {
            // OAIY reads the answer, not the status: busy is an answer here.
            let reply = match mgr.unload_gpu_worker(UNLOAD_WAIT) {
                Ok(()) => Json::obj([("ok", Json::Bool(true)), ("unloaded", Json::Bool(true))]),
                Err(why) => Json::obj([
                    ("ok", Json::Bool(false)),
                    ("unloaded", Json::Bool(false)),
                    ("busy", Json::Bool(true)),
                    ("error", Json::str(why)),
                ]),
            };
            json_reply(w, 200, &reply)
        }
        _ => {
            let rest = if route == "/v1/avatars" {
                ""
            } else if let Some(sub) = route.strip_prefix("/v1/avatars/") {
                sub
            } else {
                return send(
                    w,
                    Err(fail(404, format!("unknown avatar plugin route {method} {route}"))),
                );
            };
            let trusted = req.header("x-oaiy-trusted") == Some("1");
            avatars_openai(mgr, req, w, method, rest, trusted)
        }
    }
}

fn avatars_openai(
    mgr: &Arc<AvatarManager>,
    req: &Request,
    w: &mut TcpStream,
    method: &str,
    rest: &str,
    trusted: bool,
) -> io::Result<bool> {
    let parts: Vec<&str> = rest
        .trim_start_matches('/')
        .split('/')
        .filter(|p| !p.is_empty())
        .collect();
    let base = public_base(req);
    match (method, parts.as_slice()) {
        ("GET", []) => json_reply(
            w,
            200,
            &Json::obj([
                ("status", mgr.status()),
                ("sessions", mgr.list_sessions(&base)),
                ("packs", mgr.list_packs(&base)),
            ]),
        ),
        ("GET", ["ui"]) => {
            if !req.route().ends_with('/') {
                respond_with(
                    w,
                    302,
                    "text/plain; charset=utf-8",
                    &[("Location", "/v1/avatars/ui/"), ("Cache-Control", "no-store")],
                    b"Redirecting to /v1/avatars/ui/",
                    true,
                )?;
                return Ok(true);
            }
            serve_plugin_ui_file(mgr, w, "index.html")
        }
        ("GET", ["ui", rest @ ..]) if !rest.is_empty() => {
            let rel = rest.join("/");
            serve_plugin_ui_file(mgr, w, &rel)
        }
        ("POST", ["unload"]) => {
            send(
                w,
                mgr.unload_gpu_worker(UNLOAD_WAIT)
                    .map(|()| Reply {
                        status: 200,
                        body: Json::obj([("ok", Json::Bool(true)), ("unloaded", Json::Bool(true))]),
                    })
                    .map_err(|why| fail(409, why)),
            )
        }
        ("GET", ["packs"]) => json_reply(w, 200, &mgr.list_packs(&base)),
        ("GET", ["packs", "jobs"]) => json_reply(w, 200, &mgr.list_bake_pack_jobs(&base)),
        ("GET", ["packs", "jobs", job_id]) => send(
            w,
            mgr.get_bake_pack_job(job_id, &base)
                .map(|j| Reply { status: 200, body: j })
                .ok_or_else(|| fail(404, format!("no avatar pack job {job_id}"))),
        ),
        ("DELETE", ["packs", "jobs", job_id]) => send(
            w,
            mgr.cancel_bake_pack_job(job_id, &base)
                .map(|j| Reply { status: 200, body: j })
                .map_err(|(s, m)| fail(s, m)),
        ),
        ("POST", ["packs", "import"]) => send(
            w,
            parse_body(req).and_then(|b| {
                mgr.import_pack(&b, &base)
                    .map(|j| Reply { status: 200, body: j })
                    .map_err(|(s, m)| fail(s, m))
            }),
        ),
        ("POST", ["packs"]) => send(
            w,
            parse_body(req).and_then(|b| {
                let is_async = req
                    .query("async")
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                    || bool_or(&b, "async", false);
                if is_async {
                    mgr.submit_bake_pack_job(&b, &base, trusted)
                        .map(|j| Reply { status: 202, body: j })
                        .map_err(|(s, m)| fail(s, m))
                } else {
                    mgr.bake_pack(&b, &base, trusted)
                        .map(|j| Reply { status: 200, body: j })
                        .map_err(|(s, m)| fail(s, m))
                }
            }),
        ),
        ("DELETE", ["packs", id]) => send(
            w,
            mgr.delete_pack(id)
                .map(|j| Reply { status: 200, body: j })
                .map_err(|(s, m)| fail(s, m)),
        ),
        ("GET", ["packs", id, "thumbnail"]) => match mgr.read_pack_asset(id, "thumbnail.jpg") {
            Some(jpg) => {
                respond_with(w, 200, "image/jpeg", &[("Cache-Control", "max-age=60")], &jpg, true)?;
                Ok(true)
            }
            None => send(w, Err(fail(404, format!("no thumbnail for avatar pack {id}")))),
        },
        ("GET", ["packs", id, "visemes"]) => match mgr.read_pack_asset(id, "visemes_preview.jpg") {
            Some(jpg) => {
                respond_with(w, 200, "image/jpeg", &[("Cache-Control", "max-age=60")], &jpg, true)?;
                Ok(true)
            }
            None => send(w, Err(fail(404, format!("no viseme preview for avatar pack {id}")))),
        },
        ("GET", ["packs", id, "micro-model"]) => match mgr.ensure_micro_model(id) {
            Ok((bin, report)) => {
                if req
                    .query("info")
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                {
                    let info = report.unwrap_or_else(|| {
                        Json::obj([
                            ("format", Json::str("OAIYAVM1")),
                            ("size_bytes", Json::Int(bin.len() as i64)),
                        ])
                    });
                    return json_reply(w, 200, &info);
                }
                let want_dl = req
                    .query("download")
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                if want_dl {
                    let disp = format!("attachment; filename=\"{id}.avm\"");
                    respond_with(
                        w,
                        200,
                        "application/octet-stream",
                        &[
                            ("Cache-Control", "no-cache"),
                            ("Content-Disposition", disp.as_str()),
                        ],
                        &bin,
                        true,
                    )?;
                } else {
                    respond_with(
                        w,
                        200,
                        "application/octet-stream",
                        &[("Cache-Control", "no-cache")],
                        &bin,
                        true,
                    )?;
                }
                Ok(true)
            }
            Err((s, m)) => send(w, Err(fail(s, m))),
        },
        ("GET", ["packs", id, "embed-bundle"]) => {
            let fmt = req.query("format").unwrap_or_else(|| "avpack".into());
            let vmode = req.query("voice_mode").unwrap_or_else(|| "neural".into());
            let gender = req.query("gender").unwrap_or_else(|| "female".into());
            let bg = req.query("bg").unwrap_or_default();
            let greeting = req.query("greeting").unwrap_or_default();
            match mgr.build_embed_bundle_zip(id, &fmt, &vmode, &gender, &bg, &greeting) {
                Ok((filename, zip_bytes)) => {
                    let disp = format!("attachment; filename=\"{filename}\"");
                    respond_with(
                        w,
                        200,
                        "application/zip",
                        &[
                            ("Content-Disposition", disp.as_str()),
                            ("Cache-Control", "no-cache"),
                        ],
                        &zip_bytes,
                        true,
                    )?;
                    Ok(true)
                }
                Err((s, m)) => send(w, Err(fail(s, m))),
            }
        }
        ("GET", ["packs", id, "bundle"]) => match mgr.read_pack_asset(id, "frames.bin") {
            Some(bin) => {
                let want_dl = req
                    .query("download")
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                if want_dl {
                    let disp = format!("attachment; filename=\"{id}.avpack\"");
                    respond_with(
                        w,
                        200,
                        "application/octet-stream",
                        &[
                            ("Cache-Control", "public, max-age=86400"),
                            ("Content-Disposition", disp.as_str()),
                        ],
                        &bin,
                        true,
                    )?;
                } else {
                    respond_with(
                        w,
                        200,
                        "application/octet-stream",
                        &[("Cache-Control", "public, max-age=86400")],
                        &bin,
                        true,
                    )?;
                }
                Ok(true)
            }
            None => send(w, Err(fail(404, format!("no bundle for avatar pack {id}")))),
        },
        ("GET", ["sessions"]) => json_reply(w, 200, &mgr.list_sessions(&base)),
        ("POST", ["sessions"]) => send(
            w,
            parse_body(req).and_then(|b| {
                mgr.start_session(&b, &base, trusted)
                    .map(|j| Reply { status: 200, body: j })
                    .map_err(|(s, m)| fail(s, m))
            }),
        ),
        ("GET", ["sessions", id]) => send(
            w,
            mgr.get_session(id, &base)
                .map(|j| Reply { status: 200, body: j })
                .ok_or_else(|| fail(404, format!("no active avatar session {id}"))),
        ),
        ("DELETE", ["sessions", id]) => send(
            w,
            mgr.end_session(id)
                .map(|j| Reply { status: 200, body: j })
                .map_err(|(s, m)| fail(s, m)),
        ),
        ("GET", ["sessions", id, "snapshot"]) => match mgr.snapshot(id) {
            Some(jpg) => {
                respond_with(w, 200, "image/jpeg", &[("Cache-Control", "no-store")], &jpg, true)?;
                Ok(true)
            }
            None => send(w, Err(fail(404, format!("no snapshot for avatar session {id}")))),
        },
        ("GET", ["sessions", id, "stream"]) => {
            let fmt = req
                .query("format")
                .unwrap_or_else(|| "mp4".into())
                .to_ascii_lowercase();
            match fmt.as_str() {
                "mjpeg" | "jpg" | "jpeg" => mgr.stream_mjpeg(id, w),
                "sse" | "events" => {
                    let include_frames = req
                        .query("frames")
                        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                    let client_pack = req
                        .query("client_pack")
                        .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                    mgr.stream_sse(id, include_frames, client_pack, w)
                }
                "mp4" | "fmp4" | "webm" => {
                    let ffmpeg = mgr.env.ffmpeg_bin();
                    mgr.stream_muxed(id, &fmt, &ffmpeg, w)
                }
                other => send(
                    w,
                    Err(fail(
                        400,
                        format!("unsupported stream format {other:?}; use mp4, webm, mjpeg or sse"),
                    )),
                ),
            }
        }
        ("POST", ["sessions", id, "speak"]) => {
            send(w, parse_body(req).and_then(|b| avatar_speak(mgr, id, &b, trusted)))
        }
        ("POST", ["sessions", id, "chat"]) => {
            let caller = w.try_clone().ok();
            send(
                w,
                parse_body(req).and_then(|b| avatar_chat(mgr, req, id, &b, caller.as_ref())),
            )
        }
        ("POST", ["sessions", id, "prompt"]) => send(
            w,
            parse_body(req).and_then(|b| {
                let prompt = b
                    .get("prompt")
                    .and_then(Json::as_str)
                    .ok_or_else(|| fail(400, "prompt is required"))?
                    .to_string();
                mgr.set_prompt(id, prompt)
                    .map(|j| Reply { status: 200, body: j })
                    .map_err(|(s, m)| fail(s, m))
            }),
        ),
        ("POST", ["sessions", id, "references"]) => send(
            w,
            parse_body(req).and_then(|b| {
                let refs: Vec<String> = b
                    .get("references")
                    .or_else(|| b.get("images"))
                    .and_then(Json::as_array)
                    .ok_or_else(|| fail(400, "references array is required"))?
                    .iter()
                    .filter_map(Json::as_str)
                    .map(String::from)
                    .collect();
                mgr.set_references(id, refs, trusted)
                    .map(|j| Reply { status: 200, body: j })
                    .map_err(|(s, m)| fail(s, m))
            }),
        ),
        ("POST", ["sessions", id, "mode"]) => send(
            w,
            parse_body(req).and_then(|b| {
                let raw = b
                    .get("render_mode")
                    .or_else(|| b.get("mode"))
                    .and_then(Json::as_str)
                    .ok_or_else(|| {
                        fail(400, "render_mode (smart_idle | avatar_pack | live) is required")
                    })?;
                let mode = RenderMode::parse(raw).ok_or_else(|| {
                    fail(
                        400,
                        format!("unknown render_mode {raw:?}; use smart_idle, avatar_pack, or live"),
                    )
                })?;
                mgr.set_mode(id, mode)
                    .map(|j| Reply { status: 200, body: j })
                    .map_err(|(s, m)| fail(s, m))
            }),
        ),
        ("POST", ["sessions", id, "interrupt"]) => send(
            w,
            mgr.interrupt(id)
                .map(|j| Reply { status: 200, body: j })
                .map_err(|(s, m)| fail(s, m)),
        ),
        // Offline clip generation (`POST /v1/avatars` or `POST /v1/avatars/generations`).
        ("POST", []) | ("POST", ["generations"]) => send(
            w,
            parse_body(req)
                .and_then(|b| mgr.submit_offline_clip(&b, trusted).map_err(|(s, m)| fail(s, m)))
                .map(|j| Reply { status: 200, body: j.to_video_json() }),
        ),
        ("GET", ["generations"]) => {
            let data: Vec<Json> = mgr
                .list_offline_clips()
                .iter()
                .take(20)
                .map(|j| j.to_video_json())
                .collect();
            json_reply(
                w,
                200,
                &Json::obj([("object", Json::str("list")), ("data", Json::Arr(data))]),
            )
        }
        ("GET", ["generations", id]) => send(
            w,
            mgr.get_offline_clip(id)
                .map(|j| Reply { status: 200, body: j.to_video_json() })
                .ok_or_else(|| fail(404, "no such avatar generation")),
        ),
        ("GET", ["generations", id, "content"]) => {
            let Some(job) = mgr.get_offline_clip(id) else {
                return send(w, Err(fail(404, "no such avatar generation")));
            };
            if job.status != "completed" {
                return send(w, Err(fail(409, format!("the avatar clip is {}", job.status))));
            }
            let file = if req.query("variant").as_deref() == Some("thumbnail") {
                job.preview
            } else {
                job.file
            };
            let Some(path) = file.filter(|f| f.is_file()) else {
                return send(w, Err(fail(404, "the file is gone")));
            };
            serve_static_file(w, &path)
        }
        _ => send(
            w,
            Err(fail(405, format!("{method} is not supported on /v1/avatars{rest}"))),
        ),
    }
}

fn serve_static_file(w: &mut TcpStream, path: &Path) -> io::Result<bool> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => return send(w, Err(fail(500, format!("reading file failed: {e}")))),
    };
    let ctype = match path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "webm" => "video/webm",
        _ => "video/mp4",
    };
    respond_with(w, 200, ctype, &[("Cache-Control", "private, max-age=600")], &bytes, true)?;
    Ok(true)
}

fn avatar_speak(mgr: &Arc<AvatarManager>, id: &str, body: &Json, trusted: bool) -> Result<Reply, Reply> {
    if let Some(p) = body
        .get("prompt")
        .and_then(Json::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        mgr.set_prompt(id, p.to_string()).map_err(|(s, m)| fail(s, m))?;
    }
    if let Some(arr) = body.get("references").and_then(Json::as_array) {
        let refs: Vec<String> = arr.iter().filter_map(Json::as_str).map(String::from).collect();
        mgr.set_references(id, refs, trusted).map_err(|(s, m)| fail(s, m))?;
    }
    let ffmpeg = mgr.env.ffmpeg_bin();

    let pcm_48k = if let Some(pcm_b64) = body.get("pcm_i16_b64").and_then(Json::as_str) {
        let raw = base64_decode(pcm_b64).map_err(|e| fail(400, format!("invalid pcm_i16_b64: {e}")))?;
        let sr = body.get("sample_rate").and_then(Json::as_i64).unwrap_or(48_000).max(8000) as usize;
        let ch = body.get("channels").and_then(Json::as_i64).unwrap_or(2).clamp(1, 2) as usize;
        engine::raw_pcm_to_48k_stereo(&ffmpeg, &raw, sr, ch).map_err(|e| fail(500, e))?
    } else if let Some(audio) = body
        .get("audio")
        .or_else(|| body.get("wav_b64"))
        .and_then(Json::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        let b64 = audio.split_once(";base64,").map_or(audio, |(_, rest)| rest);
        let raw = base64_decode(b64).map_err(|e| fail(400, format!("invalid audio base64: {e}")))?;
        engine::audio_to_pcm_48k_stereo(&ffmpeg, &raw).map_err(|e| fail(400, e))?
    } else if let Some(text) = body
        .get("text")
        .or_else(|| body.get("input"))
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let res = mgr.speak_streaming_tts(id, body, text).ok_or_else(|| {
            fail(
                503,
                "avatar text-to-speech requires OAIY_GATEWAY_URL with a configured Speech model (or send audio/wav_b64 directly)",
            )
        })?;
        return res
            .map(|j| Reply { status: 200, body: j })
            .map_err(|(s, m)| fail(s, m));
    } else {
        return Err(fail(
            400,
            "send text (synthesized with OAIY TTS), audio (data:audio/wav;base64,...), wav_b64, or pcm_i16_b64",
        ));
    };

    if let Some(hint) = body
        .get("transcript")
        .or_else(|| body.get("text"))
        .and_then(Json::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        mgr.queue_speech_text_hint(id, hint);
    }
    mgr.enqueue_pcm_48k_stereo(id, &pcm_48k)
        .map(|j| Reply { status: 200, body: j })
        .map_err(|(s, m)| fail(s, m))
}

/// Pipelined real-time conversational turn (`POST /v1/avatars/sessions/{id}/chat`):
/// Streams tokens from OAIY's `/v1/chat/completions` gateway (supporting OAIY's native LLM OR
/// any dynamically loaded LLM inference plugin!) -> live SSE `chat_delta` -> sentence-by-sentence
/// real-time streaming `/v1/audio/speech` PCM -> live avatar lip-sync!
fn avatar_chat(
    mgr: &Arc<AvatarManager>,
    req: &Request,
    id: &str,
    body: &Json,
    caller: Option<&TcpStream>,
) -> Result<Reply, Reply> {
    let start_gen = mgr
        .speech_generation(id)
        .ok_or_else(|| fail(404, format!("no active avatar session {id}")))?;

    if let Some(p) = body
        .get("prompt")
        .and_then(Json::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        mgr.set_prompt(id, p.to_string()).map_err(|(s, m)| fail(s, m))?;
    }

    let messages: Vec<Json> = if let Some(arr) = body.get("messages").and_then(Json::as_array) {
        if arr.is_empty() {
            return Err(fail(400, "messages must not be empty"));
        }
        arr.to_vec()
    } else if let Some(text) = body
        .get("message")
        .or_else(|| body.get("text"))
        .or_else(|| body.get("input"))
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let mut msgs = Vec::new();
        if let Some(sys) = body
            .get("system")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            msgs.push(Json::obj([("role", Json::str("system")), ("content", Json::str(sys))]));
        }
        msgs.push(Json::obj([("role", Json::str("user")), ("content", Json::str(text))]));
        msgs
    } else {
        return Err(fail(400, "send messages (OpenAI chat array) or message/text"));
    };

    let (gw_addr, gw_key) = mgr.env.gateway.as_ref().ok_or_else(|| {
        fail(
            503,
            "avatar /chat requires OAIY_GATEWAY_URL (capability oaiy.gateway.call)",
        )
    })?;

    let requested = body
        .get("model")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    let max_tokens = body.get("max_tokens").and_then(Json::as_i64).unwrap_or(220).clamp(16, 2048);
    let temperature = body.get("temperature").and_then(Json::as_f64).unwrap_or(0.7).clamp(0.0, 2.0);
    let mut llm_fields = vec![
        ("messages".to_string(), Json::Arr(messages)),
        ("max_tokens".into(), Json::Int(max_tokens)),
        ("temperature".into(), Json::Num(temperature)),
        ("stream".into(), Json::Bool(true)),
    ];
    if let Some(ref m) = requested {
        llm_fields.push(("model".into(), Json::str(m)));
    }
    let llm_body = Json::Obj(llm_fields).to_json().into_bytes();

    let target_auth = if gw_key.is_empty() {
        String::new()
    } else {
        format!("Bearer {gw_key}")
    };
    let mut headers = vec![
        ("Content-Type", "application/json"),
        ("Accept", "text/event-stream"),
    ];
    if !target_auth.is_empty() {
        headers.push(("Authorization", target_auth.as_str()));
    }
    if req.header("x-oaiy-incognito") == Some("1") {
        headers.push(("X-OAIY-Incognito", "1"));
    }
    if let Some(session) = req.header("x-oaiy-session") {
        headers.push(("X-OAIY-Session", session));
    }

    let started = std::time::Instant::now();
    let still_wanted = || {
        caller.is_none_or(|c| !caller_gone(c)) && mgr.speech_generation(id) == Some(start_gen)
    };
    let response = match fetch_while(
        gw_addr,
        "POST",
        "/v1/chat/completions",
        &headers,
        &llm_body,
        UPSTREAM_READ,
        &still_wanted,
    ) {
        Ok(r) => r,
        Err(e) if e.kind() == io::ErrorKind::ConnectionAborted && !still_wanted() => {
            return Ok(Reply {
                status: 200,
                body: Json::obj([
                    ("ok", Json::Bool(true)),
                    ("id", Json::str(id)),
                    ("interrupted", Json::Bool(true)),
                    ("reply", Json::str("")),
                    ("chunks_queued", Json::Int(0)),
                ]),
            });
        }
        Err(e) => return Err(fail(502, format!("the language model did not answer: {e}"))),
    };
    if !(200..300).contains(&response.status) {
        let status = response.status;
        let err_bytes = response.body(256 * 1024).unwrap_or_default();
        let msg = Json::parse(&err_bytes)
            .ok()
            .and_then(|j| j.get("error").and_then(|e| e.get("message")).and_then(Json::as_str).map(str::to_owned))
            .unwrap_or_else(|| format!("LLM returned HTTP {status}"));
        return Err(fail(status, msg));
    }

    // Concurrent TTS feeder thread: streams each completed sentence immediately via `/v1/audio/speech`!
    let (sent_tx, sent_rx) = std::sync::mpsc::channel::<String>();
    let tts_mgr = Arc::clone(mgr);
    let tts_id = id.to_string();
    let tts_body = match body {
        Json::Obj(fields) => Json::Obj(fields.iter().filter(|(k, _)| k != "model").cloned().collect()),
        other => other.clone(),
    };
    let tts_handle = std::thread::Builder::new()
        .name(format!("avatar-chat-tts-{id}"))
        .spawn(move || -> Result<(usize, f64, i64, String), (u16, String)> {
            let mut total_chunks = 0usize;
            let mut total_dur = 0.0f64;
            let mut first_audio_ms = 0i64;
            let mut voice_mode = String::new();
            while let Ok(sentence) = sent_rx.recv() {
                if tts_mgr.speech_generation(&tts_id) != Some(start_gen) {
                    break;
                }
                let clean = sanitize_text_for_tts(&sentence);
                if clean.is_empty() {
                    continue;
                }
                if let Some(res) = tts_mgr.speak_streaming_tts(&tts_id, &tts_body, &clean) {
                    let j = res?;
                    total_chunks += int_or(&j, "chunks_queued", 0).max(0) as usize;
                    total_dur += j.get("duration_seconds").and_then(Json::as_f64).unwrap_or(0.0);
                    if first_audio_ms == 0 {
                        first_audio_ms = started.elapsed().as_millis() as i64;
                        voice_mode = str_or(&j, "voice_mode", "").to_string();
                    }
                    if bool_or(&j, "cancelled", false) {
                        break;
                    }
                }
            }
            Ok((total_chunks, total_dur, first_audio_ms, voice_mode))
        })
        .map_err(|e| fail(500, format!("could not start chat TTS thread: {e}")))?;

    let mut sse_buf = String::new();
    let mut full_reply = String::new();
    let mut clause_buf = String::new();
    let mut used_model = requested.unwrap_or_default();
    let mut sentences_sent = 0usize;
    let mut first_sentence_ms = 0i64;
    let mut interrupted = false;

    let stream_res = response.for_each_chunk(|chunk| {
        if !still_wanted() {
            interrupted = true;
            return Err(io::Error::new(io::ErrorKind::ConnectionAborted, "interrupted"));
        }
        sse_buf.push_str(&String::from_utf8_lossy(chunk));
        while let Some(nl) = sse_buf.find('\n') {
            let line = sse_buf[..nl].trim().to_string();
            sse_buf.drain(..=nl);
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data.is_empty() || data == "[DONE]" {
                continue;
            }
            let Ok(ev) = Json::parse(data.as_bytes()) else {
                continue;
            };
            if used_model.is_empty() {
                if let Some(m) = ev.get("model").and_then(Json::as_str) {
                    used_model = m.to_string();
                }
            }
            let delta = ev
                .get("choices")
                .and_then(Json::as_array)
                .and_then(|a| a.first())
                .and_then(|c| c.get("delta"))
                .and_then(|d| d.get("content"))
                .and_then(Json::as_str)
                .unwrap_or("");
            if delta.is_empty() {
                continue;
            }
            full_reply.push_str(delta);
            clause_buf.push_str(delta);
            mgr.broadcast_chat_delta(id, delta.to_string());

            while let Some(piece) = take_speakable_clause(&mut clause_buf, sentences_sent == 0) {
                if sentences_sent == 0 {
                    first_sentence_ms = started.elapsed().as_millis() as i64;
                }
                sentences_sent += 1;
                let _ = sent_tx.send(piece);
            }
        }
        Ok(())
    });

    if let Err(e) = stream_res {
        if !interrupted {
            drop(sent_tx);
            let _ = tts_handle.join();
            return Err(fail(502, format!("LLM stream interrupted: {e}")));
        }
    }
    if !interrupted && !clause_buf.trim().is_empty() {
        let tail = std::mem::take(&mut clause_buf);
        if sentences_sent == 0 {
            first_sentence_ms = started.elapsed().as_millis() as i64;
        }
        sentences_sent += 1;
        let _ = sent_tx.send(tail);
    }
    drop(sent_tx);

    let reply_trimmed = full_reply.trim().to_string();
    mgr.broadcast_chat_done(id, reply_trimmed.clone(), used_model.clone());

    let (chunks_queued, duration_secs, first_audio_ms, voice_mode) = match tts_handle.join() {
        Ok(Ok(stats)) => stats,
        Ok(Err((s, msg))) => {
            if interrupted {
                (0, 0.0, 0, String::new())
            } else {
                return Err(fail(s, msg));
            }
        }
        Err(_) => return Err(fail(500, "avatar chat TTS thread panicked")),
    };

    ok(Json::obj([
        ("ok", Json::Bool(true)),
        ("id", Json::str(id)),
        ("reply", Json::str(reply_trimmed)),
        ("model", Json::str(used_model)),
        ("sentences", Json::Int(sentences_sent as i64)),
        ("chunks_queued", Json::Int(chunks_queued as i64)),
        ("duration_seconds", Json::Num((duration_secs * 1000.0).round() / 1000.0)),
        ("voice_mode", Json::str(voice_mode)),
        ("first_sentence_ms", Json::Int(first_sentence_ms)),
        ("first_audio_ms", Json::Int(first_audio_ms)),
        ("total_ms", Json::Int(started.elapsed().as_millis() as i64)),
        ("interrupted", Json::Bool(interrupted)),
    ]))
}

fn take_speakable_clause(buf: &mut String, first_clause: bool) -> Option<String> {
    let bytes = buf.as_bytes();
    let len = bytes.len();
    let mut split_at: Option<usize> = None;

    for (i, ch) in buf.char_indices() {
        let next = i + ch.len_utf8();
        let trimmed_len = buf[..next].trim().len();
        if matches!(ch, '\n' | '。' | '！' | '？') && trimmed_len >= 6 {
            split_at = Some(next);
            break;
        }
        if matches!(ch, '.' | '!' | '?') && trimmed_len >= 12 {
            if next < len && matches!(bytes[next], b' ' | b'\n' | b'\r' | b'\t' | b'"' | b'\'' | b')') {
                let prefix = buf[..i].trim_end();
                let abbrev = prefix
                    .rsplit(|c: char| !c.is_ascii_alphabetic())
                    .next()
                    .is_some_and(|w| matches!(w.to_ascii_lowercase().as_str(), "mr" | "mrs" | "ms" | "dr" | "st" | "vs"));
                if !abbrev {
                    split_at = Some(next);
                    break;
                }
            }
        }
        if first_clause && matches!(ch, ',' | ';' | ':') && trimmed_len >= 38 {
            if next < len && matches!(bytes[next], b' ' | b'\n' | b'\r' | b'\t') {
                split_at = Some(next);
                break;
            }
        }
    }

    let at = split_at?;
    let piece = buf[..at].trim().to_string();
    buf.drain(..at);
    let lead = buf.len() - buf.trim_start().len();
    if lead > 0 {
        buf.drain(..lead);
    }
    (!piece.is_empty()).then_some(piece)
}

fn sanitize_text_for_tts(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '*' | '`' | '~' | '#' => {}
            '[' => {
                let mut label = String::new();
                let mut closed = false;
                for nc in chars.by_ref() {
                    if nc == ']' {
                        closed = true;
                        break;
                    }
                    label.push(nc);
                }
                out.push_str(&label);
                if closed && chars.peek() == Some(&'(') {
                    chars.next();
                    for nc in chars.by_ref() {
                        if nc == ')' {
                            break;
                        }
                    }
                }
            }
            _ => out.push(c),
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn serve_plugin_ui_file(mgr: &Arc<AvatarManager>, w: &mut TcpStream, asset: &str) -> io::Result<bool> {
    const ALLOWED: &[(&str, &str)] = &[
        ("index.html", "text/html; charset=utf-8"),
        ("style.css", "text/css; charset=utf-8"),
        ("app.js", "text/javascript; charset=utf-8"),
        ("pack-player.js", "text/javascript; charset=utf-8"),
        ("speech-motion.js", "text/javascript; charset=utf-8"),
        ("speech-blink.js", "text/javascript; charset=utf-8"),
        ("avatar-micro-player.js", "text/javascript; charset=utf-8"),
        ("audio-player.js", "text/javascript; charset=utf-8"),
        ("tts-engine.js", "text/javascript; charset=utf-8"),
        ("transport.js", "text/javascript; charset=utf-8"),
        ("pack-actions.js", "text/javascript; charset=utf-8"),
        ("icon.svg", "image/svg+xml"),
        ("manifest.json", "application/json; charset=utf-8"),
        ("permission.json", "application/json; charset=utf-8"),
        ("embed/oaiy-avatar-embed.js", "text/javascript; charset=utf-8"),
        ("embed/index.html", "text/html; charset=utf-8"),
        ("tts/LICENSE", "text/plain; charset=utf-8"),
        ("tts/tts.js", "text/javascript; charset=utf-8"),
        ("tts/tts.wasm", "application/wasm"),
        ("tts/overlays/neural.ttsn", "application/octet-stream"),
        ("tts/overlays/male.ttso", "application/octet-stream"),
        ("tts/overlays/female.ttso", "application/octet-stream"),
    ];
    let ui_dir = mgr.env.plugin_dir.join("ui");
    if asset == "avatar-studio.softn" {
        let mut entries: Vec<(&str, Vec<u8>)> = Vec::new();
        for &(name, _) in ALLOWED {
            let Ok(bytes) = std::fs::read(ui_dir.join(name)) else {
                return send(w, Err(fail(404, format!("missing Avatar Studio asset {name}"))));
            };
            entries.push((name, bytes));
        }
        let zip_bytes = build_stored_zip(&entries);
        respond_with(
            w,
            200,
            "application/zip",
            &[
                ("Content-Disposition", "attachment; filename=\"avatar-studio.softn\""),
                ("Cache-Control", "no-cache"),
            ],
            &zip_bytes,
            true,
        )?;
        return Ok(true);
    }
    let Some(&(_, mime)) = ALLOWED.iter().find(|&&(name, _)| name == asset) else {
        return send(w, Err(fail(404, format!("unknown avatar UI asset {asset:?}"))));
    };
    let path = ui_dir.join(asset);
    let Ok(bytes) = std::fs::read(&path) else {
        return send(w, Err(fail(404, format!("avatar UI asset {asset:?} not found in plugin bundle"))));
    };
    let cache = if asset.ends_with(".wasm") || asset.ends_with(".ttsn") || asset.ends_with(".ttso") {
        "public, max-age=3600"
    } else {
        "no-cache"
    };
    respond_with(w, 200, mime, &[("Cache-Control", cache)], &bytes, true)?;
    Ok(true)
}

fn zip_crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if (c & 1) != 0 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
        }
    }
    !c
}

pub(crate) fn build_stored_zip_owned(entries: &[(String, Vec<u8>)]) -> Vec<u8> {
    let refs: Vec<(&str, &[u8])> = entries.iter().map(|(k, v)| (k.as_str(), v.as_slice())).collect();
    build_stored_zip_slices(&refs)
}

fn build_stored_zip(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let refs: Vec<(&str, &[u8])> = entries.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    build_stored_zip_slices(&refs)
}

fn build_stored_zip_slices(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for (name, data) in entries {
        let off = out.len() as u32;
        let nb = name.as_bytes();
        let c = zip_crc32(data);
        let len = data.len() as u32;
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0x0800u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0x2821u16.to_le_bytes());
        out.extend_from_slice(&c.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(data);

        cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0x0800u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0x2821u16.to_le_bytes());
        cd.extend_from_slice(&c.to_le_bytes());
        cd.extend_from_slice(&len.to_le_bytes());
        cd.extend_from_slice(&len.to_le_bytes());
        cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&off.to_le_bytes());
        cd.extend_from_slice(nb);
    }
    let cd_off = out.len() as u32;
    let cd_sz = cd.len() as u32;
    out.extend_from_slice(&cd);
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_sz.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}
