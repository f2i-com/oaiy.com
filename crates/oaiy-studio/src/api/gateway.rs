//! The public API: a route table from the configuration, each route a path, a
//! method, a target (what serves it) and a spec (the dialect it speaks).
//!
//! * `chat`, `completions`, `models`: proxied to oaiy-llm-server (OpenAI chat,
//!   streamed as it arrives -- event streams are never buffered).
//! * `images` + `openai`: OpenAI Images, synchronous: `{created, data:[{b64_json}|{url}]}`.
//! * `edits` + `openai`: OpenAI image edits, as `multipart/form-data` (what the
//!   SDKs send) or JSON with `images: [{image_url}]`; same reply as `images`.
//! * `videos` + `openai`: OpenAI Videos, asynchronous: `POST P` creates,
//!   `GET P` lists, `GET P/{id}` polls, `GET P/{id}/content` downloads,
//!   `DELETE P/{id}` forgets.
//! * `images`/`videos` + `OAIY`: oaiy-llm-server's job API (`202 {id, status_url}`,
//!   `GET P/status`, `POST P/cancel`), for clients such as coder-cli.
//! * `files`: generated media under the output root.

use crate::media::{self, Job, Kind};
use crate::util::{base64_encode, bool_or, error_json, int_or, now, str_or};
use crate::Studio;
use oaiy_engine::http::{fetch, fetch_while, respond, respond_head, respond_with, Request, Stream};
use oaiy_engine::json::Json;
use std::io;
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

/// How long a chat request waits for a media job holding the LLM's GPU.
const CHAT_WAIT: Duration = Duration::from_secs(15 * 60);
/// The header a caller says with, in seconds, that its chat is to wait for no longer than that.
const WAIT_HEADER: &str = "x-oaiy-wait";
/// How long a request waits for the LLM to load.
const LOAD_WAIT: Duration = Duration::from_secs(10 * 60);
/// Longest silence from the LLM (oaiy-llm-server sends keepalives every 10 s while streaming).
const UPSTREAM_READ: Duration = Duration::from_secs(30 * 60);
/// A synchronous image request waits this long for its job.
const IMAGE_WAIT: Duration = Duration::from_secs(60 * 60);
/// A speech request (or designing a voice) waits this long.
const SPEECH_WAIT: Duration = Duration::from_secs(30 * 60);
/// A song asked for through the speech endpoint waits this long.
const MUSIC_WAIT: Duration = Duration::from_secs(90 * 60);

pub struct Reply {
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
    Reply { status, body: error_json(message.as_ref(), kind, code) }
}

/// 503 for as long as something else has the GPU or a model is on its way: whoever asks later is served. (Every other 503
/// says what is wrong, and asking again changes nothing of it.)
fn busy(message: impl AsRef<str>) -> Reply {
    Reply { status: 503, body: error_json(message.as_ref(), "server_error", "busy") }
}

/// How long the chat in `req` waits for a media job that has its GPU: [`CHAT_WAIT`], or less where its caller says so, which
/// has another model to go to, or counts the time. What it says never makes the wait longer.
fn chat_wait(req: &Request) -> Duration {
    let said = req.header(WAIT_HEADER).and_then(|s| s.trim().parse().ok()).map(Duration::from_secs);
    said.map_or(CHAT_WAIT, |said| said.min(CHAT_WAIT))
}

pub fn json_reply(w: &mut TcpStream, status: u16, v: &Json) -> io::Result<bool> {
    respond(w, status, "application/json", v.to_json().as_bytes(), true)?;
    Ok(true)
}

fn send(w: &mut TcpStream, r: Result<Reply, Reply>) -> io::Result<bool> {
    let r = r.unwrap_or_else(|e| e);
    json_reply(w, r.status, &r.body)
}

fn parse_body(req: &Request) -> Result<Json, Reply> {
    if req.header("content-type").is_some_and(|c| c.to_ascii_lowercase().starts_with("multipart/")) {
        return Err(fail(400, "multipart bodies are not supported; send JSON (images and references as data: URLs)"));
    }
    let v = Json::parse(&req.body).map_err(|e| fail(400, format!("request body: {e}")))?;
    if v.as_object().is_none() {
        return Err(fail(400, "request body must be a JSON object"));
    }
    Ok(v)
}

/// A matched route: its target, spec, and the rest of the path after it.
pub struct Matched {
    pub target: String,
    pub spec: String,
    pub rest: String,
}

/// Find the route for `method path`. Images, videos and files own the paths
/// below theirs (`/v1/videos/{id}/content`, `/files/...`, `.../status`).
pub fn route(routes: &[Json], method: &str, path: &str) -> Option<Matched> {
    let path = path.trim_end_matches('/');
    let path = if path.is_empty() { "/" } else { path };
    for r in routes.iter().filter(|r| bool_or(r, "enabled", true)) {
        let base = str_or(r, "path", "").trim_end_matches('/');
        let target = str_or(r, "target", "");
        let prefix_owner = matches!(target, "images" | "videos" | "files" | "voices" | "music" | "sound" | "model3d" | "omni");
        let rest = if path == base {
            ""
        } else if prefix_owner && path.starts_with(base) && path[base.len()..].starts_with('/') {
            &path[base.len()..]
        } else {
            continue;
        };
        // The configured method is the primary route's; sub-routes set their own.
        if rest.is_empty() && !matches!(target, "videos" | "files" | "voices" | "music" | "sound" | "model3d") && !str_or(r, "method", "POST").eq_ignore_ascii_case(method) {
            continue;
        }
        return Some(Matched { target: target.into(), spec: str_or(r, "spec", "openai").into(), rest: rest.into() });
    }
    None
}

/// Serve one gateway request. `trusted`: from the local UI port (no key needed,
/// local file references allowed).
pub fn handle(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream, m: Matched, trusted: bool) -> io::Result<bool> {
    let method = req.method.as_str();
    // (a new media job joins the queue only where it has room: past it, try again)
    // (a voice designed is a speech job too: `POST` on the voices' own route)
    let media = matches!(m.target.as_str(), "images" | "edits" | "videos" | "speech" | "voices" | "music" | "sound" | "model3d" | "background" | "upscale");
    if media && method == "POST" && m.rest.trim_matches('/').is_empty() && studio.media.queued() >= media::MAX_QUEUED {
        return send(w, Err(busy(format!("the media queue is full ({} jobs waiting); try again soon", media::MAX_QUEUED))));
    }
    match (m.target.as_str(), m.spec.as_str()) {
        ("chat", _) => proxy(studio, req, w, "/v1/chat/completions"),
        ("completions", _) => proxy(studio, req, w, "/v1/completions"),
        // (a conversation's stream is a chat that goes on as long as it does: the GPU is its model's meanwhile)
        ("omni", _) if m.rest.is_empty() => proxy(studio, req, w, LIVE),
        ("omni", _) => live(studio, req, w, &m.rest),
        ("models", _) => models(studio, req, w),
        ("health", _) => json_reply(w, 200, &health(studio)),
        ("discovery", _) => json_reply(w, 200, &crate::api::discovery::document(studio, &public_base(studio, req), true)),
        ("files", _) if method == "POST" && m.rest.trim_matches('/').is_empty() => send(w, upload(studio, req)),
        ("files", _) => files(studio, req, w, m.rest.trim_start_matches('/')),
        ("images", "openai") if m.rest.is_empty() => {
            let made = parse_body(req).and_then(|b| {
                let scratch = scratch_for(studio, req, Some(&b));
                images_openai(studio, req, b, trusted, scratch, Some(w))
            });
            send(w, made)
        }
        ("edits", _) if m.rest.is_empty() => {
            let made = edit_body(req).and_then(|(mut b, uploads)| {
                // Everything is parsed and checked before anything is written, so
                // uploads land in the right folder (an `incognito` form field
                // counts) and a rejected request leaves no files behind.
                check_image_body(&b)?;
                let scratch = scratch_for(studio, req, Some(&b));
                if !uploads.is_empty() {
                    let saved = save_uploads(studio, scratch.as_deref(), uploads).inspect_err(|_| {
                        if let Some(s) = &scratch {
                            let _ = std::fs::remove_dir_all(s);
                        }
                    })?;
                    crate::util::set(&mut b, "images", Json::Arr(saved));
                }
                images_openai(studio, req, b, trusted, scratch, Some(w))
            });
            send(w, made)
        }
        ("images", "oaiy") | ("videos", "oaiy") => {
            let kind = if m.target == "images" { Kind::Image } else { Kind::Video };
            send(w, oaiy_jobs(studio, req, kind, &m.rest, trusted))
        }
        ("videos", "openai") => videos_openai(studio, req, w, method, &m.rest, trusted),
        ("speech", _) if m.rest.is_empty() => speech_openai(studio, req, w),
        ("voices", _) => voices(studio, req, w, &m.rest),
        ("music", _) => music_openai(studio, req, w, method, &m.rest),
        ("sound", _) => sound_openai(studio, req, w, method, &m.rest),
        ("model3d", _) => model3d_openai(studio, req, w, method, &m.rest, trusted),
        ("background", _) if m.rest.is_empty() => {
            let made = parse_body(req).and_then(|b| picture_openai(studio, req, b, trusted, crate::media::picture::Op::RemoveBackground, Some(w)));
            send(w, made)
        }
        ("upscale", _) if m.rest.is_empty() => {
            let made = parse_body(req).and_then(|b| picture_openai(studio, req, b, trusted, crate::media::picture::Op::Upscale, Some(w)));
            send(w, made)
        }
        _ => send(w, Err(fail(404, format!("no route {} {}", method, req.route())))),
    }
}

pub fn health(studio: &Studio) -> Json {
    Json::obj([
        ("status", Json::str("ok")),
        ("llm", studio.llm.status().get("state").cloned().unwrap_or(Json::Null)),
        ("media_busy", Json::Bool(studio.media.busy())),
    ])
}

/// Pass a reply on as it arrives: an event stream (or a body of no stated length) chunk by chunk, anything else whole.
fn relay(w: &mut TcpStream, response: oaiy_engine::http::Response) -> io::Result<bool> {
    relay_to_its_end(w, response, None)
}

/// [`relay`], for a server whose streams say no length and end by closing the connection (tinygrad's): `mark` is what
/// a stream that ran to its end closes with, and `gone` says whether the server that sent it is there no more. A
/// stream with no mark from a server that has gone (stopped, crashed, its card unplugged) was cut short, and is not
/// finished for the client: its connection is closed on a broken stream, not on a reply that looks whole. One with
/// no mark from a server still serving is finished as it came (a tinygrad whose streams carry none).
fn relay_to_its_end(w: &mut TcpStream, response: oaiy_engine::http::Response, ended: Option<(&[u8], &dyn Fn() -> bool)>) -> io::Result<bool> {
    let mark = ended.map(|(mark, _)| mark);
    let status = response.status;
    let rtype = response.header("content-type").unwrap_or("application/json").to_string();
    let streamed = rtype.contains("event-stream") || response.header("transfer-encoding").is_some_and(|t| t.contains("chunked"));
    if streamed {
        let mut out = Stream::start_status(w, status, &rtype)?;
        // A client that leaves makes `send` fail, which drops the upstream
        // connection, which oaiy-llm-server takes as a cancel.
        // (the last bytes passed on, enough to hold the mark and the blank lines after it)
        let mut tail: Vec<u8> = Vec::new();
        let r = response.for_each_chunk(|chunk| {
            if let Some(mark) = mark {
                tail.extend_from_slice(chunk);
                let keep = mark.len() + 16;
                if tail.len() > keep {
                    tail.drain(..tail.len() - keep);
                }
            }
            out.send(chunk)
        });
        if r.is_ok() {
            if let Some((mark, gone)) = ended.filter(|(m, _)| !tail.windows(m.len()).any(|part| part == *m)) {
                // (a process that is being ended closes its connections a moment before it is seen to have gone)
                let _ = mark;
                if (0..6).any(|turn| {
                    if turn > 0 {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                    gone()
                }) {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the reply's stream ended before its end, and its server has gone"));
                }
            }
            out.finish()?;
        }
        // The stream said keep-alive and ended cleanly: the client may send its
        // next request on this connection, so keep reading it rather than close
        // it under a request already on its way.
        r.map(|_| true)
    } else {
        let body = response.body(64 << 20)?;
        respond(w, status, &rtype, &body, true).map(|_| true)
    }
}

/// A chat request for a model set to run on the eGPU (macOS, `crate::llm::egpu`): answered by the server there (`Some`),
/// or left to this computer's engine (`None`) because the request has a picture and the server is tinygrad's, which
/// does not read one, or because that server cannot be started or has gone: the card unplugged, tinygrad not installed.
/// A server that is only still loading is waited for, and past the wait the client is told to try again.
fn egpu_chat(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream, cfg: &Json, name: &str) -> Option<io::Result<bool>> {
    use crate::llm::egpu::{self, Unready};
    let llm = cfg.get("llm")?;
    let asked = Json::parse(&req.body).ok()?;
    // (tinygrad's server reads text alone. OAIY's own engine on the card reads a picture as it does anywhere, where
    // its model has a vision projector, and says at once where it has none: sent to this computer's engine instead,
    // the request had that engine load the card's model here, 16 GB of the 27B beside its copy on the card, to be
    // told the same)
    if !egpu::webgpu(llm) && egpu::has_picture(&asked) {
        return None;
    }
    let body = egpu::request_body(llm, name, &req.body)?;
    let here = |why: &str| {
        if studio.egpu.news(why) {
            let answers = egpu::fallback(llm, name);
            studio.log.push(format!("the eGPU does not answer ({}): {answers} answers on this computer", why.lines().next().unwrap_or("")));
        }
    };
    // (a media job that has the card is waited for as one on this computer's GPU is; the model's loading, as ever)
    let wait = if studio.egpu.is_lent() { chat_wait(req).min(LOAD_WAIT) } else { LOAD_WAIT };
    let (endpoint, lease) = match studio.egpu.ensure(cfg, &studio.root, name, wait) {
        Ok(ready) => ready,
        Err(Unready::Gone(why)) => {
            here(&why);
            return None;
        }
        Err(Unready::Loading(why)) => return Some(send(w, Err(busy(why)))),
    };
    let auth = format!("Bearer {}", endpoint.key);
    let thinking = if egpu::thinks(llm, &asked) { "1" } else { "0" };
    let mut headers = vec![("Authorization", auth.as_str()), ("Content-Type", "application/json"), ("X-OAIY-Thinking", thinking)];
    // (incognito as this computer's engine is told it, `proxy`: OAIY's own engine on the card reads both, and keeps an
    // incognito session's state in memory alone; tinygrad's server reads neither)
    if incognito_mode(studio) || incognito_header(req) {
        headers.push(("X-OAIY-Incognito", "1"));
    }
    if let Some(session) = req.header("x-oaiy-session") {
        headers.push(("X-OAIY-Session", session));
    }
    // (the caller watched until the answer begins, as `proxy` watches it)
    let caller: &TcpStream = w;
    let wanted = || !caller_gone(caller);
    let response = match fetch_while(&endpoint.addr, "POST", "/v1/chat/completions", &headers, &body, UPSTREAM_READ, &wanted) {
        Ok(r) => r,
        Err(e) if e.kind() == io::ErrorKind::ConnectionAborted && !wanted() => {
            // (withdrawn, not unanswered: nothing is asked of this computer's engine in its place)
            drop(lease);
            studio.log.push("a chat for the eGPU was withdrawn from tinygrad's server: its caller hung up before the answer");
            return Some(Ok(false));
        }
        Err(e) => {
            // Nothing has been sent to the client yet. A server whose process has gone is the case this computer's
            // engine is there for. One that is still there keeps its model (it gives no reply to a request it
            // cannot render, and one such request must not cost a model that took minutes to load), and what
            // becomes of this request depends on what would answer it here: a model named to stand in does; the
            // same model does not, for that would load it a second time beside the card's copy, for one request.
            drop(lease);
            let late = matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock);
            return match studio.egpu.unanswered(&e.to_string()) {
                Some(gone) => {
                    here(&gone);
                    None
                }
                None if late => Some(send(w, Err(fail(504, format!("tinygrad's server did not answer within {} minutes; it is still running", UPSTREAM_READ.as_secs() / 60))))),
                None if egpu::fallback(llm, name) != name => {
                    here(&format!("tinygrad's server gave this request no reply ({e}) and is still running"));
                    None
                }
                None => Some(send(w, Err(fail(502, format!("tinygrad's server gave this request no reply ({e}): it closes the connection on a request it cannot put into the model's chat format. It is still running, and no other model is named to answer in its place"))))),
            };
        }
    };
    let gone = || !studio.egpu.serves(&endpoint);
    let result = relay_to_its_end(w, response, Some((b"[DONE]", &gone)));
    drop(lease);
    Some(result)
}

/// Why this computer's engine did not answer a request, said for the eGPU's model where it was one (`card_away`):
/// the card did not answer it, and no model is named to stand in for it, which is what would answer it here.
fn egpu_model_here(card_away: Option<&str>, why: String) -> String {
    match card_away {
        Some(name) => format!("{name} runs on the eGPU, which does not answer this request (the card gone, or kept by a pinned picture model, or a request its server does not take), and no model is named to answer in its place (Engines, eGPU: \"When the card is not there, answer with\"). {why}"),
        None => why,
    }
}

/// A request's body with another `model` (the one that answers on this computer for a model the eGPU does not).
fn with_model(body: &[u8], model: &str) -> Option<Vec<u8>> {
    let mut v = Json::parse(body).ok().filter(|v| v.as_object().is_some())?;
    crate::util::set(&mut v, "model", Json::str(model));
    Some(v.to_json().into_bytes())
}

/// Translate only the controls where OAIY and Fermion differ. In particular, the
/// Agent's "low" is 25 on OAIY's percentage scale. Fermion expects 0.25.
fn neutrino_request(body: &[u8], llm: &Json) -> Option<Vec<u8>> {
    use crate::util::set;
    let mut v = Json::parse(body).ok().filter(|v| v.as_object().is_some())?;
    set(&mut v, "model", Json::str(crate::models::neutrino::ID));
    let thinking = v.get("thinking");
    let budget = thinking.and_then(|t| t.get("budget_tokens")).and_then(Json::as_i64);
    let effort = v.get("reasoning_effort").or_else(|| v.get("reasoning")?.get("effort"));
    let mapped = match effort {
        _ if thinking.is_some_and(|t| t.as_bool() == Some(false) || str_or(t, "type", "") == "disabled") => Some(Json::str("none")),
        Some(Json::Str(s)) if s == "max" => Some(Json::str("xhigh")),
        Some(n) => n.as_f64().filter(|f| (1.0..=100.0).contains(f)).map(|f| Json::Num((f / 100.0).min(0.99))),
        None if thinking.is_none() && !bool_or(llm, "thinking", false) => Some(Json::str("none")),
        None => None,
    };
    if let Some(e) = mapped {
        set(&mut v, "reasoning_effort", e);
    }
    if v.get("thinking_budget").is_none() {
        if let Some(n) = budget {
            set(&mut v, "thinking_budget", Json::Int(n));
        }
    }
    if v.get("max_tokens").is_none() && v.get("max_completion_tokens").is_none() {
        set(&mut v, "max_tokens", Json::Int(int_or(llm, "max_tokens", 8192)));
    }
    for field in ["temperature", "top_p"] {
        if let Some(value) = llm.get(field).filter(|_| v.get(field).is_none()) {
            set(&mut v, field, value.clone());
        }
    }
    Some(v.to_json().into_bytes())
}

/// Stream a request directly to a schemaVersion 5 plugin's private loopback HTTP server.
/// Preserves SSE, MJPEG (`multipart/x-mixed-replace`), fMP4, WebM, chunked PCM, and JSON with zero buffering.
pub fn proxy_plugin_route(
    studio: &Arc<Studio>,
    req: &Request,
    w: &mut TcpStream,
    m: crate::plugins::MatchedPluginRoute,
    trusted: bool,
) -> io::Result<bool> {
    // The gateway consumes browser query authentication. Pass through the
    // rest of the query byte-for-byte, including repeated or encoded fields.
    let mut path = req.path.clone();
    if let Some((route, query)) = req.path.split_once('?').filter(|_| m.route.query_key_auth || trusted) {
        let params: Vec<_> = query.split('&').filter(|part| {
            let name = part.split_once('=').map_or(*part, |(k, _)| k);
            oaiy_engine::http::percent_decode(name) != "key"
        }).collect();
        path = route.to_owned();
        if !params.is_empty() {
            path.push('?');
            path.push_str(&params.join("&"));
        }
    }
    proxy_plugin_http(
        studio,
        req,
        w,
        &m.plugin_id,
        &m.addr,
        &m.http_token,
        &path,
        &req.body,
        trusted,
    )
}

fn proxy_plugin_http(
    studio: &Arc<Studio>,
    req: &Request,
    w: &mut TcpStream,
    plugin_id: &str,
    addr: &str,
    http_token: &str,
    upstream_path: &str,
    body: &[u8],
    trusted: bool,
) -> io::Result<bool> {
    let auth = format!("Bearer {http_token}");
    let ctype = req.header("content-type").unwrap_or("application/json").to_string();
    let pub_base = public_base(studio, req);
    let mut headers: Vec<(&str, &str)> = vec![
        ("Authorization", auth.as_str()),
        ("X-OAIY-Public-Base", pub_base.as_str()),
    ];
    if !body.is_empty() || req.header("content-type").is_some() {
        headers.push(("Content-Type", ctype.as_str()));
    }
    if let Some(a) = req.header("accept") {
        headers.push(("Accept", a));
    }
    if let Some(r) = req.header("range") {
        headers.push(("Range", r));
    }
    // (the rest of a file is asked for only if it is still the one it was: `ETag` and `Last-Modified` reach the caller)
    if let Some(r) = req.header("if-range") {
        headers.push(("If-Range", r));
    }
    if trusted {
        headers.push(("X-OAIY-Trusted", "1"));
    }
    if incognito_mode(studio) || incognito_header(req) {
        headers.push(("X-OAIY-Incognito", "1"));
    }
    if let Some(session) = req.header("x-oaiy-session") {
        headers.push(("X-OAIY-Session", session));
    }
    // At work until it is answered, so its model is not unloaded in the middle of it. A `GET` is not counted: a page that
    // watches the plugin holds one open for as long as it is shown, and the GPU's memory would never be given back.
    let _working = (!matches!(req.method.as_str(), "GET" | "HEAD")).then(|| studio.plugins.work(plugin_id));
    let caller: &TcpStream = w;
    let wanted = || !caller_gone(caller);
    let response = match fetch_while(addr, &req.method, upstream_path, &headers, body, UPSTREAM_READ, &wanted) {
        Ok(r) => r,
        Err(e) if e.kind() == io::ErrorKind::ConnectionAborted && !wanted() => {
            return Ok(false);
        }
        Err(e) => {
            return send(w, Err(fail(502, format!("plugin {plugin_id} did not answer: {e}"))));
        }
    };
    relay_plugin_response(w, response, req.method == "HEAD")
}

/// What a plugin says of its answer, beside its type and its length, passed on: which part of a file it is, and whether it
/// is still the same file (a page's `<video>` seeks by them), the samples a second of raw sound, and the file's name.
const PLUGIN_KEPT: [&str; 8] =
    ["Content-Range", "Accept-Ranges", "ETag", "Last-Modified", "X-Sample-Rate", "Cache-Control", "Content-Disposition", "Location"];

/// Pass a plugin's answer on as it is read. `head_only`: it was asked for its head, and sends no body.
fn relay_plugin_response(w: &mut TcpStream, response: oaiy_engine::http::Response, head_only: bool) -> io::Result<bool> {
    use std::io::Write as _;
    let status = response.status;
    let rtype = response.header("content-type").unwrap_or("application/json").to_string();
    let mut extra: Vec<(&str, String)> = PLUGIN_KEPT
        .iter()
        .filter_map(|name| response.header(name).filter(|v| !v.bytes().any(|b| matches!(b, b'\r' | b'\n' | 0))).map(|v| (*name, v.to_string())))
        .collect();
    let chunked = response.header("transfer-encoding").is_some_and(|t| t.to_ascii_lowercase().contains("chunked"));
    let length = response.header("content-length").and_then(|n| n.trim().parse::<u64>().ok()).filter(|_| !chunked);
    // (these have no body whatever their head says: one is not waited for)
    let no_content = matches!(status, 204 | 304);
    let empty = head_only || no_content;
    if let Some(len) = length.or(no_content.then_some(0)).filter(|_| empty || !rtype.to_ascii_lowercase().contains("event-stream")) {
        let extra: Vec<(&str, &str)> = extra.iter().map(|(k, v)| (*k, v.as_str())).collect();
        respond_head(w, status, &rtype, &extra, len, true)?;
        if !empty {
            response.for_each_chunk(|chunk| w.write_all(chunk))?;
        }
        w.flush()?;
        return Ok(true);
    }
    // (a stream says it is not to be kept, whatever the plugin says of it)
    extra.retain(|(name, _)| *name != "Cache-Control");
    let extra: Vec<(&str, &str)> = extra.iter().map(|(k, v)| (*k, v.as_str())).collect();
    super::peers::start_chunked_head(w, status, &rtype, &extra)?;
    if empty {
        return Ok(true);
    }
    response.for_each_chunk(|chunk| {
        if chunk.is_empty() {
            return Ok(());
        }
        write!(w, "{:x}\r\n", chunk.len())?;
        w.write_all(chunk)?;
        w.write_all(b"\r\n")?;
        w.flush()
    })?;
    w.write_all(b"0\r\n\r\n")?;
    w.flush()?;
    Ok(true)
}

/// Forward an OpenAI chat/completions call to a running `inference` plugin serving that model.
fn plugin_llm_proxy(
    studio: &Arc<Studio>,
    req: &Request,
    w: &mut TcpStream,
    cfg: &Json,
    upstream: &str,
    target: crate::plugins::InferenceTarget,
) -> io::Result<bool> {
    let endpoint_path = if upstream == "/v1/completions" {
        target.inference.endpoints.completions.clone()
    } else {
        target.inference.endpoints.chat.clone()
    };
    let mut body = std::borrow::Cow::Borrowed(&req.body[..]);
    if let Some(rewritten) = with_model(&req.body, &target.model_id) {
        body = std::borrow::Cow::Owned(rewritten);
    }
    let needs_gpu = target.inference.gpu.needs_lease && target.inference.gpu.device_policy != "coexist";
    // (at work from before the language model is stopped for it: it comes back once the plugin is not)
    let _working = needs_gpu.then(|| studio.plugins.work(&target.plugin_id));
    let _lease = if needs_gpu {
        let lease = match studio.media.chat_lease(true, chat_wait(req)) {
            Ok(l) => l,
            Err(e) => return send(w, Err(busy(e))),
        };
        studio.media.let_go_local();
        if target.inference.gpu.device_policy == "pause_llm"
            && studio.llm.is_running()
            && !crate::media::pinned(cfg)
        {
            studio.llm.pause_for_plugin(&target.plugin_id);
        }
        Some(lease)
    } else {
        None
    };
    proxy_plugin_http(
        studio,
        req,
        w,
        &target.plugin_id,
        &target.addr,
        &target.http_token,
        &endpoint_path,
        &body,
        false,
    )
}

/// Forward to oaiy-llm-server, starting it if needed, and stream the reply back.
fn proxy(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream, upstream: &str) -> io::Result<bool> {
    let cfg = studio.config();
    let parsed = Json::parse(&req.body).ok();
    let requested = parsed.as_ref().and_then(|b| b.get("model")).and_then(Json::as_str)
        .map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned);
    let mut model = media::resolve_model(&cfg, requested.as_deref());
    // Keep configured model names stable. The qualified form is unambiguous
    // and must never silently pass the prompt to a different provider.
    if let Some(name) = requested.as_deref() {
        if name.starts_with("plugin:") || model.as_deref() != Some(name) {
            if let Some(target) = studio.plugins.find_inference_plugin("llm", name) {
                return plugin_llm_proxy(studio, req, w, &cfg, upstream, target);
            }
            if name.starts_with("plugin:") {
                return send(w, Err(fail(404, format!("unknown or unavailable plugin model {name}"))));
            }
        }
    } else if model.is_none() {
        if let Some(target) = studio.plugins.find_default_inference_plugin("llm") {
            return plugin_llm_proxy(studio, req, w, &cfg, upstream, target);
        }
    }
    if !cfg.get("llm").is_some_and(|l| bool_or(l, "enabled", true)) {
        return send(w, Err(fail(503, "the language model is disabled")));
    }
    // The end of an incognito session: a model that is not running holds nothing of it (never started for this);
    // when running, forward directly without releasing warm media workers or overwriting `studio.llm.resident`.
    if let Some(session) = parsed.and_then(|b| b.get("oaiy_forget_session").and_then(Json::as_str).map(str::to_owned)) {
        let Some(endpoint) = studio.llm.endpoint() else {
            return json_reply(w, 200, &Json::obj([("object", Json::str("oaiy.session.forgotten")), ("session", Json::str(session))]));
        };
        // Fermion clears private context at the end of each request. It has no session endpoint.
        let Some((_held, false)) = studio.llm.hold_endpoint(&endpoint) else {
            return json_reply(w, 200, &Json::obj([("object", Json::str("oaiy.session.forgotten")), ("session", Json::str(session))]));
        };
        let auth = format!("Bearer {}", endpoint.key);
        let ctype = req.header("content-type").unwrap_or("application/json").to_string();
        let headers = [("Authorization", auth.as_str()), ("Content-Type", ctype.as_str())];
        return match fetch(&endpoint.addr, &req.method, upstream, &headers, &req.body, Duration::from_secs(130)) {
            Ok(resp) => relay(w, resp),
            Err(e) => send(w, Err(fail(502, format!("the language model did not answer: {e}")))),
        };
    }
    // A model on the media GPU waits for a media job there (and a server that is
    // not running loads its default model first); one on other GPUs goes ahead.
    // (the request names this model itself, not the default it was given for no name or a name not configured)
    let named = requested.is_some() && requested == model;
    // A model set to run on the eGPU (a Mac's, through tinygrad's server): its chats are answered there while that
    // server answers. Otherwise, and for what that server does not do, this computer's engine answers, with the
    // model named to stand in for it where one is.
    let mut body = std::borrow::Cow::Borrowed(&req.body[..]);
    let llm = cfg.get("llm").cloned().unwrap_or(Json::Null);
    // (the eGPU's model, asked for here with no other to stand in for it: what an error here says first)
    let mut card_away = None;
    if let Some(name) = model.clone().filter(|m| crate::llm::egpu::assigned(&llm, m)) {
        if upstream == "/v1/chat/completions" {
            if let Some(answered) = egpu_chat(studio, req, w, &cfg, &name) {
                return answered;
            }
        }
        let stands_in = crate::llm::egpu::fallback(&llm, &name);
        if stands_in != name {
            if let Some(rewritten) = with_model(&req.body, &stands_in) {
                body = std::borrow::Cow::Owned(rewritten);
                model = Some(stands_in);
            }
        } else {
            card_away = Some(name);
        }
    }
    let resident = studio.llm.resident();
    let switching_off_media_gpu = model.as_deref().is_some_and(|m| resident.as_deref() != Some(m))
        && resident.as_deref().is_some_and(|r| media::needs_media_gpu(&cfg, Some(r)));
    let exclusive = media::needs_media_gpu(&cfg, model.as_deref())
        || switching_off_media_gpu
        || (!studio.llm.is_running() && media::needs_media_gpu(&cfg, None));
    let lease = match studio.media.chat_lease(exclusive, chat_wait(req)) {
        Ok(l) => l,
        Err(e) => return send(w, Err(busy(e))),
    };
    if let Some(name) = model.as_deref() {
        if let Err(e) = studio.llm.prepare_runtime(&llm, name) {
            return send(w, Err(fail(503, e)));
        }
    }
    if exclusive {
        // Free any warm local image worker before an LLM runs on the media GPU,
        studio.media.let_go_local();
        // and idle unloadable plugins before one is started or hot-switched onto it. A model that is loaded already needs
        // no more memory: a plugin used in turn with it had its model unloaded, and loaded again, at every message.
        let held = studio.llm.resident();
        let loads = !studio.llm.is_running() || model.as_deref().is_some_and(|m| held.as_deref() != Some(m) && !studio.llm.lacks(m));
        if loads {
            studio.plugins.unload_all_unloadable("LLM starting on shared GPU");
        }
    }
    // A request that names no model is answered by the model this computer's engine holds where it holds another than
    // the default (the eGPU's, which does not answer), as it was; one that names a model it was started without is
    // refused there, and says why (`Llm::ensure_ready`).
    let first = model.as_deref().filter(|m| named || card_away.is_none() || !studio.llm.lacks(m));
    let endpoint = match studio.llm.ensure_ready(&cfg, &studio.root, first, LOAD_WAIT) {
        Ok(e) => e,
        Err(e) => return send(w, Err(fail(503, egpu_model_here(card_away.as_deref(), e)))),
    };
    // (held while it is answered: not stopped for being idle under a long reply)
    let Some((held, fermion)) = studio.llm.hold_endpoint(&endpoint) else {
        return send(w, Err(busy("The language model changed while loading. Please try again.")));
    };
    // (a live conversation has the GPU for as long as it lasts: a media job waits for its end)
    let lease = if upstream == LIVE { lease.conversation() } else { lease };
    if fermion {
        if let Some(adapted) = neutrino_request(&body, &llm) {
            body = std::borrow::Cow::Owned(adapted);
        }
    }
    let auth = format!("Bearer {}", endpoint.key);
    let ctype = req.header("content-type").unwrap_or("application/json").to_string();
    let mut headers = vec![("Authorization", auth.as_str()), ("Content-Type", ctype.as_str())];
    if let Some(a) = req.header("accept") {
        headers.push(("Accept", a));
    }
    if incognito_mode(studio) || incognito_header(req) {
        headers.push(("X-OAIY-Incognito", "1"));
    }
    // An incognito session's requests reuse its state (in memory only).
    if let Some(session) = req.header("x-oaiy-session") {
        headers.push(("X-OAIY-Session", session));
    }
    // (until the answer begins, the caller is watched: a reply asked for whole is written only when the model is done, and
    // one whose caller hung up is withdrawn from the model then, as a stream is at its next chunk, not minutes later)
    let caller: &TcpStream = w;
    let wanted = || !caller_gone(caller);
    let response = match fetch_while(&endpoint.addr, &req.method, upstream, &headers, &body, UPSTREAM_READ, &wanted) {
        Ok(r) => r,
        Err(e) if e.kind() == io::ErrorKind::ConnectionAborted && !wanted() => {
            if model.as_deref() != resident.as_deref() {
                sync_resident_from_upstream(studio, &endpoint.addr, &endpoint.key);
            }
            studio.log.push(format!("a request to {upstream} was withdrawn from the language model: its caller hung up before the answer"));
            return Ok(false);
        }
        Err(e) => {
            if model.as_deref() != resident.as_deref() {
                sync_resident_from_upstream(studio, &endpoint.addr, &endpoint.key);
            }
            return send(w, Err(fail(502, format!("the language model did not answer: {e}"))));
        }
    };
    // Sync resident model tracking: on 2xx record the accepted model; on non-2xx during a switch query
    // upstream `/v1/model-status` in case `active()` loaded the new model before a 400 validation error.
    if (200..300).contains(&response.status) {
        if let Some(m) = model {
            studio.llm.set_resident(m);
        }
    } else if model.as_deref() != resident.as_deref() {
        sync_resident_from_upstream(studio, &endpoint.addr, &endpoint.key);
    }
    let result = relay(w, response);
    drop(held);
    drop(lease);
    result
}

/// The language model server's live conversations.
const LIVE: &str = "/v1/omni/sessions";

/// A second of a live conversation, or its end (`rest`: `/{id}/units`, `/{id}`), given to the language model as it is.
/// Its stream holds the model and the GPU already ([`proxy`]): this waits for neither (a media job waiting for the
/// conversation's end would hold it back until then), and starts nothing.
fn live(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream, rest: &str) -> io::Result<bool> {
    let id = rest.trim_start_matches('/').split('/').next().unwrap_or("");
    let plain = !id.is_empty() && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
    let Some(endpoint) = studio.llm.endpoint().filter(|_| plain) else {
        return send(w, Err(fail(404, "no such live conversation: it has ended, or never began")));
    };
    let auth = format!("Bearer {}", endpoint.key);
    match fetch(&endpoint.addr, &req.method, &format!("{LIVE}{rest}"), &[("Authorization", auth.as_str()), ("Content-Type", "application/json")], &req.body, Duration::from_secs(15)) {
        Ok(reply) => relay(w, reply),
        Err(e) => send(w, Err(fail(502, format!("the language model did not answer: {e}")))),
    }
}

/// Ask the running `oaiy-llm-server` which model is actually loaded after a failed or aborted switch,
/// so `studio.llm.resident` never drifts from VRAM reality.
fn sync_resident_from_upstream(studio: &Studio, addr: &str, key: &str) {
    let auth = format!("Bearer {key}");
    let Ok(resp) = fetch(addr, "GET", "/v1/model-status", &[("Authorization", auth.as_str())], &[], Duration::from_secs(2)) else {
        return;
    };
    if resp.status != 200 {
        return;
    }
    let Ok(bytes) = resp.body(256 * 1024) else {
        return;
    };
    let Ok(doc) = Json::parse(&bytes) else { return };
    if let Some(models) = doc.get("models").and_then(Json::as_array) {
        if let Some(live) = models.iter().find(|m| bool_or(m, "loaded", false)).and_then(|m| m.get("model")).and_then(Json::as_str) {
            studio.llm.set_resident(live.to_string());
        }
    }
}

/// OpenAI model list: oaiy-llm-server's own when it runs, the configured names otherwise,
/// plus the image and video models (typed, so clients can tell them apart).
fn models(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let cfg = studio.config();
    let mut data: Vec<Json> = Vec::new();
    if let Some(ep) = studio.llm.endpoint() {
        let auth = format!("Bearer {}", ep.key);
        if let Ok(r) = fetch(&ep.addr, "GET", "/v1/models", &[("Authorization", &auth)], b"", Duration::from_secs(10)) {
            if let Ok(v) = r.body(8 << 20).map(|b| Json::parse(&b)) {
                if let Some(list) = v.ok().and_then(|v| v.get("data").and_then(Json::as_array).map(<[Json]>::to_vec)) {
                    // Fermion always advertises its canonical id. A user can give the
                    // checkpoint a different name. Keep one row using that name and the real context.
                    let mut list = list;
                    if let Some((_held, true)) = studio.llm.hold_endpoint(&ep) {
                        if let Some(name) = studio.llm.resident() {
                            for entry in &mut list {
                                crate::util::set(entry, "id", Json::str(&name));
                                crate::util::set(entry, "loaded", Json::Bool(true));
                            }
                        }
                    }
                    data.extend(list);
                }
            }
        }
    }
    let seen: std::collections::HashSet<String> = data
        .iter()
        .filter_map(|m| m.get("id").and_then(Json::as_str).map(str::to_string))
        .collect();
    for m in cfg.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).unwrap_or(&[]) {
        if bool_or(m, "enabled", true) {
            let name = str_or(m, "name", "");
            if !name.is_empty() && !seen.contains(name) {
                data.push(model_entry(name, "llm", false));
            }
        }
    }
    for kind in ["image", "video", "speech", "music", "sound", "model3d"] {
        let section = cfg.get("media").and_then(|m| m.get(kind));
        if section.is_some_and(|s| bool_or(s, "enabled", true)) {
            for (name, m) in section.and_then(|s| s.get("models")).map(|m| m.members().collect::<Vec<_>>()).unwrap_or_default() {
                if bool_or(m, "enabled", true) {
                    data.push(model_entry(name, kind, false));
                }
            }
        }
    }
    // Merge models provided by active schemaVersion 5 inference plugins.
    let mut all_seen: std::collections::HashSet<_> = data.iter()
        .map(|m| (str_or(m, "type", "llm").to_owned(), str_or(m, "id", "").to_owned()))
        .collect();
    for pm in studio.plugins.public_models(&cfg) {
        if !all_seen.insert((pm.kind.clone(), pm.id.clone())) {
            continue;
        }
        // Preserve custom capabilities such as generator, family and frame
        // rate while keeping the identity and routing fields authoritative.
        let mut entry = pm.raw.clone();
        for (field, value) in [
            ("id", Json::str(&pm.id)),
            ("object", Json::str("model")),
            ("created", Json::Int(now() as i64)),
            ("owned_by", Json::str(&pm.owned_by)),
            ("type", Json::str(&pm.kind)),
            ("plugin", Json::str(&pm.plugin_id)),
            ("loaded", Json::Bool(pm.loaded)),
        ] {
            crate::util::set(&mut entry, field, value);
        }
        data.push(entry);
    }
    let _ = req;
    json_reply(w, 200, &Json::obj([("object", Json::str("list")), ("data", Json::Arr(data))]))
}

fn model_entry(name: &str, kind: &str, loaded: bool) -> Json {
    Json::obj([
        ("id", Json::str(name)),
        ("object", Json::str("model")),
        ("created", Json::Int(now() as i64)),
        ("owned_by", Json::str("oaiy-studio")),
        ("type", Json::str(kind)),
        ("loaded", Json::Bool(loaded)),
    ])
}

fn content_type(path: &std::path::Path) -> &'static str {
    match path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).as_deref() {
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("mp4") => "video/mp4",
        Some("wav") => "audio/wav",
        Some("mp3") => "audio/mpeg",
        Some("ogg" | "opus") => "audio/ogg",
        Some("flac") => "audio/flac",
        Some("json" | "jsonl") => "application/json",
        Some("glb") => "model/gltf-binary",
        _ => "application/octet-stream",
    }
}

#[derive(Debug, PartialEq)]
enum Range {
    /// No usable range (absent, several, malformed, another unit): send it all.
    Whole,
    /// `(start, end_inclusive)`.
    Part(u64, u64),
    /// A well-formed range that misses the file: 416.
    Unsatisfiable,
}

/// `bytes=a-b`, `bytes=a-` or `bytes=-n` against a file of `len` bytes. What
/// cannot be served as one range is ignored, as RFC 9110 allows.
fn byte_range(header: &str, len: u64) -> Range {
    let parsed = (|| {
        let spec = header.trim().strip_prefix("bytes=")?;
        if spec.contains(',') {
            return None;
        }
        let (a, b) = spec.split_once('-')?;
        let num = |s: &str| s.parse::<u64>().ok();
        Some(match (a.trim(), b.trim()) {
            ("", "") => return None,
            ("", n) => (None, num(n)?),
            (a, "") => (Some(num(a)?), u64::MAX),
            (a, b) => (Some(num(a)?), num(b)?),
        })
    })();
    let Some((start, end)) = parsed else { return Range::Whole };
    match start {
        None if end == 0 || len == 0 => Range::Unsatisfiable,
        None => Range::Part(len.saturating_sub(end), len - 1),
        Some(s) if end < s => Range::Whole,
        Some(s) if s >= len => Range::Unsatisfiable,
        Some(s) => Range::Part(s, end.min(len - 1)),
    }
}

/// A file, copied in pieces rather than read whole, with `Range` support so
/// players can seek in videos.
pub fn serve_file(w: &mut TcpStream, path: &std::path::Path, download: bool, range: Option<&str>) -> io::Result<bool> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let name = path.file_name().map(|n| n.to_string_lossy().replace(['"', '\r', '\n'], "")).unwrap_or_default();
    let disposition = format!("{}; filename=\"{name}\"", if download { "attachment" } else { "inline" });
    // Incognito output must not outlive its job in the browser's cache either.
    let private = path.components().any(|c| c.as_os_str() == ".incognito");
    let cache = if private { "no-store" } else { "max-age=3600" };
    let mut extra = vec![("Content-Disposition", disposition), ("Cache-Control", cache.into()), ("Accept-Ranges", "bytes".into())];
    let (status, start, count) = match range.map_or(Range::Whole, |r| byte_range(r, len)) {
        Range::Whole => (200, 0, len),
        Range::Part(a, b) => {
            extra.push(("Content-Range", format!("bytes {a}-{b}/{len}")));
            (206, a, b - a + 1)
        }
        Range::Unsatisfiable => {
            let head = [("Content-Range", format!("bytes */{len}"))];
            let head: Vec<(&str, &str)> = head.iter().map(|(k, v)| (*k, v.as_str())).collect();
            respond_with(w, 416, "text/plain", &head, b"", true)?;
            return Ok(true);
        }
    };
    let extra: Vec<(&str, &str)> = extra.iter().map(|(k, v)| (*k, v.as_str())).collect();
    oaiy_engine::http::respond_head(w, status, content_type(path), &extra, count, true)?;
    file.seek(SeekFrom::Start(start))?;
    io::copy(&mut file.take(count), w)?;
    io::Write::flush(w)?;
    Ok(true)
}

pub fn files(studio: &Studio, req: &Request, w: &mut TcpStream, rel: &str) -> io::Result<bool> {
    match media::resolve_file(&studio.output_root(), rel) {
        Some(p) => serve_file(w, &p, false, req.header("range")),
        None => send(w, Err(fail(404, "no such file"))),
    }
}

/// `X-OAIY-Incognito: 1` (or `true`, `yes`).
fn incognito_header(req: &Request) -> bool {
    req.header("x-oaiy-incognito").is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

/// Whether the studio runs in incognito mode (`privacy.incognito`).
pub fn incognito_mode(studio: &Studio) -> bool {
    studio.config().get("privacy").is_some_and(|p| bool_or(p, "incognito", false))
}

/// For an incognito request (global mode, `X-OAIY-Incognito: 1`, or
/// `"incognito": true`), a private folder its job writes everything into and
/// that is deleted with it; `None` otherwise.
fn scratch_for(studio: &Studio, req: &Request, body: Option<&Json>) -> Option<PathBuf> {
    let asked = incognito_header(req)
        || body.and_then(|b| b.get("incognito")).and_then(Json::as_bool) == Some(true);
    (incognito_mode(studio) || asked).then(|| studio.output_root().join(".incognito").join(crate::util::random_id("")))
}

/// Uploaded reference images: extension and bytes, checked but not yet saved.
type Uploads = Vec<(&'static str, Vec<u8>)>;

/// An edit request as the JSON an image job takes, plus any multipart files
/// (saved later by `save_uploads`, which puts their paths in `images`). Text
/// fields become strings or numbers. Files can arrive only as files: a text
/// field cannot name a path.
fn edit_body(req: &Request) -> Result<(Json, Uploads), Reply> {
    if req.method != "POST" {
        return Err(fail(405, "use POST"));
    }
    const NO_MASK: &str = "mask is not supported: Qwen Image edits the whole picture from the instruction in the prompt";
    let ctype = req.header("content-type").unwrap_or("");
    let mut uploads = Vec::new();
    let body = if multipart(req) {
        let parts = crate::api::multipart::parse(ctype, &req.body).map_err(|e| fail(400, e))?;
        let mut fields: Vec<(String, Json)> = Vec::new();
        for p in parts {
            let name = p.name.trim_end_matches("[]").to_string();
            match name.as_str() {
                "mask" => return Err(fail(400, NO_MASK)),
                "image" | "images" => {
                    let label = p.filename.clone().unwrap_or_else(|| "image".into());
                    let (ext, ..) = crate::api::multipart::image_info(&p.data).ok_or_else(|| fail(400, format!("{label}: not a PNG, JPEG or WebP image")))?;
                    if p.data.len() > 32 << 20 {
                        return Err(fail(400, "reference images are limited to 32 MiB"));
                    }
                    uploads.push((ext, p.data));
                }
                _ if p.filename.is_some() => return Err(fail(400, format!("unexpected file field {name}"))),
                _ => {
                    let text = String::from_utf8(p.data).map_err(|_| fail(400, format!("{name} is not UTF-8 text")))?;
                    let t = text.trim();
                    let value = if name == "prompt" || name == "negative_prompt" {
                        Json::Str(text.clone())
                    } else if let Ok(n) = t.parse::<i64>() {
                        Json::Int(n)
                    } else if let Some(x) = t.parse::<f64>().ok().filter(|x| x.is_finite()) {
                        Json::Num(x)
                    } else if t == "true" || t == "false" {
                        Json::Bool(t == "true")
                    } else {
                        Json::Str(text.clone())
                    };
                    fields.push((name, value));
                }
            }
        }
        Json::Obj(fields)
    } else {
        let body = parse_body(req)?;
        if body.get("mask").is_some_and(|m| !matches!(m, Json::Null)) {
            return Err(fail(400, NO_MASK));
        }
        body
    };
    let count: usize = ["images", "image"].iter().filter_map(|k| body.get(k)).map(|v| v.as_array().map_or(1, <[Json]>::len)).sum();
    if count + uploads.len() == 0 {
        return Err(fail(400, "an edit needs at least one image"));
    }
    Ok((body, uploads))
}

/// `POST` to the files' route: a picture kept with the edits' uploads (`inputs/` under the output root), for a caller
/// to name by its address from then on rather than send again (a flow hands a picture from step to step by its
/// address). The body is the picture (`image/png`, `image/jpeg` or `image/webp`), or JSON `{"data": "data:image/…;
/// base64,…"}`. Answers `{url, bytes, width, height}`, `url` its `/files/…` address. In incognito, refused: an upload
/// outlives the request, and incognito keeps nothing.
fn upload(studio: &Studio, req: &Request) -> Result<Reply, Reply> {
    if incognito_mode(studio) || incognito_header(req) {
        return Err(fail(400, "incognito keeps no files: send the picture with the request that uses it"));
    }
    let ctype = req.header("content-type").unwrap_or("").to_ascii_lowercase();
    let data = if ctype.starts_with("application/json") {
        let body = parse_body(req)?;
        let text = body.get("data").and_then(Json::as_str).ok_or_else(|| fail(400, "data: the picture as a data: URL or base64"))?;
        let b64 = match text.strip_prefix("data:") {
            Some(rest) => rest.split_once(";base64,").map(|(_, b)| b).ok_or_else(|| fail(400, "data: a data: URL must be base64"))?,
            None => text,
        };
        crate::util::base64_decode(b64.trim()).map_err(|e| fail(400, format!("data: {e}")))?
    } else {
        req.body.clone()
    };
    if data.len() > 32 << 20 {
        return Err(fail(400, "a picture is limited to 32 MiB"));
    }
    let (ext, width, height) = crate::api::multipart::image_info(&data).ok_or_else(|| fail(400, "not a PNG, JPEG or WebP image"))?;
    let saved = save_uploads(studio, None, vec![(ext, data.clone())])?;
    let path = saved.first().and_then(Json::as_str).map(PathBuf::from).ok_or_else(|| fail(500, "the picture was not kept"))?;
    let url = media::file_url(&studio.output_root(), &path).ok_or_else(|| fail(500, "the picture has no address"))?;
    ok(Json::obj([
        ("url", Json::str(url)),
        ("bytes", Json::Int(data.len() as i64)),
        ("width", Json::Int(width as i64)),
        ("height", Json::Int(height as i64)),
    ]))
}

/// Write checked uploads under `scratch/inputs` (incognito) or the output
/// root's `inputs/`, returning their paths.
fn save_uploads(studio: &Studio, scratch: Option<&std::path::Path>, uploads: Uploads) -> Result<Vec<Json>, Reply> {
    let dir = scratch.map_or_else(|| studio.output_root().join("inputs"), |s| s.join("inputs"));
    std::fs::create_dir_all(&dir).map_err(|e| fail(500, e.to_string()))?;
    let mut saved: Vec<PathBuf> = Vec::new();
    for (ext, data) in uploads {
        let path = dir.join(format!("{}.{ext}", crate::util::random_id("ref_")));
        if let Err(e) = std::fs::write(&path, &data) {
            for p in &saved {
                let _ = std::fs::remove_file(p);
            }
            return Err(fail(500, e.to_string()));
        }
        saved.push(path);
    }
    Ok(saved.iter().map(|p| Json::str(p.to_string_lossy())).collect())
}

/// The request fields `images_openai` rejects, checked up front.
fn check_image_body(body: &Json) -> Result<(), Reply> {
    if !matches!(body.get("response_format").and_then(Json::as_str), None | Some("b64_json" | "url")) {
        return Err(fail(400, "response_format must be b64_json or url"));
    }
    if body.get("output_format").and_then(Json::as_str).is_some_and(|f| f != "png") {
        return Err(fail(400, "output_format: this server writes png"));
    }
    Ok(())
}

/// Multipart edits carry files the gateway saved itself, so their paths are safe.
fn multipart(req: &Request) -> bool {
    req.header("content-type").is_some_and(|c| c.to_ascii_lowercase().starts_with("multipart/form-data"))
}

/// OpenAI audio.speech: speak `input` in a saved, cloned, or described voice.
/// When `response_format: "pcm"` at `speed: 1.0` on Qwen3-TTS (and not a music model), streams raw
/// 24 kHz 16-bit mono LE PCM over HTTP `Transfer-Encoding: chunked` directly from the persistent
/// warm `--serve-tts` WebGPU worker (first audio in ~200 ms, cancelling immediately if the client
/// disconnects — borrowing `oaiy-voice`'s streaming architecture). Otherwise falls back to the
/// standard job queue + FFmpeg conversion.
fn speech_openai(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    if req.method == "POST" {
        if let Ok(body) = parse_body(req) {
            let format = body.get("response_format").and_then(Json::as_str).unwrap_or("mp3");
            let speed = match body.get("speed") {
                None | Some(Json::Null) => Some(1.0),
                Some(v) => v.as_f64().filter(|s| (0.25..=4.0).contains(s)),
            };
            let cfg = studio.config();
            let music = crate::media::music::names_music_model(&cfg, &body);
            let input = body
                .get("input")
                .or_else(|| body.get("text"))
                .and_then(Json::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            if format == "pcm" && speed == Some(1.0) && !music {
                if let Some(text) = input {
                    if let Some(handled) = stream_speech_pcm_http(studio, &body, text, w)? {
                        return Ok(handled);
                    }
                }
            }
        }
    }
    // (the connection asking, whose hanging up cancels the job: the GPU is not held for a clip nobody will take)
    match speech_audio(studio, req, Some(w)) {
        Ok((bytes, ctype)) => {
            respond(w, 200, ctype, &bytes, true)?;
            Ok(true)
        }
        Err(e) => send(w, Err(e)),
    }
}

/// Stream 24 kHz mono signed-16-bit LE PCM over HTTP/1.1 chunked transfer encoding straight from
/// `TtsStreamManager::stream_qwen_tts_pcm` (`oaiy-media --serve-tts`).
/// Returns `Ok(None)` if the active speech model is not Qwen3-TTS so `speech_openai` falls back.
fn stream_speech_pcm_http(
    studio: &Arc<Studio>,
    body: &Json,
    text: &str,
    w: &mut TcpStream,
) -> io::Result<Option<bool>> {
    use std::io::Write as _;
    const SPEECH_RATE: usize = 24_000;
    let started = std::time::Instant::now();
    let mut streaming = false;
    let mut gone_writing = false;
    let mut first: Option<Duration> = None;

    let Some(res) = studio.tts_stream.stream_qwen_tts_pcm(studio, body, text, |pcm_bytes| {
        if gone_writing || pcm_bytes.is_empty() {
            return !gone_writing;
        }
        let sent = (|| -> io::Result<()> {
            if !streaming {
                write!(
                    w,
                    "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nX-Sample-Rate: {SPEECH_RATE}\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
                )?;
                streaming = true;
                first = Some(started.elapsed());
            }
            write!(w, "{:x}\r\n", pcm_bytes.len())?;
            w.write_all(pcm_bytes)?;
            w.write_all(b"\r\n")?;
            w.flush()
        })();
        gone_writing = sent.is_err();
        !gone_writing
    }) else {
        return Ok(None);
    };

    if gone_writing {
        studio.log.push("speech stream: client disconnected mid-stream; cancelled TTS");
        return Ok(Some(false));
    }
    match (streaming, res) {
        (false, Err((status, msg))) => Ok(Some(send(w, Err(fail(status, msg)))?)),
        (true, Err((_, msg))) => {
            // Partial chunked stream already sent: close without terminating chunk so client sees truncation.
            studio.log.push(format!("speech stream failed mid-stream: {msg}"));
            Ok(Some(false))
        }
        (streaming, Ok(_)) => {
            if !streaming {
                write!(
                    w,
                    "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nX-Sample-Rate: {SPEECH_RATE}\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n"
                )?;
            }
            w.write_all(b"0\r\n\r\n")?;
            w.flush()?;
            if let Some(fa) = first {
                studio.log.push(format!(
                    "speech stream: {} chars, first audio {:.0}ms, total {:.0}ms",
                    text.len(),
                    fa.as_secs_f64() * 1e3,
                    started.elapsed().as_secs_f64() * 1e3
                ));
            }
            Ok(Some(true))
        }
    }
}

fn speech_audio(studio: &Arc<Studio>, req: &Request, caller: Option<&TcpStream>) -> Result<(Vec<u8>, &'static str), Reply> {
    if req.method != "POST" {
        return Err(fail(405, "use POST"));
    }
    let body = parse_body(req)?;
    let format = body.get("response_format").and_then(Json::as_str).unwrap_or("mp3");
    let ctype = crate::media::speech::FORMATS.iter().find(|(f, _)| *f == format).map(|(_, c)| *c)
        .ok_or_else(|| fail(400, "response_format must be mp3, opus, aac, flac, wav or pcm"))?;
    let speed = match body.get("speed") {
        None | Some(Json::Null) => 1.0,
        Some(v) => v.as_f64().filter(|s| (0.25..=4.0).contains(s)).ok_or_else(|| fail(400, "speed must be between 0.25 and 4"))?,
    };
    if body.get("stream_format").and_then(Json::as_str).is_some_and(|s| s != "audio") {
        return Err(fail(400, "stream_format: the whole clip is returned at once (\"audio\")"));
    }
    let cfg = studio.config();
    let scratch = scratch_for(studio, req, Some(&body));
    let out = scratch.clone().unwrap_or_else(|| studio.output_root());
    let drop_scratch = |e: String| {
        if let Some(s) = &scratch {
            let _ = std::fs::remove_dir_all(s);
        }
        fail(400, e)
    };
    // A music model sings: `input` is the lyrics and `instructions` the style,
    // as the official Music 3 server takes them.
    let music = crate::media::music::names_music_model(&cfg, &body);
    let (job, wait) = if music {
        let (request, model, label, frames, seconds) = crate::media::music::music_request(&cfg, &studio.root, &media::day_dir(&out, "music"), &body).map_err(drop_scratch)?;
        (studio.media.submit(Kind::Music, request, model, label, frames, seconds, keep_jobs(&cfg), scratch), MUSIC_WAIT)
    } else {
        let (request, model, voice, frames) = crate::media::speech::speech_request(&cfg, &studio.root, &media::day_dir(&out, "speech"), &body).map_err(drop_scratch)?;
        (studio.media.submit(Kind::Speech, request, model, voice, frames, 0.0, keep_jobs(&cfg), scratch), SPEECH_WAIT)
    };
    let done = wait_for_caller(studio, &job.id, wait, caller).ok_or_else(|| fail(500, "the job disappeared"))?;
    let finish = |studio: &Arc<Studio>| {
        if done.incognito {
            if done.finished() { studio.media.purge(&done.id) } else { studio.media.remove(&done.id); }
        }
    };
    if done.status != "completed" {
        finish(studio);
        return Err(fail(if done.status == "in_progress" { 504 } else { 500 }, done.error.clone().unwrap_or_else(|| format!("{} job {}", done.kind.name(), done.status))));
    }
    let wav = done.files.first().cloned().ok_or_else(|| fail(500, "the job wrote no audio"))?;
    let bytes = convert_audio(studio, &cfg, &wav, format, speed, music);
    finish(studio);
    Ok((bytes?, ctype))
}

/// The worker's WAV as `format` at `speed` (FFmpeg unless it is WAV at 1x).
fn convert_audio(studio: &Arc<Studio>, cfg: &Json, wav: &std::path::Path, format: &str, speed: f64, music: bool) -> Result<Vec<u8>, Reply> {
    if format == "wav" && speed == 1.0 {
        return std::fs::read(wav).map_err(|e| fail(500, e.to_string()));
    }
    let ffmpeg = crate::config::program(&studio.root, cfg.get("media").and_then(|m| m.get("video")).map_or("ffmpeg", |v| str_or(v, "ffmpeg", "ffmpeg")));
    let args = if music { crate::media::music::convert_args(format, speed) } else { crate::media::speech::convert_args(format, speed) };
    let mut command = oaiy_host_env::command(&ffmpeg);
    command.args(["-hide_banner", "-loglevel", "error", "-i"]).arg(wav).args(args).arg("pipe:1");
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000);
    }
    match command.output() {
        Ok(o) if o.status.success() => Ok(o.stdout),
        Ok(o) => Err(fail(500, format!("FFmpeg could not write {format}: {}", String::from_utf8_lossy(&o.stderr).trim()))),
        Err(e) => Err(fail(500, format!("FFmpeg ({}) is needed for {format} or speed: {e}", ffmpeg.display()))),
    }
}

/// A song job as an object shaped like OpenAI's video jobs.
pub fn music_object(job: &Job) -> Json {
    let (status, error) = match job.status.as_str() {
        "cancelled" => ("failed", Json::obj([("code", Json::str("cancelled")), ("message", Json::str("the job was cancelled"))])),
        "failed" => ("failed", Json::obj([("code", Json::str("generation_failed")), ("message", Json::str(job.error.as_deref().unwrap_or("failed")))])),
        s => (s, Json::Null),
    };
    let r = &job.result;
    Json::obj([
        ("id", Json::str(&job.id)),
        ("object", Json::str("music")),
        ("model", Json::str(&job.model)),
        ("status", Json::str(status)),
        ("progress", Json::Int(job.progress.floor() as i64)),
        ("created_at", Json::Int(job.created_at as i64)),
        ("completed_at", job.completed_at.map_or(Json::Null, |t| Json::Int(t as i64))),
        ("prompt", Json::str(&job.prompt)),
        ("lyrics", job.request.get("lyrics").cloned().unwrap_or(Json::Null)),
        // The cap until it is done; then the song's length.
        ("seconds", r.get("duration").cloned().unwrap_or(Json::Num(job.seconds))),
        ("finish_reason", r.get("finish_reason").cloned().unwrap_or(Json::Null)),
        ("seed", job.request.get("seed").cloned().unwrap_or(Json::Null)),
        ("sample_rate", Json::Int(44_100)),
        ("channels", Json::Int(2)),
        ("error", error),
    ])
}

/// Songs as asynchronous jobs: create, list, get, delete, download
/// (`/content?format=mp3|opus|aac|flac|wav|pcm`).
fn music_openai(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream, method: &str, rest: &str) -> io::Result<bool> {
    let parts: Vec<&str> = rest.trim_start_matches('/').split('/').filter(|p| !p.is_empty()).collect();
    let song = |id: &str| studio.media.get(id).filter(|j| j.kind == Kind::Music && str_or(&j.request, "kind", "") == "music");
    match (method, parts.as_slice()) {
        ("POST", []) => send(w, parse_body(req).and_then(|b| {
            let cfg = studio.config();
            let scratch = scratch_for(studio, req, Some(&b));
            let out = scratch.clone().unwrap_or_else(|| studio.output_root());
            let (request, model, label, frames, seconds) = crate::media::music::music_request(&cfg, &studio.root, &media::day_dir(&out, "music"), &b).map_err(|e| {
                if let Some(s) = &scratch {
                    let _ = std::fs::remove_dir_all(s);
                }
                fail(400, e)
            })?;
            let job = studio.media.submit(Kind::Music, request, model, label, frames, seconds, keep_jobs(&cfg), scratch);
            Ok(Reply { status: 200, body: music_object(&job) })
        })),
        ("GET", []) => {
            let limit = req.query("limit").and_then(|l| l.parse::<usize>().ok()).unwrap_or(20).clamp(1, 100);
            let songs: Vec<Job> = studio.media.list().into_iter().filter(|j| j.kind == Kind::Music && str_or(&j.request, "kind", "") == "music").collect();
            let has_more = songs.len() > limit;
            let data: Vec<Json> = songs.iter().take(limit).map(music_object).collect();
            let id = |i: Option<&Json>| i.and_then(|v| v.get("id")).cloned().unwrap_or(Json::Null);
            json_reply(w, 200, &Json::obj([
                ("object", Json::str("list")),
                ("first_id", id(data.first())),
                ("last_id", id(data.last())),
                ("has_more", Json::Bool(has_more)),
                ("data", Json::Arr(data)),
            ]))
        }
        ("GET", [id]) => send(w, song(id).map(|j| Reply { status: 200, body: music_object(&j) }).ok_or_else(|| fail(404, "no such song"))),
        ("DELETE", [id]) => {
            let deleted = song(id).is_some() && studio.media.remove(id);
            send(w, Ok(Reply { status: if deleted { 200 } else { 404 }, body: Json::obj([("id", Json::str(*id)), ("object", Json::str("music.deleted")), ("deleted", Json::Bool(deleted))]) }))
        }
        ("POST", [id, "cancel"]) => {
            let cancelled = song(id).is_some() && studio.media.cancel(id);
            send(w, Ok(Reply { status: if cancelled { 200 } else { 404 }, body: Json::obj([("id", Json::str(*id)), ("cancelled", Json::Bool(cancelled))]) }))
        }
        ("GET", [id, "content"]) => {
            let Some(job) = song(id) else { return send(w, Err(fail(404, "no such song"))) };
            if job.status != "completed" {
                return send(w, Err(fail(409, format!("the song is {}", job.status))));
            }
            let Some(wav) = job.files.first().filter(|f| f.is_file()).cloned() else { return send(w, Err(fail(404, "the file is gone"))) };
            let format = req.query("format").unwrap_or_else(|| "wav".into());
            if format == "wav" {
                return serve_file(w, &wav, true, req.header("range"));
            }
            let Some(ctype) = crate::media::speech::FORMATS.iter().find(|(f, _)| *f == format).map(|(_, c)| *c) else {
                return send(w, Err(fail(400, "format must be mp3, opus, aac, flac, wav or pcm")));
            };
            let cfg = studio.config();
            match convert_audio(studio, &cfg, &wav, &format, 1.0, true) {
                Ok(bytes) => {
                    respond(w, 200, ctype, &bytes, true)?;
                    Ok(true)
                }
                Err(e) => send(w, Err(e)),
            }
        }
        _ => send(w, Err(fail(405, format!("{method} is not supported here")))),
    }
}

pub fn sound_object(job: &Job) -> Json {
    let (status, error) = match job.status.as_str() {
        "cancelled" => ("failed", Json::obj([("code", Json::str("cancelled")), ("message", Json::str("the job was cancelled"))])),
        "failed" => ("failed", Json::obj([("code", Json::str("generation_failed")), ("message", Json::str(job.error.as_deref().unwrap_or("failed")))])),
        s => (s, Json::Null),
    };
    Json::obj([
        ("id", Json::str(&job.id)),
        ("object", Json::str("sound_effect")),
        ("model", Json::str(&job.model)),
        ("status", Json::str(status)),
        ("progress", Json::Int(job.progress.floor() as i64)),
        ("created_at", Json::Int(job.created_at as i64)),
        ("completed_at", job.completed_at.map_or(Json::Null, |t| Json::Int(t as i64))),
        ("prompt", Json::str(&job.prompt)),
        ("seconds", job.result.get("duration").cloned().unwrap_or(Json::Num(job.seconds))),
        ("seed", job.request.get("seed").cloned().unwrap_or(Json::Null)),
        ("sample_rate", Json::Int(crate::media::sound::SAMPLE_RATE)),
        ("channels", Json::Int(1)),
        ("error", error),
    ])
}

/// Sound effects as asynchronous jobs: create, list, get, cancel, delete, download
/// (`/content?format=mp3|opus|aac|flac|wav|pcm`).
fn sound_openai(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream, method: &str, rest: &str) -> io::Result<bool> {
    let parts: Vec<&str> = rest.trim_start_matches('/').split('/').filter(|p| !p.is_empty()).collect();
    let effect = |id: &str| studio.media.get(id).filter(|j| j.kind == Kind::Sound);
    match (method, parts.as_slice()) {
        ("POST", []) => send(w, parse_body(req).and_then(|b| {
            let cfg = studio.config();
            let scratch = scratch_for(studio, req, Some(&b));
            let out = scratch.clone().unwrap_or_else(|| studio.output_root());
            let (request, model, label, seconds) = crate::media::sound::sound_request(&cfg, &studio.root, &media::day_dir(&out, "sound"), &b).map_err(|e| {
                if let Some(s) = &scratch {
                    let _ = std::fs::remove_dir_all(s);
                }
                fail(400, e)
            })?;
            let job = studio.media.submit(Kind::Sound, request, model, label, 1, seconds, keep_jobs(&cfg), scratch);
            Ok(Reply { status: 200, body: sound_object(&job) })
        })),
        ("GET", []) => {
            let limit = req.query("limit").and_then(|l| l.parse::<usize>().ok()).unwrap_or(20).clamp(1, 100);
            let effects: Vec<Job> = studio.media.list().into_iter().filter(|j| j.kind == Kind::Sound).collect();
            let has_more = effects.len() > limit;
            let data: Vec<Json> = effects.iter().take(limit).map(sound_object).collect();
            let id = |i: Option<&Json>| i.and_then(|v| v.get("id")).cloned().unwrap_or(Json::Null);
            json_reply(w, 200, &Json::obj([
                ("object", Json::str("list")),
                ("first_id", id(data.first())),
                ("last_id", id(data.last())),
                ("has_more", Json::Bool(has_more)),
                ("data", Json::Arr(data)),
            ]))
        }
        ("GET", [id]) => send(w, effect(id).map(|j| Reply { status: 200, body: sound_object(&j) }).ok_or_else(|| fail(404, "no such sound effect"))),
        ("DELETE", [id]) => {
            let deleted = effect(id).is_some() && studio.media.remove(id);
            send(w, Ok(Reply { status: if deleted { 200 } else { 404 }, body: Json::obj([("id", Json::str(*id)), ("object", Json::str("sound_effect.deleted")), ("deleted", Json::Bool(deleted))]) }))
        }
        ("POST", [id, "cancel"]) => {
            let cancelled = effect(id).is_some() && studio.media.cancel(id);
            send(w, Ok(Reply { status: if cancelled { 200 } else { 404 }, body: Json::obj([("id", Json::str(*id)), ("cancelled", Json::Bool(cancelled))]) }))
        }
        ("GET", [id, "content"]) => {
            let Some(job) = effect(id) else { return send(w, Err(fail(404, "no such sound effect"))) };
            if job.status != "completed" {
                return send(w, Err(fail(409, format!("the sound effect is {}", job.status))));
            }
            let Some(wav) = job.files.first().filter(|f| f.is_file()).cloned() else { return send(w, Err(fail(404, "the file is gone"))) };
            let format = req.query("format").unwrap_or_else(|| "wav".into());
            if format == "wav" {
                return serve_file(w, &wav, true, req.header("range"));
            }
            let Some(ctype) = crate::media::speech::FORMATS.iter().find(|(f, _)| *f == format).map(|(_, c)| *c) else {
                return send(w, Err(fail(400, "format must be mp3, opus, aac, flac, wav or pcm")));
            };
            let cfg = studio.config();
            match convert_audio(studio, &cfg, &wav, &format, 1.0, true) {
                Ok(bytes) => {
                    respond(w, 200, ctype, &bytes, true)?;
                    Ok(true)
                }
                Err(e) => send(w, Err(e)),
            }
        }
        _ => send(w, Err(fail(405, format!("{method} is not supported here")))),
    }
}

pub fn model3d_object(job: &Job) -> Json {
    let (status, error) = match job.status.as_str() {
        "cancelled" => ("failed", Json::obj([("code", Json::str("cancelled")), ("message", Json::str("the job was cancelled"))])),
        "failed" => ("failed", Json::obj([("code", Json::str("generation_failed")), ("message", Json::str(job.error.as_deref().unwrap_or("failed")))])),
        s => (s, Json::Null),
    };
    let r = |k: &str| job.result.get(k).cloned().unwrap_or(Json::Null);
    Json::obj([
        ("id", Json::str(&job.id)),
        ("object", Json::str("model3d")),
        ("model", Json::str(&job.model)),
        ("status", Json::str(status)),
        ("progress", Json::Int(job.progress.floor() as i64)),
        ("stage", Json::str(&job.stage)),
        ("created_at", Json::Int(job.created_at as i64)),
        ("completed_at", job.completed_at.map_or(Json::Null, |t| Json::Int(t as i64))),
        ("seed", job.request.get("seed").cloned().unwrap_or(Json::Null)),
        ("resolution", job.request.get("resolution").cloned().unwrap_or(Json::Null)),
        ("format", Json::str("glb")),
        ("faces", r("faces")),
        ("vertices", r("vertices")),
        ("bytes", r("bytes")),
        ("matte", r("matte")),
        ("upscaled", r("upscaled")),
        ("seconds_taken", r("seconds")),
        ("error", error),
    ])
}

/// 3D models from a picture as asynchronous jobs: create, list, get, cancel, delete,
/// download the GLB (`/content`) and see the picture as it was cut out (`/input`).
fn model3d_openai(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream, method: &str, rest: &str, trusted: bool) -> io::Result<bool> {
    let parts: Vec<&str> = rest.trim_start_matches('/').split('/').filter(|p| !p.is_empty()).collect();
    let model = |id: &str| studio.media.get(id).filter(|j| j.kind == Kind::Model3d);
    match (method, parts.as_slice()) {
        ("POST", []) => send(w, parse_body(req).and_then(|b| {
            let cfg = studio.config();
            let scratch = scratch_for(studio, req, Some(&b));
            let out = scratch.clone().unwrap_or_else(|| studio.output_root());
            let (request, name, label) = crate::media::model3d::model3d_request(&cfg, &studio.root, &media::day_dir(&out, "3d"), &b, trusted).map_err(|e| {
                if let Some(s) = &scratch {
                    let _ = std::fs::remove_dir_all(s);
                }
                fail(400, e)
            })?;
            let job = studio.media.submit(Kind::Model3d, request, name, label, 1, 0.0, keep_jobs(&cfg), scratch);
            Ok(Reply { status: 200, body: model3d_object(&job) })
        })),
        ("GET", []) => {
            let limit = req.query("limit").and_then(|l| l.parse::<usize>().ok()).unwrap_or(20).clamp(1, 100);
            let models: Vec<Job> = studio.media.list().into_iter().filter(|j| j.kind == Kind::Model3d).collect();
            let has_more = models.len() > limit;
            let data: Vec<Json> = models.iter().take(limit).map(model3d_object).collect();
            let id = |i: Option<&Json>| i.and_then(|v| v.get("id")).cloned().unwrap_or(Json::Null);
            json_reply(w, 200, &Json::obj([
                ("object", Json::str("list")),
                ("first_id", id(data.first())),
                ("last_id", id(data.last())),
                ("has_more", Json::Bool(has_more)),
                ("data", Json::Arr(data)),
            ]))
        }
        ("GET", [id]) => send(w, model(id).map(|j| Reply { status: 200, body: model3d_object(&j) }).ok_or_else(|| fail(404, "no such 3D model"))),
        ("DELETE", [id]) => {
            let deleted = model(id).is_some() && studio.media.remove(id);
            send(w, Ok(Reply { status: if deleted { 200 } else { 404 }, body: Json::obj([("id", Json::str(*id)), ("object", Json::str("model3d.deleted")), ("deleted", Json::Bool(deleted))]) }))
        }
        ("POST", [id, "cancel"]) => {
            let cancelled = model(id).is_some() && studio.media.cancel(id);
            send(w, Ok(Reply { status: if cancelled { 200 } else { 404 }, body: Json::obj([("id", Json::str(*id)), ("cancelled", Json::Bool(cancelled))]) }))
        }
        ("GET", [id, what]) if *what == "content" || *what == "input" => {
            let Some(job) = model(id) else { return send(w, Err(fail(404, "no such 3D model"))) };
            if job.status != "completed" {
                return send(w, Err(fail(409, format!("the 3D model is {}", job.status))));
            }
            let file = if *what == "content" { job.files.first().cloned() } else { job.preview.clone() };
            match file.filter(|f| f.is_file()) {
                Some(f) => serve_file(w, &f, true, req.header("range")),
                None => send(w, Err(fail(404, "the file is gone"))),
            }
        }
        _ => send(w, Err(fail(405, format!("{method} is not supported here")))),
    }
}

/// Saved voices: list, design and save, show, sample clip, delete.
fn voices(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream, rest: &str) -> io::Result<bool> {
    let cfg = studio.config();
    let dir = crate::media::speech::voices_dir(&cfg, &studio.root);
    let parts: Vec<String> = rest.split('/').filter(|s| !s.is_empty()).map(oaiy_engine::http::percent_decode).collect();
    let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
    match (req.method.as_str(), parts.as_slice()) {
        ("GET", []) => json_reply(w, 200, &Json::obj([("object", Json::str("list")), ("data", Json::Arr(crate::media::speech::list(&dir)))])),
        ("POST", []) => {
            let made = create_voice(studio, req, &dir, Some(w));
            send(w, made)
        }
        ("GET", [name]) => match crate::media::speech::get(&dir, name) {
            Some(v) => json_reply(w, 200, &v),
            None => send(w, Err(fail(404, format!("no voice named {name}")))),
        },
        ("GET", [name, "sample"]) => {
            let clip = crate::media::speech::sample_file(&dir, name);
            if crate::media::speech::valid_name(name) && clip.is_file() {
                serve_file(w, &clip, false, req.header("range"))
            } else {
                send(w, Err(fail(404, format!("no sample for {name}"))))
            }
        }
        ("DELETE", [name]) => {
            if crate::media::speech::remove(&dir, name) {
                json_reply(w, 200, &Json::obj([("id", Json::str(*name)), ("object", Json::str("voice.deleted")), ("deleted", Json::Bool(true))]))
            } else {
                send(w, Err(fail(404, format!("no voice named {name}"))))
            }
        }
        _ => send(w, Err(fail(405, "voices: GET (list), POST (save one), GET/DELETE {name}, GET {name}/sample"))),
    }
}

/// Design a voice from a description and save it under its name, or, with
/// `keep: false` (and always in incognito), hand it back instead: the voice
/// and its sample clip, for the caller to keep and send with each request
/// (`voice` as that object), with nothing left here.
fn create_voice(studio: &Arc<Studio>, req: &Request, dir: &std::path::Path, caller: Option<&TcpStream>) -> Result<Reply, Reply> {
    let body = parse_body(req)?;
    let incognito = incognito_mode(studio) || incognito_header(req) || body.get("incognito").and_then(Json::as_bool) == Some(true);
    let keep = match body.get("keep").and_then(Json::as_bool) {
        Some(true) if incognito => return Err(fail(400, "incognito keeps nothing, so voices are not saved here; send keep: false to have the voice handed back instead")),
        Some(k) => k,
        None => !incognito,
    };
    let name = body.get("name").and_then(Json::as_str).unwrap_or("").trim().to_string();
    if keep && crate::media::speech::get(dir, &name).is_some() && body.get("replace").and_then(Json::as_bool) != Some(true) {
        return Err(fail(409, format!("a voice named {name} already exists; delete it first, or send replace: true")));
    }
    let cfg = studio.config();
    let private = incognito || !keep;
    let scratch = scratch_for(studio, req, Some(&body)).or_else(|| {
        private.then(|| studio.output_root().join(".incognito").join(crate::util::random_id("")))
    });
    let out = scratch.clone().unwrap_or_else(|| studio.output_root());
    let (request, model, label) = crate::media::speech::voice_request(&cfg, &studio.root, &media::day_dir(&out, "voices"), &body).map_err(|e| {
        if let Some(s) = &scratch {
            let _ = std::fs::remove_dir_all(s);
        }
        fail(400, e)
    })?;
    let job = studio.media.submit(Kind::Speech, request, model, format!("voice: {label}"), 1, 0.0, keep_jobs(&cfg), scratch);
    let done = match wait_for_caller(studio, &job.id, SPEECH_WAIT, caller) {
        Some(done) => done,
        None => {
            if private {
                studio.media.remove(&job.id);
            }
            return Err(fail(500, "the job disappeared"));
        }
    };
    if done.status != "completed" {
        if private {
            studio.media.remove(&done.id);
        }
        return Err(fail(if done.status == "in_progress" { 504 } else { 500 }, done.error.unwrap_or_else(|| format!("voice job {}", done.status))));
    }
    let path = |k: &str| done.result.get(k).and_then(Json::as_str).map(std::path::PathBuf::from).ok_or_else(|| fail(500, format!("the voice job returned no {k}")));
    if !keep {
        let handed = path("voice_file")
            .and_then(|vf| path("path").map(|p| (vf, p)))
            .and_then(|(vf, p)| crate::media::speech::hand_back(&label, &vf, &p).map_err(|e| fail(500, e)));
        studio.media.remove(&done.id);
        return handed.and_then(ok);
    }
    let voice = crate::media::speech::keep(dir, &label, &path("voice_file")?, &path("path")?).map_err(|e| fail(500, e))?;
    // Its files have moved into the voices folder; the job has nothing left to show.
    studio.media.remove(&done.id);
    ok(voice)
}

/// Whether the caller on `stream` has hung up (its end closed or reset): nothing more is due from it once its request is
/// read, so anything but "nothing yet" says it has gone. (Asked of the connection itself, never of a duplicate: on
/// Windows one goes to whatever process is started meanwhile, as `oaiy_engine::http::serve_gated` has it.)
fn caller_gone(stream: &TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return false;
    }
    let mut byte = [0u8; 1];
    let gone = match stream.peek(&mut byte) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) => !matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted),
    };
    let _ = stream.set_nonblocking(false);
    gone
}

/// Wait for job `id` as `Media::wait` does, but cancel it when its caller hangs up (a flow stopped mid-picture): the
/// GPU is not held for a picture nobody will take.
fn wait_for_caller(studio: &Studio, id: &str, limit: Duration, caller: Option<&TcpStream>) -> Option<media::Job> {
    let Some(caller) = caller else { return studio.media.wait(id, limit) };
    let until = std::time::Instant::now() + limit;
    loop {
        let left = until.saturating_duration_since(std::time::Instant::now());
        let job = studio.media.wait(id, left.min(Duration::from_millis(500)))?;
        if job.finished() || left.is_zero() {
            return Some(job);
        }
        if caller_gone(caller) {
            studio.media.cancel(id);
            studio.log.push(format!("{} job {id} cancelled: its caller hung up", job.kind.name()));
            return studio.media.wait(id, Duration::from_secs(30));
        }
    }
}

/// OpenAI Images: generate, wait, and answer with base64 PNGs or URLs. `caller`: the connection asking, whose hanging
/// up cancels the job.
fn images_openai(studio: &Arc<Studio>, req: &Request, body: Json, trusted: bool, scratch: Option<PathBuf>, caller: Option<&TcpStream>) -> Result<Reply, Reply> {
    if req.method != "POST" {
        return Err(fail(405, "use POST"));
    }
    check_image_body(&body)?;
    let format = body.get("response_format").and_then(Json::as_str).unwrap_or("b64_json");
    let job = submit_image(studio, &body, trusted || multipart(req), scratch)?;
    let done = wait_for_caller(studio, &job.id, IMAGE_WAIT, caller).ok_or_else(|| fail(500, "the job disappeared"))?;
    if done.status != "completed" {
        if done.incognito {
            // Still running after the wait: stop it too, or its scratch folder
            // would vanish under a worker nobody can cancel any more.
            if done.finished() {
                studio.media.purge(&done.id);
            } else {
                studio.media.remove(&done.id);
            }
        }
        return Err(fail(if done.status == "in_progress" { 504 } else { 500 }, done.error.unwrap_or_else(|| format!("image job {}", done.status))));
    }
    let root = studio.output_root();
    let base = public_base(studio, req);
    let records: Vec<Json> = done.result.get("data").and_then(Json::as_array).map(<[Json]>::to_vec).unwrap_or_default();
    let mut data = Vec::new();
    for (i, file) in done.files.iter().enumerate() {
        let item = if format == "url" {
            let url = media::file_url(&root, file).ok_or_else(|| fail(500, "output outside the output root"))?;
            ("url", Json::str(format!("{base}{url}")))
        } else {
            let bytes = std::fs::read(file).map_err(|e| fail(500, format!("reading {}: {e}", file.display())))?;
            ("b64_json", Json::str(base64_encode(&bytes)))
        };
        let mut fields = vec![(item.0.to_string(), item.1), ("revised_prompt".to_string(), Json::str(&done.prompt))];
        // (what made it, for a flow or an app to keep: a reference to its file, never its path; none for incognito)
        if !done.incognito {
            fields.push(("oaiy".into(), provenance(&done, records.get(i), media::file_url(&root, file).map(|u| format!("{base}{u}")))));
        }
        data.push(Json::Obj(fields));
    }
    // Incognito images returned inline exist nowhere else now; URLs stay
    // fetchable until the job expires (ten minutes).
    if done.incognito && format != "url" {
        studio.media.purge(&done.id);
    }
    ok(Json::obj([
        ("created", Json::Int(now() as i64)),
        ("data", Json::Arr(data)),
        ("output_format", Json::str("png")),
        ("size", Json::str(&done.size)),
        ("model", Json::str(&done.model)),
    ]))
}

/// A picture's provenance in an images answer: its job, its file's URL, the model, the worker's own record of it
/// (seed, steps, size and the like: its paths left out) and how long each stage took
/// (`{job, file, model, seed, ..., timings}`).
fn provenance(job: &media::Job, record: Option<&Json>, file: Option<String>) -> Json {
    const KEPT: [&str; 13] = ["seed", "steps", "cfg", "shift", "width", "height", "architecture", "distilled", "uncond_skip_layers", "negative_prompt", "sampling_seconds", "decode_seconds", "noise_generator"];
    let mut fields = vec![("job".to_string(), Json::str(&job.id)), ("file".to_string(), file.map_or(Json::Null, Json::str)), ("model".to_string(), Json::str(&job.model))];
    if let Some(r) = record {
        fields.extend(KEPT.iter().filter_map(|k| r.get(k).map(|v| (k.to_string(), v.clone()))));
    }
    fields.push(("timings".into(), job.timings()));
    Json::Obj(fields)
}

/// A picture's background removed, or the picture made larger: wait, and answer
/// as OpenAI Images does, with a base64 PNG or a URL.
fn picture_openai(studio: &Arc<Studio>, req: &Request, body: Json, trusted: bool, op: crate::media::picture::Op, caller: Option<&TcpStream>) -> Result<Reply, Reply> {
    if req.method != "POST" {
        return Err(fail(405, "use POST"));
    }
    let format = body.get("response_format").and_then(Json::as_str).unwrap_or("b64_json");
    if !matches!(format, "b64_json" | "url") {
        return Err(fail(400, "response_format must be b64_json or url"));
    }
    let cfg = studio.config();
    let scratch = scratch_for(studio, req, Some(&body));
    let root = scratch.clone().unwrap_or_else(|| studio.output_root());
    let (request, model, label) = crate::media::picture::picture_request(&cfg, &studio.root, &root, &body, trusted, op).map_err(|e| {
        if let Some(s) = &scratch {
            let _ = std::fs::remove_dir_all(s);
        }
        fail(400, e)
    })?;
    let job = studio.media.submit(Kind::Picture, request, model, label, 1, 0.0, keep_jobs(&cfg), scratch);
    let done = wait_for_caller(studio, &job.id, IMAGE_WAIT, caller).ok_or_else(|| fail(500, "the job disappeared"))?;
    if done.status != "completed" {
        if done.incognito {
            if done.finished() {
                studio.media.purge(&done.id);
            } else {
                studio.media.remove(&done.id);
            }
        }
        return Err(fail(if done.status == "in_progress" { 504 } else { 500 }, done.error.unwrap_or_else(|| format!("picture job {}", done.status))));
    }
    let file = done.files.first().ok_or_else(|| fail(500, "the job made no picture"))?;
    let item = if format == "url" {
        let url = media::file_url(&studio.output_root(), file).ok_or_else(|| fail(500, "output outside the output root"))?;
        ("url", Json::str(format!("{}{url}", public_base(studio, req))))
    } else {
        let bytes = std::fs::read(file).map_err(|e| fail(500, format!("reading {}: {e}", file.display())))?;
        ("b64_json", Json::str(base64_encode(&bytes)))
    };
    if done.incognito && format != "url" {
        studio.media.purge(&done.id);
    }
    let int = |k: &str| done.result.get(k).cloned().unwrap_or(Json::Null);
    ok(Json::obj([
        ("created", Json::Int(now() as i64)),
        ("data", Json::Arr(vec![Json::obj([item])])),
        ("output_format", Json::str("png")),
        ("width", int("width")),
        ("height", int("height")),
        ("size", Json::str(format!("{}x{}", crate::util::int_or(&done.result, "width", 0), crate::util::int_or(&done.result, "height", 0)))),
        ("model", Json::str(&done.model)),
        ("seconds_taken", int("seconds")),
    ]))
}

fn submit_image(studio: &Arc<Studio>, body: &Json, allow_local: bool, scratch: Option<PathBuf>) -> Result<Job, Reply> {
    let cfg = studio.config();
    let root = scratch.clone().unwrap_or_else(|| studio.output_root());
    let prepared = media::image_request(&cfg, &studio.root, &root, body, allow_local);
    let (request, model, size, n) = prepared.map_err(|e| {
        if let Some(s) = &scratch {
            let _ = std::fs::remove_dir_all(s);
        }
        fail(400, e)
    })?;
    // (`release`: its models let go as soon as it is done, set atomically before waking the runner)
    let release = body.get("release").and_then(Json::as_bool) == Some(true);
    let job = studio.media.submit_with_release(Kind::Image, request, model, size, n, 0.0, keep_jobs(&cfg), scratch, release);
    Ok(job)
}

fn submit_video(studio: &Arc<Studio>, body: &Json, trusted: bool, scratch: Option<PathBuf>) -> Result<Job, Reply> {
    let cfg = studio.config();
    let root = scratch.clone().unwrap_or_else(|| studio.output_root());
    let prepared = media::video_request(&cfg, &studio.root, &root, body, trusted);
    let (request, model, size, seconds) = prepared.map_err(|e| {
        if let Some(s) = &scratch {
            let _ = std::fs::remove_dir_all(s);
        }
        fail(400, e)
    })?;
    Ok(studio.media.submit(Kind::Video, request, model, size, 1, seconds, keep_jobs(&cfg), scratch))
}

fn submit_video_upscale(studio: &Arc<Studio>, body: &Json, trusted: bool, scratch: Option<PathBuf>) -> Result<Job, Reply> {
    let cfg = studio.config();
    let root = scratch.clone().unwrap_or_else(|| studio.output_root());
    let job_file = match body.get("video_id").and_then(Json::as_str).map(str::trim).filter(|s| !s.is_empty()) {
        Some(id) => {
            let Some(prev) = studio.media.get(id).filter(|j| j.kind == Kind::Video) else {
                if let Some(s) = &scratch {
                    let _ = std::fs::remove_dir_all(s);
                }
                return Err(fail(404, format!("no such video {id}")));
            };
            if prev.status != "completed" {
                if let Some(s) = &scratch {
                    let _ = std::fs::remove_dir_all(s);
                }
                return Err(fail(409, format!("video {id} is {}", prev.status)));
            }
            Some(prev.files.first().cloned().ok_or_else(|| fail(404, "the referenced video file is gone"))?)
        }
        None => None,
    };
    let prepared = media::video_upscale_request(&cfg, &studio.root, &root, body, trusted, job_file);
    let (request, model, size, seconds) = prepared.map_err(|e| {
        if let Some(s) = &scratch {
            let _ = std::fs::remove_dir_all(s);
        }
        fail(400, e)
    })?;
    Ok(studio.media.submit(Kind::Video, request, model, size, 1, seconds, keep_jobs(&cfg), scratch))
}

fn keep_jobs(cfg: &Json) -> usize {
    cfg.get("media").map_or(200, |m| int_or(m, "keep_jobs", 200)).clamp(1, 100_000) as usize
}

/// Where clients reach this gateway: `gateway.public_url`, else the Host they used.
pub fn public_base(studio: &Studio, req: &Request) -> String {
    let cfg = studio.config();
    let configured = cfg.get("gateway").map_or("", |g| str_or(g, "public_url", "")).trim_end_matches('/').to_string();
    if !configured.is_empty() {
        return configured;
    }
    format!("http://{}", req.header("host").unwrap_or("127.0.0.1"))
}

/// A job as an OpenAI video object.
pub fn video_object(job: &Job) -> Json {
    let (status, error) = match job.status.as_str() {
        "cancelled" => ("failed", Json::obj([("code", Json::str("cancelled")), ("message", Json::str("the job was cancelled"))])),
        "failed" => ("failed", Json::obj([("code", Json::str("generation_failed")), ("message", Json::str(job.error.as_deref().unwrap_or("failed")))])),
        s => (s, Json::Null),
    };
    let clip = job.clip_seconds();
    let seconds = if clip.fract().abs() < 0.05 { format!("{}", clip.round() as i64) } else { format!("{:.1}", clip) };
    Json::obj([
        ("id", Json::str(&job.id)),
        ("object", Json::str("video")),
        ("model", Json::str(&job.model)),
        ("status", Json::str(status)),
        ("progress", Json::Int(job.progress.floor() as i64)),
        ("created_at", Json::Int(job.created_at as i64)),
        ("completed_at", job.completed_at.map_or(Json::Null, |t| Json::Int(t as i64))),
        ("expires_at", Json::Null),
        ("prompt", Json::str(&job.prompt)),
        ("seconds", Json::str(seconds)),
        ("size", Json::str(&job.size)),
        ("remixed_from_video_id", Json::Null),
        ("error", error),
    ])
}

fn videos_openai(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream, method: &str, rest: &str, trusted: bool) -> io::Result<bool> {
    let parts: Vec<&str> = rest.trim_start_matches('/').split('/').filter(|p| !p.is_empty()).collect();
    let video = |id: &str| studio.media.get(id).filter(|j| j.kind == Kind::Video);
    match (method, parts.as_slice()) {
        ("POST", []) => send(w, parse_body(req).and_then(|b| {
            let scratch = scratch_for(studio, req, Some(&b));
            submit_video(studio, &b, trusted, scratch)
        }).map(|j| Reply { status: 200, body: video_object(&j) })),
        ("POST", ["upscale"]) => send(w, parse_body(req).and_then(|b| {
            let scratch = scratch_for(studio, req, Some(&b));
            submit_video_upscale(studio, &b, trusted, scratch)
        }).map(|j| Reply { status: 200, body: video_object(&j) })),
        ("GET", []) => {
            let limit = req.query("limit").and_then(|l| l.parse::<usize>().ok()).unwrap_or(20).clamp(1, 100);
            let videos: Vec<Job> = studio.media.list().into_iter().filter(|j| j.kind == Kind::Video).collect();
            let has_more = videos.len() > limit;
            let data: Vec<Json> = videos.iter().take(limit).map(video_object).collect();
            let id = |i: Option<&Json>| i.and_then(|v| v.get("id")).cloned().unwrap_or(Json::Null);
            json_reply(w, 200, &Json::obj([
                ("object", Json::str("list")),
                ("first_id", id(data.first())),
                ("last_id", id(data.last())),
                ("has_more", Json::Bool(has_more)),
                ("data", Json::Arr(data)),
            ]))
        }
        ("GET", [id]) => send(w, video(id).map(|j| Reply { status: 200, body: video_object(&j) }).ok_or_else(|| fail(404, "no such video"))),
        ("DELETE", [id]) => {
            let deleted = video(id).is_some() && studio.media.remove(id);
            send(w, Ok(Reply { status: if deleted { 200 } else { 404 }, body: Json::obj([("id", Json::str(*id)), ("object", Json::str("video.deleted")), ("deleted", Json::Bool(deleted))]) }))
        }
        // (as a song's or a sound's: the render stops and the GPU is let go; a flow's Stop sends it)
        ("POST", [id, "cancel"]) => {
            let cancelled = video(id).is_some() && studio.media.cancel(id);
            send(w, Ok(Reply { status: if cancelled { 200 } else { 404 }, body: Json::obj([("id", Json::str(*id)), ("cancelled", Json::Bool(cancelled))]) }))
        }
        ("GET", [id, "content"]) => {
            let Some(job) = video(id) else { return send(w, Err(fail(404, "no such video"))) };
            if job.status != "completed" {
                return send(w, Err(fail(409, format!("the video is {}", job.status))));
            }
            let file = match req.query("variant").as_deref().unwrap_or("video") {
                "video" => job.files.first().cloned(),
                "thumbnail" => job.preview.clone(),
                other => return send(w, Err(fail(400, format!("variant {other} is not available (video or thumbnail)")))),
            };
            match file.filter(|f| f.is_file()) {
                Some(f) => serve_file(w, &f, true, req.header("range")),
                None => send(w, Err(fail(404, "the file is gone"))),
            }
        }
        _ => send(w, Err(fail(405, format!("{method} is not supported here")))),
    }
}

/// oaiy-llm-server's asynchronous job API.
fn oaiy_jobs(studio: &Arc<Studio>, req: &Request, kind: Kind, rest: &str, trusted: bool) -> Result<Reply, Reply> {
    let latest = || match req.query("id") {
        Some(id) => studio.media.get(&id).filter(|j| j.kind == kind),
        None => studio.media.list().into_iter().find(|j| j.kind == kind),
    };
    match (req.method.as_str(), rest) {
        ("POST", "") => {
            let body = parse_body(req)?;
            let scratch = scratch_for(studio, req, Some(&body));
            let job = if kind == Kind::Image { submit_image(studio, &body, trusted, scratch)? } else { submit_video(studio, &body, trusted, scratch)? };
            Ok(Reply {
                status: 202,
                body: Json::obj([
                    ("id", Json::str(&job.id)),
                    ("state", Json::str("queued")),
                    ("status_url", Json::str(format!("{}/status?id={}", req.route().trim_end_matches('/'), job.id))),
                ]),
            })
        }
        ("GET", "/status") => {
            let job = latest();
            ok(Json::obj([
                ("configured", Json::Bool(true)),
                ("job", job.map_or(Json::Null, |j| {
                    let state = match j.status.as_str() { "in_progress" => "running", s => s };
                    Json::obj([
                        ("id", Json::str(&j.id)),
                        ("kind", Json::str(j.kind.name())),
                        ("state", Json::str(state)),
                        ("progress", Json::obj([("percent", Json::Num(j.progress)), ("stage", Json::str(&j.stage))])),
                        ("result", j.result.clone()),
                        ("error", j.error.as_ref().map_or(Json::Null, Json::str)),
                    ])
                })),
            ]))
        }
        ("POST", "/cancel") => {
            let job = match req.query("id") {
                Some(id) => studio.media.get(&id).filter(|j| j.kind == kind),
                None => studio.media.list().into_iter().find(|j| j.kind == kind && !j.finished()),
            };
            let cancelled = job.is_some_and(|j| studio.media.cancel(&j.id));
            ok(Json::obj([("cancelled", Json::Bool(cancelled))]))
        }
        _ => Err(fail(404, format!("no route {} {}", req.method, req.route()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutrino_converts_effort_and_preserves_streams_tools_and_explicit_settings() {
        let llm = Json::parse(br#"{"max_tokens":1024,"temperature":0.7,"top_p":0.9}"#).unwrap();
        let convert = |body: &[u8]| Json::parse(&neutrino_request(body, &llm).unwrap()).unwrap();
        let body = br#"{"model":"alias","reasoning_effort":25,"stream":true,"temperature":0,
            "messages":[{"role":"tool","content":"done","tool_call_id":"42"}],
            "tools":[{"type":"function","function":{"name":"lookup"}}]}"#;
        let original = Json::parse(body).unwrap();
        let mapped = convert(body);
        for key in ["messages", "stream", "tools", "temperature"] {
            assert_eq!(original.get(key), mapped.get(key));
        }
        assert_eq!(str_or(&mapped, "model", ""), "neutrino-2");
        assert_eq!(mapped.get("reasoning_effort").and_then(Json::as_f64), Some(0.25));
        assert_eq!(int_or(&mapped, "max_tokens", 0), 1024);
        assert_eq!(mapped.get("top_p"), llm.get("top_p"));
        let max = convert(br#"{"reasoning_effort":"max","max_completion_tokens":18}"#);
        assert!(max.get("max_tokens").is_none());
        assert_eq!(str_or(&max, "reasoning_effort", ""), "xhigh");
        assert_eq!(str_or(&convert(b"{}"), "reasoning_effort", ""), "none");
        assert_eq!(int_or(&convert(br#"{"thinking":{"budget_tokens":140}}"#), "thinking_budget", 0), 140);
        assert!(neutrino_request(b"[]", &llm).is_none());
    }

    fn routes() -> Vec<Json> {
        crate::config::default_json().get("gateway").unwrap().get("routes").unwrap().as_array().unwrap().to_vec()
    }

    #[test]
    fn routes_match_by_method_and_own_their_subpaths() {
        let r = routes();
        let m = route(&r, "POST", "/v1/chat/completions").unwrap();
        assert_eq!(m.target, "chat");
        assert!(route(&r, "GET", "/v1/chat/completions").is_none());
        let v = route(&r, "GET", "/v1/videos/video_abc/content").unwrap();
        assert_eq!((v.target.as_str(), v.rest.as_str()), ("videos", "/video_abc/content"));
        assert_eq!(route(&r, "DELETE", "/v1/videos/x").unwrap().rest, "/x");
        assert_eq!(route(&r, "GET", "/files/images/a.png").unwrap().target, "files");
        // (a picture handed to the engines is posted to the files' route itself)
        let up = route(&r, "POST", "/files").unwrap();
        assert_eq!((up.target.as_str(), up.rest.as_str()), ("files", ""));
        assert!(route(&r, "POST", "/v1/videosx").is_none());
        assert!(route(&r, "POST", "/v1/chat/completions/extra").is_none());
        // Custom paths and dialects come from the table.
        let custom = vec![Json::parse(br#"{"path":"/api/gen","method":"POST","target":"images","spec":"oaiy"}"#).unwrap()];
        let m = route(&custom, "GET", "/api/gen/status").unwrap();
        assert_eq!((m.spec.as_str(), m.rest.as_str()), ("oaiy", "/status"));
        let disabled = vec![Json::parse(br#"{"path":"/x","method":"POST","target":"chat","enabled":false}"#).unwrap()];
        assert!(route(&disabled, "POST", "/x").is_none());
        // 3D model jobs own their sub-paths, and listing them is a GET on the route itself.
        let m = route(&r, "GET", "/v1/3d/models/m3d_abc/content").unwrap();
        assert_eq!((m.target.as_str(), m.rest.as_str()), ("model3d", "/m3d_abc/content"));
        assert_eq!(route(&r, "GET", "/v1/3d/models").unwrap().target, "model3d");
        assert_eq!(route(&r, "POST", "/v1/3d/models/m3d_abc/cancel").unwrap().rest, "/m3d_abc/cancel");
    }

    /// A stand-in for a language-model server on a loopback port: every request's head and body are kept, and
    /// answered with `answer`'s bytes, written whole before the connection closes (as tinygrad's server ends a
    /// reply: no length, the connection closed). Dropped: nothing listens there any more.
    struct StandIn {
        addr: String,
        seen: Arc<std::sync::Mutex<Vec<(String, Vec<u8>)>>>,
        stop: Arc<std::sync::atomic::AtomicBool>,
    }

    impl StandIn {
        fn new(answer: &'static str) -> StandIn {
            use std::io::{BufRead, BufReader, Read, Write};
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap().to_string();
            let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
            let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let (kept, stopped) = (Arc::clone(&seen), Arc::clone(&stop));
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    if stopped.load(std::sync::atomic::Ordering::SeqCst) {
                        return;
                    }
                    let Ok(stream) = stream else { continue };
                    // (no duplicate to write to: a process another test starts meanwhile would hold it open)
                    let mut reader = BufReader::new(stream);
                    let (mut head, mut length) = (String::new(), 0usize);
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                            break;
                        }
                        if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            length = n.trim().parse().unwrap_or(0);
                        }
                        head.push_str(&line);
                    }
                    let mut body = vec![0; length];
                    let _ = reader.read_exact(&mut body);
                    kept.lock().unwrap().push((head, body));
                    let _ = reader.get_mut().write_all(answer.as_bytes());
                }
            });
            StandIn { addr, seen, stop }
        }

        fn requests(&self) -> Vec<(String, Json)> {
            self.seen.lock().unwrap().iter().map(|(head, body)| (head.clone(), Json::parse(body).unwrap_or(Json::Null))).collect()
        }
    }

    impl Drop for StandIn {
        fn drop(&mut self) {
            self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
            let _ = std::net::TcpStream::connect(&self.addr);
        }
    }

    /// A chat request as a client of the gateway sends it: the reply's status, its type and its body.
    fn chat(studio: &Arc<Studio>, body: &str) -> (u16, String, String) {
        ask(studio, "chat", body)
    }

    /// A request for the gateway's `target` (`chat` or `completions`), likewise.
    fn ask(studio: &Arc<Studio>, target: &'static str, body: &str) -> (u16, String, String) {
        ask_with(studio, target, &[], body)
    }

    /// The same, with `more` headers.
    fn ask_with(studio: &Arc<Studio>, target: &'static str, more: &[(&str, &str)], body: &str) -> (u16, String, String) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let served = Arc::clone(studio);
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            oaiy_engine::http::serve(stream, |req, w| handle(&served, req, w, Matched { target: target.into(), spec: "openai".into(), rest: String::new() }, true));
        });
        let headers = [&[("Content-Type", "application/json")], more].concat();
        let reply = fetch(&addr, "POST", "/v1/whatever-the-route-is", &headers, body.as_bytes(), Duration::from_secs(900)).unwrap();
        let (status, kind) = (reply.status, reply.header("content-type").unwrap_or("").to_string());
        (status, kind, String::from_utf8_lossy(&reply.body(8 << 20).unwrap()).into_owned())
    }

    /// As tinygrad's server streams a reply, and as OAIY's own engine answers one whole.
    const TINYGRAD_SAYS: &str = "HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n\r\ndata: {\"choices\": [{\"index\": 0, \"delta\": {\"content\": \"from the eGPU\"}}]}\n\ndata: [DONE]\n\n";
    const ENGINE_SAYS: &str = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 32\r\nConnection: close\r\n\r\n{\"answered\": \"on this computer\"}";

    fn egpu_studio(root: &std::path::Path, stands_in: &str) -> Arc<Studio> {
        let cfg = format!(
            r#"{{"llm": {{"enabled": true, "temperature": 0.7, "max_tokens": 256, "server": "no-such/oaiy-llm-server", "server_webgpu": "no-such/oaiy-llm-server-webgpu",
                "egpu": {{"enabled": true, "fallback_model": "{stands_in}"}},
                "models": [{{"name": "big", "path": "big.gguf", "egpu": true}}, {{"name": "small", "path": "small.gguf"}}]}},
                "media": {{"llm_policy": "coexist"}}}}"#
        );
        Arc::new(Studio::for_test(root, Json::parse(cfg.as_bytes()).unwrap()))
    }

    /// A picture for a model on the card, where the card runs OAIY's own engine: that engine's to answer (it reads
    /// pictures, or says its model has no vision), not this computer's, which would load the model here to say so.
    #[test]
    fn a_picture_for_a_model_on_the_egpu_goes_to_oaiys_own_engine_there() {
        let root = std::env::temp_dir();
        let mut cfg = egpu_studio(&root, "small").config();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["llm", "egpu"]).unwrap(), "engine", Json::str("webgpu"));
        let studio = Arc::new(Studio::for_test(&root, cfg));
        let (card, engine) = (StandIn::new(TINYGRAD_SAYS), StandIn::new(ENGINE_SAYS));
        studio.egpu.adopt(&card.addr, "sk-egpu-test", "big", None);
        studio.llm.adopt(&engine.addr, "sk-studio-test");
        let picture = r#"{"model": "big", "stream": true, "messages": [{"role": "user", "content": [{"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]}"#;
        let (status, _, body) = chat(&studio, picture);
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("from the eGPU"), "{body}");
        assert_eq!(card.requests().len(), 1);
        assert!(engine.requests().is_empty(), "this computer's engine was not asked");
    }

    #[test]
    fn a_chat_with_a_model_on_the_egpu_is_answered_by_tinygrads_server_and_the_others_by_this_computers() {
        let root = std::env::temp_dir();
        let studio = egpu_studio(&root, "small");
        let (tinygrad, engine) = (StandIn::new(TINYGRAD_SAYS), StandIn::new(ENGINE_SAYS));
        studio.egpu.adopt(&tinygrad.addr, "sk-egpu-test", "big", None);
        studio.llm.adopt(&engine.addr, "sk-studio-test");
        // The eGPU's model: tinygrad's server, with its key, OAIY's name for the model, and the settings tinygrad
        // would otherwise decide differently. Its stream, which says no length and ends by closing, arrives whole.
        let (status, kind, body) = chat(&studio, r#"{"model": "big", "stream": true, "messages": [{"role": "user", "content": "hi"}]}"#);
        assert_eq!((status, kind.as_str()), (200, "text/event-stream"));
        assert!(body.contains("from the eGPU") && body.trim_end().ends_with("data: [DONE]"), "{body}");
        let sent = tinygrad.requests();
        assert_eq!(sent.len(), 1);
        assert!(sent[0].0.starts_with("POST /v1/chat/completions ") && sent[0].0.contains("Authorization: Bearer sk-egpu-test"), "{}", sent[0].0);
        assert_eq!(sent[0].1.get("model").and_then(Json::as_str), Some("big"));
        assert_eq!(sent[0].1.get("temperature").and_then(Json::as_f64), Some(0.7));
        assert_eq!(sent[0].1.get("max_tokens").and_then(Json::as_i64), Some(256));
        assert!(engine.requests().is_empty(), "this computer's engine was not asked");
        // Whether to think first, which tinygrad's server reads from no request: said beside each, as OAIY's own
        // engine would decide it (not unless asked).
        assert!(sent[0].0.contains("X-OAIY-Thinking: 0"), "{}", sent[0].0);
        assert_eq!(chat(&studio, r#"{"model": "big", "reasoning_effort": "low", "messages": [{"role": "user", "content": "hi"}]}"#).0, 200);
        assert!(tinygrad.requests()[1].0.contains("X-OAIY-Thinking: 1"));
        // Another model: this computer's engine, as it was sent.
        let (status, _, body) = chat(&studio, r#"{"model": "small", "messages": [{"role": "user", "content": "hi"}]}"#);
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("on this computer"));
        assert_eq!(engine.requests().last().unwrap().1.get("model").and_then(Json::as_str), Some("small"));
        assert_eq!(engine.requests().last().unwrap().1.get("temperature"), None);
        // A picture, which tinygrad's server does not read: this computer's engine, with the model that stands in.
        let picture = r#"{"model": "big", "messages": [{"role": "user", "content": [{"type": "text", "text": "what is this"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]}]}"#;
        assert_eq!(chat(&studio, picture).0, 200);
        assert_eq!(engine.requests().last().unwrap().1.get("model").and_then(Json::as_str), Some("small"));
        // And a plain completion, which tinygrad's server does not answer: likewise.
        assert_eq!(ask(&studio, "completions", r#"{"model": "big", "prompt": "Once"}"#).0, 200);
        let (head, sent) = engine.requests().last().unwrap().clone();
        assert!(head.starts_with("POST /v1/completions "), "{head}");
        assert_eq!(sent.get("model").and_then(Json::as_str), Some("small"));
        assert_eq!(tinygrad.requests().len(), 2, "tinygrad's server was not asked again");
    }

    /// A language model's server that takes one request and writes nothing back, as `oaiy-llm-server` writes a whole
    /// answer only once it is done: `asked` is told when the request is in, and `let_go` when the gateway closed its
    /// connection (or after two minutes, when no gateway would have).
    fn a_model_that_thinks() -> (String, std::sync::mpsc::Receiver<()>, std::sync::mpsc::Receiver<std::time::Instant>) {
        use std::io::{BufRead, BufReader, Read};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let (asked, asked_rx) = std::sync::mpsc::channel();
        let (let_go, let_go_rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let Ok((stream, _)) = listener.accept() else { return };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));
            let mut reader = BufReader::new(stream);
            let mut length = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = n.trim().parse().unwrap_or(0);
                }
            }
            let mut body = vec![0; length];
            let _ = reader.read_exact(&mut body);
            let _ = asked.send(());
            let mut rest = Vec::new();
            let _ = reader.read_to_end(&mut rest);
            let _ = let_go.send(std::time::Instant::now());
        });
        (addr, asked_rx, let_go_rx)
    }

    /// A conversation's seconds go to the model that holds it, as they are and with its key; one with no engine running
    /// has ended, and starts none.
    #[test]
    fn a_live_conversations_seconds_go_to_the_model_that_holds_it() {
        let root = std::env::temp_dir();
        let cfg = br#"{"llm": {"enabled": true, "server": "no-such/oaiy-llm-server", "server_webgpu": "no-such/oaiy-llm-server-webgpu", "models": [{"name": "small", "path": "small.gguf"}]}}"#;
        let studio = Arc::new(Studio::for_test(&root, Json::parse(cfg).unwrap()));
        // (one gateway for them all, that serves whoever calls: another test's late call to a port that was its own takes
        // no request's place)
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let gateway = listener.local_addr().unwrap().to_string();
        let served = Arc::clone(&studio);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let served = Arc::clone(&served);
                std::thread::spawn(move || {
                    oaiy_engine::http::serve(stream, |req, w| {
                        let rest = req.path.strip_prefix(LIVE).unwrap_or("").to_string();
                        handle(&served, req, w, Matched { target: "omni".into(), spec: "openai".into(), rest }, true)
                    });
                });
            }
        });
        let ask = |method: &str, rest: &str, body: &str| -> String {
            use std::io::{Read, Write};
            let mut client = std::net::TcpStream::connect(&gateway).unwrap();
            let request = format!("{method} {LIVE}{rest} HTTP/1.1\r\nHost: {gateway}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
            client.write_all(request.as_bytes()).unwrap();
            let (mut answer, asked) = (String::new(), std::time::Instant::now());
            client.read_to_string(&mut answer).unwrap_or_else(|e| panic!("{method} {rest} after {:?}: {e} (so far {answer:?})", asked.elapsed()));
            answer
        };
        assert!(ask("POST", "/omni-1/units", "{}").contains(" 404 "));

        let engine = StandIn::new("HTTP/1.1 202 Accepted\r\nContent-Type: application/json\r\nContent-Length: 14\r\nConnection: close\r\n\r\n{\"taken\":true}");
        studio.llm.adopt(&engine.addr, "sk-studio-test");
        assert!(ask("POST", "/omni-1/units", r#"{"hush":true}"#).ends_with(r#"{"taken":true}"#));
        assert!(ask("DELETE", "/omni-1", "").contains(" 202 "));
        // (an id is not a way to another of the engine's paths)
        assert!(ask("POST", "/../../v1/models", "{}").contains(" 404 "));
        let asked = engine.requests();
        assert_eq!(asked.len(), 2);
        assert!(asked[0].0.starts_with("POST /v1/omni/sessions/omni-1/units ") && asked[0].0.contains("sk-studio-test"), "{}", asked[0].0);
        assert_eq!(asked[0].1.get("hush").and_then(Json::as_bool), Some(true));
        assert!(asked[1].0.starts_with("DELETE /v1/omni/sessions/omni-1 "), "{}", asked[1].0);
    }

    /// A chat asked for whole (no `stream`) is answered when the model is done; its caller hung up before that, so the
    /// model is let go then, as a stream's is at its next chunk, and the engine is not kept at an answer nobody will read.
    #[test]
    fn a_chat_asked_for_whole_is_withdrawn_from_the_model_when_its_caller_hangs_up() {
        use std::io::Write;
        let root = std::env::temp_dir();
        let cfg = br#"{"llm": {"enabled": true, "server": "no-such/oaiy-llm-server", "server_webgpu": "no-such/oaiy-llm-server-webgpu", "models": [{"name": "small", "path": "small.gguf"}]}, "media": {"llm_policy": "coexist"}}"#;
        for (target, path, body) in [
            ("chat", "/v1/chat/completions", r#"{"model": "small", "messages": [{"role": "user", "content": "a long essay, please"}]}"#),
            ("completions", "/v1/completions", r#"{"model": "small", "prompt": "Once upon a time"}"#),
        ] {
            let studio = Arc::new(Studio::for_test(&root, Json::parse(cfg).unwrap()));
            let (model, asked, let_go) = a_model_that_thinks();
            studio.llm.adopt(&model, "sk-studio-test");
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let gateway = listener.local_addr().unwrap().to_string();
            let served = Arc::clone(&studio);
            std::thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                oaiy_engine::http::serve(stream, |req, w| handle(&served, req, w, Matched { target: target.into(), spec: "openai".into(), rest: String::new() }, true));
            });
            let mut client = std::net::TcpStream::connect(&gateway).unwrap();
            write!(client, "POST {path} HTTP/1.1\r\nHost: {gateway}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            asked.recv_timeout(Duration::from_secs(30)).expect("the model was asked");
            let hung_up = std::time::Instant::now();
            drop(client);
            let closed = let_go.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|_| panic!("{target}: the model was still at the answer 20 seconds after its caller hung up"));
            assert!(closed.duration_since(hung_up) < Duration::from_secs(5), "{target}: let go {:?} after", closed.duration_since(hung_up));
            // (said by the gateway's thread just after it let the model go)
            let said = (0..50).any(|_| {
                let found = studio.log.tail(10).contains("its caller hung up before the answer");
                if !found {
                    std::thread::sleep(Duration::from_millis(100));
                }
                found
            });
            assert!(said, "{target}: {}", studio.log.tail(10));
        }

        // A Mac's eGPU (tinygrad's server) likewise; and the request withdrawn is not answered by this computer's engine
        // in its place, as one the card left unanswered would be.
        let studio = egpu_studio(&root, "small");
        let (card, asked, let_go) = a_model_that_thinks();
        let engine = StandIn::new(ENGINE_SAYS);
        studio.egpu.adopt(&card, "sk-egpu-test", "big", None);
        studio.llm.adopt(&engine.addr, "sk-studio-test");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let gateway = listener.local_addr().unwrap().to_string();
        let served = Arc::clone(&studio);
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            oaiy_engine::http::serve(stream, |req, w| handle(&served, req, w, Matched { target: "chat".into(), spec: "openai".into(), rest: String::new() }, true));
        });
        let body = r#"{"model": "big", "messages": [{"role": "user", "content": "hi"}]}"#;
        let mut client = std::net::TcpStream::connect(&gateway).unwrap();
        write!(client, "POST /v1/chat/completions HTTP/1.1\r\nHost: {gateway}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        asked.recv_timeout(Duration::from_secs(30)).expect("the card was asked");
        let hung_up = std::time::Instant::now();
        drop(client);
        let closed = let_go.recv_timeout(Duration::from_secs(20)).expect("the card was let go when its caller hung up");
        assert!(closed.duration_since(hung_up) < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(500));
        assert!(engine.requests().is_empty(), "this computer's engine was not asked in the card's place");
        studio.egpu.stop();
    }

    /// A live conversation has its GPU for as long as it lasts: a picture asked for meanwhile says that it waits for the
    /// call, and is made once the caller has gone.
    #[test]
    fn a_picture_waits_for_the_live_conversation_on_its_gpu() {
        let dir = std::env::temp_dir().join(format!("oaiy-gateway-live-{}", std::process::id()));
        let cfg = br#"{"llm": {"enabled": true, "server": "no-such/oaiy-llm-server", "server_webgpu": "no-such/oaiy-llm-server-webgpu", "models": [{"name": "small", "path": "small.gguf"}]},
            "media": {"llm_policy": "pause_llm", "resume_llm": false, "worker": "no-such-worker-here"}}"#;
        let studio = Arc::new(Studio::for_test(&dir, Json::parse(cfg).unwrap()));
        let (engine, asked, _let_go) = a_model_that_thinks();
        studio.llm.adopt(&engine, "sk-studio-test");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let gateway = listener.local_addr().unwrap();
        let served = Arc::clone(&studio);
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            oaiy_engine::http::serve(stream, |req, w| handle(&served, req, w, Matched { target: "omni".into(), spec: "openai".into(), rest: String::new() }, true));
        });
        let mut call = std::net::TcpStream::connect(gateway).unwrap();
        std::io::Write::write_all(&mut call, b"POST /v1/omni/sessions HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\n{}").unwrap();
        asked.recv_timeout(Duration::from_secs(30)).expect("the conversation began");
        let runner = Arc::clone(&studio);
        std::thread::spawn(move || Arc::clone(&runner.media).run(&runner));
        let picture = Json::parse(br#"{"prompt":"a","architecture":"sdxl"}"#).unwrap();
        let job = studio.media.submit(media::Kind::Image, picture, "anime".into(), "1x1".into(), 1, 0.0, 8, None);
        let until = |what: &str, done: &dyn Fn(media::Job) -> bool| {
            let deadline = std::time::Instant::now() + Duration::from_secs(20);
            while !studio.media.get(&job.id).is_some_and(done) {
                assert!(std::time::Instant::now() < deadline, "waited too long for {what}: {:?}", studio.media.get(&job.id).map(|j| (j.status, j.stage)));
                std::thread::sleep(Duration::from_millis(20));
            }
        };
        until("the picture to wait for the call", &|j| j.stage == "waiting for a live call to end");
        assert_eq!(studio.llm.state(), crate::llm::State::Ready);
        drop(call);
        until("the picture's turn", &|j| j.finished());
        studio.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A plugin at `addr` with one language model, and what it says of the GPU.
    fn gpu_plugin(id: &str, addr: &str, policy: &str) -> crate::plugins::ExternalPlugin {
        crate::plugins::ExternalPlugin {
            id: id.into(),
            name: id.into(),
            version: "1.0.0".into(),
            dir: PathBuf::from("."),
            addr: addr.into(),
            http_token: format!("tok-{id}"),
            capabilities: vec!["oaiy.api.route".into(), "oaiy.inference.llm".into(), "oaiy.gpu.lease".into()],
            routes: vec![crate::plugins::PluginRoute {
                prefix: format!("/ext/{id}"),
                methods: vec!["GET".into(), "HEAD".into()],
                streaming: true,
                auth: "gateway".into(),
                query_key_auth: true,
                description: String::new(),
                operations: Vec::new(),
            }],
            inference: Some(crate::plugins::PluginInference {
                kinds: vec!["llm".into()],
                model_catalog: None,
                gpu: crate::plugins::PluginGpu { needs_lease: false, default_vram_gb: 4.0, can_unload: true, device_policy: policy.into() },
                endpoints: crate::plugins::PluginEndpoints::default(),
            }),
            initial_models: Vec::new(),
        }
    }

    /// What `head` (a request's, without its last empty line) gets from plugin `id`'s route through the gateway, as it
    /// goes over the wire.
    fn from_plugin(studio: &Arc<Studio>, head: &str) -> Vec<u8> {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let served = Arc::clone(studio);
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            oaiy_engine::http::serve(stream, |req, w| {
                let to = served.plugins.match_route(&req.method, req.route()).unwrap();
                proxy_plugin_route(&served, req, w, to, false).map(|_| false)
            });
        });
        let mut client = std::net::TcpStream::connect(addr).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        write!(client, "{head}\r\nHost: {addr}\r\n\r\n").unwrap();
        let mut got = Vec::new();
        let _ = client.read_to_end(&mut got);
        got
    }

    /// A page's `<video>` asks for a file in ranges, and part of one that does not say which part it is does not play.
    #[test]
    fn a_plugins_answer_says_which_part_of_a_file_it_is() {
        const PART: &str = "HTTP/1.1 206 Partial Content\r\nContent-Type: video/mp4\r\nContent-Length: 4\r\nContent-Range: bytes 2-5/10\r\nAccept-Ranges: bytes\r\nETag: \"v1\"\r\nCache-Control: max-age=60\r\nConnection: close\r\n\r\n2345";
        let studio = Arc::new(Studio::for_test(&std::env::temp_dir(), crate::config::default_json()));
        let plugin = StandIn::new(PART);
        studio.provide_plugins(vec![gpu_plugin("clips", &plugin.addr, "auto")]);
        let got = String::from_utf8(from_plugin(&studio, "GET /ext/clips/a.mp4?key=k HTTP/1.1\r\nRange: bytes=2-5\r\nIf-Range: \"v1\"")).unwrap();
        assert!(got.starts_with("HTTP/1.1 206 ") && got.ends_with("\r\n\r\n2345"), "{got}");
        for line in ["Content-Type: video/mp4", "Content-Length: 4", "Content-Range: bytes 2-5/10", "Accept-Ranges: bytes", "ETag: \"v1\"", "Cache-Control: max-age=60"] {
            assert_eq!(got.matches(&format!("{line}\r\n")).count(), 1, "{line}: {got}");
        }
        assert!(!got.contains("no-cache") && !got.contains("chunked"), "{got}");
        let (asked, _) = plugin.requests().remove(0);
        assert!(asked.contains("Range: bytes=2-5\r\n") && asked.contains("If-Range: \"v1\"\r\n"), "{asked}");
        // Its head alone, asked for alone: no body is waited for, and none is made up.
        const HEAD: &str = "HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: 10\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n";
        let plugin = StandIn::new(HEAD);
        studio.provide_plugins(vec![gpu_plugin("clips", &plugin.addr, "auto")]);
        let got = String::from_utf8(from_plugin(&studio, "HEAD /ext/clips/a.mp4 HTTP/1.1")).unwrap();
        assert!(got.starts_with("HTTP/1.1 200 ") && got.contains("Content-Length: 10\r\n") && got.contains("Accept-Ranges: bytes\r\n") && got.ends_with("\r\n\r\n"), "{got}");
        // A stream of a length nobody knows goes on as it comes, with what the plugin says of it.
        const STREAM: &str = "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nX-Sample-Rate: 24000\r\nConnection: close\r\n\r\npcmpcm";
        let plugin = StandIn::new(STREAM);
        studio.provide_plugins(vec![gpu_plugin("clips", &plugin.addr, "auto")]);
        let got = String::from_utf8(from_plugin(&studio, "GET /ext/clips/say HTTP/1.1")).unwrap();
        assert!(got.contains("X-Sample-Rate: 24000\r\n") && got.contains("Transfer-Encoding: chunked\r\n") && got.ends_with("6\r\npcmpcm\r\n0\r\n\r\n"), "{got}");
        assert_eq!(got.matches("Cache-Control: no-cache\r\n").count(), 1, "{got}");
    }

    /// A plugin that ends in the middle of an answer: the caller is not told the answer is whole, whichever way the
    /// plugin sent it, and nothing of a header's value becomes a header of the gateway's.
    #[test]
    fn an_answer_a_plugin_broke_off_is_not_passed_on_as_whole() {
        const CHUNKED: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n8\r\ndata: 1\n\r\n8\r\ndata";
        const OF_A_LENGTH: &str = "HTTP/1.1 200 OK\r\nContent-Type: video/mp4\r\nContent-Length: 10\r\nETag: \"a\"\rSet-Cookie: a=b\r\n\r\n2345";
        let studio = Arc::new(Studio::for_test(&std::env::temp_dir(), crate::config::default_json()));
        for (answer, ends) in [(CHUNKED, "data: 1\n\r\n"), (OF_A_LENGTH, "\r\n\r\n2345")] {
            let plugin = StandIn::new(answer);
            studio.provide_plugins(vec![gpu_plugin("clips", &plugin.addr, "auto")]);
            let got = String::from_utf8(from_plugin(&studio, "GET /ext/clips/a HTTP/1.1")).unwrap();
            assert!(got.starts_with("HTTP/1.1 200 ") && got.contains(ends) && !got.ends_with("0\r\n\r\n"), "{got:?}");
            assert!(!got.contains("Set-Cookie"), "{got:?}");
        }
    }

    /// A file is passed on as it is read, however large: one over 64 MiB was an answer cut off after nothing.
    #[test]
    fn a_large_file_of_a_plugin_is_passed_on_whole() {
        use std::io::{Read, Write};
        const LEN: usize = 65 << 20;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = stream.read(&mut [0u8; 4096]);
            let _ = write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/zip\r\nContent-Length: {LEN}\r\nConnection: close\r\n\r\n");
            let piece = vec![7u8; 1 << 20];
            for _ in 0..LEN >> 20 {
                if stream.write_all(&piece).is_err() {
                    return;
                }
            }
        });
        let studio = Arc::new(Studio::for_test(&std::env::temp_dir(), crate::config::default_json()));
        studio.provide_plugins(vec![gpu_plugin("files", &addr, "auto")]);
        let got = from_plugin(&studio, "GET /ext/files/weights.zip HTTP/1.1");
        let body = got.windows(4).position(|w| w == b"\r\n\r\n").map_or(0, |at| got.len() - at - 4);
        assert_eq!(body, LEN);
    }

    /// The GPU's memory is asked back from a plugin for a language model that loads, not for each message to one that is
    /// loaded; and never from one that said it runs beside it, nor in the middle of what one is writing.
    #[test]
    fn a_plugin_is_asked_for_the_gpus_memory_only_when_a_language_model_loads() {
        use std::io::Write;
        const DONE: &str = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{\"ok\":true}";
        let cfg = br#"{"llm": {"enabled": true, "server": "no-such/oaiy-llm-server", "server_webgpu": "no-such/oaiy-llm-server-webgpu",
            "models": [{"name": "small", "path": "small.gguf"}, {"name": "other", "path": "other.gguf"}]}, "media": {"llm_policy": "pause_llm"}}"#;
        let studio = Arc::new(Studio::for_test(&std::env::temp_dir(), Json::parse(cfg).unwrap()));
        let (makes_way, beside, engine) = (StandIn::new(DONE), StandIn::new(DONE), StandIn::new(ENGINE_SAYS));
        let (busy, asked, _let_go) = a_model_that_thinks();
        studio.provide_plugins(vec![gpu_plugin("makes-way", &makes_way.addr, "auto"), gpu_plugin("beside", &beside.addr, "coexist"), gpu_plugin("busy", &busy, "auto")]);
        // One is writing a reply all the while.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let gateway = listener.local_addr().unwrap();
        let served = Arc::clone(&studio);
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            oaiy_engine::http::serve(stream, |req, w| handle(&served, req, w, Matched { target: "chat".into(), spec: "openai".into(), rest: String::new() }, true));
        });
        let mut writing = std::net::TcpStream::connect(gateway).unwrap();
        let body = r#"{"model": "plugin:busy/any", "messages": []}"#;
        write!(writing, "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        asked.recv_timeout(Duration::from_secs(30)).expect("the busy plugin was asked");

        let unloads = |p: &StandIn| p.requests().iter().filter(|(head, _)| head.starts_with("POST /internal/unload ")).count();
        let say = |model: &str| chat(&studio, &format!(r#"{{"model": "{model}", "messages": []}}"#)).0;
        let began = std::time::Instant::now();
        // (nothing runs: the model is loaded for it, or would be, were its server here)
        assert_eq!(say("small"), 503);
        assert_eq!(unloads(&makes_way), 1);
        studio.llm.adopt_serving(&engine.addr, "sk-studio-test", &["small", "other"]);
        assert_eq!((say("small"), say("small")), (200, 200));
        assert_eq!(unloads(&makes_way), 1, "the model that answers was loaded already");
        assert_eq!(say("other"), 200);
        assert_eq!(unloads(&makes_way), 2, "another model loads in its place");
        assert_eq!(unloads(&beside), 0, "it said both fit");
        assert!(began.elapsed() < Duration::from_secs(8), "no chat waited for the plugin that is writing: {:?}", began.elapsed());
        assert!(studio.plugins.log.said_since(0, "busy is at work"), "{}", studio.plugins.log.tail(20));
        drop(writing);
    }

    /// A caller that has another model to go to, or that counts the time, is told at once that something else has the GPU. It
    /// can only ever ask to wait less.
    #[test]
    fn a_chat_waits_for_the_gpu_no_longer_than_its_caller_says() {
        let asks = |said: &str| chat_wait(&Request::new("POST", "/v1/chat/completions", vec![("X-OAIY-Wait".into(), said.into())], Vec::new()));
        assert_eq!(["0", " 7 ", "901", "-1", "soon", ""].map(asks), [Duration::ZERO, Duration::from_secs(7), CHAT_WAIT, CHAT_WAIT, CHAT_WAIT, CHAT_WAIT]);
        assert_eq!(chat_wait(&Request::new("POST", "/v1/chat/completions", Vec::new(), Vec::new())), CHAT_WAIT);

        let cfg = br#"{"llm": {"enabled": true, "server": "no-such/oaiy-llm-server", "server_webgpu": "no-such/oaiy-llm-server-webgpu",
            "models": [{"name": "small", "path": "small.gguf"}]}, "media": {"llm_policy": "pause_llm"}}"#;
        let studio = Arc::new(Studio::for_test(&std::env::temp_dir(), Json::parse(cfg).unwrap()));
        let (engine, plugin) = (StandIn::new(ENGINE_SAYS), StandIn::new(ENGINE_SAYS));
        let mut leased = gpu_plugin("leased", &plugin.addr, "auto");
        leased.inference.as_mut().unwrap().gpu.needs_lease = true;
        studio.provide_plugins(vec![leased]);
        let line = studio.media.speech_turn(&studio, &studio.config()).expect("the GPU is free for a line");
        studio.llm.adopt(&engine.addr, "sk-studio-test");
        let ask = |model: &str| ask_with(&studio, "chat", &[("X-OAIY-Wait", "0")], &format!(r#"{{"model": "{model}", "messages": []}}"#));
        let began = std::time::Instant::now();
        for model in ["small", "plugin:leased/any"] {
            let (status, _, said) = ask(model);
            assert_eq!(status, 503, "{said}");
            assert!(said.contains(r#""busy""#), "{said}");
        }
        assert!(began.elapsed() < Duration::from_secs(20), "it waited: {:?}", began.elapsed());
        assert!(engine.requests().is_empty() && plugin.requests().is_empty());
        drop(line);
        assert_eq!(["small", "plugin:leased/any"].map(|model| ask(model).0), [200, 200]);
    }

    /// Something that stands for a server's process and stays for a minute.
    fn idler() -> std::process::Child {
        use std::process::{Command, Stdio};
        let mut c = if cfg!(windows) { Command::new("ping") } else { Command::new("sleep") };
        if cfg!(windows) { c.args(["-n", "60", "127.0.0.1"]) } else { c.arg("60") };
        c.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap()
    }

    #[test]
    fn a_request_tinygrads_server_gives_no_reply_to_does_not_cost_it_its_model() {
        let root = std::env::temp_dir();
        let studio = egpu_studio(&root, "small");
        // As tinygrad's server treats a request it cannot render: the connection closed, not a word sent. Its
        // process is still there, holding a model that took minutes to load.
        let (tinygrad, engine) = (StandIn::new(""), StandIn::new(ENGINE_SAYS));
        studio.egpu.adopt(&tinygrad.addr, "sk-egpu-test", "big", Some(idler()));
        studio.llm.adopt(&engine.addr, "sk-studio-test");
        let (status, _, body) = chat(&studio, r#"{"model": "big", "messages": [{"role": "user", "content": "hi"}]}"#);
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("on this computer"), "this one request is answered here: {body}");
        assert_eq!(studio.egpu.state(), crate::llm::State::Ready, "and the server keeps its model");
        assert!(studio.log.tail(10).contains("gave this request no reply"), "{}", studio.log.tail(10));
        // The next chat is tinygrad's again.
        chat(&studio, r#"{"model": "big", "messages": []}"#);
        assert_eq!(tinygrad.requests().len(), 2);
        studio.egpu.stop();
    }

    #[test]
    fn when_tinygrads_server_is_gone_this_computers_engine_answers_in_its_place() {
        let root = std::env::temp_dir();
        for (stands_in, answers) in [("small", "small"), ("", "big")] {
            let studio = egpu_studio(&root, stands_in);
            let engine = StandIn::new(ENGINE_SAYS);
            studio.llm.adopt(&engine.addr, "sk-studio-test");
            // tinygrad's server was there and is not any more (the card unplugged): nothing listens at its address.
            let gone = { let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap(); l.local_addr().unwrap().to_string() };
            studio.egpu.adopt(&gone, "sk-egpu-test", "big", None);
            let (status, _, body) = chat(&studio, r#"{"model": "big", "messages": [{"role": "user", "content": "hi"}]}"#);
            assert_eq!(status, 200, "{body}");
            assert!(body.contains("on this computer"), "{body}");
            assert_eq!(engine.requests().last().unwrap().1.get("model").and_then(Json::as_str), Some(answers), "the model that stands in, else the same one");
            assert_eq!(studio.egpu.state(), crate::llm::State::Failed);
            let said = studio.log.tail(10);
            assert!(said.contains("the eGPU does not answer") && said.contains(&format!("{answers} answers on this computer")), "{said}");
            // The next requests go straight to this computer's engine until it is tried again, and the log says it once.
            assert_eq!(chat(&studio, r#"{"model": "big", "messages": []}"#).0, 200);
            assert_eq!(studio.log.tail(10).matches("the eGPU does not answer").count(), 1);
        }
    }

    /// The card gone (or kept by a pinned picture model), no model named to stand in, and this computer's engine
    /// running a model of its own, started without the card's: the request was sent there, the engine answered 400 for
    /// a model it does not know, and the status said the card's model was loaded here. It is answered 503, saying why.
    #[test]
    fn the_egpus_model_is_not_sent_to_an_engine_here_that_was_started_without_it() {
        let root = std::env::temp_dir();
        let studio = egpu_studio(&root, "");
        let engine = StandIn::new(ENGINE_SAYS);
        studio.llm.adopt_serving(&engine.addr, "sk-studio-test", &["small"]);
        let gone = { let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap(); l.local_addr().unwrap().to_string() };
        studio.egpu.adopt(&gone, "sk-egpu-test", "big", None);
        let (status, _, body) = chat(&studio, r#"{"model": "big", "messages": [{"role": "user", "content": "hi"}]}"#);
        assert_eq!(status, 503, "{body}");
        assert!(body.contains("big runs on the eGPU") && body.contains("big is not loaded on this computer") && body.contains("runs small"), "{body}");
        assert!(engine.requests().is_empty(), "this computer's engine was not asked");
        assert_eq!(studio.llm.resident().as_deref(), Some("small"), "nor said to hold the card's model");
        // Its own model is answered there as ever.
        assert_eq!(chat(&studio, r#"{"model": "small", "messages": []}"#).0, 200);
        // A request that names no model (the default, the first: the card's), or one not configured, is answered by
        // the model it holds, as it was, and the status does not say the card's model is loaded here.
        for unnamed in [r#"{"messages": [{"role": "user", "content": "hi"}]}"#, r#"{"model": "gpt-4o", "messages": []}"#] {
            let (status, _, body) = chat(&studio, unnamed);
            assert_eq!(status, 200, "{unnamed}: {body}");
            assert_eq!(studio.llm.resident().as_deref(), Some("small"), "{unnamed}");
        }
    }

    #[test]
    fn with_the_egpu_switched_off_its_models_are_this_computers() {
        let root = std::env::temp_dir();
        let studio = egpu_studio(&root, "small");
        let mut cfg = studio.config();
        let mut llm = cfg.get("llm").cloned().unwrap();
        crate::util::set(&mut llm, "egpu", Json::parse(br#"{"enabled": false, "fallback_model": "small"}"#).unwrap());
        crate::util::set(&mut cfg, "llm", llm);
        let studio = Arc::new(Studio::for_test(&root, cfg));
        let (tinygrad, engine) = (StandIn::new(TINYGRAD_SAYS), StandIn::new(ENGINE_SAYS));
        studio.egpu.adopt(&tinygrad.addr, "sk-egpu-test", "big", None);
        studio.llm.adopt(&engine.addr, "sk-studio-test");
        assert_eq!(chat(&studio, r#"{"model": "big", "messages": []}"#).0, 200);
        assert!(tinygrad.requests().is_empty());
        assert_eq!(engine.requests().last().unwrap().1.get("model").and_then(Json::as_str), Some("big"), "the model asked for, not a stand-in");
    }

    /// The whole way with the real tinygrad: a Python that has it (OAIY_EGPU_TEST_PYTHON), a small GGUF
    /// (OAIY_EGPU_TEST_MODEL), on the device OAIY_EGPU_TEST_DEV names (CPU unless set). The launcher starts
    /// tinygrad's server; it lists its model only with the key and listens on this computer only; a chat through the
    /// gateway is answered by it, streamed and whole; and let go of, it stops by itself.
    #[test]
    #[ignore = "needs a Python with tinygrad (OAIY_EGPU_TEST_PYTHON) and a small GGUF (OAIY_EGPU_TEST_MODEL)"]
    fn tinygrads_real_server_answers_through_the_gateway_held_to_this_computer_and_a_key() {
        let (Ok(python), Ok(file)) = (std::env::var("OAIY_EGPU_TEST_PYTHON"), std::env::var("OAIY_EGPU_TEST_MODEL")) else { return };
        let device = std::env::var("OAIY_EGPU_TEST_DEV").unwrap_or_else(|_| "CPU".into());
        let dir = std::env::temp_dir().join(format!("oaiy-egpu-real-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = Json::obj([
            ("llm", Json::obj([
                ("enabled", Json::Bool(true)),
                ("temperature", Json::Num(0.0)),
                ("max_tokens", Json::Int(16)),
                ("server", Json::str("no-such/oaiy-llm-server")),
                ("server_webgpu", Json::str("no-such/oaiy-llm-server-webgpu")),
                ("egpu", Json::obj([("enabled", Json::Bool(true)), ("python", Json::str(python)), ("device", Json::str(device)), ("ctx", Json::Int(1024))])),
                ("models", Json::Arr(vec![Json::obj([("name", Json::str("m")), ("path", Json::str(file)), ("egpu", Json::Bool(true))])])),
            ])),
            ("media", Json::obj([("llm_policy", Json::str("coexist"))])),
        ]);
        let studio = Arc::new(Studio::for_test(&dir, cfg.clone()));
        let said = studio.egpu.check(&cfg, &dir);
        eprintln!("check: {}", said.to_json());
        assert_eq!(said.get("ok").and_then(Json::as_bool), Some(true), "{}", said.to_json());
        // The first chat starts it and waits for it; streamed, as tinygrad sends it.
        let t = std::time::Instant::now();
        let (status, kind, body) = chat(&studio, r#"{"model": "m", "stream": true, "messages": [{"role": "user", "content": "Say hello."}]}"#);
        eprintln!("first chat after {:.1} s: {status} {kind}\n{}", t.elapsed().as_secs_f64(), body.chars().take(700).collect::<String>());
        assert_eq!(status, 200, "{body}\n{}", studio.egpu.log.tail(40));
        assert_eq!(kind, "text/event-stream");
        assert!(body.contains("chat.completion.chunk") && body.trim_end().ends_with("data: [DONE]"), "{body}");
        let status_now = studio.egpu.status(cfg.get("llm").unwrap());
        eprintln!("status: {}", status_now.to_json());
        assert_eq!(status_now.get("state").and_then(Json::as_str), Some("ready"));
        // Whole, with its counts; and answered straight away, not thought about first, since nothing asked for that
        // (a Qwen model's chat format thinks unless told not to, and tinygrad's server does not tell it).
        let (status, _, body) = chat(&studio, r#"{"model": "m", "messages": [{"role": "user", "content": "Say hello."}]}"#);
        eprintln!("second chat: {status} {body}");
        let reply = Json::parse(body.as_bytes()).unwrap();
        assert_eq!((status, reply.get("model").and_then(Json::as_str)), (200, Some("m")));
        assert!(reply.get("usage").and_then(|u| u.get("completion_tokens")).and_then(Json::as_i64).is_some_and(|n| (1..=16).contains(&n)), "the reply limit OAIY filled in: {body}");
        let message = reply.get("choices").and_then(|c| c.at(0)).and_then(|c| c.get("message")).cloned().unwrap_or(Json::Null);
        assert!(message.get("content").and_then(Json::as_str).is_some_and(|c| !c.trim().is_empty()), "an answer: {body}");
        assert!(message.get("reasoning_content").is_none(), "no thinking unless asked: {body}");
        // Asked to think, it does.
        let (status, _, body) = chat(&studio, r#"{"model": "m", "reasoning_effort": "low", "messages": [{"role": "user", "content": "Say hello."}]}"#);
        eprintln!("third chat, asked to think: {status} {body}");
        let reply = Json::parse(body.as_bytes()).unwrap();
        let message = reply.get("choices").and_then(|c| c.at(0)).and_then(|c| c.get("message")).cloned().unwrap_or(Json::Null);
        assert!(message.get("reasoning_content").and_then(Json::as_str).is_some_and(|c| !c.trim().is_empty()), "thinking when asked: {body}");
        // Itself: nothing without the key, its model with it, and nothing at all on the computer's other address.
        let (endpoint, lease) = studio.egpu.ensure(&cfg, &dir, "m", Duration::from_secs(5)).map_err(|e| format!("{e:?}")).unwrap();
        let models = |auth: &[(&str, &str)]| fetch(&endpoint.addr, "GET", "/v1/models", auth, b"", Duration::from_secs(10)).unwrap().status;
        let auth = format!("Bearer {}", endpoint.key);
        assert_eq!((models(&[]), models(&[("Authorization", "Bearer wrong")]), models(&[("Authorization", &auth)])), (401, 401, 200));
        let port: u16 = endpoint.addr.rsplit(':').next().unwrap().parse().unwrap();
        let elsewhere = std::net::UdpSocket::bind("0.0.0.0:0").and_then(|s| s.connect("192.0.2.1:9").and_then(|()| s.local_addr())).ok().map(|a| a.ip()).filter(|ip| !ip.is_loopback() && !ip.is_unspecified());
        match elsewhere {
            Some(ip) => {
                let refused = std::net::TcpStream::connect_timeout(&std::net::SocketAddr::new(ip, port), Duration::from_secs(3)).is_err();
                eprintln!("on {ip}:{port}: {}", if refused { "refused" } else { "ANSWERED" });
                assert!(refused, "tinygrad's server answers on {ip}");
            }
            None => eprintln!("this computer has no other address to try"),
        }
        if let Ok(pause) = std::env::var("OAIY_EGPU_TEST_PAUSE") {
            // (time for whoever runs this to read what listens on the port from the OS)
            eprintln!("port {port}");
            std::thread::sleep(Duration::from_secs(pause.parse().unwrap_or(5)));
        }
        drop(lease);
        // Let go of without being stopped (as when the studio dies): its standard input closes and it goes.
        let gone = studio.egpu.let_go(Duration::from_secs(15));
        eprintln!("after its lifeline closed: {}", if gone { "exited by itself" } else { "STILL RUNNING" });
        assert!(gone, "tinygrad's server outlived the studio");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_request_that_gets_no_reply_is_an_error_where_no_other_model_stands_in() {
        let root = std::env::temp_dir();
        // (no stand-in named: what would answer here is the same model, loaded a second time for one request)
        let studio = egpu_studio(&root, "");
        let (tinygrad, engine) = (StandIn::new(""), StandIn::new(ENGINE_SAYS));
        studio.egpu.adopt(&tinygrad.addr, "sk-egpu-test", "big", Some(idler()));
        studio.llm.adopt(&engine.addr, "sk-studio-test");
        let (status, _, body) = chat(&studio, r#"{"model": "big", "messages": [{"role": "user", "content": "hi"}]}"#);
        assert_eq!(status, 502, "{body}");
        assert!(body.contains("gave this request no reply"), "{body}");
        assert!(engine.requests().is_empty(), "this computer's engine was not asked to load it too");
        assert_eq!(studio.egpu.state(), crate::llm::State::Ready, "and the server keeps its model");
        studio.egpu.stop();
    }

    #[test]
    fn a_stream_with_no_end_mark_from_a_server_still_serving_is_finished_as_it_came() {
        // (a tinygrad whose streams carry no end mark: its replies are not to be broken for the lack of one. Only a
        // server that has gone leaves a stream cut short: `a_stream_cut_short_is_not_passed_on_as_a_finished_reply`)
        const UNMARKED: &str = "HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"choices\": [{\"index\": 0, \"delta\": {\"content\": \"all of it\"}}]}\n\n";
        let root = std::env::temp_dir();
        let studio = egpu_studio(&root, "small");
        let tinygrad = StandIn::new(UNMARKED);
        studio.egpu.adopt(&tinygrad.addr, "sk-egpu-test", "big", Some(idler()));
        let (status, kind, body) = chat(&studio, r#"{"model": "big", "stream": true, "messages": [{"role": "user", "content": "hi"}]}"#);
        assert_eq!((status, kind.as_str()), (200, "text/event-stream"), "{body}");
        assert!(body.contains("all of it"), "{body}");
        studio.egpu.stop();
    }

    /// tinygrad's LLM server as far as OAIY's side can tell, for [`fake_tinygrad`]: Python's socket server asked to
    /// listen on every interface, HTTP/1.0, its model listed once it has "loaded" (FAKE_LOAD seconds), a chat
    /// streamed with no length and ended by closing, or whole, and no reply at all to a chat with no messages. A
    /// reply says which model file it was started with and what it was told of thinking; a chat that says `cut`
    /// has it die mid-stream, as a card unplugged would.
    const FAKE_TINYGRAD: &str = r#"
import argparse, http.server, json, os, socketserver, time
p = argparse.ArgumentParser()
p.add_argument("--model"); p.add_argument("--serve", type=int); p.add_argument("--max_context", type=int)
a = p.parse_args()
name = os.path.basename(a.model)
time.sleep(float(os.environ.get("FAKE_LOAD", "0.3")))

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def whole(self, code, kind, body):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/v1/models": self.whole(200, "application/json", json.dumps({"object": "list", "data": [{"id": name}]}).encode())
        else: self.whole(200, "text/html", b"<html>the chat page</html>")
    def do_PUT(self): self.whole(200, "text/plain", b"put")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        messages = body.get("messages") or []
        if not messages: return
        said = "%s thinking=%s" % (name, self.headers.get("X-OAIY-Thinking"))
        if body.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            self.wfile.write(("data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": said}}]}) + "\n\n").encode()); self.wfile.flush()
            if messages[-1].get("content") == "cut": os._exit(3)
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            time.sleep(float(os.environ.get("FAKE_REPLY", "0")))
            self.whole(200, "application/json", json.dumps({"model": body.get("model"), "choices": [{"index": 0, "message": {"role": "assistant", "content": said}}]}).encode())

class S(socketserver.TCPServer):
    allow_reuse_address = True

print("loaded model", name, "on FAKE", flush=True)
S(("", a.serve), H).serve_forever()
"#;

    /// A stand-in for tinygrad itself in `dir` ([`FAKE_TINYGRAD`]) and two model files, `x.gguf` and `y.gguf`, and a
    /// studio whose eGPU is set to them: the launcher and the supervisor then run for real. None where this computer
    /// has no Python to run it with.
    fn fake_tinygrad(dir: &std::path::Path, load_seconds: &str, stands_in: &str) -> Option<Arc<Studio>> {
        use std::process::{Command, Stdio};
        let runs = |p: &&str| Command::new(p).arg("--version").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|s| s.success());
        let python = ["python3", "python"].into_iter().find(runs)?;
        let _ = std::fs::remove_dir_all(dir);
        let package = dir.join("tinygrad").join("llm");
        std::fs::create_dir_all(&package).unwrap();
        std::fs::write(dir.join("tinygrad").join("__init__.py"), "").unwrap();
        std::fs::write(package.join("__init__.py"), "").unwrap();
        std::fs::write(package.join("__main__.py"), FAKE_TINYGRAD).unwrap();
        let model = |name: &str, egpu: bool| {
            let file = dir.join(format!("{name}.gguf"));
            std::fs::write(&file, b"GGUF").unwrap();
            Json::obj([("name", Json::str(name)), ("path", Json::str(file.to_string_lossy())), ("egpu", Json::Bool(egpu))])
        };
        let cfg = Json::obj([
            ("llm", Json::obj([
                ("enabled", Json::Bool(true)),
                ("temperature", Json::Num(0.0)),
                ("max_tokens", Json::Int(16)),
                ("server", Json::str("no-such/oaiy-llm-server")),
                ("server_webgpu", Json::str("no-such/oaiy-llm-server-webgpu")),
                ("egpu", Json::obj([
                    ("enabled", Json::Bool(true)),
                    ("python", Json::str(python)),
                    ("tinygrad", Json::str(dir.to_string_lossy())),
                    ("device", Json::str("CPU")),
                    ("fallback_model", Json::str(stands_in)),
                    ("env", Json::obj([("FAKE_LOAD", Json::str(load_seconds))])),
                ])),
                ("models", Json::Arr(vec![model("x", true), model("y", true), model("small", false)])),
            ])),
            ("media", Json::obj([("llm_policy", Json::str("coexist"))])),
        ]);
        Some(Arc::new(Studio::for_test(dir, cfg)))
    }

    fn fake_dir(what: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("oaiy-egpu-fake-{what}-{}", std::process::id()))
    }

    /// How often the supervisor started a server, by its log.
    fn starts(studio: &Studio) -> usize {
        studio.egpu.log.tail(400).matches("studio: starting").count()
    }

    fn until(what: &str, done: impl Fn() -> bool) {
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while !done() {
            assert!(std::time::Instant::now() < deadline, "waited a minute for {what}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// A stand-in for OAIY's engine on the card: it takes a buffer on the card through its socket (as its weights
    /// would), says it has its model, and answers every chat "from the card".
    #[cfg(unix)]
    const FAKE_ENGINE: &str = r#"#!/usr/bin/env python3
import http.server, json, os, socket, struct, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
card = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
card.connect(os.environ["OAIY_WEBGPU_ADAPTER"].split(":", 1)[1])
def ask(cmd, payload=b""):
    card.sendall(struct.pack("<IQ", cmd, len(payload)) + payload)
    head = b""
    while len(head) < 12: head += card.recv(12 - len(head))
    status, n = struct.unpack("<IQ", head)
    body = b""
    while len(body) < n: body += card.recv(n - len(body))
    assert status == 0, body
ask(1)
ask(2, struct.pack("<Q", 1 << 20))
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def whole(self, body):
        body = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self): self.whole({"data": [{"id": "x"}]})
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.whole({"choices": [{"index": 0, "message": {"role": "assistant", "content": "from the card"}}]})
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"#;

    /// [`fake_tinygrad`]'s studio with OAIY's engine on the card ([`FAKE_ENGINE`]), the card's work on the CPU
    /// (`OAIY_EGPU_EMULATE`): the launcher, the card's server and the supervisor run for real. Only `x` is set to the
    /// eGPU.
    #[cfg(unix)]
    fn fake_card(dir: &std::path::Path) -> Option<Arc<Studio>> {
        use std::os::unix::fs::PermissionsExt;
        let studio = fake_tinygrad(dir, "0", "")?;
        let engine = dir.join("fake-engine");
        std::fs::write(&engine, FAKE_ENGINE).unwrap();
        std::fs::set_permissions(&engine, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut cfg = studio.config();
        let llm = crate::models::registry::obj_mut(&mut cfg, &["llm"]).unwrap();
        crate::util::set(llm, "server", Json::str(engine.to_string_lossy()));
        let egpu = crate::models::registry::obj_mut(&mut cfg, &["llm", "egpu"]).unwrap();
        crate::util::set(egpu, "engine", Json::str("webgpu"));
        crate::util::set(egpu, "env", Json::obj([("OAIY_EGPU_EMULATE", Json::str("1"))]));
        if let Some(Json::Arr(models)) = crate::models::registry::obj_mut(&mut cfg, &["llm", "models"]) {
            for m in models.iter_mut().filter(|m| str_or(m, "name", "") == "y") {
                crate::util::set(m, "egpu", Json::Bool(false));
            }
        }
        Some(Arc::new(Studio::for_test(dir, cfg)))
    }

    /// A stand-in for `oaiy-media --serve`: each job a line in, its answer a line out (a picture's path), and when it
    /// started (with its adapter) and ended noted beside it, in `fake-media.log`.
    #[cfg(unix)]
    const FAKE_SERVE: &str = r#"#!/usr/bin/env python3
import json, os, sys
log = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake-media.log")
open(log, "a").write("started " + os.environ.get("OAIY_WEBGPU_ADAPTER", "") + "\n")
assert sys.argv[1:] == ["--serve"], sys.argv
for line in sys.stdin:
    ask = json.loads(line)
    print(json.dumps({"stage": "sampling", "image": 1, "step": 1, "steps": 1}), file=sys.stderr, flush=True)
    if ask["prompt"] == "slow":
        import time; time.sleep(60)
    os.makedirs(ask["output_dir"], exist_ok=True)
    path = os.path.join(ask["output_dir"], ask["prompt"] + ".png")
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n")
    print(json.dumps({"data": [{"path": path}], "seconds": 0.01}), flush=True)
open(log, "a").write("ended\n")
"#;

    #[cfg(unix)]
    #[test]
    fn pictures_on_the_card_share_one_kept_worker_which_a_chat_for_the_card_ends() {
        use std::os::unix::fs::PermissionsExt;
        let dir = fake_dir("serve");
        let Some(first) = fake_card(&dir) else { return };
        let worker = dir.join("fake-media");
        std::fs::write(&worker, FAKE_SERVE).unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut cfg = first.config();
        let media = crate::models::registry::obj_mut(&mut cfg, &["media"]).unwrap();
        crate::util::set(media, "worker", Json::str(worker.to_string_lossy()));
        let studio = Arc::new(Studio::for_test(&dir, cfg));
        let runner = Arc::clone(&studio);
        std::thread::spawn(move || {
            let media = Arc::clone(&runner.media);
            media.run(&runner);
        });
        let log = || std::fs::read_to_string(dir.join("fake-media.log")).unwrap_or_default();
        let out = dir.join("out");
        let picture = |prompt: &str| Json::obj([("prompt", Json::str(prompt)), ("output_dir", Json::str(out.to_string_lossy()))]);
        // Two pictures one after the other: one worker for both, on the card's socket, and kept after them.
        for prompt in ["fox", "owl"] {
            let job = studio.media.submit(Kind::Image, picture(prompt), "turbo".into(), "1024x1024".into(), 1, 0.0, 8, None);
            let done = studio.media.wait(&job.id, Duration::from_secs(60)).unwrap();
            assert_eq!(done.status, "completed", "{:?}\n{}\n{}", done.error, studio.media.log.tail(20), studio.egpu.log.tail(20));
            assert!(done.files[0].ends_with(format!("{prompt}.png")), "{:?}", done.files);
        }
        assert_eq!(log().matches("started").count(), 1, "{}", log());
        assert!(log().contains("started tinygpu:/"), "the card's socket its adapter: {}", log());
        assert!(!log().contains("ended") && studio.egpu.is_lent(), "kept, with the card, for the next picture");
        // A picture cancelled as it is made: the worker killed at once, and the next picture has a new one.
        let slow = studio.media.submit(Kind::Image, picture("slow"), "turbo".into(), "1024x1024".into(), 1, 0.0, 8, None);
        until("the slow picture to start", || studio.media.get(&slow.id).is_some_and(|j| j.status == "in_progress"));
        std::thread::sleep(Duration::from_millis(300));
        let asked = std::time::Instant::now();
        assert!(studio.media.cancel(&slow.id));
        let done = studio.media.wait(&slow.id, Duration::from_secs(10)).unwrap();
        assert!(done.status == "cancelled" && asked.elapsed() < Duration::from_secs(5), "{} after {:?}", done.status, asked.elapsed());
        let job = studio.media.submit(Kind::Image, picture("cat"), "turbo".into(), "1024x1024".into(), 1, 0.0, 8, None);
        assert_eq!(studio.media.wait(&job.id, Duration::from_secs(60)).unwrap().status, "completed");
        assert_eq!(log().matches("started").count(), 2, "{}", log());
        // A chat for the card's model: the kept worker ends, the card is given back, and the chat is answered on it.
        let (status, _, body) = chat(&studio, r#"{"model": "x", "messages": [{"role": "user", "content": "hi"}]}"#);
        assert!(status == 200 && body.contains("from the card"), "{status} {body}\n{}", studio.media.log.tail(20));
        until("the kept worker to end", || log().contains("ended"));
        assert!(!studio.egpu.is_lent());
        studio.egpu.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A pinned picture model (`media.pinned`): loaded by the pins' keeper (`media::pins::tend`) with nothing asked, kept
    /// past the keep time and a release, a job that would let it go (another family's picture, another kind's worker)
    /// refused with the pin named, its own pictures made in the same worker; unpinned, it is let go as any other again.
    #[cfg(unix)]
    #[test]
    fn a_pinned_picture_model_is_loaded_kept_and_never_let_go_by_a_job() {
        use crate::media::pins;
        use std::os::unix::fs::PermissionsExt;
        let dir = fake_dir("pins");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let worker = dir.join("fake-media");
        std::fs::write(&worker, FAKE_SERVE).unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut cfg = crate::config::default_json();
        let media = crate::models::registry::obj_mut(&mut cfg, &["media"]).unwrap();
        crate::util::set(media, "worker", Json::str(worker.to_string_lossy()));
        crate::util::set(media, "keep_minutes", Json::Int(0));
        crate::util::set(media, "output_dir", Json::str(dir.join("out").to_string_lossy()));
        let model = |arch: &str| Json::obj([("architecture", Json::str(arch)), ("transformer", Json::str("t.gguf")), ("text_encoder", Json::str("te.gguf")), ("vae", Json::str("vae.safetensors")), ("base", Json::str("qwen"))]);
        let image = crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap();
        crate::util::set(image, "models", Json::obj([("qwen", model("qwen-image")), ("moss", model("moss-image"))]));
        let cfg = pins::with(&cfg, "qwen", true);
        let studio = Arc::new(Studio::for_test(&dir, cfg));
        let runner = Arc::clone(&studio);
        std::thread::spawn(move || {
            let media = Arc::clone(&runner.media);
            media.run(&runner);
        });
        let log = || std::fs::read_to_string(dir.join("fake-media.log")).unwrap_or_default();
        let count = |line: &str| log().lines().filter(|l| l.trim() == line).count();
        let state = || studio.media.pin_states().get("qwen").cloned();
        // Loaded with nothing asked, and kept: the keep time (none) and a release pass it by.
        until("the pinned model loaded", || {
            pins::tend(&studio);
            state() == Some(pins::State::Ready)
        });
        assert_eq!(count("started"), 1, "{}\n{}", log(), studio.media.log.tail(20));
        std::thread::sleep(Duration::from_millis(1500));
        studio.media.release_now();
        std::thread::sleep(Duration::from_millis(1500));
        assert_eq!(count("ended"), 0, "kept past the keep time and a release: {}", log());
        let snapshot = crate::resources::snapshot(&studio);
        assert_eq!(snapshot.get("pins").and_then(|p| p.as_array()).map(|p| str_or(&p[0], "state", "")), Some("ready"), "{}", snapshot.to_json());
        let kept = snapshot.get("models").and_then(Json::as_array).unwrap().iter().find(|m| str_or(m, "model", "") == "qwen").cloned().unwrap();
        assert_eq!((kept.get("pinned").and_then(Json::as_bool), kept.get("keep_seconds_left")), (Some(true), Some(&Json::Null)));
        // What would let it go is refused, the pin named; its own pictures are made in the same worker.
        let out = dir.join("out");
        let ask = |prompt: &str, arch: &str, model: &str, kind: Kind| {
            let job = studio.media.submit(kind, Json::obj([("prompt", Json::str(prompt)), ("output_dir", Json::str(out.to_string_lossy())), ("architecture", Json::str(arch))]), model.into(), "1024x1024".into(), 1, 0.0, 50, None);
            studio.media.wait(&job.id, Duration::from_secs(60)).unwrap()
        };
        for (arch, model, kind) in [("moss-image", "moss", Kind::Image), ("ltx-video", "ltx", Kind::Video)] {
            let done = ask("owl", arch, model, kind);
            assert_eq!(done.status, "failed", "{model}");
            assert!(done.error.as_deref().is_some_and(|e| e.contains("pinned picture model qwen")), "{model}: {:?}", done.error);
        }
        assert_eq!(ask("fox", "qwen-image", "qwen", Kind::Image).status, "completed");
        assert_eq!((count("started"), count("ended")), (1, 0), "{}", log());
        // Unpinned: let go as any other model (here at once, with no keep time).
        studio.set_config(pins::with(&studio.config(), "qwen", false)).unwrap();
        until("the unpinned model let go", || count("ended") == 1);
        pins::tend(&studio);
        assert!(state().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A picture model pinned on the eGPU's card: a job refused for the pin (another family's picture, another kind's
    /// worker) leaves the card lent to the pinned worker, its language model not brought back beside it; unpinned, the
    /// card is given back.
    #[cfg(unix)]
    #[test]
    fn a_pin_on_the_card_keeps_it_lent_through_a_job_refused_for_it() {
        use crate::media::pins;
        use std::os::unix::fs::PermissionsExt;
        let dir = fake_dir("pin-card");
        let Some(first) = fake_card(&dir) else { return };
        let worker = dir.join("fake-media");
        std::fs::write(&worker, FAKE_SERVE).unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut cfg = first.config();
        let media = crate::models::registry::obj_mut(&mut cfg, &["media"]).unwrap();
        crate::util::set(media, "worker", Json::str(worker.to_string_lossy()));
        crate::util::set(media, "keep_minutes", Json::Int(0));
        crate::util::set(media, "output_dir", Json::str(dir.join("out").to_string_lossy()));
        let model = |arch: &str| Json::obj([("architecture", Json::str(arch)), ("transformer", Json::str("t.gguf")), ("text_encoder", Json::str("te.gguf")), ("vae", Json::str("vae.safetensors")), ("base", Json::str("qwen"))]);
        let mut image = media.get("image").cloned().unwrap_or(Json::Obj(Vec::new()));
        crate::util::set(&mut image, "models", Json::obj([("qwen", model("qwen-image")), ("moss", model("moss-image"))]));
        crate::util::set(media, "image", image);
        let studio = Arc::new(Studio::for_test(&dir, pins::with(&cfg, "qwen", true)));
        let runner = Arc::clone(&studio);
        std::thread::spawn(move || {
            let media = Arc::clone(&runner.media);
            media.run(&runner);
        });
        let log = || std::fs::read_to_string(dir.join("fake-media.log")).unwrap_or_default();
        until("the pinned model loaded on the card", || {
            pins::tend(&studio);
            studio.media.pin_states().get("qwen") == Some(&pins::State::Ready)
        });
        assert!(log().contains("started tinygpu:/") && studio.egpu.is_lent(), "{}\n{}", log(), studio.media.log.tail(20));
        let out = dir.join("out");
        for (arch, model, kind) in [("moss-image", "moss", Kind::Image), ("ltx-video", "ltx", Kind::Video)] {
            let job = studio.media.submit(kind, Json::obj([("prompt", Json::str("owl")), ("output_dir", Json::str(out.to_string_lossy())), ("architecture", Json::str(arch))]), model.into(), "1024x1024".into(), 1, 0.0, 50, None);
            let done = studio.media.wait(&job.id, Duration::from_secs(60)).unwrap();
            assert!(done.status == "failed" && done.error.as_deref().is_some_and(|e| e.contains("pinned picture model qwen")), "{model}: {:?}", done.error);
            assert!(studio.egpu.is_lent(), "the card stays lent to the pinned worker after {model}'s refusal: {}", studio.egpu.log.tail(20));
        }
        std::thread::sleep(Duration::from_millis(1500));
        assert!(studio.egpu.is_lent() && !log().contains("ended"), "{}", log());
        studio.set_config(pins::with(&studio.config(), "qwen", false)).unwrap();
        until("the card given back once unpinned", || !studio.egpu.is_lent());
        studio.egpu.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A stand-in for this computer's language-model engine: it answers `/health` and every chat ("from this computer"),
    /// and notes its start in `fake-media.log`, beside the picture worker's notes.
    #[cfg(unix)]
    const FAKE_LOCAL_ENGINE: &str = r#"#!/usr/bin/env python3
import http.server, json, os, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake-media.log"), "a").write("engine started\n")
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def whole(self, body):
        body = json.dumps(body).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self): self.whole({"data": [{"id": "m"}]})
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.whole({"choices": [{"index": 0, "message": {"role": "assistant", "content": "from this computer"}}]})
server = http.server.HTTPServer(("127.0.0.1", port), H)
# (as oaiy-llm-server says it once it serves: the studio takes it as ready only after hearing so from it)
sys.stderr.write("oaiy-llm-server: serving m at http://127.0.0.1:%d/v1\n" % port); sys.stderr.flush()
server.serve_forever()
"#;

    /// Pictures on this computer's GPU with no language model there running share one kept worker; the language model
    /// starting (a chat) lets it go first; a picture made while the language model runs pauses it, and its worker is let
    /// go and the model comes back once no picture waits.
    #[cfg(unix)]
    #[test]
    fn pictures_here_share_one_kept_worker_which_makes_way_for_the_language_model() {
        use std::os::unix::fs::PermissionsExt;
        let dir = fake_dir("serve-here");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let (worker, engine) = (dir.join("fake-media"), dir.join("fake-llm"));
        for (path, body) in [(&worker, FAKE_SERVE), (&engine, FAKE_LOCAL_ENGINE)] {
            std::fs::write(path, body).unwrap();
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let mut cfg = crate::config::default_json();
        let llm = crate::models::registry::obj_mut(&mut cfg, &["llm"]).unwrap();
        for key in ["server", "server_webgpu"] {
            crate::util::set(llm, key, Json::str(engine.to_string_lossy()));
        }
        crate::util::set(llm, "models", Json::Arr(vec![Json::obj([("name", Json::str("m")), ("path", Json::str("m.gguf"))])]));
        crate::util::set(llm, "default_model", Json::str("m"));
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["media"]).unwrap(), "worker", Json::str(worker.to_string_lossy()));
        let studio = Arc::new(Studio::for_test(&dir, cfg));
        let runner = Arc::clone(&studio);
        std::thread::spawn(move || {
            let media = Arc::clone(&runner.media);
            media.run(&runner);
        });
        let log = || std::fs::read_to_string(dir.join("fake-media.log")).unwrap_or_default();
        let count = |line: &str| log().lines().filter(|l| l.trim() == line).count();
        let out = dir.join("out");
        let picture = |prompt: &str| {
            let job = studio.media.submit(Kind::Image, Json::obj([("prompt", Json::str(prompt)), ("output_dir", Json::str(out.to_string_lossy()))]), "turbo".into(), "1024x1024".into(), 1, 0.0, 8, None);
            let done = studio.media.wait(&job.id, Duration::from_secs(60)).unwrap();
            assert_eq!(done.status, "completed", "{:?}\n{}", done.error, studio.media.log.tail(20));
        };
        // Two pictures, no language model running: one worker for both, on this computer's GPU, kept after them.
        picture("fox");
        picture("owl");
        assert_eq!((count("started"), count("ended")), (1, 0), "{}", log());
        assert!(!log().contains("tinygpu"), "no card's adapter: {}", log());
        std::thread::sleep(Duration::from_millis(1500));
        assert_eq!(count("ended"), 0, "kept while no language model wants the GPU: {}", log());
        // A chat: the language model starts, and the kept worker is let go before it does.
        let (status, _, body) = chat(&studio, r#"{"model": "m", "messages": [{"role": "user", "content": "hi"}]}"#);
        assert!(status == 200 && body.contains("from this computer"), "{status} {body}\n{}\n{}", studio.media.log.tail(20), studio.llm.log.tail(20));
        let (ended, started) = (log().find("ended"), log().find("engine started"));
        assert!(ended.is_some() && ended < started, "the worker let go before the engine started: {}", log());
        // A picture while the language model runs: it is paused, the picture has a worker of its own again, and once no
        // picture waits that worker is let go and the language model comes back.
        picture("cat");
        assert_eq!(count("started"), 2, "{}", log());
        until("the worker let go and the language model back", || count("ended") == 2 && count("engine started") == 2 && studio.llm.is_running());
        studio.llm.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A kept picture worker as `FAKE_SERVE`, its stages said, that runs out of memory once for the prompt `oom` (the
    /// first worker it is; the next does it).
    #[cfg(unix)]
    const FAKE_SERVE_STAGES: &str = r#"#!/usr/bin/env python3
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
log = os.path.join(here, "fake-media.log")
open(log, "a").write("started\n")
for line in sys.stdin:
    ask = json.loads(line)
    for stage in ["encoding_text", "loading_transformer", "sampling", "decoding"]:
        print(json.dumps({"stage": stage, "image": 1, "step": 1, "steps": 1}), file=sys.stderr, flush=True)
        time.sleep(0.05)
    if ask["prompt"] == "never":
        time.sleep(60)
    if ask["prompt"] == "oom" and not os.path.exists(os.path.join(here, "oom-once")):
        open(os.path.join(here, "oom-once"), "w").write("")
        print(json.dumps({"error": "the GPU is out of memory"}), flush=True)
        continue
    os.makedirs(ask["output_dir"], exist_ok=True)
    path = os.path.join(ask["output_dir"], ask["prompt"] + ".png")
    open(path, "wb").write(b"\x89PNG\r\n\x1a\n")
    print(json.dumps({"data": [{"path": path, "seed": 7, "steps": 8, "transformer": "/a/local/path"}], "seconds": 0.2}), flush=True)
open(log, "a").write("ended\n")
"#;

    /// The scheduler's word on a picture: each stage timed (and the queue's wait), its provenance in the answer (its
    /// file's URL, seed and timings, never a local path); `release` lets its kept worker go at once, not after the keep
    /// time; a job that runs out of memory is tried once more with the kept worker let go; the view of what is loaded
    /// shows the kept worker; and a queue already full refuses a new job.
    #[cfg(unix)]
    #[test]
    fn pictures_are_timed_released_retried_and_turned_away_when_the_queue_is_full() {
        use std::os::unix::fs::PermissionsExt;
        // (the retry event looked for below is in the process's event log, which another test fills)
        let _events = crate::resources::EVENTS_TESTED.lock().unwrap_or_else(|e| e.into_inner());
        let dir = fake_dir("scheduler");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let worker = dir.join("fake-media");
        std::fs::write(&worker, FAKE_SERVE_STAGES).unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut cfg = crate::config::default_json();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["media"]).unwrap(), "worker", Json::str(worker.to_string_lossy()));
        let studio = Arc::new(Studio::for_test(&dir, cfg));
        let runner = Arc::clone(&studio);
        std::thread::spawn(move || {
            let media = Arc::clone(&runner.media);
            media.run(&runner);
        });
        let log = || std::fs::read_to_string(dir.join("fake-media.log")).unwrap_or_default();
        let count = |line: &str| log().lines().filter(|l| l.trim() == line).count();
        let out = dir.join("out");
        let picture = |prompt: &str, release: bool| {
            let job = studio.media.submit(Kind::Image, Json::obj([("prompt", Json::str(prompt)), ("output_dir", Json::str(out.to_string_lossy()))]), "turbo".into(), "1024x1024".into(), 1, 0.0, 8, None);
            if release {
                studio.media.release_after(&job.id);
            }
            studio.media.wait(&job.id, Duration::from_secs(60)).unwrap()
        };
        // timed: the queue's wait, then each stage as it began, the last counted to its end
        let done = picture("fox", false);
        assert_eq!(done.status, "completed", "{:?}", done.error);
        let t = done.timings();
        let stages: Vec<String> = t.get("stages").and_then(Json::as_array).unwrap().iter().map(|s| str_or(s, "stage", "").to_string()).collect();
        assert_eq!(stages, ["starting", "encoding_text", "loading_transformer", "sampling", "decoding"], "{}", t.to_json());
        assert!(t.get("total_seconds").and_then(Json::as_f64).is_some_and(|s| s >= 0.15), "{}", t.to_json());
        assert_eq!(t.get("device").and_then(Json::as_str), Some("gpu0"));
        // its provenance, as an images answer carries it: the worker's record, its paths left out
        let record = done.result.get("data").and_then(|d| d.at(0)).cloned();
        let p = provenance(&done, record.as_ref(), Some("http://x/files/fox.png".into()));
        assert_eq!((p.get("seed").and_then(Json::as_i64), p.get("file").and_then(Json::as_str)), (Some(7), Some("http://x/files/fox.png")));
        assert!(p.get("transformer").is_none() && p.get("timings").is_some_and(|t| t.get("stages").is_some()), "{}", p.to_json());
        // kept, and shown so
        std::thread::sleep(Duration::from_millis(1200));
        assert_eq!((count("started"), count("ended")), (1, 0), "{}", log());
        let view = crate::resources::snapshot(&studio);
        let kept = view.get("models").and_then(Json::as_array).unwrap().iter().find(|m| str_or(m, "kind", "") == "image").cloned().unwrap_or(Json::Null);
        assert_eq!((str_or(&kept, "model", ""), str_or(&kept, "state", "")), ("turbo", "kept"), "{}", view.to_json());
        // MOSS-Image's and FLUX 3 Image Klein's kept side by side in the one worker; a Qwen Image picture lets both go
        let of = |prompt: &str, architecture: &str, model: &str| {
            let job = studio.media.submit(Kind::Image, Json::obj([("prompt", Json::str(prompt)), ("architecture", Json::str(architecture)), ("output_dir", Json::str(out.to_string_lossy()))]), model.into(), "1024x1024".into(), 1, 0.0, 8, None);
            studio.media.wait(&job.id, Duration::from_secs(60)).unwrap().status
        };
        assert_eq!(of("a mug", "moss-image", "moss"), "completed");
        assert_eq!(of("the mug blue", "flux3-klein", "klein"), "completed");
        assert_eq!(studio.media.kept_worker().unwrap().models, ["moss", "klein"]);
        let view = crate::resources::snapshot(&studio);
        let kept: Vec<&str> = view.get("models").and_then(Json::as_array).unwrap().iter().filter(|m| str_or(m, "state", "") == "kept").map(|m| str_or(m, "model", "")).collect();
        assert_eq!(kept, ["moss", "klein"], "{}", view.to_json());
        assert_eq!(of("another mug", "moss-image", "moss"), "completed");
        assert_eq!(studio.media.kept_worker().unwrap().models, ["moss", "klein"], "the same model again loads nothing");
        assert_eq!(of("a fox", "qwen-image", "turbo"), "completed");
        assert_eq!(studio.media.kept_worker().unwrap().models, ["turbo"]);
        assert_eq!((count("started"), count("ended")), (1, 0), "all in the one worker: {}", log());
        // released after a picture that asks: let go as soon as it is done
        assert_eq!(picture("owl", true).status, "completed");
        until("the released worker to end", || count("ended") == 1);
        // out of memory once: tried again (a new worker) and made
        let done = picture("oom", false);
        assert_eq!(done.status, "completed", "{:?}\n{}", done.error, studio.media.log.tail(10));
        assert!(done.stages.iter().any(|s| s.name == "retrying"), "{:?}", done.stages);
        assert!(crate::resources::events(0).iter().any(|e| str_or(e, "event", "") == "retry"));
        // a caller that hangs up mid-picture: its job cancelled, the GPU not held for a picture nobody will take
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = std::net::TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (served, _) = listener.accept().unwrap();
        let gone = studio.media.submit(Kind::Image, Json::obj([("prompt", Json::str("never")), ("output_dir", Json::str(out.to_string_lossy()))]), "turbo".into(), "1x1".into(), 1, 0.0, 100, None);
        until("the hung-up picture to start", || studio.media.get(&gone.id).is_some_and(|j| j.status == "in_progress"));
        let waiter = {
            let (studio, id) = (Arc::clone(&studio), gone.id.clone());
            std::thread::spawn(move || wait_for_caller(&studio, &id, Duration::from_secs(60), Some(&served)).map(|j| j.status))
        };
        std::thread::sleep(Duration::from_millis(1200));
        assert!(!waiter.is_finished(), "it waits while its caller is there");
        drop(client);
        assert_eq!(waiter.join().unwrap().as_deref(), Some("cancelled"));
                // a full queue: a new picture turned away (the runner held up by a picture that never ends)
        let slow = studio.media.submit(Kind::Image, Json::obj([("prompt", Json::str("never")), ("output_dir", Json::str(out.to_string_lossy()))]), "turbo".into(), "1x1".into(), 1, 0.0, 100, None);
        until("the never-ending picture to start", || studio.media.get(&slow.id).is_some_and(|j| j.status == "in_progress"));
        let waiting: Vec<_> = (0..crate::media::MAX_QUEUED).map(|i| studio.media.submit(Kind::Image, Json::obj([("prompt", Json::str(format!("q{i}"))), ("output_dir", Json::str(out.to_string_lossy()))]), "turbo".into(), "1x1".into(), 1, 0.0, 100, None)).collect();
        until("the queue to fill", || studio.media.queued() >= crate::media::MAX_QUEUED);
        let (status, _, body) = ask(&studio, "images", r#"{"prompt": "one too many"}"#);
        assert_eq!(status, 503, "{body}");
        assert!(body.contains("queue is full"), "{body}");
        for j in waiting.iter().chain([&slow]) {
            studio.media.cancel(&j.id);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The card's server, asked who it is at `socket` (as the image worker's adapter first does).
    #[cfg(unix)]
    fn card_hello(socket: &str) -> String {
        use std::io::{Read, Write};
        let mut s = std::os::unix::net::UnixStream::connect(socket).unwrap();
        s.write_all(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        let mut head = [0u8; 12];
        s.read_exact(&mut head).unwrap();
        let n = u64::from_le_bytes(head[4..].try_into().unwrap()) as usize;
        let mut body = vec![0u8; n];
        s.read_exact(&mut body).unwrap();
        String::from_utf8_lossy(&body).into_owned()
    }

    /// With every enabled model set to the eGPU, the page's "Language model" card is the card's server's: its Stop
    /// unloads the model from the card, and its Start and Restart bring it back there. This computer's engine, which
    /// would load the same model a second time, is never started by them.
    #[cfg(unix)]
    #[test]
    fn with_every_model_on_the_egpu_the_language_models_buttons_are_its_servers() {
        let dir = fake_dir("buttons");
        let Some(first) = fake_card(&dir) else { return };
        let mut cfg = first.config();
        if let Some(Json::Arr(models)) = crate::models::registry::obj_mut(&mut cfg, &["llm", "models"]) {
            models.retain(|m| str_or(m, "name", "") == "x");
        }
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["llm"]).unwrap(), "default_model", Json::str("x"));
        let studio = Arc::new(Studio::for_test(&dir, cfg));
        let cfg = studio.config();
        let llm = cfg.get("llm").unwrap();
        assert!(!crate::llm::holds_a_model(llm));
        assert_eq!(studio.egpu.status(llm).get("holds_all"), Some(&Json::Bool(true)));
        let here = || studio.llm.status().get("state").and_then(Json::as_str).unwrap_or("").to_string();
        let there = || studio.egpu.status(llm).get("state").and_then(Json::as_str).unwrap_or("").to_string();

        let ask_x = r#"{"model": "x", "messages": [{"role": "user", "content": "hi"}]}"#;
        let (status, _, body) = chat(&studio, ask_x);
        assert!(status == 200 && body.contains("from the card"), "{status} {body}\n{}", studio.egpu.log.tail(40));
        assert_eq!((here().as_str(), there().as_str(), starts(&studio)), ("stopped", "ready", 1));

        // Not while the card is lent to a picture in the making: its worker is on the socket that server holds.
        let socket = studio.egpu.lend(&cfg, &studio.root, Duration::from_secs(30)).unwrap_or_else(|e| panic!("{e}\n{}", studio.egpu.log.tail(40)));
        crate::admin::llm_stop(&studio, &cfg);
        assert!(card_hello(&socket).contains("\"protocol\""), "the card is the job's still");
        assert!(!studio.egpu.log.tail(400).contains("studio: tinygrad's server stopped"));
        studio.egpu.give_back();
        let (status, _, body) = chat(&studio, ask_x);
        assert!(status == 200 && body.contains("from the card"), "{status} {body}");
        assert_eq!(starts(&studio), 1, "the card was opened once");

        // Stop: the model is the card's, and it is the card's server that stops.
        crate::admin::llm_stop(&studio, &cfg);
        until("the launcher to go", || studio.egpu.log.tail(400).contains("studio: tinygrad's server stopped"));
        assert_eq!((here().as_str(), there().as_str()), ("stopped", "stopped"));

        // Start: on the card again, and nothing on this computer.
        crate::admin::llm_start(&studio, &cfg).unwrap_or_else(|e| panic!("{e}\n{}", studio.egpu.log.tail(40)));
        until("the card's server again", || there() == "ready");
        assert_eq!((here().as_str(), starts(&studio)), ("stopped", 2));
        let (status, _, body) = chat(&studio, ask_x);
        assert!(status == 200 && body.contains("from the card"), "{status} {body}");

        // Restart: stopped and started there.
        crate::admin::llm_stop(&studio, &cfg);
        crate::admin::llm_start(&studio, &cfg).unwrap();
        until("the card's server a third time", || there() == "ready" && starts(&studio) == 3);
        assert_eq!(here(), "stopped");
        studio.egpu.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// One language model loaded at a time, where the default runs: a default chosen on this computer has the card let
    /// go of its model (and this computer's engine begin loading it); one chosen on the eGPU has the card load it at
    /// once, with nothing asked of it yet; a change that leaves the default where it was starts and stops nothing.
    #[cfg(unix)]
    #[test]
    fn choosing_the_default_model_loads_it_where_it_runs_and_lets_the_other_go() {
        let dir = fake_dir("place");
        let Some(studio) = fake_card(&dir) else { return };
        let there = || studio.egpu.status(studio.config().get("llm").unwrap()).get("state").and_then(Json::as_str).unwrap_or("").to_string();
        let with = |edit: &dyn Fn(&mut Json)| {
            let mut cfg = studio.config();
            edit(crate::models::registry::obj_mut(&mut cfg, &["llm"]).unwrap());
            studio.set_config(cfg).unwrap_or_else(|e| panic!("{e}"));
        };
        let ask_x = r#"{"model": "x", "messages": [{"role": "user", "content": "hi"}]}"#;
        let (status, _, body) = chat(&studio, ask_x);
        assert!(status == 200 && body.contains("from the card"), "{status} {body}\n{}", studio.egpu.log.tail(40));
        assert_eq!(starts(&studio), 1);

        // y, this computer's: the card lets go of x, and this computer's engine is asked to load y
        with(&|llm| crate::util::set(llm, "default_model", Json::str("y")));
        until("the card to let go", || there() == "stopped");
        until("y asked for here", || studio.log.tail(100).contains("y did not start loading on this computer") || studio.log.tail(100).contains("loading y on this computer"));

        // x, the card's: loaded there at once, with no request for it
        with(&|llm| crate::util::set(llm, "default_model", Json::str("x")));
        until("x on the card again", || there() == "ready");
        assert_eq!(studio.llm.status().get("state").and_then(Json::as_str), Some("stopped"), "nothing held here beside the card's");
        assert_eq!(starts(&studio), 2);

        // another setting (none of the language model's launch), the default where it was: nothing started or stopped
        let mut cfg = studio.config();
        crate::util::set(crate::models::registry::obj_mut(&mut cfg, &["media"]).unwrap(), "resume_llm", Json::Bool(false));
        studio.set_config(cfg).unwrap();
        std::thread::sleep(Duration::from_millis(300));
        assert_eq!((there().as_str(), starts(&studio)), ("ready", 2));
        studio.egpu.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn a_picture_borrows_the_card_its_engine_pauses_and_comes_back_after() {
        let dir = fake_dir("lend");
        let Some(studio) = fake_card(&dir) else { return };
        let ask_x = r#"{"model": "x", "messages": [{"role": "user", "content": "hi"}]}"#;
        let (status, _, body) = chat(&studio, ask_x);
        assert!(status == 200 && body.contains("from the card"), "{status} {body}\n{}", studio.egpu.log.tail(40));

        // Lent: the engine stopped and its buffer freed, the card still held, its socket answering the worker.
        let cfg = studio.config();
        let socket = studio.egpu.lend(&cfg, &studio.root, Duration::from_secs(30)).unwrap_or_else(|e| panic!("{e}\n{}", studio.egpu.log.tail(40)));
        assert!(card_hello(&socket).contains("\"protocol\""));
        let status_now = studio.egpu.status(cfg.get("llm").unwrap());
        assert_eq!((status_now.get("lent"), status_now.get("paused")), (Some(&Json::Bool(true)), Some(&Json::Bool(true))));
        assert!(studio.egpu.log.tail(400).contains("oaiy-egpu: paused"));

        // A chat meanwhile waits for the card, and is answered once it is given back and the engine is there again; one that
        // has no time to wait is told that it is taken.
        let asked = {
            let studio = Arc::clone(&studio);
            std::thread::spawn(move || chat(&studio, ask_x))
        };
        let (status, _, said) = ask_with(&studio, "chat", &[("X-OAIY-Wait", "0")], ask_x);
        assert!(status == 503 && said.contains(r#""busy""#), "{status} {said}");
        std::thread::sleep(Duration::from_millis(1500));
        assert!(!asked.is_finished(), "a chat is not answered while the card is lent");
        studio.egpu.give_back();
        let (status, _, body) = asked.join().unwrap();
        assert!(status == 200 && body.contains("from the card"), "{status} {body}");
        assert!(studio.egpu.log.tail(400).contains("oaiy-egpu: resumed"));
        assert_eq!(starts(&studio), 1, "the card was opened once");

        // Not running: lent all the same, the card opened with its engine paused, which a chat for its model brings.
        studio.egpu.stop();
        until("the launcher to go", || studio.egpu.log.tail(400).contains("studio: tinygrad's server stopped"));
        let socket = studio.egpu.lend(&cfg, &studio.root, Duration::from_secs(30)).unwrap_or_else(|e| panic!("{e}\n{}", studio.egpu.log.tail(40)));
        assert!(card_hello(&socket).contains("\"protocol\""));
        studio.egpu.give_back();
        let status_now = studio.egpu.status(cfg.get("llm").unwrap());
        assert_eq!(status_now.get("paused"), Some(&Json::Bool(true)), "not brought back for nothing");
        let (status, _, body) = chat(&studio, ask_x);
        assert!(status == 200 && body.contains("from the card"), "{status} {body}");
        assert_eq!(starts(&studio), 2);
        studio.egpu.stop();
        if std::env::var("SHOW_EGPU_LOG").is_ok() {
            eprintln!("{}", studio.egpu.log.tail(400));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_models_asked_for_at_once_are_each_answered_and_neither_load_is_stopped_for_the_other() {
        let dir = fake_dir("two");
        let Some(studio) = fake_tinygrad(&dir, "1.5", "") else { return };
        let engine = StandIn::new(ENGINE_SAYS);
        studio.llm.adopt(&engine.addr, "sk-studio-test");
        // Both at once: one loads and answers, then the other, each started once. (Counted as waiting for the
        // model that is loading, the first's request keeps it; before, each stopped the other's load in turn.)
        let asked = ["x", "y"].map(|m| {
            let studio = Arc::clone(&studio);
            std::thread::spawn(move || chat(&studio, &format!(r#"{{"model": "{m}", "messages": [{{"role": "user", "content": "hi"}}]}}"#)))
        });
        for (m, reply) in ["x", "y"].into_iter().zip(asked) {
            let (status, _, body) = reply.join().unwrap();
            assert_eq!(status, 200, "{m}: {body}\n{}", studio.egpu.log.tail(40));
            assert!(body.contains(&format!("{m}.gguf thinking=0")), "{m} answered by its own model, not asked to think: {body}");
        }
        assert_eq!(starts(&studio), 2, "each model started once:\n{}", studio.egpu.log.tail(40));
        assert!(engine.requests().is_empty(), "this computer's engine was not asked");
        // Itself: nothing without the key, whatever the method, and nothing at all on the computer's other address.
        let cfg = studio.config();
        let held = studio.egpu.held().unwrap();
        let (endpoint, lease) = studio.egpu.ensure(&cfg, &dir, &held, Duration::from_secs(30)).map_err(|e| format!("{e:?}")).unwrap();
        let auth = format!("Bearer {}", endpoint.key);
        let status = |method: &str, path: &str, headers: &[(&str, &str)]| fetch(&endpoint.addr, method, path, headers, b"{}", Duration::from_secs(10)).unwrap().status;
        assert_eq!((status("GET", "/v1/models", &[]), status("GET", "/", &[]), status("PUT", "/x", &[]), status("POST", "/v1/chat/completions", &[("Authorization", "Bearer wrong")])), (401, 401, 401, 401));
        assert_eq!((status("GET", "/v1/models", &[("Authorization", &auth)]), status("PUT", "/x", &[("Authorization", &auth)])), (200, 200));
        let port: u16 = endpoint.addr.rsplit(':').next().unwrap().parse().unwrap();
        let elsewhere = std::net::UdpSocket::bind("0.0.0.0:0").and_then(|s| s.connect("192.0.2.1:9").and_then(|()| s.local_addr())).ok().map(|a| a.ip()).filter(|ip| !ip.is_loopback() && !ip.is_unspecified());
        if let Some(ip) = elsewhere {
            assert!(std::net::TcpStream::connect_timeout(&std::net::SocketAddr::new(ip, port), Duration::from_secs(3)).is_err(), "it answers on {ip}");
        }
        // A start by hand of the model it has changes nothing; of the other, while this one is being used, is
        // refused and cuts nothing off.
        let other = if held == "x" { "y" } else { "x" };
        assert_eq!(studio.egpu.start(&cfg, &dir, &held), Ok(()));
        let refused = studio.egpu.start(&cfg, &dir, other).unwrap_err();
        assert!(refused.contains(&format!("answering with {held}")), "{refused}");
        assert_eq!((starts(&studio), studio.egpu.state()), (2, crate::llm::State::Ready));
        drop(lease);
        // Let go of without being stopped (as when the studio dies): its standard input closes and it goes.
        assert!(studio.egpu.let_go(Duration::from_secs(15)), "the server outlived the studio");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stop_while_the_server_is_starting_holds_and_the_waiting_request_is_answered_here() {
        let dir = fake_dir("stop");
        let Some(studio) = fake_tinygrad(&dir, "4", "small") else { return };
        let engine = StandIn::new(ENGINE_SAYS);
        studio.llm.adopt(&engine.addr, "sk-studio-test");
        let asking = {
            let studio = Arc::clone(&studio);
            std::thread::spawn(move || chat(&studio, r#"{"model": "x", "messages": [{"role": "user", "content": "hi"}]}"#))
        };
        until("the server to be starting", || studio.egpu.state() == crate::llm::State::Starting);
        studio.egpu.stop();
        // The request that was waiting for it is answered by this computer's engine, with the model that stands
        // in, and does not start the server again.
        let (status, _, body) = asking.join().unwrap();
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("on this computer"), "{body}");
        assert_eq!(engine.requests().last().unwrap().1.get("model").and_then(Json::as_str), Some("small"));
        std::thread::sleep(Duration::from_secs(1));
        assert_eq!((starts(&studio), studio.egpu.state()), (1, crate::llm::State::Stopped), "{}", studio.egpu.log.tail(20));
        // The next request starts it afresh.
        let (status, _, body) = chat(&studio, r#"{"model": "x", "messages": [{"role": "user", "content": "hi"}]}"#);
        assert_eq!(status, 200, "{body}\n{}", studio.egpu.log.tail(20));
        assert!(body.contains("x.gguf"), "{body}");
        studio.egpu.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stream_cut_short_is_not_passed_on_as_a_finished_reply() {
        let dir = fake_dir("cut");
        let Some(studio) = fake_tinygrad(&dir, "0.2", "small") else { return };
        let engine = StandIn::new(ENGINE_SAYS);
        studio.llm.adopt(&engine.addr, "sk-studio-test");
        // A stream that runs to its end arrives whole.
        let (status, kind, body) = chat(&studio, r#"{"model": "x", "stream": true, "messages": [{"role": "user", "content": "hi"}]}"#);
        assert_eq!((status, kind.as_str()), (200, "text/event-stream"), "{body}\n{}", studio.egpu.log.tail(20));
        assert!(body.contains("x.gguf") && body.trim_end().ends_with("data: [DONE]"), "{body}");
        // One whose server dies mid-reply (the card unplugged): the client's connection breaks; it is not handed
        // the first words as a whole reply.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let served = Arc::clone(&studio);
        std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            oaiy_engine::http::serve(stream, |req, w| handle(&served, req, w, Matched { target: "chat".into(), spec: "openai".into(), rest: String::new() }, true));
        });
        let reply = fetch(&addr, "POST", "/v1/chat/completions", &[("Content-Type", "application/json")], br#"{"model": "x", "stream": true, "messages": [{"role": "user", "content": "cut"}]}"#, Duration::from_secs(60)).unwrap();
        assert_eq!(reply.status, 200);
        let read = reply.body(8 << 20);
        assert!(read.is_err(), "a broken stream, not a reply: {:?}", read.map(|b| String::from_utf8_lossy(&b).into_owned()));
        // Its process has gone: the next chats are this computer's engine's.
        until("the server to be seen gone", || studio.egpu.state() == crate::llm::State::Failed);
        let (status, _, body) = chat(&studio, r#"{"model": "x", "messages": [{"role": "user", "content": "hi"}]}"#);
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("on this computer"), "{body}");
        studio.egpu.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn byte_ranges_follow_rfc_7233() {
        assert_eq!(byte_range("bytes=0-99", 1000), Range::Part(0, 99));
        assert_eq!(byte_range("bytes=500-", 1000), Range::Part(500, 999));
        assert_eq!(byte_range("bytes=-100", 1000), Range::Part(900, 999));
        assert_eq!(byte_range("bytes=-5000", 1000), Range::Part(0, 999));
        assert_eq!(byte_range("bytes=990-2000", 1000), Range::Part(990, 999));
        assert_eq!(byte_range("bytes=1000-", 1000), Range::Unsatisfiable);
        assert_eq!(byte_range("bytes=-0", 1000), Range::Unsatisfiable);
        // Several ranges, other units and nonsense are ignored: the whole file.
        assert_eq!(byte_range("bytes=0-1,5-9", 1000), Range::Whole);
        assert_eq!(byte_range("items=0-1", 1000), Range::Whole);
        assert_eq!(byte_range("bytes=9-3", 1000), Range::Whole);
        assert_eq!(byte_range("bytes=x-", 1000), Range::Whole);
    }

    #[test]
    fn jobs_render_as_openai_video_objects() {
        let m = crate::media::Media::new();
        let job = m.submit(Kind::Video, Json::obj([("prompt", Json::str("waves"))]), "ltx".into(), "1024x576".into(), 1, 4.0, 10, None);
        let v = video_object(&job);
        assert_eq!(v.get("object").and_then(Json::as_str), Some("video"));
        assert_eq!(v.get("status").and_then(Json::as_str), Some("queued"));
        assert_eq!(v.get("seconds").and_then(Json::as_str), Some("4"));
        assert_eq!(v.get("error"), Some(&Json::Null));
        m.cancel(&job.id);
        let v = video_object(&m.get(&job.id).unwrap());
        assert_eq!(v.get("status").and_then(Json::as_str), Some("failed"));
        assert_eq!(v.get("error").unwrap().get("code").and_then(Json::as_str), Some("cancelled"));
    }

    #[test]
    fn jobs_render_as_3d_model_objects() {
        let m = crate::media::Media::new();
        let request = Json::obj([("kind", Json::str("model3d")), ("seed", Json::Int(7)), ("resolution", Json::Int(1536))]);
        let job = m.submit(Kind::Model3d, request, "pixal3d".into(), "1536, 200000 faces".into(), 1, 0.0, 10, None);
        assert!(job.id.starts_with("m3d_"));
        let v = model3d_object(&job);
        assert_eq!(v.get("object").and_then(Json::as_str), Some("model3d"));
        assert_eq!(v.get("status").and_then(Json::as_str), Some("queued"));
        assert_eq!(v.get("format").and_then(Json::as_str), Some("glb"));
        assert_eq!((v.get("seed").and_then(Json::as_i64), v.get("resolution").and_then(Json::as_i64)), (Some(7), Some(1536)));
        assert_eq!(v.get("error"), Some(&Json::Null));
        m.cancel(&job.id);
        let v = model3d_object(&m.get(&job.id).unwrap());
        assert_eq!(v.get("status").and_then(Json::as_str), Some("failed"));
        assert_eq!(v.get("error").unwrap().get("code").and_then(Json::as_str), Some("cancelled"));
        assert_eq!(content_type(std::path::Path::new("a/model.glb")), "model/gltf-binary");
    }

    #[test]
    fn create_voice_incognito_and_unkept_use_scratch_and_clean_up_on_failure() {
        let dir = std::env::temp_dir().join(format!("oaiy-studio-voice-priv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("breeze")).unwrap();
        let mut cfg = crate::config::default_json();
        let speech = crate::models::registry::obj_mut(&mut cfg, &["media", "speech"]).unwrap();
        crate::util::set(speech, "models", Json::parse(br#"{"breeze":{"breeze":"breeze"}}"#).unwrap());
        let studio = Arc::new(Studio::for_test(&dir, cfg));

        for (label, extra_hdr, body) in [
            ("incognito", Some(("X-OAIY-Incognito", "1")), r#"{"name":"Ghost","description":"soft whisper"}"#),
            ("keep_false", None, r#"{"name":"Temp","description":"warm baritone","keep":false}"#),
        ] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap().to_string();
            let served = Arc::clone(&studio);
            let server = std::thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                let _ = oaiy_engine::http::serve(stream, |req, w| {
                    handle(&served, req, w, Matched { target: "voices".into(), spec: "openai".into(), rest: String::new() }, true)
                });
            });
            let body_bytes = body.as_bytes().to_vec();
            let client = std::thread::spawn(move || {
                let mut hdrs = vec![("Content-Type", "application/json")];
                if let Some(h) = extra_hdr {
                    hdrs.push(h);
                }
                fetch(&addr, "POST", "/v1/audio/voices", &hdrs, &body_bytes, Duration::from_secs(30)).unwrap().status
            });

            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            let id = loop {
                if let Some(id) = studio.media.private_activity().as_array().and_then(|a| a.first()).and_then(|j| j.get("id")).and_then(Json::as_str).map(String::from) {
                    break id;
                }
                assert!(std::time::Instant::now() < deadline, "{label}: expected incognito voice job in private_activity");
                std::thread::sleep(Duration::from_millis(10));
            };

            let job = studio.media.get(&id).expect("job present while queued");
            assert!(job.incognito, "{label}: job must be marked incognito");
            assert!(studio.media.list().is_empty(), "{label}: private voice job must not appear in list()");
            let scratch = job.scratch.clone().expect("scratch dir assigned");
            let out_dir = str_or(&job.request, "output_dir", "");
            assert!(std::path::Path::new(out_dir).starts_with(&scratch), "{label}: output_dir {out_dir} must live inside scratch {}", scratch.display());
            std::fs::create_dir_all(&scratch).unwrap();
            std::fs::write(scratch.join("leftover.wav"), b"RIFF").unwrap();

            assert!(studio.media.cancel(&id));
            let status = client.join().unwrap();
            let _ = server.join();
            assert_eq!(status, 500, "{label}: cancelled job returns 500");
            assert!(studio.media.get(&id).is_none(), "{label}: job removed after failure");
            assert!(!scratch.exists(), "{label}: scratch dir deleted after failure");
            assert!(!dir.join("outputs").join("voices").exists(), "{label}: no files in outputs/voices");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
