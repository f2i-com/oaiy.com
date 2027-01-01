//! The OpenAI-compatible endpoints: `POST /v1/chat/completions` (streamed as
//! server-sent events or whole), `POST /v1/completions` (raw text),
//! `GET /v1/models` and `GET /health`.
//!
//! Chat requests go through the DeepSeek-V4.1 chat format ([`crate::dsv41::chat`]):
//! `tools` and `response_format` attach to the system message, reasoning
//! comes back as `reasoning_content` (as DeepSeek's own API does), and the
//! model's DSML tool calls come back as OpenAI `tool_calls`.
//!
//! A streamed chat reply starts at once: while the prompt goes in (minutes,
//! for a long one on cold caches) chunks with no choices carry
//! `oaiy_progress: {prompt_done, prompt_total}` (tokens the prefix cache did
//! not hold), which OpenAI clients skip. A tool call comes whole at the end
//! of the reply; while one is being written, such chunks carry
//! `oaiy_tool: {calls, name, parameter, chars, tail}` (the last lines of
//! the parameter being written), a few times a second.
//!
//! Images (`image_url` parts: base64 `data:` URLs, or local paths when the
//! server allows them) are decoded and sized here, on the request's thread,
//! with the reference's preprocessing; the worker runs them through the
//! vision tower.

use std::io;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::dsv41::chat::{self, Delta, Mode};
use crate::dsv41::config::VisionConfig;
use crate::dsv41::vision;
use oaiy_engine::json::Json;

use crate::engines::job::{Event, Finish, Job, JobImage, Sampling};
use crate::models::Refused;
use oaiy_engine::http::{respond, Refusal, Request, Stream};

pub mod live;

pub struct Config {
    pub model_name: String,
    pub api_key: Option<String>,
    pub max_seq: usize,
    /// Mode when a request does not ask for one.
    pub thinking: bool,
    pub effort: u32,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    /// Repeat penalty on reply prose when a request gives none (1 = off).
    pub repeat_penalty: f32,
    /// The vision tower's config when it is loaded (else images are refused).
    pub vision: Option<VisionConfig>,
    pub qwen_vision: Option<crate::llm::MmProjConfig>,
    /// MiniCPM-V 4.7's pictures (a Qwen3.5 model with its projector): cut into tiles and laid out on canvases.
    pub minicpmv: Option<crate::engines::qwen::MiniCpmV>,
    /// Gemma 4's pictures, where its vision projector is loaded.
    pub gemma_vision: Option<GemmaVision>,
    /// GLM-5.3 Flash's pictures, where its vision projector is loaded.
    pub glm_vision: Option<GlmVision>,
    /// Inkling-2 / Inkling-2-Mini's pictures, where its built-in or mmproj vision tower is loaded.
    pub inkling_vision: Option<InklingVision>,
    /// Baidu Unlimited-SVG's DeepEncoder input side length (default `2048` -> 1,057 tokens per image).
    pub unlimited_svg_vision: Option<usize>,
    /// The token a picture stands as in a prompt; none on a model with no picture token. (No number can mean none:
    /// every id is some model's token, and id 0 is `!` in a byte-level vocabulary, so a text-only model that said 0
    /// refused any prompt with a `!` in it.)
    pub image_token_id: Option<u32>,
    /// Whether it hears and speaks itself, and holds live conversations ([`live`]).
    pub speech: bool,
    /// Whether an image may name a file on this machine (a path or file://
    /// URL); off unless the server only listens on loopback.
    pub local_images: bool,
}

impl Config {
    /// Whether a prompt holds this model's picture token, which a prompt with no picture to go with it must not.
    pub(crate) fn holds_image_token(&self, prompt: &[u32]) -> bool {
        self.image_token_id.is_some_and(|id| prompt.contains(&id))
    }
}

/// How Gemma 4 takes a picture: sized to at most `max_soft_tokens` (of `patch` pixels' patches, 3 x 3 a token), its
/// soft tokens between `open` (`<|image>`) and `close` (`<image|>`) in place of its marker (`<|image|>`, which the
/// soft tokens are too).
#[derive(Clone, Copy, Debug)]
pub struct GemmaVision {
    pub patch: usize,
    pub max_soft_tokens: usize,
    pub open: u32,
    pub close: u32,
}

/// GLM-5.3 Flash's pictures: its tower's geometry (patch and merge, for sizing a picture) and the tokens a
/// picture is at most.
#[derive(Clone, Debug)]
pub struct GlmVision {
    pub shape: crate::llm::arch::glm5next::vision::VisionShape,
    pub max_tokens: usize,
}

/// Inkling-2 / Inkling-2-Mini's pictures: its vision tower config and maximum merged image tokens.
#[derive(Clone, Debug)]
pub struct InklingVision {
    pub cfg: crate::llm::arch::inkling2::vision::Inkling2VisionConfig,
    pub max_tokens: usize,
}

pub struct Server {
    pub images: Arc<crate::media::Images>,
    // more than one configured model, switched on demand.
    /// The configured models and whichever is loaded. A request naming a different
    /// one unloads the current model first — see [`crate::models::Models::activate`].
    pub models: Arc<crate::models::Models>,
    /// Server-wide, not per model.
    pub api_key: Option<String>,
    pub local_images: bool,
    /// Every request incognito (`--incognito`); otherwise per request.
    pub incognito: bool,
    /// The configured context cap (0: each model's own), for `/v1/models`. What a
    /// model actually allows is in its own `Config` once it is loaded.
    pub ctx: usize,
    /// Whether it listens on loopback only: a request then has to name loopback as its `Host` (see [`Server::gate`]).
    pub loopback: bool,
    /// The live conversation there is.
    pub talks: live::Talks,
}

struct ApiError {
    status: u16,
    message: String,
    code: &'static str,
}

impl From<Refused> for ApiError {
    fn from(why: Refused) -> Self {
        match why {
            Refused::Busy(message) => ApiError { status: 503, message, code: "busy" },
            Refused::Failed(message) => ApiError { status: 400, message, code: "model_not_found" },
            Refused::Gone => closed(io::ErrorKind::ConnectionAborted.into()),
        }
    }
}

fn bad(message: impl Into<String>) -> ApiError {
    ApiError { status: 400, message: message.into(), code: "invalid_request" }
}

/// The start of [`past_context`]'s words: how [`image_refusal`] knows them.
const PAST_CONTEXT: &str = "the prompt with its pictures is ";

/// A prompt its pictures take past the context (`max_seq`), in the words [`Server::submit`] refuses a prompt of text
/// with (OpenAI's, which clients look for): OAIY's Agent compacts its conversation and asks again, where "past the
/// context" it took for another error, and ended the run. `tokens`: the prompt with its pictures, or as much of it as was
/// counted when it passed the context. [`image_refusal`] sends it with its code.
pub(crate) fn past_context(tokens: impl std::fmt::Display, max_seq: usize) -> String {
    format!("{}{tokens} tokens, and the model's maximum context length is {max_seq} tokens here", PAST_CONTEXT)
}

/// What a run the GPUs had no room for is answered with (`engines::qwen`, when letting go of what the model keeps on
/// them and asking once more did not make room): past the context as a prompt of text past it is (code
/// `context_length_exceeded`), the context the conversation's cache had room for before it had to grow (`fits`) as the
/// model's maximum length, in the words clients look for, so that OAIY's Agent takes it as its window, compacts and goes
/// on. It was "native Qwen inference failed", which ended the Agent's run.
pub(crate) const NO_ROOM: &str = "the GPUs have no room beside what else is on them for this conversation's cache at ";

pub(crate) fn no_room_context(needed: usize, fits: usize) -> String {
    format!("{NO_ROOM}{needed} positions, and the model's maximum context length is {fits} tokens here while they hold what they do")
}

/// The code an engine's error goes to its client with: a run the GPUs had no room for as a prompt past the context
/// ([`no_room_context`]), a guard's or the tool contract's as theirs, anything else the server's own.
fn error_code(e: &str) -> &'static str {
    if e.starts_with(NO_ROOM) {
        "context_length_exceeded"
    } else if e.contains(TOOL_CONTRACT_CODE) {
        TOOL_CONTRACT_CODE
    } else if e.contains(crate::guards::repetition::CODE) {
        crate::guards::repetition::CODE
    } else if e.contains(crate::guards::observer::CODE) {
        crate::guards::observer::CODE
    } else {
        "server_error"
    }
}

/// A request's pictures refused, as the client is told: past the context ([`past_context`]) as a prompt of text past it
/// is, with the code `context_length_exceeded`; anything else as a request the server cannot take.
fn image_refusal(message: String) -> ApiError {
    if message.starts_with(PAST_CONTEXT) {
        ApiError { status: 400, message, code: "context_length_exceeded" }
    } else {
        bad(message)
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn random_id(prefix: &str) -> String {
    static ID_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = ID_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut s = SystemTime::now().duration_since(UNIX_EPOCH).map_or(7, |d| d.as_nanos() as u64)
        ^ (std::process::id() as u64).wrapping_shl(32)
        ^ seq.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let alphabet = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut out = String::from(prefix);
    for _ in 0..24 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push(alphabet[(s >> 33) as usize % alphabet.len()] as char);
    }
    out
}

/// How long a request waits on the model before showing it is still alive:
/// a comment line on an event stream, or a check that the client is still
/// connected. A long prompt takes minutes, and harnesses time out on silence.
const KEEPALIVE: Duration = Duration::from_secs(10);

/// How often a tool call being written is previewed, and how much of it.
const PREVIEW_EVERY: Duration = Duration::from_millis(300);
const PREVIEW_LINES: usize = 8;
const PREVIEW_CHARS: usize = 800;

/// The last `lines` lines of `text`, at most `max_chars` characters.
fn tail_of(text: &str, lines: usize, max_chars: usize) -> &str {
    let start = text.rmatch_indices('\n').nth(lines.saturating_sub(1)).map_or(0, |(i, _)| i + 1);
    let tail = &text[start..];
    let skip = tail.chars().count().saturating_sub(max_chars);
    tail.char_indices().nth(skip).map_or(tail, |(i, _)| &tail[i..])
}

/// Whether the client is still connected (has not closed its end).
fn client_alive(s: &TcpStream) -> bool {
    if s.set_nonblocking(true).is_err() {
        return true;
    }
    let r = s.peek(&mut [0u8; 1]);
    let _ = s.set_nonblocking(false);
    match r {
        Ok(0) => false,
        Ok(_) => true,
        Err(e) => e.kind() == io::ErrorKind::WouldBlock,
    }
}

/// The next event from the model, keeping the connection alive meanwhile:
/// `None` when the model side is gone. A client that has left cancels the
/// job (and `gone` is set). An event stream's client is found gone at a send;
/// a whole reply's is looked at every [`KEEPALIVE`] (`checked`: when it last
/// was) whether events come or not, as a reply whose tokens keep coming never
/// waits long enough for the timeout below.
fn next_event(rx: &mpsc::Receiver<Event>, sse: &mut Option<Stream>, peer: Option<&TcpStream>, cancel: &AtomicBool, gone: &mut bool, checked: &mut Instant) -> Option<Event> {
    loop {
        match rx.recv_timeout(KEEPALIVE) {
            Ok(ev) => {
                if sse.is_none() && !*gone && checked.elapsed() >= KEEPALIVE {
                    *checked = Instant::now();
                    if !peer.is_none_or(client_alive) {
                        cancel.store(true, Ordering::Relaxed);
                        *gone = true;
                    }
                }
                return Some(ev);
            }
            Err(RecvTimeoutError::Disconnected) => return None,
            Err(RecvTimeoutError::Timeout) => {
                *checked = Instant::now();
                let alive = match sse.as_mut() {
                    Some(s) => s.send(b": keepalive\n\n").is_ok(),
                    None => peer.is_none_or(client_alive),
                };
                if !alive {
                    cancel.store(true, Ordering::Relaxed);
                    *gone = true;
                }
            }
        }
    }
}

/// Whether an `Authorization` header carries `key`: its scheme in any case (as RFC 9110 has it), the key compared in a
/// time that does not tell how much of it a guess had right.
fn key_matches(header: Option<&str>, key: &str) -> bool {
    let Some((scheme, given)) = header.map(str::trim).and_then(|h| h.split_once(' ')) else { return false };
    scheme.eq_ignore_ascii_case("bearer") && same_secret(given.trim().as_bytes(), key.as_bytes())
}

fn same_secret(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        diff |= usize::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    std::hint::black_box(diff) == 0
}

/// Whether a `Host` (or an origin's host), its port aside, is this computer's loopback: `localhost` (and names under
/// it, which browsers keep on loopback whatever DNS says) or a loopback address.
fn loopback_name(host: &str) -> bool {
    let host = host.trim().to_ascii_lowercase();
    if let Some(rest) = host.strip_prefix('[') {
        let Some((inner, after)) = rest.split_once(']') else { return false };
        let port_ok = after.is_empty()
            || after
                .strip_prefix(':')
                .is_some_and(|p| p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok());
        return port_ok
            && inner
                .parse::<std::net::Ipv6Addr>()
                .is_ok_and(|ip| ip.to_canonical().is_loopback());
    }
    let name = if host.parse::<std::net::IpAddr>().is_ok() {
        host.as_str()
    } else {
        match host.rsplit_once(':') {
            Some((name, port)) if port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok() => name,
            Some(_) => return false,
            None => host.as_str(),
        }
    };
    name == "localhost"
        || (name.ends_with(".localhost") && name.len() > ".localhost".len())
        || name.parse::<std::net::IpAddr>().is_ok_and(|ip| match ip {
            std::net::IpAddr::V4(v4) => v4.is_loopback(),
            std::net::IpAddr::V6(v6) => v6.to_canonical().is_loopback(),
        })
}

/// Whether an `Origin` is a page served from this computer's loopback.
fn loopback_origin(origin: &str) -> bool {
    let origin = origin.trim();
    let rest = origin.strip_prefix("http://").or_else(|| origin.strip_prefix("https://"));
    rest.is_some_and(|host| !host.contains('/') && loopback_name(host))
}

fn json_response(w: &mut TcpStream, status: u16, v: &Json) -> io::Result<bool> {
    respond(w, status, "application/json", v.to_json().as_bytes(), true)?;
    Ok(true)
}

fn error_response(w: &mut TcpStream, e: &ApiError) -> io::Result<bool> {
    let v = Json::obj([(
        "error",
        Json::obj([("message", Json::str(&e.message)), ("type", Json::str("invalid_request_error")), ("code", Json::str(e.code))]),
    )]);
    json_response(w, e.status, &v)
}

/// A request refused on its head, before its body is read: a wrong or missing key; on a server with no key, a page of
/// another site (an `Origin` not of this computer's loopback: such a server answers whoever reaches it, and a page in a
/// browser can); and on one that listens on loopback only, a `Host` naming anything else (a site's name pointed at
/// 127.0.0.1, which a browser takes for that site's own server).
fn gate(key: Option<&str>, loopback: bool, req: &Request) -> Option<Refusal> {
    if loopback && req.header("host").is_some_and(|h| !loopback_name(h)) {
        return Some(Refusal::new(403, "this server answers to its loopback address only (localhost or 127.0.0.1)", "forbidden_host"));
    }
    let path = req.route();
    let key = key.filter(|k| !k.is_empty());
    match key {
        None if req.header("origin").is_some_and(|o| !loopback_origin(o)) => Some(Refusal::new(
            403,
            "this server has no API key, so it answers no web page but this computer's own; start it with --api-key to serve others",
            "forbidden_origin",
        )),
        Some(key) if req.method != "OPTIONS" && path != "/health" && path != "/" && !key_matches(req.header("authorization"), key) => {
            Some(Refusal::new(401, "missing or wrong API key", "invalid_api_key"))
        }
        _ => None,
    }
}

/// What a connection past the limit is for ([`oaiy_engine::http::slot`]): a host's look at `/health`, which is how it
/// tells a server that is busy from one to start again. All else is told it is busy.
fn past_the_limit(req: &Request) -> Option<Refusal> {
    let probe = req.method == "GET" && matches!(req.route(), "/health" | "/");
    (!probe).then(|| Refusal::new(503, "too many connections: try again shortly", "busy"))
}

impl Server {
    /// [`gate`]'s answer for this server, on a connection that is or is not one for a probe alone.
    pub fn gate(&self, req: &Request, probe_only: bool) -> Option<Refusal> {
        gate(self.api_key.as_deref(), self.loopback, req).or_else(|| if probe_only { past_the_limit(req) } else { None })
    }

    /// One request; returns whether the connection may stay open.
    pub fn handle(&self, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
        if req.method == "OPTIONS" {
            respond(w, 204, "text/plain", b"", true)?;
            return Ok(true);
        }
        let path = req.path.split('?').next().unwrap_or("");
        if path == "/health" || path == "/" {
            return json_response(w, 200, &Json::obj([("status", Json::str("ok"))]));
        }
        if let Some(key) = self.api_key.as_deref().filter(|k| !k.is_empty()) {
            if !key_matches(req.header("authorization"), key) {
                return error_response(w, &ApiError { status: 401, message: "missing or wrong API key".into(), code: "invalid_api_key" });
            }
        }
        let result = match (req.method.as_str(), path) {
            ("POST", "/v1/images/generations") => {
                match Self::parse_body(req).and_then(|body| {
                    crate::media::reference_paths(&body,self.local_images).map_err(bad)?;
                    self.images.submit(&body).map_err(bad)
                }) {
                    Ok(job)=>return json_response(w,202,&job),Err(e)=>Err(e),
                }
            }
            ("POST", "/v1/videos/generations") => {
                match Self::parse_body(req).and_then(|body| {
                    for key in ["image", "end_image"] {
                        crate::media::video_reference_path(&body, key, self.local_images).map_err(bad)?;
                    }
                    self.images.submit_video(&body).map_err(bad)
                }) {
                    Ok(job) => return json_response(w,202,&job), Err(e) => Err(e),
                }
            }
            ("GET", "/v1/images/status" | "/v1/videos/status") => return json_response(w,200,&self.images.status()),
            ("POST", "/v1/images/cancel" | "/v1/videos/cancel") => {self.images.cancel();return json_response(w,200,&self.images.status());}
            ("POST", "/v1/images/release" | "/v1/videos/release") => {
                match self.images.release(){Ok(())=>return json_response(w,200,&Json::obj([("released",Json::Bool(true))])),Err(e)=>Err(bad(e))}
            }
            ("GET", "/v1/models") => return json_response(w, 200, &self.models()),
            ("GET", "/v1/model-status") => return json_response(w, 200, &self.models.status()),
            ("POST", "/v1/chat/completions") => self.chat(req, w),
            ("POST", "/v1/completions") => self.completions(req, w),
            (_, p) if p == "/v1/omni/sessions" || p.starts_with("/v1/omni/sessions/") => self.live(req, w, &p["/v1/omni/sessions".len()..]),
            (_, "/v1/models" | "/v1/chat/completions" | "/v1/completions") => {
                Err(ApiError { status: 405, message: format!("{} not allowed here", req.method), code: "method_not_allowed" })
            }
            _ => Err(ApiError { status: 404, message: format!("no route {path}"), code: "not_found" }),
        };
        match result {
            Ok(keep) => Ok(keep),
            // the reply had begun, or the client had gone: nothing more can be said on this connection
            Err(e) if e.status == 0 => Ok(false),
            Err(e) => error_response(w, &e),
        }
    }

    /// Every configured model, with the loaded one marked.
    fn models(&self) -> Json {
        let loaded = self.models.loaded_context();
        let data: Vec<Json> = self
            .models
            .names()
            .into_iter()
            .map(|name| {
                let context = loaded.as_ref().filter(|(n, _)| *n == name).map(|&(_, c)| c);
                let is_loaded = context.is_some();
                Json::obj([
                    ("id", Json::str(&name)),
                    ("object", Json::str("model")),
                    ("created", Json::Int(now() as i64)),
                    ("owned_by", Json::str("oaiy")),
                    // The loaded model's own; the others' is known once they load.
                    ("context_length", context.or((self.ctx > 0).then_some(self.ctx)).map_or(Json::Null, |c| Json::Int(c as i64))),
                    // Not OpenAI's, but a client switching models wants to know
                    // which one is resident: the others cost a load.
                    ("loaded", Json::Bool(is_loaded)),
                    // Whether it hears and speaks itself (`/v1/omni/sessions`), loaded or not.
                    ("speech", Json::Bool(self.models.speaks(&name))),
                ])
            })
            .collect();
        Json::obj([("object", Json::str("list")), ("data", Json::Arr(data))])
    }

    /// The model a request asks for, loading it if it is not the live one.
    ///
    /// A switch unloads the current model first, so this can take as long as a load
    /// — which is why `/v1/models` says which one is already resident.
    fn active(&self, body: &Json) -> Result<crate::models::Active, ApiError> {
        let want = body.get("model").and_then(Json::as_str).filter(|s| !s.is_empty());
        if self.models.on_call() {
            return Err(Refused::Busy(crate::models::ON_CALL.into()).into());
        }
        Ok(self.models.activate(want)?)
    }

    fn parse_body(req: &Request) -> Result<Json, ApiError> {
        let body = Json::parse(&req.body).map_err(|e| bad(format!("request body: {e}")))?;
        if body.as_object().is_none() {
            return Err(bad("request body must be a JSON object"));
        }
        Ok(body)
    }

    fn sampling(&self, a: &crate::models::Active, body: &Json) -> Result<(Sampling, usize), ApiError> {
        let num = |k: &str| body.get(k).filter(|v| !matches!(v, Json::Null)).map(|v| v.as_f64().ok_or_else(|| bad(format!("{k} must be a number")))).transpose();
        let temperature = num("temperature")?.map_or(a.cfg.temperature, |v| v as f32);
        let top_p = num("top_p")?.map_or(a.cfg.top_p, |v| v as f32);
        if !((0.0..=2.0).contains(&temperature) && top_p > 0.0 && top_p <= 1.0) {
            return Err(bad("temperature must be in [0, 2] and top_p in (0, 1]"));
        }
        let top_k = num("top_k")?.map_or(0, |v| v.max(0.0) as usize);
        let seed = num("seed")?.map_or_else(|| SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64), |v| v as u64);
        // `max_tokens <= 0` (e.g. `-1`, used by llama.cpp / Qwen3.5-4B-3D-Coder) means unlimited up to the context window.
        let max_tokens = resolve_max_tokens(num("max_completion_tokens")?.or(num("max_tokens")?), a.cfg.max_tokens, a.cfg.max_seq);
        if body.get("n").and_then(Json::as_i64).is_some_and(|n| n != 1) {
            return Err(bad("n > 1 is not supported"));
        }
        let reasoning_repeat_penalty = num("reasoning_repeat_penalty")?.unwrap_or(1.0);
        let reasoning_repeat_last_n = num("reasoning_repeat_last_n")?.unwrap_or(256.0);
        if !(1.0..=2.0).contains(&reasoning_repeat_penalty) || !(0.0..=4096.0).contains(&reasoning_repeat_last_n) || reasoning_repeat_last_n.fract()!=0.0 {
            return Err(bad("reasoning_repeat_penalty must be in [1,2]; reasoning_repeat_last_n must be an integer in [0,4096]"));
        }
        // The reply's prose: a repeat penalty (llama.cpp's repeat_penalty, or
        // repetition_penalty), and OpenAI's presence and frequency penalties.
        let repeat_penalty = num("repeat_penalty")?.or(num("repetition_penalty")?).unwrap_or(a.cfg.repeat_penalty as f64);
        let repeat_last_n = num("repeat_last_n")?.unwrap_or(256.0);
        let presence_penalty = num("presence_penalty")?.unwrap_or(0.0);
        let frequency_penalty = num("frequency_penalty")?.unwrap_or(0.0);
        if !(1.0..=2.0).contains(&repeat_penalty) || !(0.0..=4096.0).contains(&repeat_last_n) || repeat_last_n.fract() != 0.0 {
            return Err(bad("repeat_penalty must be in [1,2]; repeat_last_n must be an integer in [0,4096]"));
        }
        if !(-2.0..=2.0).contains(&presence_penalty) || !(-2.0..=2.0).contains(&frequency_penalty) {
            return Err(bad("presence_penalty and frequency_penalty must be in [-2,2]"));
        }
        Ok((Sampling {
            temperature, top_p, top_k, seed,
            reasoning_repeat_penalty: reasoning_repeat_penalty as f32, reasoning_repeat_last_n: reasoning_repeat_last_n as usize,
            repeat_penalty: repeat_penalty as f32, repeat_last_n: repeat_last_n as usize,
            presence_penalty: presence_penalty as f32, frequency_penalty: frequency_penalty as f32,
        }, max_tokens))
    }

    fn stops(body: &Json) -> Result<Vec<String>, ApiError> {
        match body.get("stop") {
            None | Some(Json::Null) => Ok(Vec::new()),
            Some(Json::Str(s)) => Ok(vec![s.clone()]),
            Some(Json::Arr(a)) => a.iter().map(|v| v.as_str().map(str::to_string).ok_or_else(|| bad("stop must be strings"))).collect(),
            Some(_) => Err(bad("stop must be a string or a list of strings")),
        }
        .map(|v: Vec<String>| v.into_iter().filter(|s| !s.is_empty()).collect())
    }

    /// Thinking mode and effort: `reasoning_effort` ("none"/"minimal" turn
    /// it off; "low".."max" or 1-100 turn it on), or DeepSeek's
    /// `thinking: {"type": "enabled"|"disabled"}`, else the server default.
    fn mode(&self, a: &crate::models::Active, body: &Json) -> Result<(Mode, u32), ApiError> {
        Self::mode_of(body, a.cfg.thinking, a.cfg.effort)
    }

    /// [`Self::mode`] for a server that thinks by default or not (`thinking`) at `effort`. A `thinking` that gives a
    /// budget and no type (`{"budget_tokens": 2048}`, the Agent's "auto") leaves the default: it only caps a thought
    /// where there is one.
    fn mode_of(body: &Json, thinking: bool, effort: u32) -> Result<(Mode, u32), ApiError> {
        let default = (if thinking { Mode::Thinking } else { Mode::Chat }, effort);
        if let Some(e) = body.get("reasoning_effort").filter(|v| !matches!(v, Json::Null)) {
            if matches!(e.as_str(), Some("none" | "minimal" | "off")) {
                return Ok((Mode::Chat, effort));
            }
            let effort = chat::parse_effort(e).ok_or_else(|| bad("reasoning_effort must be none, off, low, medium, high, xhigh, max or 1-100"))?;
            return Ok((Mode::Thinking, effort));
        }
        match body.get("thinking").and_then(|t| t.get("type")).and_then(Json::as_str) {
            Some("enabled") => Ok((Mode::Thinking, default.1)),
            Some("disabled") => Ok((Mode::Chat, default.1)),
            _ => Ok(default),
        }
    }

    /// OpenAI messages to the chat format's: `developer` is a system
    /// message; tools and a response format go on the (first) system
    /// message, one being added when the conversation has none.
    fn messages(body: &Json) -> Result<Vec<Json>, ApiError> {
        let list = body.get("messages").and_then(Json::as_array).ok_or_else(|| bad("messages must be a list"))?;
        if list.is_empty() {
            return Err(bad("messages is empty"));
        }
        let mut msgs: Vec<Json> = Vec::with_capacity(list.len() + 1);
        for m in list {
            let Json::Obj(fields) = m else { return Err(bad("each message must be an object")) };
            let mut fields = fields.clone();
            for (k, v) in fields.iter_mut() {
                if k == "role" {
                    if let Json::Str(r) = v {
                        match r.as_str() {
                            "developer" => *r = "system".into(),
                            "function" => *r = "tool".into(),
                            "system" | "user" | "assistant" | "tool" => {}
                            other => return Err(bad(format!("unknown role {other:?}"))),
                        }
                    }
                }
            }
            msgs.push(Json::Obj(fields));
        }
        let tool_choice_none = body.get("tool_choice").and_then(Json::as_str) == Some("none");
        let tools = body.get("tools").and_then(Json::as_array).filter(|t| !t.is_empty() && !tool_choice_none);
        let format = body.get("response_format").filter(|f| f.get("type").and_then(Json::as_str).is_some_and(|t| t != "text"));
        if tools.is_some() || format.is_some() {
            if msgs[0].get("role").and_then(Json::as_str) != Some("system") {
                msgs.insert(0, Json::obj([("role", Json::str("system")), ("content", Json::str(""))]));
            }
            if let Json::Obj(first) = &mut msgs[0] {
                if let Some(t) = tools {
                    first.push(("tools".into(), Json::Arr(t.to_vec())));
                }
                if let Some(f) = format {
                    first.push(("response_format".into(), f.clone()));
                }
            }
        }
        Ok(msgs)
    }

    /// Decode and size a request's images and expand their placeholders in
    /// the prompt into image spans.
    fn prepare_images(&self, a: &crate::models::Active, records: &[Json], prompt: Vec<u32>) -> Result<(Vec<u32>, Vec<JobImage>), ApiError> {
        // (worded for a client that looks for "image" or "vision" to go on in text, as OAIY's Agent does)
        let no_vision = || bad(format!("{} has no vision here (no vision projector is set for it, or the server runs with --no-vision); images are not supported", a.cfg.model_name));
        // (each vision config below is set with its token: a model with no token has none of them)
        let Some(image) = a.cfg.image_token_id else { return Err(no_vision()) };
        if a.cfg.minicpmv.is_some()
            || a.cfg.qwen_vision.is_some()
            || a.cfg.gemma_vision.is_some()
            || a.cfg.glm_vision.is_some()
            || a.cfg.inkling_vision.is_some()
            || a.cfg.unlimited_svg_vision.is_some()
        {
            let _turn = vision::decoding_turn().ok_or_else(|| ApiError {
                status: 503,
                message: "the server is busy decoding other pictures: try again shortly".into(),
                code: "busy",
            })?;
            if let Some(m) = &a.cfg.minicpmv {
                return crate::engines::qwen::prepare_minicpmv(records, prompt, image, m, |s| a.flavour.encode(s), self.local_images, a.cfg.max_seq).map_err(image_refusal);
            }
            if let Some(vc) = &a.cfg.qwen_vision {
                return crate::engines::qwen::prepare_images(records, prompt, image, vc, self.local_images, a.cfg.max_seq).map_err(image_refusal);
            }
            if let Some(gv) = &a.cfg.gemma_vision {
                return gemma_images(records, prompt, image, gv, self.local_images, a.cfg.max_seq).map_err(image_refusal);
            }
            if let Some(gv) = &a.cfg.glm_vision {
                return glm_images(records, prompt, image, gv, self.local_images, a.cfg.max_seq).map_err(image_refusal);
            }
            if let Some(iv) = &a.cfg.inkling_vision {
                return inkling_images(records, prompt, image, iv, self.local_images, a.cfg.max_seq).map_err(image_refusal);
            }
            if let Some(side) = a.cfg.unlimited_svg_vision {
                return crate::engines::unlimited_svg::prepare_images(records, prompt, image, side, self.local_images, a.cfg.max_seq).map_err(image_refusal);
            }
        }
        let Some(vc) = &a.cfg.vision else { return Err(no_vision()) };
        let count = prompt.iter().filter(|&&t| t == image).count();
        if count != records.len() {
            return Err(bad(format!("found {count} image tokens but got {} images", records.len())));
        }
        let mut total_tokens = prompt.len();
        let mut preps = Vec::with_capacity(records.len());
        let mut hashes = Vec::with_capacity(records.len());
        for (i, rec) in records.iter().enumerate() {
            if total_tokens >= a.cfg.max_seq {
                return Err(image_refusal(past_context(total_tokens, a.cfg.max_seq)));
            }
            let bytes = vision::image_bytes(rec, self.local_images).map_err(|e| bad(format!("image {}: {e}", i + 1)))?;
            let turn = vision::decoding_turn().ok_or_else(|| ApiError { status: 503, message: "the server is busy decoding other pictures: try again shortly".into(), code: "busy" })?;
            let prep = vision::load_image(&bytes, vc).map_err(|e| bad(format!("image {}: {e}", i + 1)))?;
            drop(turn);
            total_tokens = total_tokens.saturating_add(prep.n_tokens().saturating_sub(1));
            if total_tokens >= a.cfg.max_seq {
                return Err(image_refusal(past_context(total_tokens, a.cfg.max_seq)));
            }
            let mut h = std::hash::DefaultHasher::new();
            std::hash::Hasher::write(&mut h, &bytes);
            hashes.push(std::hash::Hasher::finish(&h));
            preps.push(prep);
        }
        let (ids, starts) = vision::expand_placeholders(&prompt, image, &preps).map_err(|e| bad(e.to_string()))?;
        let images = preps.into_iter().zip(starts).zip(hashes).map(|((prep, start), hash)| JobImage { start, prep: crate::engines::job::ImagePrep::Deepseek(prep), hash }).collect();
        Ok((ids, images))
    }

    /// Reasoning tokens a reply of `max_tokens` may spend before it has to answer: `thinking.budget_tokens` when the
    /// request gives it (0 or less: no limit), else by effort: 1-50 ("low") 2,048; 51-75 ("medium", "high") 8,192;
    /// 76-99 16,384; 100 ("max") no limit. A model that goes round in circles then stops and acts.
    ///
    /// Whatever was asked, no limit too, a thought ends with room left for the answer: at most `max_tokens` less a
    /// quarter of it (256 tokens at least) is thought. A budget at or past `max_tokens` (8,192 at the default effort,
    /// with the default reply of 8,192, or a reply of 4,096) let the model think to the reply's last token: it ended
    /// with nothing said.
    fn think_budget(body: &Json, effort: u32, max_tokens: usize) -> Option<usize> {
        let asked = match body.get("thinking").and_then(|t| t.get("budget_tokens")).and_then(Json::as_i64) {
            Some(n) => (n > 0).then_some(n as usize),
            None => match effort {
                100.. => None,
                76..=99 => Some(16_384),
                51..=75 => Some(8_192),
                _ => Some(2_048),
            },
        };
        let room = max_tokens.saturating_sub((max_tokens / 4).max(256));
        Some(asked.map_or(room, |n| n.min(room)))
    }

    /// The tokens a reply has room for: what it asked for, or less where its prompt leaves less of the context
    /// (`max_seq`). [`Self::submit`] cuts the reply so.
    fn reply_room(max_tokens: usize, max_seq: usize, prompt: usize) -> usize {
        max_tokens.min(max_seq.saturating_sub(prompt))
    }

    /// A reply's thinking budget as `chat` sends it: [`Self::think_budget`] of the room the reply really has. Taken from
    /// what it asked for, a long prompt's reply (a prompt of 15,000 tokens in a context of 16,384 leaves 1,384 of an
    /// 8,192 asked for) could think to its last token and say nothing. In chat mode too: a budget counts only a thought
    /// there is, and there a thought the model opens itself (a template that opens none, a model that thinks when asked
    /// not to) went on with no budget and no closing words to the reply's last token, the Agent's "auto" budget given or
    /// not.
    fn reply_budget(body: &Json, effort: u32, max_tokens: usize, max_seq: usize, prompt: usize) -> Option<usize> {
        Self::think_budget(body, effort, Self::reply_room(max_tokens, max_seq, prompt))
    }
}


/// Gemma 4's pictures: each sized as its image processor sizes it, its marker in `prompt` (`image_id`) made `open`,
/// a soft token a 3 x 3 of patches (`image_id` each), `close`.
pub(crate) fn gemma_images(records: &[Json], prompt: Vec<u32>, image_id: u32, gv: &GemmaVision, local: bool, max_seq: usize) -> Result<(Vec<u32>, Vec<JobImage>), String> {
    let count = prompt.iter().filter(|&&t| t == image_id).count();
    if count != records.len() {
        return Err("the pictures' markers in the prompt are not one a picture".into());
    }
    if prompt.len() >= max_seq {
        return Err(past_context(prompt.len(), max_seq));
    }
    let (mut ids, mut images, mut records) = (Vec::with_capacity(prompt.len()), Vec::new(), records.iter());
    for id in prompt {
        if id != image_id {
            ids.push(id);
            continue;
        }
        if ids.len() >= max_seq {
            return Err(past_context(ids.len(), max_seq));
        }
        let i = images.len() + 1;
        let bytes = vision::image_bytes(records.next().expect("a record a marker"), local).map_err(|e| format!("image {i}: {e}"))?;
        let pixels = crate::llm::vision::gemma4_image(&bytes, gv.patch, gv.max_soft_tokens).map_err(|e| format!("image {i}: {e}"))?;
        let side = 3 * gv.patch;
        let tokens = (pixels.dim(1) / side) * (pixels.dim(2) / side);
        ids.push(gv.open);
        images.push(JobImage { start: ids.len(), prep: crate::engines::job::ImagePrep::Gemma { pixels, tokens }, hash: crate::engines::disk::fnv(&bytes, 0) });
        ids.extend(std::iter::repeat_n(image_id, tokens));
        ids.push(gv.close);
        if ids.len() >= max_seq {
            return Err(past_context(ids.len(), max_seq));
        }
    }
    if ids.len() >= max_seq {
        return Err(past_context(ids.len(), max_seq));
    }
    Ok((ids, images))
}

/// GLM-5.3 Flash's pictures: each sized as its image processor sizes it (within `gv.max_tokens`), its `<|image|>` in
/// `prompt` (`image_id`, between the `<|begin_of_image|>` and `<|end_of_image|>` its template writes) made a token
/// an image token.
pub(crate) fn glm_images(records: &[Json], prompt: Vec<u32>, image_id: u32, gv: &GlmVision, local: bool, max_seq: usize) -> Result<(Vec<u32>, Vec<JobImage>), String> {
    let count = prompt.iter().filter(|&&t| t == image_id).count();
    if count != records.len() {
        return Err("the pictures' markers in the prompt are not one a picture".into());
    }
    if prompt.len() >= max_seq {
        return Err(past_context(prompt.len(), max_seq));
    }
    let (mut ids, mut images, mut records) = (Vec::with_capacity(prompt.len()), Vec::new(), records.iter());
    for id in prompt {
        if id != image_id {
            ids.push(id);
            continue;
        }
        if ids.len() >= max_seq {
            return Err(past_context(ids.len(), max_seq));
        }
        let i = images.len() + 1;
        let bytes = vision::image_bytes(records.next().expect("a record a marker"), local).map_err(|e| format!("image {i}: {e}"))?;
        let (pixels, width, height) = crate::llm::arch::glm5next::vision::preprocess_bytes_within(&bytes, &gv.shape, gv.max_tokens).map_err(|e| format!("image {i}: {e}"))?;
        let tokens = gv.shape.n_out_tokens(width / gv.shape.patch, height / gv.shape.patch);
        images.push(JobImage { start: ids.len(), prep: crate::engines::job::ImagePrep::Glm { pixels, width, height, tokens }, hash: crate::engines::disk::fnv(&bytes, 0) });
        ids.extend(std::iter::repeat_n(image_id, tokens));
        if ids.len() >= max_seq {
            return Err(past_context(ids.len(), max_seq));
        }
    }
    if ids.len() >= max_seq {
        return Err(past_context(ids.len(), max_seq));
    }
    Ok((ids, images))
}

/// Inkling-2 / Inkling-2-Mini's pictures: each preprocessed via `Inkling2ImageProcessor`
/// (checkerboard alpha composite, pad to multiple of 40 with `-1.0`, rescale & normalize),
/// expanding each `<|unused_200054|>` placeholder token into `rows * cols` placeholder tokens.
pub(crate) fn inkling_images(
    records: &[Json],
    prompt: Vec<u32>,
    image_id: u32,
    iv: &InklingVision,
    local: bool,
    max_seq: usize,
) -> Result<(Vec<u32>, Vec<JobImage>), String> {
    let count = prompt.iter().filter(|&&t| t == image_id).count();
    if count != records.len() {
        return Err("the pictures' markers in the prompt are not one a picture".into());
    }
    if prompt.len() >= max_seq {
        return Err(past_context(prompt.len(), max_seq));
    }
    let (mut ids, mut images, mut records) = (Vec::with_capacity(prompt.len()), Vec::new(), records.iter());
    for id in prompt {
        if id != image_id {
            ids.push(id);
            continue;
        }
        if ids.len() >= max_seq {
            return Err(past_context(ids.len(), max_seq));
        }
        let i = images.len() + 1;
        let bytes = vision::image_bytes(records.next().expect("a record a marker"), local)
            .map_err(|e| format!("image {i}: {e}"))?;
        let prep = crate::llm::arch::inkling2::vision::preprocess_image_bytes(
            &bytes,
            &iv.cfg,
            iv.max_tokens,
        )
        .map_err(|e| format!("image {i}: {e}"))?;
        let tokens = prep.n_tokens();
        images.push(JobImage {
            start: ids.len(),
            prep: crate::engines::job::ImagePrep::Inkling2(prep),
            hash: crate::engines::disk::fnv(&bytes, 0),
        });
        ids.extend(std::iter::repeat_n(image_id, tokens));
        if ids.len() >= max_seq {
            return Err(past_context(ids.len(), max_seq));
        }
    }
    if ids.len() >= max_seq {
        return Err(past_context(ids.len(), max_seq));
    }
    Ok((ids, images))
}

/// Whether a request asked to leave nothing behind: `"incognito": true` in its
/// body, or an `X-OAIY-Incognito: 1` header.
pub fn incognito_request(req: &Request, body: Option<&Json>) -> bool {
    req.header("x-oaiy-incognito").is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        || body.and_then(|b| b.get("incognito")).and_then(Json::as_bool) == Some(true)
}

impl Server {
    fn forget(&self, req: &Request, body: &Json) -> bool {
        self.incognito || incognito_request(req, Some(body))
    }

    #[allow(clippy::too_many_arguments)]
    fn submit(&self, a: &crate::models::Active, prompt: Vec<u32>, images: Vec<JobImage>, sampling: Sampling, max_tokens: usize, think_budget: Option<usize>, tool_precision: bool, observer_context: String, tools: Vec<Json>, forget: bool, session: Option<String>) -> Result<(mpsc::Receiver<Event>, Arc<AtomicBool>), ApiError> {
        if prompt.len() + 1 > a.cfg.max_seq {
            return Err(ApiError {
                status: 400,
                // (worded as OpenAI's is, which clients look for: OAIY's Agent compacts the conversation and asks again)
                message: format!(
                    "the prompt is {} tokens, and {}'s maximum context length is {} tokens here",
                    prompt.len(),
                    a.cfg.model_name,
                    a.cfg.max_seq
                ),
                code: "context_length_exceeded",
            });
        }
        let max_tokens = Self::reply_room(max_tokens, a.cfg.max_seq, prompt.len());
        let (tx, rx) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        // (the words a thought cut off at its budget is closed with, in this model's own tokens)
        let think_closing = if think_budget.is_some() { a.flavour.encode(crate::engines::job::THINK_CLOSING) } else { Vec::new() };
        let job = Job { tools, tool_precision, observer_context, prompt, images, max_tokens, think_budget, think_closing, sampling, cancel: Arc::clone(&cancel), events: tx, forget, session: session.filter(|_| forget), wipe: false, live: None };
        a.jobs
            .send(job)
            .map_err(|_| ApiError { status: 503, message: "the model worker has stopped".into(), code: "unavailable" })?;
        Ok((rx, cancel))
    }

    fn chat(&self, req: &Request, w: &mut TcpStream) -> Result<bool, ApiError> {
        let body = Self::parse_body(req)?;
        // The end of an incognito session: what the model holds of it is wiped
        // (a model that is not loaded holds nothing, and is not loaded for this).
        if let Some(session) = body.get("oaiy_forget_session").and_then(Json::as_str) {
            // (the model loaded now, never one loaded for this: a model unloaded since took the session's state with it)
            let mut wiped = true;
            if let Some(a) = self.models.live() {
                let (tx, rx) = mpsc::channel();
                let job = Job { forget: true, session: Some(session.to_owned()), wipe: true, ..Job::none(tx) };
                a.jobs.send(job).map_err(|_| ApiError { status: 503, message: "the model worker has stopped".into(), code: "unavailable" })?;
                // Still busy after two minutes: the wipe waits its turn, and the reply says it has not happened yet.
                wiped = !matches!(rx.recv_timeout(std::time::Duration::from_secs(120)), Err(RecvTimeoutError::Timeout));
            }
            let reply = if wiped {
                Json::obj([("object", Json::str("oaiy.session.forgotten")), ("session", Json::str(session))])
            } else {
                Json::obj([
                    ("object", Json::str("oaiy.session.forgetting")),
                    ("session", Json::str(session)),
                    ("message", Json::str("the model is busy: it wipes the session when it has finished what it is doing")),
                ])
            };
            return json_response(w, if wiped { 200 } else { 202 }, &reply).map_err(closed);
        }
        observer_review_policy(&body)?;
        if body.get("oaiy_file_write_yield").is_some_and(|v| !matches!(v, Json::Bool(_))) {
            return Err(bad("oaiy_file_write_yield must be a boolean"));
        }
        // Observer approval is for the full proposed batch; never cut it short.
        let yield_files = matches!(body.get("oaiy_file_write_yield"), Some(Json::Bool(true)))
            && body.get("oaiy_observer_review").and_then(Json::as_str).unwrap_or("off") == "off";
        // Before loading a model: validate stateless request fields so malformed calls do not trigger unload/load.
        let stops = Self::stops(&body)?;
        let msgs = Self::messages(&body)?;
        // Which model, loading it if it is not the live one.
        let a = self.active(&body)?;
        let (sampling, max_tokens) = self.sampling(&a, &body)?;
        let (mode, effort) = self.mode(&a, &body)?;
        // Each model's own template.
        let encoded = a
            .flavour
            .chat_prompt(&msgs, &chat::Options { mode, effort, drop_thinking: true })
            .map_err(bad)?;
        let prompt = a.flavour.encode(&encoded.prompt);
        let (prompt, images) = if encoded.images.is_empty() { (prompt, Vec::new()) } else { self.prepare_images(&a, &encoded.images, prompt)? };
        if images.is_empty() && a.cfg.holds_image_token(&prompt) {
            return Err(bad("the prompt holds an image placeholder but no image"));
        }
        let n_prompt = prompt.len();
        let stream = body.get("stream").and_then(Json::as_bool).unwrap_or(false);
        let include_usage = body.get("stream_options").and_then(|o| o.get("include_usage")).and_then(Json::as_bool).unwrap_or(false);
        // (from the room the reply really has: the prompt may leave it less than it asked for)
        let think_budget = Self::reply_budget(&body, effort, max_tokens, a.cfg.max_seq, n_prompt);
        let request_clock = Instant::now();
        let mut prefilled_at = None;
        let forget = self.forget(req, &body);
        // An incognito session (X-OAIY-Session, or oaiy_session): its state is reused by its next request, in memory only.
        let session = req.header("x-oaiy-session").map(str::to_owned).or_else(|| body.get("oaiy_session").and_then(Json::as_str).map(str::to_owned))
            .map(|s| s.trim().to_owned()).filter(|s| !s.is_empty() && s.len() <= 128);
        let active_tools = if body.get("tool_choice").and_then(Json::as_str) == Some("none") {
            Vec::new()
        } else {
            body.get("tools").and_then(Json::as_array).unwrap_or(&[]).to_vec()
        };
        let (rx, cancel) = self.submit(&a, prompt, images, sampling, max_tokens, think_budget, crate::models::needs_tool_precision(&body), observer_context(&body), active_tools, forget, session)?;
        let _stop = StopOnReturn(&cancel);
        let peer = w.try_clone().ok();
        let id = random_id("chatcmpl-");
        let created = now();
        let model = a.cfg.model_name.clone();

        let chunk = |delta: Json, finish: Option<&str>| -> Json {
            Json::obj([
                ("id", Json::str(&id)),
                ("object", Json::str("chat.completion.chunk")),
                ("created", Json::Int(created as i64)),
                ("model", Json::str(&model)),
                (
                    "choices",
                    Json::Arr(vec![Json::obj([
                        ("index", Json::Int(0)),
                        ("delta", delta),
                        ("finish_reason", finish.map_or(Json::Null, Json::str)),
                    ])]),
                ),
            ])
        };

        let mut sse = if stream {
            let mut s = Stream::start(w, "text/event-stream").map_err(closed)?;
            let first = chunk(Json::obj([("role", Json::str("assistant")), ("content", Json::str(""))]), None);
            s.send(format!("data: {}\n\n", first.to_json()).as_bytes()).map_err(closed)?;
            Some(s)
        } else {
            None
        };
        let initial_mode = if a.flavour.opens_thought(mode, &encoded.prompt) {
            chat::Mode::Thinking
        } else {
            chat::Mode::Chat
        };
        let mut parser = chat::StreamParser::new(initial_mode);
        let mut stop = StopFilter::new(stops);
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut send_err = false;
        let mut emit = |d: Delta, sse: &mut Option<Stream>, stop: &mut StopFilter, cancel: &AtomicBool| {
            let (key, text) = match d {
                Delta::Reasoning(s) => ("reasoning_content", s),
                Delta::Content(s) => {
                    let (out, hit) = stop.push(&s);
                    if hit {
                        cancel.store(true, Ordering::Relaxed);
                    }
                    ("content", out)
                }
            };
            if text.is_empty() {
                return;
            }
            if key == "content" {
                content.push_str(&text);
            } else {
                reasoning.push_str(&text);
            }
            if let Some(s) = sse.as_mut() {
                let c = chunk(Json::obj([(key, Json::str(text))]), None);
                if s.send(format!("data: {}\n\n", c.to_json()).as_bytes()).is_err() {
                    cancel.store(true, Ordering::Relaxed);
                    send_err = true;
                }
            }
        };

        let (mut finish, mut completion_tokens, mut cached) = (Finish::Stop, 0usize, 0usize);
        let mut reuse = None;
        let mut error = None;
        let mut gone = false;
        let mut last_preview = Instant::now() - PREVIEW_EVERY;
        let mut live_tool_preview = false;
        let mut tool_shown = 0usize;
        let mut checked = Instant::now();
        while let Some(ev) = next_event(&rx, &mut sse, peer.as_ref(), &cancel, &mut gone, &mut checked) {
            match ev {
                Event::ReasoningPreview(text) => {
                    if let Some(s) = sse.as_mut() {
                        let c = Json::obj([("oaiy_reasoning_preview",Json::str(text))]);
                        if s.send(format!("data: {}\n\n",c.to_json()).as_bytes()).is_err() { cancel.store(true,Ordering::Relaxed); gone = true; }
                    }
                }
                Event::ObserverDelta {text,thinking,start} => {
                    if let Some(s)=sse.as_mut() {
                        let c=Json::obj([("oaiy_observer_delta",Json::obj([("text",Json::str(text)),("thinking",Json::Bool(thinking)),("start",Json::Bool(start))]))]);
                        if s.send(format!("data: {}\n\n",c.to_json()).as_bytes()).is_err() {cancel.store(true,Ordering::Relaxed); gone = true;}
                    }
                }
                Event::ContentPreview(text) => {
                    if let Some(s) = sse.as_mut() {
                        let c=Json::obj([("oaiy_content_preview",Json::str(text))]);
                        if s.send(format!("data: {}\n\n",c.to_json()).as_bytes()).is_err() {cancel.store(true,Ordering::Relaxed); gone = true;}
                    }
                }
                Event::ToolPreview {text,start} => {
                    live_tool_preview=true;
                    if let Some(s) = sse.as_mut() {
                        let c=Json::obj([("oaiy_tool_preview",Json::obj([("text",Json::str(text)),("start",Json::Bool(start))]))]);
                        if s.send(format!("data: {}\n\n",c.to_json()).as_bytes()).is_err() {cancel.store(true,Ordering::Relaxed); gone = true;}
                    }
                }
                Event::ObserverProgress {action,comment} => {
                    if let Some(s) = sse.as_mut() {
                        let c = Json::obj([("oaiy_observer_progress",Json::obj([("action",Json::str(action)),("comment",Json::str(comment))]))]);
                        if s.send(format!("data: {}\n\n",c.to_json()).as_bytes()).is_err() {cancel.store(true,Ordering::Relaxed); gone = true;}
                    }
                }
                Event::Observer(comment) => {
                    if let Some(s) = sse.as_mut() {
                        let c = Json::obj([("oaiy_observer", Json::str(comment))]);
                        if s.send(format!("data: {}\n\n", c.to_json()).as_bytes()).is_err() { cancel.store(true, Ordering::Relaxed); gone = true; }
                    }
                }
                Event::CacheReuse { cached: c, source, common } => {
                    cached = c;
                    reuse = Some((c, source, common));
                }
                Event::Progress { done, total } => {
                    if let Some(s) = sse.as_mut() {
                        let mut c = chunk(Json::obj::<&str>([]), None);
                        if let Json::Obj(fields) = &mut c {
                            for (k, v) in fields.iter_mut() {
                                if k == "choices" {
                                    *v = Json::Arr(Vec::new());
                                }
                            }
                            fields.push((
                                "oaiy_progress".into(),
                                Json::obj([
                                    ("prompt_done", Json::Int(done as i64)), ("prompt_total", Json::Int(total as i64)),
                                    ("cached_tokens", reuse.map_or(Json::Null, |(n,_,_)| Json::Int(n as i64))),
                                    ("cache_source", reuse.map_or(Json::Null, |(_,s,_)| Json::str(s))),
                                    ("previous_prefix_tokens", reuse.map_or(Json::Null, |(_,_,n)| Json::Int(n as i64))),
                                ]),
                            ));
                        }
                        // a client gone while the prompt goes in (minutes of it) stops it
                        if s.send(format!("data: {}\n\n", c.to_json()).as_bytes()).is_err() {
                            cancel.store(true, Ordering::Relaxed);
                            gone = true;
                        }
                    }
                }
                Event::Prefilled { cached: c } => { cached = c; prefilled_at = Some(Instant::now()); },
                Event::Thinking { used, budget, done } => {
                    if done { for d in parser.end_reasoning() { emit(d, &mut sse, &mut stop, &cancel); } }
                    if let Some(s) = sse.as_mut() {
                        let mut c = chunk(Json::obj::<&str>([]), None);
                        if let Json::Obj(fields) = &mut c {
                            for (k, v) in fields.iter_mut() {
                                if k == "choices" {
                                    *v = Json::Arr(Vec::new());
                                }
                            }
                            fields.push((
                                "oaiy_thinking".into(),
                                Json::obj([
                                    ("used", Json::Int(used as i64)),
                                    ("budget", budget.map_or(Json::Null, |b| Json::Int(b as i64))),
                                    ("done", Json::Bool(done)),
                                ]),
                            ));
                        }
                        if s.send(format!("data: {}\n\n", c.to_json()).as_bytes()).is_err() {
                            cancel.store(true, Ordering::Relaxed);
                            gone = true;
                        }
                    }
                }
                Event::Text(t) => {
                    if stop.hit {
                        continue;
                    }
                    for d in parser.push(&t) {
                        emit(d, &mut sse, &mut stop, &cancel);
                    }
                    if yield_files { parser.yield_completed_file(); }
                    if parser.tool_calls_ready() {
                        // Stop generation at the completed call envelope so the
                        // client can execute tools before the model continues.
                        cancel.store(true, Ordering::Relaxed);
                    }
                    // Also stream every raw tool character without an observer.
                    // Accepted observer replay must not duplicate the live draft.
                    if !live_tool_preview && parser.tool_draft().len()>tool_shown {
                        let draft=parser.tool_draft();
                        if let Some(s)=sse.as_mut() {
                            let c=Json::obj([("oaiy_tool_preview",Json::obj([("text",Json::str(&draft[tool_shown..])),("start",Json::Bool(tool_shown==0))]))]);
                            if s.send(format!("data: {}\n\n",c.to_json()).as_bytes()).is_err() {cancel.store(true,Ordering::Relaxed); gone = true;}
                        }
                        tool_shown=draft.len();
                    }
                    // a tool call being written shows as it takes shape
                    if let (Some(s), Some(p)) = (sse.as_mut(), parser.call_preview()) {
                        if last_preview.elapsed() >= PREVIEW_EVERY {
                            last_preview = Instant::now();
                            let mut c = chunk(Json::obj::<&str>([]), None);
                            if let Json::Obj(fields) = &mut c {
                                for (k, v) in fields.iter_mut() {
                                    if k == "choices" {
                                        *v = Json::Arr(Vec::new());
                                    }
                                }
                                fields.push((
                                    "oaiy_tool".into(),
                                    Json::obj([
                                        ("calls", Json::Int(p.calls as i64)),
                                        ("name", Json::Str(p.name)),
                                        ("parameter", p.parameter.map_or(Json::Null, Json::Str)),
                                        ("chars", Json::Int(p.value.chars().count() as i64)),
                                        ("tail", Json::str(tail_of(&p.value, PREVIEW_LINES, PREVIEW_CHARS))),
                                    ]),
                                ));
                            }
                            if s.send(format!("data: {}\n\n", c.to_json()).as_bytes()).is_err() {
                                cancel.store(true, Ordering::Relaxed);
                                gone = true;
                            }
                        }
                    }
                }
                Event::Done { finish: f, completion_tokens: n } => {
                    finish = f;
                    completion_tokens = n;
                    break;
                }
                Event::Error(e) => {
                    error = Some(e);
                    break;
                }
            }
        }
        if error.is_none() && !gone {
            if let Some(at) = prefilled_at {
                self.models.record_request(&model,n_prompt,cached,completion_tokens,at.duration_since(request_clock).as_secs_f64(),at.elapsed().as_secs_f64());
            }
        }
        let malformed_tools = parser.tool_call_error();
        if error.is_none() && !stop.hit {
            if let Some(detail) = &malformed_tools {
                error = Some(format!("{TOOL_CONTRACT_CODE}: invalid DSML tool call ({detail}); no tool from this batch was executed"));
            }
        }
        if error.is_none() && !stop.hit && parser.tool_calls_ready() {
            if let Err(detail) = validate_completed_tool_contract(&body, parser.tool_draft()) {
                error = Some(detail);
            }
        }
        let in_thought = parser.is_reasoning();
        let (rest, calls) = parser.finish();
        if !stop.hit && malformed_tools.is_none() {
            for d in rest {
                emit(d, &mut sse, &mut stop, &cancel);
            }
        }
        // text held back for a stop string that never came
        let tail = stop.finish();
        if !tail.is_empty() {
            content.push_str(&tail);
            if let Some(s) = sse.as_mut() {
                let c = chunk(Json::obj([("content", Json::str(&tail))]), None);
                gone |= s.send(format!("data: {}\n\n", c.to_json()).as_bytes()).is_err();
            }
        }
        if let Some(answer) = answer_left_in_thought(in_thought, finish, calls.len(), &content, &reasoning).filter(|_| error.is_none() && !stop.hit) {
            content = answer;
            reasoning.clear();
            if let Some(s) = sse.as_mut() {
                let c = chunk(Json::obj([("content", Json::str(&content))]), None);
                gone |= s.send(format!("data: {}\n\n", c.to_json()).as_bytes()).is_err();
            }
        }
        let calls = if stop.hit { Vec::new() } else { calls };
        let tool_calls: Vec<Json> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let name = match &c.namespace {
                    Some(ns) => format!("{ns}::{}", c.name),
                    None => c.name.clone(),
                };
                Json::obj([
                    ("index", Json::Int(i as i64)),
                    ("id", Json::str(random_id("call_"))),
                    ("type", Json::str("function")),
                    ("function", Json::obj([("name", Json::Str(name)), ("arguments", Json::str(&c.arguments))])),
                ])
            })
            .collect();
        let reason = if !tool_calls.is_empty() {
            "tool_calls"
        } else if finish == Finish::Length && !stop.hit {
            "length"
        } else {
            "stop"
        };
        let usage = Json::obj([
            ("prompt_tokens", Json::Int(n_prompt as i64)),
            ("completion_tokens", Json::Int(completion_tokens as i64)),
            ("total_tokens", Json::Int((n_prompt + completion_tokens) as i64)),
            ("prompt_tokens_details", Json::obj([("cached_tokens", Json::Int(cached as i64))])),
        ]);
        // Why a request failed, for the log: never what the model wrote.
        if let (Some(e), false) = (&error, forget) {
            let why = e.split(". The model wrote:").next().unwrap_or(e);
            eprintln!("  chat failed: {}", why.chars().take(300).collect::<String>());
        }

        match sse {
            Some(mut s) => {
                if send_err || gone {
                    return Ok(false);
                }
                let mut send = |v: Json| s.send(format!("data: {}\n\n", v.to_json()).as_bytes());
                if let Some(e) = &error {
                    let code = error_code(e);
                    let kind = if code == "context_length_exceeded" { "invalid_request_error" } else { "server_error" };
                    let _ = send(Json::obj([("error", Json::obj([("message", Json::str(e)), ("type", Json::str(kind)), ("code", Json::str(code))]))]));
                } else {
                    if !tool_calls.is_empty() {
                        send(chunk(Json::obj([("tool_calls", Json::Arr(tool_calls))]), None)).map_err(closed)?;
                    }
                    send(chunk(Json::obj::<&str>([]), Some(reason))).map_err(closed)?;
                    if include_usage {
                        let mut u = chunk(Json::obj::<&str>([]), None);
                        if let Json::Obj(fields) = &mut u {
                            for (k, v) in fields.iter_mut() {
                                if k == "choices" {
                                    *v = Json::Arr(Vec::new());
                                }
                            }
                            fields.push(("usage".into(), usage));
                        }
                        send(u).map_err(closed)?;
                    }
                }
                s.send(b"data: [DONE]\n\n").map_err(closed)?;
                s.finish().map_err(closed)?;
                Ok(true)
            }
            None => {
                if gone {
                    return Ok(false);
                }
                if let Some(e) = error {
                    let code = error_code(&e);
                    let status = match code {
                        "context_length_exceeded" => 400,
                        "server_error" => 500,
                        _ => 422,
                    };
                    return Err(ApiError { status, message: e, code });
                }
                let mut message = vec![
                    ("role".to_string(), Json::str("assistant")),
                    ("content".to_string(), if content.is_empty() && !tool_calls.is_empty() { Json::Null } else { Json::Str(content) }),
                ];
                if !reasoning.is_empty() {
                    message.push(("reasoning_content".into(), Json::Str(reasoning)));
                }
                if !tool_calls.is_empty() {
                    let calls = tool_calls
                        .into_iter()
                        .map(|c| match c {
                            Json::Obj(f) => Json::Obj(f.into_iter().filter(|(k, _)| k != "index").collect()),
                            other => other,
                        })
                        .collect();
                    message.push(("tool_calls".into(), Json::Arr(calls)));
                }
                let v = Json::obj([
                    ("id", Json::str(&id)),
                    ("object", Json::str("chat.completion")),
                    ("created", Json::Int(created as i64)),
                    ("model", Json::str(&model)),
                    (
                        "choices",
                        Json::Arr(vec![Json::obj([
                            ("index", Json::Int(0)),
                            ("message", Json::Obj(message)),
                            ("finish_reason", Json::str(reason)),
                        ])]),
                    ),
                    ("usage", usage),
                ]);
                json_response(w, 200, &v).map_err(closed)
            }
        }
    }

    /// Raw completion of a text prompt (no chat template).
    fn completions(&self, req: &Request, w: &mut TcpStream) -> Result<bool, ApiError> {
        let body = Self::parse_body(req)?;
        let a = self.active(&body)?;
        let (sampling, max_tokens) = self.sampling(&a, &body)?;
        let stops = Self::stops(&body)?;
        let text = body.get("prompt").and_then(Json::as_str).ok_or_else(|| bad("prompt must be a string"))?;
        let prompt = a.flavour.encode(text);
        if prompt.is_empty() {
            return Err(bad("prompt is empty"));
        }
        if a.cfg.holds_image_token(&prompt) {
            return Err(bad("raw completions take no images; send them to /v1/chat/completions"));
        }
        let n_prompt = prompt.len();
        let stream = body.get("stream").and_then(Json::as_bool).unwrap_or(false);
        let forget = self.forget(req, &body);
        let (rx, cancel) = self.submit(&a, prompt, Vec::new(), sampling, max_tokens, None, false, String::new(), Vec::new(), forget, None)?;
        let _stop = StopOnReturn(&cancel);
        let peer = w.try_clone().ok();
        let id = random_id("cmpl-");
        let created = now();
        let chunk = |text: &str, finish: Option<&str>| -> Json {
            Json::obj([
                ("id", Json::str(&id)),
                ("object", Json::str("text_completion")),
                ("created", Json::Int(created as i64)),
                ("model", Json::str(&a.cfg.model_name)),
                (
                    "choices",
                    Json::Arr(vec![Json::obj([
                        ("index", Json::Int(0)),
                        ("text", Json::str(text)),
                        ("finish_reason", finish.map_or(Json::Null, Json::str)),
                    ])]),
                ),
            ])
        };
        let mut sse = if stream { Some(Stream::start(w, "text/event-stream").map_err(closed)?) } else { None };
        let mut stop = StopFilter::new(stops);
        let (mut all, mut finish, mut n) = (String::new(), Finish::Stop, 0usize);
        let mut gone = false;
        let mut checked = Instant::now();
        while let Some(ev) = next_event(&rx, &mut sse, peer.as_ref(), &cancel, &mut gone, &mut checked) {
            match ev {
                Event::Text(t) if !stop.hit => {
                    let (out, hit) = stop.push(&t);
                    if hit {
                        cancel.store(true, Ordering::Relaxed);
                    }
                    all.push_str(&out);
                    if let (Some(s), false) = (sse.as_mut(), out.is_empty()) {
                        if s.send(format!("data: {}\n\n", chunk(&out, None).to_json()).as_bytes()).is_err() {
                            cancel.store(true, Ordering::Relaxed);
                            return Ok(false);
                        }
                    }
                }
                Event::Done { finish: f, completion_tokens } => {
                    finish = f;
                    n = completion_tokens;
                    break;
                }
                Event::Error(e) => {
                    // (a run the GPUs had no room for as a prompt past the context: `error_code`)
                    let past = e.starts_with(NO_ROOM);
                    let (status, code, kind) = if past { (400, "context_length_exceeded", "invalid_request_error") } else { (500, "server_error", "server_error") };
                    let Some(mut s) = sse.take() else { return Err(ApiError { status, message: e, code }) };
                    // The stream has begun: the error goes in it, as a chat's does, and the stream ends.
                    let error = Json::obj([("error", Json::obj([("message", Json::str(&e)), ("type", Json::str(kind)), ("code", Json::str(code))]))]);
                    let _ = s.send(format!("data: {}\n\n", error.to_json()).as_bytes());
                    let _ = s.send(b"data: [DONE]\n\n");
                    let _ = s.finish();
                    return Ok(false);
                }
                _ => {}
            }
        }
        if gone {
            return Ok(false);
        }
        let tail = stop.finish();
        all.push_str(&tail);
        let reason = if finish == Finish::Length && !stop.hit { "length" } else { "stop" };
        match sse.as_mut() {
            Some(s) => {
                if !tail.is_empty() {
                    s.send(format!("data: {}\n\n", chunk(&tail, None).to_json()).as_bytes()).map_err(closed)?;
                }
                s.send(format!("data: {}\n\n", chunk("", Some(reason)).to_json()).as_bytes()).map_err(closed)?;
                s.send(b"data: [DONE]\n\n").map_err(closed)?;
                sse.take().expect("some").finish().map_err(closed)?;
                Ok(true)
            }
            None => {
                let mut v = chunk(&all, Some(reason));
                if let Json::Obj(fields) = &mut v {
                    for (k, val) in fields.iter_mut() {
                        if k == "object" {
                            *val = Json::str("text_completion");
                        }
                    }
                    fields.push((
                        "usage".into(),
                        Json::obj([
                            ("prompt_tokens", Json::Int(n_prompt as i64)),
                            ("completion_tokens", Json::Int(n as i64)),
                            ("total_tokens", Json::Int((n_prompt + n) as i64)),
                        ]),
                    ));
                }
                json_response(w, 200, &v).map_err(closed)
            }
        }
    }
}

/// A write to the client failed, or a stream had begun: there is no answering on this connection any more (status 0,
/// which [`Server::handle`] closes it on rather than writing an error into it).
fn closed(_: io::Error) -> ApiError {
    ApiError { status: 0, message: String::new(), code: "closed" }
}

/// Stops the request's job when its handler returns, however it does: an engine goes on with a reply nobody reads
/// until it is told to (its events' receiver dropped does not), and a reply already ended is not changed by it.
struct StopOnReturn<'a>(&'a AtomicBool);

impl Drop for StopOnReturn<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Cuts the reply at the first stop string, holding back any tail that
/// could be the start of one.
pub struct StopFilter {
    stops: Vec<String>,
    held: String,
    pub hit: bool,
}

impl StopFilter {
    pub fn new(stops: Vec<String>) -> StopFilter {
        StopFilter { stops, held: String::new(), hit: false }
    }

    /// Text that is safe to show now, and whether a stop string was found.
    pub fn push(&mut self, s: &str) -> (String, bool) {
        if self.hit {
            return (String::new(), true);
        }
        if self.stops.is_empty() {
            return (s.to_string(), false);
        }
        self.held.push_str(s);
        if let Some(at) = self.stops.iter().filter_map(|st| self.held.find(st.as_str())).min() {
            let out = self.held[..at].to_string();
            self.held.clear();
            self.hit = true;
            return (out, true);
        }
        let keep = self
            .stops
            .iter()
            .map(|st| {
                (1..st.len().min(self.held.len() + 1))
                    .rev()
                    .find(|&k| self.held.is_char_boundary(self.held.len() - k) && st.starts_with(&self.held[self.held.len() - k..]))
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        let out: String = self.held.drain(..self.held.len() - keep).collect();
        (out, false)
    }

    /// End of the reply: whatever was held back (no stop string came).
    pub fn finish(&mut self) -> String {
        if self.hit {
            String::new()
        } else {
            std::mem::take(&mut self.held)
        }
    }
}

/// The answer of a reply that ended (its stop token, not its length) inside its thought, with no answer and no call:
/// its thought, the model having written its answer where its thought goes (Nanbeige4.3's did, given no system
/// message), said again as the content. A client showed the whole reply as thinking and no answer.
fn answer_left_in_thought(in_thought: bool, finish: Finish, calls: usize, content: &str, reasoning: &str) -> Option<String> {
    (in_thought && finish == Finish::Stop && calls == 0 && content.trim().is_empty() && !reasoning.trim().is_empty()).then(|| reasoning.trim().to_owned())
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    fn req(method: &str, path: &str, headers: &[(&str, &str)]) -> Request {
        Request::new(method, path, headers.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), Vec::new())
    }

    #[test]
    fn a_key_is_read_in_any_case_of_its_scheme_and_only_whole() {
        assert!(key_matches(Some("Bearer sk-1"), "sk-1"));
        assert!(key_matches(Some("bearer  sk-1 "), "sk-1"));
        assert!(key_matches(Some("BEARER sk-1"), "sk-1"));
        for wrong in [None, Some("Bearer sk-12"), Some("Bearer sk-"), Some("Basic sk-1"), Some("sk-1"), Some("Bearer ")] {
            assert!(!key_matches(wrong, "sk-1"), "{wrong:?}");
        }
    }

    #[test]
    fn loopback_is_localhost_and_the_loopback_addresses_with_or_without_a_port() {
        for host in ["localhost", "LOCALHOST:8000", "127.0.0.1", "127.0.0.1:8000", "[::1]", "[::1]:8000", "[::ffff:127.0.0.1]:8000", "::1", "oaiy.localhost:80", "127.9.9.9"] {
            assert!(loopback_name(host), "{host}");
        }
        for host in [
            "evil.example",
            "evil.example:8000",
            "192.168.1.4:8000",
            "localhost.evil.example",
            "[::2]:80",
            "[::1].evil.com",
            "[::1].evil.com:8000",
            "[127.0.0.1]evil.com",
            "[127.0.0.1]",
            "[localhost",
            "[localhost]",
            "[::1]:",
            "[::1]:99999",
            ".localhost",
            "",
        ] {
            assert!(!loopback_name(host), "{host}");
        }
        assert!(loopback_origin("http://localhost:5173") && loopback_origin("https://127.0.0.1") && loopback_origin("http://[::1]:8080"));
        for origin in [
            "null",
            "https://evil.example",
            "http://localhost.evil.example",
            "http://[::1].evil.com",
            "http://[127.0.0.1]evil.com",
            "http://[localhost",
            "file://",
            "http://localhost/x",
            "chrome-extension://abc",
        ] {
            assert!(!loopback_origin(origin), "{origin}");
        }
    }

    #[test]
    fn empty_api_key_behaves_like_no_key_in_gate() {
        let page = req("POST", "/v1/chat/completions", &[("Host", "127.0.0.1:8000"), ("Origin", "https://evil.example")]);
        let r1 = gate(Some(""), true, &page).expect("refused");
        assert_eq!(r1.status, 403);
        assert!(r1.body.contains("forbidden_origin"));
        let with_empty_bearer = req("POST", "/v1/chat/completions", &[("Host", "127.0.0.1:8000"), ("Origin", "https://evil.example"), ("Authorization", "Bearer ")]);
        let r2 = gate(Some(""), true, &with_empty_bearer).expect("refused");
        assert_eq!(r2.status, 403);
        assert!(r2.body.contains("forbidden_origin"));
        let mut opts = crate::Options::default();
        opts.api_key = Some(String::new());
        assert!(!opts.local_images_or_default(true));
    }

    #[test]
    fn a_server_without_a_key_answers_no_other_sites_page_and_one_on_loopback_no_other_host() {
        let page = req("POST", "/v1/chat/completions", &[("Host", "127.0.0.1:8000"), ("Origin", "https://evil.example")]);
        assert_eq!(gate(None, true, &page).map(|r| r.status), Some(403));
        let preflight = req("OPTIONS", "/v1/chat/completions", &[("Host", "127.0.0.1:8000"), ("Origin", "https://evil.example")]);
        assert_eq!(gate(None, true, &preflight).map(|r| r.status), Some(403));
        let rebound = req("GET", "/v1/models", &[("Host", "evil.example:8000")]);
        assert_eq!(gate(None, true, &rebound).map(|r| r.status), Some(403));
        assert!(gate(None, false, &rebound).is_none(), "a server on the network answers any name");
        let harness = req("POST", "/v1/chat/completions", &[("Host", "127.0.0.1:8000")]);
        assert!(gate(None, true, &harness).is_none());
        let own = req("POST", "/v1/chat/completions", &[("Host", "localhost:8000"), ("Origin", "http://localhost:3000")]);
        assert!(gate(None, true, &own).is_none());
        // with a key, the key decides, and a page of any site with it is served
        assert_eq!(gate(Some("k"), true, &page).map(|r| r.status), Some(401));
        let keyed = req("POST", "/v1/chat/completions", &[("Host", "127.0.0.1:8000"), ("Origin", "https://evil.example"), ("Authorization", "Bearer k")]);
        assert!(gate(Some("k"), true, &keyed).is_none());
        assert!(gate(Some("k"), true, &preflight).is_none());
        assert!(gate(Some("k"), true, &req("GET", "/health", &[])).is_none());
    }

    #[test]
    fn a_connection_past_the_limit_is_for_a_look_at_health_alone() {
        for probe in [req("GET", "/health", &[]), req("GET", "/health?x=1", &[]), req("GET", "/", &[])] {
            assert!(past_the_limit(&probe).is_none(), "{}", probe.path);
        }
        for other in [req("POST", "/v1/chat/completions", &[]), req("GET", "/v1/models", &[]), req("POST", "/health", &[])] {
            assert_eq!(past_the_limit(&other).map(|r| r.status), Some(503), "{} {}", other.method, other.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reply_that_stopped_in_its_thought_with_no_answer_answers_with_it() {
        let said = "\n## Mixture-of-experts models\n\nThey route each token to a few experts.\n";
        assert_eq!(answer_left_in_thought(true, Finish::Stop, 0, "", said).as_deref(), Some(said.trim()));
        // not one cut off by its length (still thinking), one that answered or called, or one that left the thought
        assert_eq!(answer_left_in_thought(true, Finish::Length, 0, "", said), None);
        assert_eq!(answer_left_in_thought(true, Finish::Stop, 0, "The answer.", said), None);
        assert_eq!(answer_left_in_thought(true, Finish::Stop, 1, "", said), None);
        assert_eq!(answer_left_in_thought(false, Finish::Stop, 0, "", said), None);
        assert_eq!(answer_left_in_thought(true, Finish::Stop, 0, "", " \n"), None);
    }

    #[test]
    fn stop_filter_cuts_at_the_first_stop_across_pieces() {
        let mut f = StopFilter::new(vec!["STOP".into(), "\n\n#".into()]);
        let mut out = String::new();
        for piece in ["Hello ", "wor", "ld ST", "O", "P and more"] {
            let (s, _) = f.push(piece);
            out.push_str(&s);
        }
        assert!(f.hit);
        assert_eq!(out, "Hello world ");
        let mut f = StopFilter::new(vec!["STOP".into()]);
        assert_eq!(f.push("abc ST").0, "abc ");
        assert_eq!(f.finish(), "ST");
    }

    #[test]
    fn reasoning_budgets_follow_the_effort_unless_the_request_gives_one() {
        // (a reply long enough for every budget an effort gives)
        const LONG: usize = 65_536;
        let none = Json::parse(br#"{}"#).unwrap();
        assert_eq!(Server::think_budget(&none, 25, LONG), Some(2_048));
        assert_eq!(Server::think_budget(&none, 50, LONG), Some(2_048));
        assert_eq!(Server::think_budget(&none, 51, LONG), Some(8_192));
        assert_eq!(Server::think_budget(&none, 75, LONG), Some(8_192));
        assert_eq!(Server::think_budget(&none, 99, LONG), Some(16_384));
        // max is no limit but the answer's room
        assert_eq!(Server::think_budget(&none, 100, LONG), Some(LONG - LONG / 4));
        let given = Json::parse(br#"{"thinking":{"type":"enabled","budget_tokens":500}}"#).unwrap();
        assert_eq!(Server::think_budget(&given, 50, LONG), Some(500));
        let unlimited = Json::parse(br#"{"thinking":{"budget_tokens":0}}"#).unwrap();
        assert_eq!(Server::think_budget(&unlimited, 50, LONG), Some(LONG - LONG / 4));
    }

    /// A thought never takes the whole reply: a quarter of it (256 tokens at least) is left for the answer, whatever
    /// the budget, no limit too. Measured before (Qwen3.5-4B on "medium", a reply of 4,096): it thought all 4,096
    /// tokens, 940 s, and answered nothing.
    #[test]
    fn a_thought_leaves_room_for_the_answer() {
        let none = Json::parse(br#"{}"#).unwrap();
        let unlimited = Json::parse(br#"{"thinking":{"budget_tokens":0}}"#).unwrap();
        let big = Json::parse(br#"{"thinking":{"type":"enabled","budget_tokens":100000}}"#).unwrap();
        let small = Json::parse(br#"{"thinking":{"type":"enabled","budget_tokens":512}}"#).unwrap();
        // the default effort's 8,192 in the default reply of 8,192, and in one of 4,096
        assert_eq!(Server::think_budget(&none, 75, 8_192), Some(6_144));
        assert_eq!(Server::think_budget(&none, 75, 4_096), Some(3_072));
        // no limit, and a budget past the reply, alike
        assert_eq!(Server::think_budget(&unlimited, 75, 4_096), Some(3_072));
        assert_eq!(Server::think_budget(&big, 75, 16_384), Some(12_288));
        // a short reply keeps 256 tokens for the answer, and one shorter than that has no room to think
        assert_eq!(Server::think_budget(&small, 75, 600), Some(344));
        assert_eq!(Server::think_budget(&small, 75, 200), Some(0));
        // a budget inside the room is the budget
        assert_eq!(Server::think_budget(&small, 75, 4_096), Some(512));
        for max in [1, 256, 257, 1_000, 4_096, 8_192, 100_000] {
            for body in [&none, &unlimited, &big, &small] {
                let thought = Server::think_budget(body, 100, max).unwrap();
                assert!(thought + (max / 4).max(256).min(max) <= max, "a reply of {max}: {thought} thought");
            }
        }
    }

    /// A long prompt leaves its reply less of the context than it asked for: the budget is taken from the room the
    /// reply really has, so a thought still leaves the answer room (a prompt of 15,000 tokens in a context of 16,384
    /// leaves 1,384 of the 8,192 asked for; budgeted from 8,192, the thought took all 1,384 and the answer was empty).
    #[test]
    fn a_reply_the_context_cuts_short_keeps_room_to_answer() {
        assert_eq!(Server::reply_room(8_192, 16_384, 15_000), 1_384);
        assert_eq!(Server::reply_room(4_096, 65_536, 2_000), 4_096, "where the context leaves more, what was asked");
        assert_eq!(Server::reply_room(4_096, 16_384, 16_384), 0);
        let unlimited = Json::parse(br#"{"thinking":{"budget_tokens":0}}"#).unwrap();
        let on = Json::parse(br#"{"reasoning_effort":25,"thinking":{"type":"enabled","budget_tokens":2048}}"#).unwrap();
        let none = Json::parse(br#"{}"#).unwrap();
        for body in [&unlimited, &on, &none] {
            let thought = Server::reply_budget(body, 75, 8_192, 16_384, 15_000).unwrap();
            assert!(thought + 256 <= 1_384, "a cut reply of 1,384: {thought} thought");
            // not as it was: from the 8,192 asked for
            assert!(thought < Server::think_budget(body, 75, 8_192).unwrap(), "{thought}");
        }
        assert_eq!(Server::reply_budget(&on, 25, 8_192, 16_384, 15_000), Some(1_038));
        // a reply the context does not cut: the budget asked for
        assert_eq!(Server::reply_budget(&on, 25, 8_192, 65_536, 2_000), Some(2_048));
        // the Agent's "auto" (a budget alone) on a server in chat mode: the same budget, for a thought the model opens
        // itself (it had none, and thought to the reply's last token)
        let auto = Json::parse(br#"{"thinking":{"budget_tokens":2048}}"#).unwrap();
        assert_eq!(Server::mode_of(&auto, false, 75).ok().map(|(mode, _)| mode), Some(Mode::Chat));
        assert_eq!(Server::reply_budget(&auto, 75, 8_192, 65_536, 2_000), Some(2_048));
    }

    /// The Agent's requests: "on" is an effort and a budget, "auto" a budget alone (the server's default says whether
    /// it thinks), "off" none. A budget alone never turns thinking on or off.
    #[test]
    fn a_budget_alone_leaves_the_servers_default_mode() {
        let mode = |json: &[u8], thinking: bool| Server::mode_of(&Json::parse(json).unwrap(), thinking, 75).ok().unwrap();
        let auto: &[u8] = br#"{"thinking":{"budget_tokens":2048}}"#;
        assert_eq!(mode(auto, false), (Mode::Chat, 75));
        assert_eq!(mode(auto, true), (Mode::Thinking, 75));
        let on: &[u8] = br#"{"reasoning_effort":25,"thinking":{"type":"enabled","budget_tokens":2048}}"#;
        assert_eq!(mode(on, false), (Mode::Thinking, 25));
        assert_eq!(mode(br#"{"reasoning_effort":"none"}"#, true), (Mode::Chat, 75));
        assert_eq!(mode(br#"{"reasoning_effort":"off"}"#, true), (Mode::Chat, 75));
        assert_eq!(mode(br#"{"reasoning_effort":"low"}"#, false), (Mode::Thinking, 50));
        assert_eq!(mode(br#"{"reasoning_effort":"xhigh"}"#, false), (Mode::Thinking, 100));
        assert_eq!(mode(br#"{"thinking":{"type":"disabled","budget_tokens":2048}}"#, true), (Mode::Chat, 75));
        assert!(Server::mode_of(&Json::parse(br#"{"reasoning_effort":"lots"}"#).unwrap(), true, 75).is_err());
    }

    #[test]
    fn messages_get_tools_on_a_system_message() {
        let body = Json::parse(br#"{"messages":[{"role":"developer","content":"be brief"},{"role":"user","content":"hi"}],
            "tools":[{"type":"function","function":{"name":"f","parameters":{}}}]}"#)
        .unwrap();
        let m = Server::messages(&body).ok().unwrap();
        assert_eq!(m[0].get("role").and_then(Json::as_str), Some("system"));
        assert_eq!(m[0].get("tools").map(Json::len), Some(1));
        let body = Json::parse(br#"{"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function","function":{"name":"f"}}]}"#).unwrap();
        let m = Server::messages(&body).ok().unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m[0].get("content").and_then(Json::as_str), Some(""));
        let body = Json::parse(br#"{"messages":[{"role":"user","content":"hi"}],"tool_choice":"none","tools":[{"type":"function","function":{"name":"f"}}]}"#).unwrap();
        assert_eq!(Server::messages(&body).ok().unwrap().len(), 1);
    }

    /// A prompt its pictures take past the context is refused as one of text is, in OpenAI's words and with its code, so
    /// a client compacts its conversation and asks again: OAIY's Agent read "past the context" and "images exceed
    /// configured context" as other errors, and ended its run on them.
    #[test]
    fn a_prompt_its_pictures_take_past_the_context_is_refused_as_one_of_text_is() {
        let refused = image_refusal(past_context(70_000, 65_536));
        assert_eq!((refused.status, refused.code), (400, "context_length_exceeded"));
        assert_eq!(refused.message, "the prompt with its pictures is 70000 tokens, and the model's maximum context length is 65536 tokens here");
        // anything else a picture is refused for is a request the server cannot take, as it was
        let other = image_refusal("image 1: not a picture".into());
        assert_eq!((other.status, other.code), (400, "invalid_request"));
        // Gemma 4's: the prompt with a picture of 256 soft tokens, in a context of 200
        let png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";
        let gv = GemmaVision { patch: 16, max_soft_tokens: crate::models::GEMMA_SOFT_TOKENS, open: 7, close: 8 };
        let rec = Json::obj([("url", Json::Str(png.into()))]);
        let Err(e) = gemma_images(std::slice::from_ref(&rec), vec![1, 9], 9, &gv, false, 200) else { panic!("past the context") };
        assert!(e.contains("is 259 tokens, and the model's maximum context length is 200 tokens here"), "{e}");
        assert_eq!(image_refusal(e).code, "context_length_exceeded");
        // Multimodal DoS: once the first image crosses `max_seq`, later images are not decoded at all.
        let broken = Json::obj([("url", Json::Str("data:image/png;base64,not-valid-base64!!!".into()))]);
        let Err(e) = gemma_images(&[rec.clone(), broken.clone()], vec![1, 9, 9], 9, &gv, false, 200) else { panic!("past the context") };
        assert_eq!(image_refusal(e).code, "context_length_exceeded");
        let Err(e) = gemma_images(&[broken], vec![1, 1, 9], 9, &gv, false, 3) else { panic!("past the context before decode") };
        assert_eq!(image_refusal(e).code, "context_length_exceeded");
        // Qwen's, before a picture is read: one of 24 x 24 tokens (768 pixels, patches of 16 merged two by two)
        let cfg = crate::llm::MmProjConfig {
            image_size: 768, patch_size: 16, embedding_dim: 1152, n_layers: 27, n_heads: 16, head_dim: 72, ff_dim: 4304,
            layer_norm_eps: 1e-6, projector: crate::llm::ProjectorKind::Qwen3Vl, mean: [0.5; 3], std: [0.5; 3],
        };
        let Err(e) = crate::engines::qwen::prepare_images(std::slice::from_ref(&rec), vec![1, 9, 2], 9, &cfg, false, 500) else { panic!("past the context") };
        assert!(e.contains("is 578 tokens, and the model's maximum context length is 500 tokens here"), "{e}");
        assert_eq!(image_refusal(e).code, "context_length_exceeded");
    }

    /// A run the GPUs had no room for goes to the client as a prompt past the context, the room it had as the window, so
    /// that OAIY's Agent compacts and goes on: as "native Qwen inference failed" (code server_error) its run ended.
    #[test]
    fn a_run_the_gpus_had_no_room_for_goes_out_as_past_the_context() {
        let said = no_room_context(40_823, 32_768);
        assert_eq!(said, "the GPUs have no room beside what else is on them for this conversation's cache at 40823 positions, and the model's maximum context length is 32768 tokens here while they hold what they do");
        assert_eq!(error_code(&said), "context_length_exceeded");
        // the others as they were
        assert_eq!(error_code("native Qwen inference failed"), "server_error");
        assert_eq!(error_code("tool_contract_error: missing function tag; no tool from this batch was executed"), TOOL_CONTRACT_CODE);
        assert_eq!(error_code(&format!("{}: the reply went on repeating", crate::guards::repetition::CODE)), crate::guards::repetition::CODE);
    }
}

const TOOL_CONTRACT_CODE: &str = "tool_contract_error";

fn resolve_max_tokens(requested: Option<f64>, default_max_tokens: usize, max_seq: usize) -> usize {
    requested.map_or(default_max_tokens, |v| {
        if !v.is_finite() || v <= 0.0 {
            max_seq
        } else {
            (v.max(1.0) as usize).min(max_seq)
        }
    })
}

#[test]
fn random_id_produces_unique_ids_in_tight_loop() {
    let mut seen = std::collections::HashSet::with_capacity(1000);
    for _ in 0..1000 {
        let id = random_id("call_");
        assert!(id.starts_with("call_"));
        assert!(seen.insert(id), "duplicate random_id generated in same tick");
    }
}

#[test]
fn negative_or_zero_max_tokens_uses_context_window() {
    assert_eq!(resolve_max_tokens(None, 4096, 65536), 4096);
    assert_eq!(resolve_max_tokens(Some(-1.0), 4096, 65536), 65536);
    assert_eq!(resolve_max_tokens(Some(0.0), 4096, 65536), 65536);
    assert_eq!(resolve_max_tokens(Some(f64::NAN), 4096, 65536), 65536);
    assert_eq!(resolve_max_tokens(Some(f64::INFINITY), 4096, 65536), 65536);
    assert_eq!(resolve_max_tokens(Some(0.5), 4096, 65536), 1);
    assert_eq!(resolve_max_tokens(Some(1234.0), 4096, 65536), 1234);
    assert_eq!(resolve_max_tokens(Some(999_999.0), 4096, 65536), 65536);
}

fn observer_review_policy(body: &Json) -> Result<(), ApiError> {
    match body.get("oaiy_observer_review") {
        None => Ok(()),
        Some(Json::Str(policy)) if matches!(policy.as_str(), "auto" | "blocking" | "off") => Ok(()),
        _ => Err(bad("oaiy_observer_review must be auto, blocking, or off")),
    }
}

fn validate_completed_tool_contract(body: &Json, draft: &str) -> Result<(), String> {
    crate::guards::observer::validate_tools(&observer_context(body), draft)
        .map_err(|e| format!("{TOOL_CONTRACT_CODE}: {e}; no tool from this batch was executed"))
}

#[test]
fn direct_tool_calls_still_require_declared_names_and_valid_arguments() {
    let body = Json::parse(br#"{"oaiy_observer_review":"off","tools":[{"function":{"name":"list_files","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}]}"#).unwrap();
    let draft = |name: &str, params: &str| format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"{name}\">{params}</｜DSML｜ invoke></｜DSML｜ calls>");
    let parameter = "<｜DSML｜ parameter name=\"path\" string=\"true\">.</｜DSML｜ parameter>";
    assert!(validate_completed_tool_contract(&body, &draft("list_files", parameter)).is_ok());
    for invalid in [draft("list_files", ""), draft("unlisted", parameter), draft("list_files", "<｜DSML｜ parameter name=\"path\" string=\"false\">123</｜DSML｜ parameter>")] {
        assert!(validate_completed_tool_contract(&body, &invalid).unwrap_err().starts_with(TOOL_CONTRACT_CODE));
    }
    for policy in ["auto", "blocking", "off"] {
        assert!(observer_review_policy(&Json::obj([("oaiy_observer_review", Json::str(policy))])).is_ok());
    }
    assert!(observer_review_policy(&Json::obj([("oaiy_observer_review", Json::str("skip-everything"))])).is_err());
    assert!(observer_review_policy(&Json::obj([("oaiy_observer_review", Json::Bool(false))])).is_err());
}

fn observer_context(body: &Json) -> String {
    let task = body.get("messages").and_then(Json::as_array).and_then(|m| m.iter().rev()
        .find(|m| m.get("role").and_then(Json::as_str) == Some("user")))
        .and_then(|m|m.get("content")).cloned().unwrap_or(Json::Null);
    let recent: Vec<Json> = body.get("messages").and_then(Json::as_array).into_iter().flatten()
        .filter(|m|m.get("role").and_then(Json::as_str)!=Some("system")).rev().take(6)
        .map(|m|Json::obj([("role",m.get("role").cloned().unwrap_or(Json::Null)),
            ("content_excerpt",Json::str(m.get("content").map(Json::to_json).unwrap_or_default().chars().take(800).collect::<String>()))])).collect();
    let active_tools = if body.get("tool_choice").and_then(Json::as_str) == Some("none") {
        Json::Null
    } else {
        body.get("tools").cloned().unwrap_or(Json::Null)
    };
    Json::obj([("latest_user_request", task), ("tools", active_tools),
        ("review_progress",body.get("oaiy_review_progress").cloned().unwrap_or(Json::Bool(false))),
        ("tool_context",body.get("oaiy_tool_context").cloned().unwrap_or(Json::Bool(false))),
        ("review_policy",body.get("oaiy_observer_review").cloned().unwrap_or(Json::str("off"))),
        ("recent_context",Json::Arr(recent))]).to_json()
}
