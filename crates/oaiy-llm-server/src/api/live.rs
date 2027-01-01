//! Live conversations with a model that hears and speaks itself ([`crate::omni`]):
//!
//! - `POST /v1/omni/sessions` begins one: `{model, instructions, tools, temperature, seed, speak_over, voice}` (`voice`, for
//!   another than the model's own: `{made, sample}` in base64, see `omni/voice/made.rs`). Its answer is a
//!   stream of server-sent events as long as the conversation: `session` (its id) once the model has read them, then
//!   what the model does as it does it: `listening` or `speaking`, `line` (a line of `say` begins), `text`, `audio` (24 kHz mono PCM16 in base64),
//!   `turn_end`, `tool_call`, `tool_call_unread`, and `done` as each second is dealt with; `error` where it fails.
//!   A client that closes the stream has ended the conversation.
//! - `POST /v1/omni/sessions/{id}/units` gives it a second: `{audio, results: [{id, content}], notes, say, hush}`, `audio`
//!   16 kHz mono PCM16 in base64, a second at most (what is short of one is silence).
//! - `POST /v1/omni/sessions/{id}/transcriptions` has the model write down something that was said, `{audio}` (30 seconds
//!   at most, as a unit's is written): `{text}`. It does so in the time the seconds leave it, and the conversation does
//!   not know of it.
//! - `DELETE /v1/omni/sessions/{id}` ends it. One that is given nothing for [`ABANDONED`] ends by itself.
//!
//! There is one at a time, and the model answers nothing else while there is.

use super::*;
use crate::omni::live::{Given, Holds, Live, Told, Write, ABANDONED};
use crate::omni::session::{Brief, Did, Unit, Writing, UNIT_SAMPLES};
use crate::omni::speech::Other;

/// The longest a conversation waits to begin: a reply being written, then its instructions read. A caller is waiting.
const OPENS_WITHIN: Duration = Duration::from_secs(30);

/// The longest something is waited for to be written down, and the longest it may be.
const WRITTEN_WITHIN: Duration = Duration::from_secs(3);
const WRITTEN_SECONDS: usize = 30;

/// How often the client is looked for while the model has nothing to tell it. One that has hung up leaves the model busy
/// until it is found gone, and the next caller may be ringing.
const LOOKS: Duration = Duration::from_millis(250);

/// The conversation there is, if one is.
#[derive(Default)]
pub struct Talks(std::sync::Mutex<Option<(String, mpsc::Sender<Given>)>>);

impl Talks {
    fn begin(&self, id: String, seconds: mpsc::Sender<Given>) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = Some((id, seconds));
    }

    fn find(&self, id: &str) -> Option<mpsc::Sender<Given>> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).as_ref().filter(|(i, _)| i == id).map(|(_, s)| s.clone())
    }

    /// Let go of: the engine's side ends as its channel closes.
    fn end(&self, id: &str) -> bool {
        let mut talk = self.0.lock().unwrap_or_else(|p| p.into_inner());
        let is = talk.as_ref().is_some_and(|(i, _)| i == id);
        if is {
            *talk = None;
        }
        is
    }
}

fn gone(id: &str) -> ApiError {
    ApiError { status: 404, message: format!("no live conversation {id}: it has ended, or never began"), code: "no_session" }
}

fn pcm16(sound: &[f32]) -> String {
    let bytes: Vec<u8> = sound.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes()).collect();
    base64(&bytes)
}

fn base64(bytes: &[u8]) -> String {
    const OF: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let v = u32::from(c[0]) << 16 | u32::from(*c.get(1).unwrap_or(&0)) << 8 | u32::from(*c.get(2).unwrap_or(&0));
        for i in 0..4 {
            out.push(if i <= c.len() { OF[(v >> (18 - 6 * i)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

/// The strings of `body`'s list `key`; none where it has no such list.
fn strings(body: &Json, key: &str) -> Result<Vec<String>, ApiError> {
    match body.get(key) {
        None | Some(Json::Null) => Ok(Vec::new()),
        Some(Json::Str(s)) => Ok(vec![s.clone()]),
        Some(Json::Arr(a)) => a.iter().map(|v| v.as_str().map(str::to_owned).ok_or_else(|| bad(format!("{key} must be strings")))).collect(),
        Some(_) => Err(bad(format!("{key} must be a list of strings"))),
    }
}

fn number(body: &Json, key: &str, within: std::ops::RangeInclusive<f64>, else_: f64) -> Result<f64, ApiError> {
    match body.get(key) {
        None | Some(Json::Null) => Ok(else_),
        Some(v) => v.as_f64().filter(|v| within.contains(v)).ok_or_else(|| bad(format!("{key} must be a number from {} to {}", within.start(), within.end()))),
    }
}

fn brief(body: &Json) -> Result<Brief, ApiError> {
    let task = body.get("instructions").and_then(Json::as_str).unwrap_or("").to_owned();
    let tools = match body.get("tools") {
        None | Some(Json::Null) => Vec::new(),
        Some(Json::Arr(tools)) => crate::omni::wire::declared(tools).map_err(bad)?,
        Some(_) => return Err(bad("tools must be a list")),
    };
    let drawn = crate::omni::sampling::Drawn { temperature: number(body, "temperature", 0.0..=2.0, 0.0)? as f32, ..Default::default() };
    let speak_over = number(body, "speak_over", 0.0..=1.0, 0.3)? as f32;
    let seed = body.get("seed").and_then(Json::as_i64).map_or_else(|| now() ^ u64::from(std::process::id()) << 32, |s| s as u64);
    Ok(Brief { task, tools, drawn, speak_over, seed })
}

/// The voice asked for, where it is not the model's own.
fn voice(body: &Json) -> Result<Option<Other>, ApiError> {
    let voice = match body.get("voice") {
        None | Some(Json::Null) => return Ok(None),
        Some(voice) => voice,
    };
    let part = |key: &str| match voice.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Str(s)) => crate::dsv41::vision::base64_decode(s).map(Some).map_err(|e| bad(format!("voice.{key}: {e}"))),
        Some(_) => Err(bad(format!("voice.{key} must be base64"))),
    };
    let made = part("made")?.ok_or_else(|| bad("a voice needs its `made`"))?;
    Other::read(&made, part("sample")?.as_deref()).map(Some).map_err(bad)
}

/// The sound of `body`, `seconds` of it at most.
fn sound(body: &Json, seconds: usize) -> Result<Vec<f32>, ApiError> {
    let bytes = crate::dsv41::vision::base64_decode(body.get("audio").and_then(Json::as_str).unwrap_or("")).map_err(|e| bad(format!("audio: {e}")))?;
    if bytes.len() % 2 != 0 || bytes.len() / 2 > seconds * UNIT_SAMPLES {
        return Err(bad(format!("audio is {} bytes, where a second of 16 kHz PCM16 is {}, and {seconds} may be given", bytes.len(), 2 * UNIT_SAMPLES)));
    }
    Ok(bytes.chunks_exact(2).map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0).collect())
}

fn unit(body: &Json) -> Result<Unit, ApiError> {
    let mut pcm = sound(body, 1)?;
    pcm.resize(UNIT_SAMPLES, 0.0);
    let results = match body.get("results") {
        None | Some(Json::Null) => Vec::new(),
        Some(Json::Arr(a)) => a
            .iter()
            .map(|r| match (r.get("id").and_then(Json::as_str), r.get("content")) {
                (Some(id), Some(Json::Str(s))) => Ok((id.to_owned(), s.clone())),
                (Some(id), Some(v)) => Ok((id.to_owned(), v.to_json())),
                _ => Err(bad("a result needs the call's id and its content")),
            })
            .collect::<Result<_, _>>()?,
        Some(_) => return Err(bad("results must be a list")),
    };
    Ok(Unit { pcm, results, notes: strings(body, "notes")?, say: strings(body, "say")?, hush: body.get("hush").and_then(Json::as_bool) == Some(true) })
}

/// Waits until the conversation has begun, its instructions read: not for ever, and no longer than its client is `here`.
fn opened(tells: &mpsc::Receiver<Told>, model: &str, here: &dyn Fn() -> bool) -> Result<(), ApiError> {
    let until = Instant::now() + OPENS_WITHIN;
    loop {
        match tells.recv_timeout(LOOKS) {
            Ok(Told::Failed(message)) => return Err(bad(message)),
            Ok(_) => return Ok(()),
            Err(RecvTimeoutError::Timeout) if !here() => return Err(closed(io::ErrorKind::ConnectionAborted.into())),
            Err(RecvTimeoutError::Timeout) if Instant::now() < until => {}
            Err(RecvTimeoutError::Timeout) => return Err(ApiError { status: 503, message: format!("{model} is busy with something else"), code: "busy" }),
            Err(RecvTimeoutError::Disconnected) => return Err(ApiError { status: 500, message: "the model failed as it read the instructions".into(), code: "server_error" }),
        }
    }
}

/// What came of the conversation, as the client is told.
fn event(told: Told) -> Json {
    let kind = |t: &str| ("type", Json::str(t));
    match told {
        Told::Opened => Json::obj([kind("opened")]),
        Told::Did(Did::Listened(p)) => Json::obj([kind("listening"), ("sure", Json::Num(f64::from(p)))]),
        Told::Did(Did::Spoke(p)) => Json::obj([kind("speaking"), ("sure", Json::Num(f64::from(p)))]),
        Told::Did(Did::Line) => Json::obj([kind("line")]),
        Told::Did(Did::Words(w)) => Json::obj([kind("text"), ("text", Json::Str(w))]),
        Told::Did(Did::Sound(s)) => Json::obj([kind("audio"), ("audio", Json::Str(pcm16(&s)))]),
        Told::Did(Did::TurnOver { hushed }) => Json::obj([kind("turn_end"), ("hushed", Json::Bool(hushed))]),
        Told::Did(Did::Call { id, name, arguments }) => Json::obj([kind("tool_call"), ("id", Json::Str(id)), ("name", Json::Str(name)), ("arguments", arguments)]),
        Told::Did(Did::Unread { id, error }) => Json::obj([kind("tool_call_unread"), ("id", Json::Str(id)), ("message", Json::Str(error))]),
        Told::Done { took, held } => Json::obj([kind("done"), ("seconds", Json::Num(took.as_secs_f64())), ("tokens", Json::Int(held as i64))]),
        Told::Failed(e) => Json::obj([kind("error"), ("message", Json::Str(e))]),
    }
}

impl Server {
    /// A request under `/v1/omni/sessions`; `path` is what follows that.
    pub(super) fn live(&self, req: &Request, w: &mut TcpStream, path: &str) -> Result<bool, ApiError> {
        let parts: Vec<&str> = path.split('/').filter(|p| !p.is_empty()).collect();
        match (req.method.as_str(), parts.as_slice()) {
            ("POST", []) => self.live_begins(req, w),
            ("POST", [id, "units"]) => self.live_goes_on(req, w, id),
            ("POST", [id, "transcriptions"]) => self.live_writes(req, w, id),
            ("DELETE", [id]) => {
                if !self.talks.end(id) {
                    return Err(gone(id));
                }
                json_response(w, 200, &Json::obj([("id", Json::str(*id)), ("deleted", Json::Bool(true))])).map_err(closed)
            }
            (_, [] | [_] | [_, "units" | "transcriptions"]) => Err(ApiError { status: 405, message: format!("{} not allowed here", req.method), code: "method_not_allowed" }),
            _ => Err(ApiError { status: 404, message: format!("no route {}", req.route()), code: "not_found" }),
        }
    }

    fn live_begins(&self, req: &Request, w: &mut TcpStream) -> Result<bool, ApiError> {
        let body = Self::parse_body(req)?;
        let (brief, voice) = (brief(&body)?, voice(&body)?);
        let want = body.get("model").and_then(Json::as_str).filter(|s| !s.is_empty());
        let (a, on_call) = self.models.begin_call(want, &|| client_alive(w))?;
        if !a.cfg.speech {
            return Err(ApiError { status: 400, message: format!("{} neither hears nor speaks: choose a model that does (MiniCPM-o)", a.cfg.model_name), code: "no_speech" });
        }
        let (seconds, rx) = mpsc::channel();
        let (told, tells) = mpsc::channel();
        let (events, _) = mpsc::channel();
        let holds = Holds::new(on_call);
        let job = Job { live: Some(Box::new(Live { brief, voice, seconds: rx, told, holds: holds.clone() }.into())), ..Job::none(events) };
        let begun = a.jobs.send(job).map_err(|_| ApiError { status: 503, message: "the model worker has stopped".into(), code: "unavailable" }).and_then(|()| opened(&tells, &a.cfg.model_name, &|| client_alive(w)));
        if let Err(e) = begun {
            // (it may still wait for its turn behind a long reply, and the caller is answered by something else
            // meanwhile, which this model may be asked for too: there is no call from now on)
            drop(holds.take());
            return Err(e);
        }
        let id = random_id("omni-");
        self.talks.begin(id.clone(), seconds);
        let sound = |rate: i64| Json::obj([("format", Json::str("pcm16")), ("rate", Json::Int(rate))]);
        let session = Json::obj([
            ("type", Json::str("session")),
            ("id", Json::str(&id)),
            ("model", Json::str(&a.cfg.model_name)),
            ("context_length", Json::Int(a.cfg.max_seq as i64)),
            ("input", sound(UNIT_SAMPLES as i64)),
            ("output", sound(24_000)),
            ("ends_after_seconds", Json::Int(ABANDONED.as_secs() as i64)),
        ]);
        let told = Self::live_told(w, session, &tells);
        // (its stream over, whichever side ended it, so is the conversation: the engine finds its seconds closed)
        self.talks.end(&id);
        told.map(|()| true).map_err(closed)
    }

    /// The conversation's stream, to its end.
    fn live_told(w: &mut TcpStream, session: Json, tells: &mpsc::Receiver<Told>) -> io::Result<()> {
        let mut out = Stream::start(w, "text/event-stream")?;
        let mut said = session;
        loop {
            out.send(format!("data: {}\n\n", said.to_json()).as_bytes())?;
            let mut quiet = Instant::now();
            said = loop {
                match tells.recv_timeout(LOOKS) {
                    Ok(told) => break event(told),
                    Err(RecvTimeoutError::Timeout) if !client_alive(out.client()) => return Err(io::ErrorKind::ConnectionAborted.into()),
                    Err(RecvTimeoutError::Timeout) if quiet.elapsed() < KEEPALIVE => {}
                    Err(RecvTimeoutError::Timeout) => {
                        out.send(b": keepalive\n\n")?;
                        quiet = Instant::now();
                    }
                    Err(RecvTimeoutError::Disconnected) => return out.finish(),
                }
            };
        }
    }

    fn live_goes_on(&self, req: &Request, w: &mut TcpStream, id: &str) -> Result<bool, ApiError> {
        let unit = unit(&Self::parse_body(req)?)?;
        let seconds = self.talks.find(id).ok_or_else(|| gone(id))?;
        seconds.send(Given::Second(unit)).map_err(|_| gone(id))?;
        json_response(w, 202, &Json::obj([("id", Json::str(id)), ("taken", Json::Bool(true))])).map_err(closed)
    }

    fn live_writes(&self, req: &Request, w: &mut TcpStream, id: &str) -> Result<bool, ApiError> {
        let writing = Writing::of(sound(&Self::parse_body(req)?, WRITTEN_SECONDS)?);
        let (wrote, written) = mpsc::channel();
        let by = Instant::now() + WRITTEN_WITHIN;
        self.talks.find(id).ok_or_else(|| gone(id))?.send(Given::Write(Write { writing, by, wrote })).map_err(|_| gone(id))?;
        match written.recv_timeout(WRITTEN_WITHIN) {
            Ok(Ok(text)) => json_response(w, 200, &Json::obj([("text", Json::Str(text))])).map_err(closed),
            Ok(Err(message)) => Err(ApiError { status: 500, message, code: "server_error" }),
            Err(_) => Err(ApiError { status: 503, message: "the conversation left no time to write it down".into(), code: "busy" }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(s: &str) -> Json {
        Json::parse(s.as_bytes()).unwrap()
    }

    /// The phone rings while the model writes a long reply, and the desktop has the caller answered by something else
    /// after a few seconds. That asks this same model, and is not told that it is on a call: there is none.
    #[test]
    fn a_caller_who_no_longer_waits_leaves_the_model_to_everyone_else() {
        // (nothing takes the jobs: the engine is at its reply)
        let (jobs, queue) = mpsc::channel();
        let models = Arc::new(crate::models::Models::holding("minicpm-o", "qwen", jobs));
        let images = Arc::new(crate::media::Images::new(Arc::clone(&models)));
        let server = Arc::new(Server { images, models, api_key: None, local_images: false, incognito: false, ctx: 0, loopback: true, talks: Default::default() });
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut w, _) = listener.accept().unwrap();
        let waiting = std::thread::spawn({
            let server = Arc::clone(&server);
            move || {
                let begin = Request::new("POST", "/v1/omni/sessions", Vec::new(), br#"{"model":"minicpm-o","instructions":"Be kind."}"#.to_vec());
                server.handle(&begin, &mut w).unwrap()
            }
        });
        let mut job: Job = queue.recv_timeout(Duration::from_secs(5)).expect("it is asked of the engine");
        // While the call waits to begin, a chat is told to come back.
        let chat = || server.active(&json("{}")).map(|_| ()).map_err(|e| (e.status, e.code));
        assert_eq!(chat(), Err((503, "busy")));
        let asked = Instant::now();
        drop(client);
        assert!(!waiting.join().unwrap(), "nobody is there to be told anything");
        assert!(asked.elapsed() < Duration::from_secs(5), "{:?}", asked.elapsed());
        assert_eq!(chat(), Ok(()));
        // The engine, free at last, passes it over.
        assert!(job.live.take().unwrap().into_inner().unwrap().holds.take().is_none());
    }

    #[test]
    fn sound_goes_out_and_comes_back_the_same() {
        for n in 0..5usize {
            let bytes: Vec<u8> = (0..n as u8).map(|i| 250 - i).collect();
            assert_eq!(crate::dsv41::vision::base64_decode(&base64(&bytes)).unwrap(), bytes);
            assert_eq!(base64(&bytes).len() % 4, 0);
        }
        assert_eq!(pcm16(&[0.0, 2.0, -1.0]), base64(&[0, 0, 0xff, 0x7f, 0x01, 0x80]));
    }

    #[test]
    fn a_voice_is_read_or_refused_and_none_is_the_models_own() {
        let made = base64(&crate::omni::voice::made_bytes());
        for own in ["{}", r#"{"voice":null}"#] {
            assert!(voice(&json(own)).map_err(|e| e.message).unwrap().is_none());
        }
        assert!(voice(&json(&format!(r#"{{"voice":{{"made":"{made}"}}}}"#))).map_err(|e| e.message).unwrap().is_some());
        for wrong in [r#"{"voice":"nova"}"#.to_owned(), r#"{"voice":{}}"#.into(), r#"{"voice":{"made":"AAAA"}}"#.into(), r#"{"voice":{"made":7}}"#.into(), format!(r#"{{"voice":{{"made":"{made}","sample":"AAAA"}}}}"#)] {
            assert!(voice(&json(&wrong)).is_err(), "{wrong}");
        }
    }

    #[test]
    fn a_second_is_read_and_one_too_long_refused() {
        let half: Vec<u8> = 16384i16.to_le_bytes().repeat(8000);
        let u = unit(&json(&format!(r#"{{"audio":"{}","results":[{{"id":"a","content":"x"}},{{"id":"b","content":{{"n":1}}}}],"notes":["n"],"say":"Hello","hush":true}}"#, base64(&half)))).map_err(|e| e.message).unwrap();
        assert_eq!((u.pcm.len(), u.pcm[7999], u.pcm[8000]), (UNIT_SAMPLES, 0.5, 0.0));
        assert_eq!(u.results, [("a".to_owned(), "x".to_owned()), ("b".to_owned(), "{\"n\":1}".to_owned())]);
        assert_eq!((u.notes, u.say, u.hush), (vec!["n".to_owned()], vec!["Hello".to_owned()], true));
        let long = base64(&vec![0; 2 * UNIT_SAMPLES + 2]);
        assert!(unit(&json(&format!(r#"{{"audio":"{long}"}}"#))).err().unwrap().message.contains("a second"));
        for wrong in [r#"{"audio":"?"}"#, r#"{"audio":"AA=="}"#, r#"{"results":[{"id":"a"}]}"#, r#"{"notes":[1]}"#, r#"{"say":{}}"#] {
            assert!(unit(&json(wrong)).is_err(), "{wrong}");
        }
        assert_eq!(unit(&json("{}")).map_err(|e| e.message).unwrap().pcm, vec![0.0; UNIT_SAMPLES]);
    }

    #[test]
    fn a_brief_keeps_to_what_the_model_takes() {
        let b = brief(&json(r#"{"instructions":"Be kind.","tools":[{"type":"function","function":{"name":"f","strict":true}}],"seed":5}"#)).map_err(|e| e.message).unwrap();
        assert_eq!((b.task.as_str(), b.seed, b.speak_over, b.drawn.temperature), ("Be kind.", 5, 0.3, 0.0));
        assert_eq!(b.tools[0].to_json(), r#"{"type":"function","function":{"name":"f"}}"#);
        for wrong in [r#"{"tools":[{}]}"#, r#"{"tools":{}}"#, r#"{"temperature":3}"#, r#"{"speak_over":"x"}"#] {
            assert!(brief(&json(wrong)).is_err(), "{wrong}");
        }
    }
}
