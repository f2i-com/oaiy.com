//! Speech for calls: speech-to-text and text-to-speech from OAIY's own voice
//! service (`oaiy-voice`), started when a call needs it. Standard uses Parakeet
//! and Qwen3-TTS with a reference clip. Lightweight speech uses TinyASR or
//! the small English Conformer of stt.computer, and a preset neural voice of tts.computer.

use std::time::{Duration, Instant};

use base64::Engine as _;
use futures_util::StreamExt;
use tokio::sync::mpsc;

use super::audio::{self, Resampler};
use super::effects;
use super::lightweight::{self, Spoken};
use crate::services::registry::RegistryHandle;

/// The voice model can turn 0491570006 into a quantity, dropping digits and
/// saying "thousand". Spell out English phone readbacks for synthesis only.
/// Keep the original digits in the agent's history and in Aokie's transcript.
fn speech_input(text: &str) -> std::borrow::Cow<'_, str> {
    static PHONE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(concat!(
            r"(?i)\b((?:(?:call[ -]?back|mobile|contact|phone|telephone|cell)(?: (?:phone|mobile))?(?: number)?|",
            r"(?:your|the) number|(?:call|reach) (?:you|me)(?: back)?)",
            r"(?: is| as| at| on|'s|’s)?[ ,:\-]+)",
            r"(\+?\(?[0-9](?:[ ()\-]*[0-9]){7,})\b"
        )).expect("valid phone readback pattern")
    });
    const DIGITS: [&str; 10] = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"];
    PHONE.replace_all(text, |m: &regex::Captures<'_>| {
        let digits: Vec<_> = m[2].bytes().filter(u8::is_ascii_digit).collect();
        if digits.len() > 15 {
            return m[0].to_owned();
        }
        let mut words = m[1].to_owned();
        if m[2].starts_with('+') {
            words.push_str("plus ");
        }
        // Short groups avoid a run of zeros being merged. Ten digits use 4-3-3.
        for (i, d) in digits.iter().enumerate() {
            if i != 0 {
                words.push_str(if i >= 2 && (digits.len() - i) % 3 == 0 { ", " } else { " " });
            }
            words.push_str(DIGITS[(d - b'0') as usize]);
        }
        words
    })
}

#[test]
fn phone_readback_preserves_digits_and_order_details() {
    for number in ["0491570006", "0491 570 006", "0491-570-006"] {
        let line = format!("3 pizzas at 6:30 pm, callback number {number}. Total $66.00.");
        assert_eq!(speech_input(&line), "3 pizzas at 6:30 pm, callback number zero four nine one, five seven zero, zero zero six. Total $66.00.");
    }
    assert_eq!(speech_input("Call you back on +61 491 570 006?"),
               "Call you back on plus six one, four nine one, five seven zero, zero zero six?");
    for line in ["Order 0491570006.", "2 garlic breads at $7.50.", "Your number is 12.", "Callback number: 1234567890123456."] {
        assert_eq!(speech_input(line), line);
    }
}

/// One process serves both: speech-to-text and text-to-speech.
pub const STT_SERVICE: &str = "oaiy-voice";
pub const TTS_SERVICE: &str = "oaiy-voice";
/// The rate calls run at on the wire (Aokie's realtime stream).
pub const WIRE_RATE: u32 = 24_000;
/// What speech-to-text takes.
pub const STT_RATE: u32 = 16_000;
/// How long a starting service may take to answer (it loads its model first).
const START_WAIT: Duration = Duration::from_secs(180);
/// How long a worker the heartbeat found not answering is given to answer when asked once more.
const ASKED_AGAIN: Duration = Duration::from_secs(2);

#[derive(Clone)]
pub struct Engines {
    registry: Option<RegistryHandle>,
    http: reqwest::Client,
    /// Fixed addresses (tests): no services are started.
    fixed: Option<(String, String)>,
    /// The voices copied to a worker whose speech is used in place of this computer's (OAIY Network), by worker,
    /// voice and clip: the name each is kept under there.
    copied: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, String>>>,
    /// A worker's speech used whatever the network's settings say (tests).
    pinned: Option<crate::network::ServiceTarget>,
    /// A call's own ([`Engines::for_call`]): where its speech was first heard, kept for the rest of the call.
    call: Option<std::sync::Arc<tokio::sync::Mutex<Option<Chosen>>>>,
    /// The voice a lightweight engine speaks in, where it is not the one chosen now: a call's own, as it was chosen when
    /// the call began, or one being tried.
    lightweight: Option<Spoken>,
    /// A model that hears and speaks itself, whatever is chosen (tests).
    speaker: Option<super::call::converse::Speaker>,
}

#[cfg(test)]
#[tokio::test]
async fn the_live_cpu_probe_overrides_a_stale_heartbeat_before_copying_a_voice() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let router = axum::Router::new().route("/v1/models", axum::routing::get(|| async {
        ([("x-oaiy-voice-backend", "cpu")], "{}")
    }));
    let task = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let engines = Engines::via(crate::network::ServiceTarget {
        client: reqwest::Client::new(), root: base.clone(), base, node_name: "worker".into(),
        fingerprint: "abcdef".into(), offline: false, cpu_voice: false, voice_choice: false, voice_effects: false,
    });
    let target = engines.target(TTS_SERVICE).await.unwrap();
    assert_eq!(engines.voiced(serde_json::json!({}), &target, Some("receptionist")).await["voice"], "Serena");
    assert!(engines.copied.lock().unwrap().is_empty());
    task.abort();
}

/// Where a call's speech is heard and spoken, chosen as the call begins: a worker's, as it was reached then, or this
/// computer's own.
#[derive(Clone)]
enum Chosen {
    There(crate::network::ServiceTarget),
    Here,
}

#[cfg(test)]
#[tokio::test]
async fn a_paired_standard_voice_keeps_its_clip_and_a_local_lightweight_fallback_uses_serena() {
    use crate::services::registry::{Registry, VoiceBackend};
    let data = std::env::temp_dir().join(format!("oaiy-voice-route-{}", uuid::Uuid::new_v4()));
    let mut registry = Registry::init(data.clone(), data.join("models"), Vec::new()).unwrap();
    registry.set_voice_backend(VoiceBackend::Webgpu).unwrap();
    let remote = crate::network::ServiceTarget {
        client: reqwest::Client::new(), root: String::new(), base: String::new(), node_name: "worker".into(),
        fingerprint: "abcdef".into(), offline: false, cpu_voice: false, voice_choice: false, voice_effects: false,
    };
    let engines = Engines::via_or_here(remote, std::sync::Arc::new(std::sync::Mutex::new(registry)));
    assert_eq!(engines.call_voice_info(), serde_json::json!({"remote": true, "preset": false, "voiceChoice": false, "voiceEffects": false}));
    let local = Target { http: reqwest::Client::new(), base: String::new(), remote: None };
    assert_eq!(engines.voiced(serde_json::json!({}), &local, Some("front-desk")).await, serde_json::json!({"voice": "Serena"}));
    // (with no clip in the folder too: its voice is no clip's)
    assert_eq!(engines.voiced(serde_json::json!({}), &local, None).await["voice"], "Serena");
    // One being tried is spoken in, changed as it is asked for, and a call keeps the voice it began in.
    let changes = std::collections::BTreeMap::from([("speed".to_string(), 10.0)]);
    let tried = engines.in_voice(lightweight::named("Kit", Some(&changes)).unwrap()).for_call();
    assert_eq!(tried.voiced(serde_json::json!({}), &local, Some("front-desk")).await, serde_json::json!({"voice": "Kit", "voice_settings": {"speed": 1.183}}));
    std::fs::remove_dir_all(data).unwrap();
}

/// Where a speech service answers: the client that reaches it and its address, this computer's own or a paired
/// worker's chosen in its place (`remote`).
struct Target {
    http: reqwest::Client,
    base: String,
    remote: Option<crate::network::ServiceTarget>,
}

impl Target {
    /// A worker's.
    fn on(mut remote: crate::network::ServiceTarget, cpu_voice: bool) -> Self {
        remote.cpu_voice = cpu_voice;
        Self { http: remote.client.clone(), base: remote.base.clone(), remote: Some(remote) }
    }
}

impl Engines {
    /// Report the selected call route without starting a service. A paired
    /// worker advertises preset support but may not distinguish CPU and
    /// WebGPU. Never fill those unknown fields with the local selection.
    pub(super) fn call_voice_info(&self) -> serde_json::Value {
        if let Some(remote) = self.remote_now(STT_SERVICE) {
            return serde_json::json!({ "remote": true, "preset": remote.cpu_voice, "voiceChoice": remote.cpu_voice && remote.voice_choice, "voiceEffects": remote.cpu_voice && remote.voice_effects });
        }
        self.registry.as_ref()
            .and_then(|registry| registry.lock().ok())
            .and_then(|registry| registry.call_voice_info())
            .unwrap_or(serde_json::Value::Null)
    }

    pub fn new(registry: RegistryHandle) -> Self {
        Self { registry: Some(registry), http: reqwest::Client::new(), fixed: None, copied: Default::default(), pinned: None, call: None, lightweight: None, speaker: None }
    }

    /// Speech on a paired worker, whatever the network's settings say (tests).
    pub fn via(remote: crate::network::ServiceTarget) -> Self {
        Self { registry: None, http: reqwest::Client::new(), fixed: None, copied: Default::default(), pinned: Some(remote), call: None, lightweight: None, speaker: None }
    }

    /// Speech on a paired worker, this computer's own (`registry`'s) answering where the worker does not (tests).
    #[cfg(test)]
    pub(crate) fn via_or_here(remote: crate::network::ServiceTarget, registry: RegistryHandle) -> Self {
        Self { registry: Some(registry), http: reqwest::Client::new(), fixed: None, copied: Default::default(), pinned: Some(remote), call: None, lightweight: None, speaker: None }
    }

    /// Speech at fixed addresses (tests, or a voice server run by hand).
    pub fn at(stt: &str, tts: &str) -> Self {
        Self { registry: None, http: reqwest::Client::new(), fixed: Some((stt.to_string(), tts.to_string())), copied: Default::default(), pinned: None, call: None, lightweight: None, speaker: None }
    }

    #[cfg(test)]
    pub(crate) fn conversing(self, speaker: super::call::converse::Speaker) -> Self {
        Self { speaker: Some(speaker), ..self }
    }

    /// Whether a model that hears and speaks itself is chosen for calls (it may not be there).
    pub fn may_converse(&self) -> bool {
        self.speaker.is_some() || super::voices::speaker().is_some()
    }

    /// ...and that model, as the engines have it now.
    pub async fn converses(&self) -> Option<super::call::converse::Speaker> {
        if self.speaker.is_some() {
            return self.speaker.clone();
        }
        let name = super::voices::speaker()?;
        match super::call::converse::Speaker::find(&name).await {
            Ok(speaker) => Some(speaker),
            Err(e) => {
                log::warn!("voice: {name} is chosen for calls, and OAIY Voice answers them: {e}");
                None
            }
        }
    }

    /// The same speech for one call: where its speech is first heard (as the call begins) is kept for the rest of it,
    /// and each of its lines goes there. A line went wherever the network said then: one heartbeat missed sent the next
    /// to this computer's own OAIY Voice, which could be starting cold for minutes in the middle of the call, and the
    /// heartbeat after it sent the lines back, in another voice.
    /// The voice it speaks in is kept the same way: one chosen in the middle of the call is the next call's.
    pub fn for_call(&self) -> Self {
        Self { call: Some(Default::default()), lightweight: Some(self.lightweight_voice()), ..self.clone() }
    }

    /// The same speech in `voice` where a lightweight engine speaks, whichever is chosen: one to try.
    pub fn in_voice(&self, voice: Spoken) -> Self {
        Self { lightweight: Some(voice), ..self.clone() }
    }

    /// This computer's services, OAIY Voice among them.
    pub fn registry(&self) -> Option<RegistryHandle> {
        self.registry.clone()
    }

    fn lightweight_voice(&self) -> Spoken {
        self.lightweight.clone().unwrap_or_else(lightweight::chosen)
    }

    /// `body`, a request to speak, with the voice it is to be spoken in at `target`: one of the lightweight engines' own
    /// where one of them answers there (clips are Standard's), else `voice`, a clip's, as `target` knows it.
    async fn voiced(&self, mut body: serde_json::Value, target: &Target, voice: Option<&str>) -> serde_json::Value {
        // This target may be local after a paired computer dropped out.
        // Only the engine that answers there determines whether it can use a clip.
        if self.is_lightweight(target) {
            self.lightweight_voice().ask_for(&mut body);
        } else if let Some(voice) = voice {
            body["voice"] = serde_json::Value::String(self.voice_at(target, voice).await);
        }
        body
    }

    fn is_lightweight(&self, target: &Target) -> bool {
        match &target.remote {
            Some(remote) => remote.cpu_voice,
            None => self.registry.as_ref().and_then(|registry| registry.lock().ok()).is_some_and(|registry| registry.is_lightweight_voice(TTS_SERVICE)),
        }
    }

    /// `text` as the engine at `target` is asked to say it: with its laughs and whispers where that engine performs them
    /// ([`effects`]), else its words. Nothing where that leaves nothing to say.
    fn said_at<'a>(&self, target: &Target, text: &'a str) -> Option<std::borrow::Cow<'a, str>> {
        let performs = self.is_lightweight(target) && target.remote.as_ref().is_none_or(|remote| remote.voice_effects);
        let words = effects::without(text);
        if performs && words != text {
            return Some(speech_input(text));
        }
        effects::has_words(&words).then(|| std::borrow::Cow::Owned(speech_input(&words).into_owned()))
    }

    /// Where a speech service answers now: a paired worker's chosen in place of this computer's (OAIY Network, Services
    /// → Other computers), else this computer's own, started if it is not running; either waited on until it answers.
    /// That computer not answering (asked now: once more, briefly, where the heartbeat found it not answering), this
    /// computer's own OAIY Voice answers where it is set up here, said in the log. A call's is chosen once
    /// ([`Engines::for_call`]): its other lines go where its first did, and that worker no longer answering in the
    /// middle of it, they go to this computer's own only where that runs already (not started then, with the caller
    /// waiting), and stay there; elsewhere the line is not heard, and the worker is asked again at the next.
    async fn target(&self, id: &'static str) -> Result<Target, String> {
        let Some(call) = &self.call else { return self.choose(id).await.map(|(t, _)| t) };
        let mut chosen = call.lock().await;
        let remote = match chosen.clone() {
            None => {
                let (target, choice) = self.choose(id).await?;
                *chosen = Some(choice);
                return Ok(target);
            }
            Some(Chosen::Here) => {
                drop(chosen);
                return Ok(Target { http: self.http.clone(), base: self.base(id).await?, remote: None });
            }
            Some(Chosen::There(remote)) => remote,
        };
        drop(chosen);
        // (the heartbeat's word on it now: one found not answering is asked once, briefly)
        let offline = self.remote_now(id).is_some_and(|now| now.fingerprint == remote.fingerprint && now.offline);
        match self.reach(id, &remote, offline).await {
            Ok(cpu) => Ok(Target::on(remote, cpu)),
            Err((e, true)) => {
                let Some(base) = self.running_here(id).await else { return Err(e) };
                *call.lock().await = Some(Chosen::Here);
                log::warn!("voice: {e}; this computer's own OAIY Voice, running already, answers for the rest of the call");
                Ok(Target { http: self.http.clone(), base, remote: None })
            }
            Err((e, false)) => Err(e),
        }
    }

    /// Where a speech service answers, chosen now ([`Engines::target`]), and what was chosen.
    async fn choose(&self, id: &'static str) -> Result<(Target, Chosen), String> {
        let Some(remote) = self.remote_now(id) else {
            return Ok((Target { http: self.http.clone(), base: self.base(id).await?, remote: None }, Chosen::Here));
        };
        let unanswered = match self.reach(id, &remote, remote.offline).await {
            Ok(cpu) => return Ok((Target::on(remote.clone(), cpu), Chosen::There(remote))),
            Err((e, true)) if self.installed_here(id) => e,
            Err((e, _)) => return Err(e),
        };
        // (said once a minute at most: a call asks for each line)
        {
            static SAID: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
            let mut said = SAID.lock().unwrap_or_else(|p| p.into_inner());
            if said.is_none_or(|at| at.elapsed() > Duration::from_secs(60)) {
                *said = Some(Instant::now());
                log::warn!("voice: {unanswered}; this computer's own OAIY Voice answers meanwhile");
            }
        }
        Ok((Target { http: self.http.clone(), base: self.base(id).await?, remote: None }, Chosen::Here))
    }

    /// The worker whose service `id` is used in place of this computer's, as the network says now (or as pinned).
    fn remote_now(&self, id: &'static str) -> Option<crate::network::ServiceTarget> {
        match &self.pinned {
            Some(r) => Some(r.clone()),
            None if self.fixed.is_none() && self.registry.is_some() => crate::network::service_target(id),
            None => None,
        }
    }

    /// This computer's own service `id`'s address where it runs and answers now, nothing started.
    async fn running_here(&self, id: &'static str) -> Option<String> {
        let port = self.registry.as_ref()?.lock().ok()?.running_service_lease(id)?.port;
        let base = format!("http://127.0.0.1:{port}");
        let r = self.http.get(format!("{base}/v1/models")).timeout(ASKED_AGAIN).send().await.ok()?;
        r.status().is_success().then_some(base)
    }

    /// A worker's speech service, asked until it answers (it starts there when asked): why not, and whether that is
    /// the worker itself not answering (`true`), not its service. `briefly`: the heartbeat found it not answering, and
    /// it is asked once, for a moment ([`ASKED_AGAIN`]).
    /// Both lightweight modes advertise the legacy "cpu" preset capability.
    async fn reach(&self, id: &'static str, remote: &crate::network::ServiceTarget, briefly: bool) -> Result<bool, (String, bool)> {
        let started = Instant::now();
        let mut unreachable = 0;
        let (tries, wait) = if briefly { (1, ASKED_AGAIN) } else { (2, Duration::from_secs(5)) };
        loop {
            match remote.client.get(format!("{}/v1/models", remote.base)).timeout(wait).send().await {
                Ok(r) if r.status().is_success() => return Ok(r.headers().get("x-oaiy-voice-backend").is_some_and(|v| v == "cpu")),
                Ok(r) if !matches!(r.status().as_u16(), 503 | 502) => {
                    return Err((format!("{id} on {}: HTTP {}: {}", remote.node_name, r.status(), r.text().await.unwrap_or_default()), false));
                }
                // (the worker itself not answering, not its service starting: said at once, not waited on for each
                // line of a call; asked a second time for a moment's dropout, where the heartbeat heard it last)
                Err(e) => {
                    unreachable += 1;
                    if unreachable >= tries {
                        return Err((format!("{} does not answer ({id} is used there): {e}", remote.node_name), true));
                    }
                    tokio::time::sleep(Duration::from_millis(700)).await;
                }
                _ if started.elapsed() > START_WAIT => return Err((format!("{id} on {} did not answer within {} s", remote.node_name, START_WAIT.as_secs()), false)),
                _ => tokio::time::sleep(Duration::from_millis(500)).await,
            }
        }
    }

    /// Whether this computer has its own of service `id` set up, to answer in a worker's place.
    fn installed_here(&self, id: &str) -> bool {
        self.registry.as_ref().and_then(|r| r.lock().ok()).is_some_and(|r| r.snapshot().services.iter().any(|s| s.id == id && s.installed))
    }

    /// The voice as `target` knows it: this computer's own name, or on a worker the copy of its clip kept there (copied
    /// the first time it is used there, and again when its clip changes). A voice that cannot be copied is asked for
    /// by its own name (the worker may have it).
    async fn voice_at(&self, target: &Target, voice: &str) -> String {
        let Some(remote) = &target.remote else { return voice.to_string() };
        let Some(clip) = super::voices::list().into_iter().find(|c| c.name == voice) else { return voice.to_string() };
        let Some(dir) = super::voices::dir() else { return voice.to_string() };
        let path = dir.join(&clip.file);
        // (copied again when its clip or its words change, or to another computer at that address)
        let changed = |p: &std::path::Path| std::fs::metadata(p).and_then(|m| m.modified()).ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_millis());
        let key = format!("{}|{}|{}|{}|{}|{}", remote.fingerprint, clip.name, clip.file, clip.bytes, changed(&path), changed(&path.with_extension("txt")));
        if let Some(name) = self.copied.lock().ok().and_then(|c| c.get(&key).cloned()) {
            return name;
        }
        let words = std::fs::read_to_string(path.with_extension("txt")).ok();
        let Ok(bytes) = tokio::fs::read(&path).await else { return voice.to_string() };
        let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("wav").to_string();
        let body = serde_json::json!({ "clip": base64::engine::general_purpose::STANDARD.encode(bytes), "extension": extension, "words": words });
        let name = percent_encoding::utf8_percent_encode(&clip.name, percent_encoding::NON_ALPHANUMERIC);
        let answer = remote.client.put(format!("{}/worker/v1/voices/{name}", remote.root)).json(&body).timeout(Duration::from_secs(60)).send().await;
        match answer {
            Ok(r) if r.status().is_success() => {
                let name = r.json::<serde_json::Value>().await.ok().and_then(|v| v["voice"].as_str().map(str::to_owned)).unwrap_or_else(|| voice.to_string());
                if let Ok(mut c) = self.copied.lock() {
                    c.insert(key, name.clone());
                }
                name
            }
            Ok(r) => {
                log::warn!("voice: {voice} could not be copied to {}: HTTP {}", remote.node_name, r.status());
                voice.to_string()
            }
            Err(e) => {
                log::warn!("voice: {voice} could not be copied to {}: {e}", remote.node_name);
                voice.to_string()
            }
        }
    }

    /// A worker that did not know a voice copied there (it was removed, or the worker set up again): copied again
    /// the next time it is spoken in.
    fn forget_copies(&self, target: &Target, status: reqwest::StatusCode) {
        if target.remote.is_some() && matches!(status.as_u16(), 400 | 404) {
            if let Ok(mut c) = self.copied.lock() {
                c.clear();
            }
        }
    }

    /// A speech service's address on this computer, started if it is not running and waited on until it answers.
    async fn base(&self, id: &'static str) -> Result<String, String> {
        if let Some((stt, tts)) = &self.fixed {
            return Ok(if id == STT_SERVICE { stt.clone() } else { tts.clone() });
        }
        let registry = self.registry.clone().ok_or("no services")?;
        let (port, lightweight) = tokio::task::spawn_blocking(move || -> Result<_, String> {
            let mut r = registry.lock().map_err(|_| "the services are unavailable".to_string())?;
            r.start(id).map_err(|e| format!("{id} did not start: {e}"))?;
            let port = r.service_port(id).ok_or_else(|| format!("{id} has no port"))?;
            Ok((port, r.is_lightweight_voice(id)))
        })
        .await
        .map_err(|e| e.to_string())??;
        let base = format!("http://127.0.0.1:{port}");
        let started = Instant::now();
        loop {
            // A bad lightweight model or missing Node runtime exits immediately.
            // Do not hold the caller for the Standard server's warm-up period.
            if lightweight && (started.elapsed() > Duration::from_secs(30)
                || !self.registry.as_ref().and_then(|r| r.lock().ok()).is_some_and(|r| r.running_service_lease(id).is_some())) {
                return Err("Lightweight speech did not start. Check Services → OAIY Voice → Logs and reinstall the speech models if needed.".into());
            }
            match self.http.get(format!("{base}/v1/models")).timeout(Duration::from_secs(3)).send().await {
                Ok(r) if r.status().is_success() => return Ok(base),
                _ if started.elapsed() > START_WAIT => return Err(format!("{id} did not answer within {} s", START_WAIT.as_secs())),
                _ => tokio::time::sleep(Duration::from_millis(500)).await,
            }
        }
    }

    /// Start both (a call is coming: the first words should not wait for a model to load).
    pub async fn warm(&self) -> Result<(), String> {
        if STT_SERVICE == TTS_SERVICE && self.fixed.is_none() {
            return self.target(STT_SERVICE).await.map(|_| ());
        }
        let (a, b) = tokio::join!(self.target(STT_SERVICE), self.target(TTS_SERVICE));
        a.and(b).map(|_| ())
    }

    /// What was said in an utterance (24 kHz phone audio).
    pub async fn transcribe(&self, utterance: &[i16]) -> Result<String, String> {
        let pcm = Resampler::new(WIRE_RATE, STT_RATE).process(utterance);
        self.transcribe_wav(audio::wav(&pcm, STT_RATE)).await
    }

    /// What was said in a recording: a 16 kHz mono 16-bit WAV.
    pub async fn transcribe_wav(&self, wav: Vec<u8>) -> Result<String, String> {
        let t = self.target(STT_SERVICE).await?;
        let body = serde_json::json!({
            "audio": base64::engine::general_purpose::STANDARD.encode(wav),
            "response_format": "json",
        });
        let resp = t.http.post(format!("{}/v1/audio/transcriptions", t.base)).json(&body).timeout(Duration::from_secs(60)).send().await.map_err(|e| format!("speech-to-text: {e}"))?;
        let status = resp.status();
        // (the status first: a failure's answer is often not JSON, and reading it as JSON hid the HTTP error behind a
        // parse error)
        if !status.is_success() {
            let said = resp.text().await.unwrap_or_default();
            return Err(format!("speech-to-text: HTTP {status}: {}", said.chars().take(400).collect::<String>()));
        }
        let value: serde_json::Value = resp.json().await.map_err(|e| format!("speech-to-text answer: {e}"))?;
        Ok(value.get("text").and_then(|t| t.as_str()).unwrap_or("").trim().to_string())
    }

    /// Have `text` made whole and kept by the speech server, to be said from memory when it is asked for: a caller's
    /// greeting, while the line settles. The server makes it again with another seed where it does not sound like its
    /// voice (one line in twenty or so does not, and a greeting so made was the same at every call).
    /// Answers with what the server said of it (`prepared`, and where it was made, its `likeness` and `seed`).
    pub async fn prepare(&self, text: &str, voice: Option<&str>) -> Result<serde_json::Value, String> {
        let t = self.target(TTS_SERVICE).await?;
        let Some(input) = self.said_at(&t, text) else { return Ok(serde_json::Value::Null) };
        let body = self.voiced(serde_json::json!({ "input": input, "response_format": "pcm", "prepare": true }), &t, voice).await;
        let resp = t.http.post(format!("{}/v1/audio/speech", t.base)).json(&body).timeout(Duration::from_secs(60)).send().await.map_err(|e| format!("text-to-speech: {e}"))?;
        if !resp.status().is_success() {
            self.forget_copies(&t, resp.status());
            return Err(format!("text-to-speech: HTTP {}", resp.status()));
        }
        Ok(resp.json().await.unwrap_or(serde_json::Value::Null))
    }

    /// Speak `text`: its audio at the wire rate, chunk by chunk as it is made,
    /// until done or `out` is closed (the item was cancelled).
    pub async fn speak(&self, text: &str, voice: Option<&str>, out: &mpsc::Sender<Vec<i16>>) -> Result<(), String> {
        let t = self.target(TTS_SERVICE).await?;
        let Some(input) = self.said_at(&t, text) else { return Ok(()) };
        let body = self.voiced(serde_json::json!({ "input": input, "response_format": "pcm" }), &t, voice).await;
        let resp = t.http.post(format!("{}/v1/audio/speech", t.base)).json(&body).timeout(Duration::from_secs(120)).send().await.map_err(|e| format!("text-to-speech: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            self.forget_copies(&t, status);
            return Err(format!("text-to-speech: HTTP {status}: {}", resp.text().await.unwrap_or_default()));
        }
        let rate = resp.headers().get("x-sample-rate").and_then(|v| v.to_str().ok()).and_then(|v| v.parse::<u32>().ok()).unwrap_or(WIRE_RATE);
        let mut resample = Resampler::new(rate, WIRE_RATE);
        let mut stream = resp.bytes_stream();
        let mut odd: Option<u8> = None;
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| format!("text-to-speech stream: {e}"))?;
            let mut bytes = Vec::with_capacity(chunk.len() + 1);
            if let Some(b) = odd.take() {
                bytes.push(b);
            }
            bytes.extend_from_slice(&chunk);
            if bytes.len() % 2 == 1 {
                odd = bytes.pop();
            }
            let samples = resample.process(&audio::samples(&bytes));
            if !samples.is_empty() && out.send(samples).await.is_err() {
                // Cancelled: stop reading, which ends the request.
                return Ok(());
            }
        }
        Ok(())
    }
}
