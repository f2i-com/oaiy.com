//! A call held by a model that hears and speaks itself (MiniCPM-o 5.5: the engines' live conversations,
//! `/v1/omni/sessions`), where it is chosen for calls: the caller's voice goes to it a second at a time, and its own voice
//! comes back. OAIY Voice's speech-to-text, the Agent's model and text-to-speech have no part in what is said.
//!
//! What stays as it is on any call is all the rest: the opening, the owner's ring, the tools, the goodbye and the hang-up
//! are the call's ([`super::run_on`]), and a line of theirs is given to the model to say in its own voice. The Agent's page
//! gives it its instructions and tools, and runs the tools it calls. What the caller says is written out beside it, for
//! the page and for the phone (which looks for the caller's yes to a booking), and decides nothing about who speaks: the
//! model hears when it is spoken over.
//!
//! A model that is not there, or fails in the middle of a call, leaves the call to OAIY Voice.

use std::future::Future;

use base64::Engine as _;

use super::*;
use crate::voice::audio::Resampler;
use crate::voice::engines::STT_RATE;

/// A second as the model hears it, which is what it is given at a time.
const SECOND: usize = STT_RATE as usize;
/// A line that carries nothing is silence: a second is given after this long without one.
const SILENT_FOR: Duration = Duration::from_millis(1_250);
/// How much longer than its own length a turn's first sound has to last. The model speaks a second at a time, and the
/// next is there a second after the one before, or this much later: a first sound of less than a second is kept back for
/// what it lacks of that, or a gap would follow it.
const CUSHION: Duration = Duration::from_millis(140);
/// How long the greeting waits for the app to say what the model is to be (an app that does not know of it never does).
pub(super) const ASKED_WITHIN: Duration = Duration::from_millis(1_500);
/// How long it then waits for the model to read its instructions. After that the call is OAIY Voice's.
pub(super) const OPENS_WITHIN: Duration = Duration::from_secs(5);
/// The seconds given and not dealt with, past which the model is too slow to hold a call.
const MOST_BEHIND: u64 = 6;
/// How long a tool call waits for the words the caller said before it to be written out.
const WORDS_WAIT: Duration = Duration::from_secs(4);
/// How long the model may take to write them (its engine gives up a little sooner); speech-to-text has them after that.
const WRITES_WITHIN: Duration = Duration::from_millis(3_500);
/// How long what it said last may be the goodbye it then asks for.
const PARTED_WITHIN: Duration = Duration::from_secs(5);

/// Whether `said` ends with `goodbye`, or as good as. (The model often says its goodbye in the turn it calls `end_call`
/// in; the caller is not told it twice.)
pub(super) fn parted(said: &str, goodbye: &str) -> bool {
    let words = |s: &str| s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_owned).collect::<Vec<_>>();
    let (said, goodbye) = (words(said), words(goodbye));
    let end = &said[said.len().saturating_sub(goodbye.len() + 4)..];
    !goodbye.is_empty() && 4 * goodbye.iter().filter(|w| end.contains(w)).count() >= 3 * goodbye.len()
}

/// A model that can hold a call, and where.
#[derive(Clone, Debug)]
pub struct Speaker {
    pub model: String,
    /// The engines' live conversations.
    sessions: String,
    /// Loaded now: one that is not would take a caller's minute to load.
    pub loaded: bool,
    /// The voice it speaks in ([`speaker_voices`](crate::voice::speaker_voices)); none is its own.
    voice: Option<Value>,
    http: reqwest::Client,
}

/// Has the model that holds a call write down what was said in it.
#[derive(Clone)]
pub(super) struct Writer {
    model: String,
    http: reqwest::Client,
    at: String,
}

impl Writer {
    /// The words of an utterance, as the phone sent it: none, where nobody spoke in it.
    async fn write(&self, utterance: &[i16]) -> Result<String, String> {
        let pcm = Resampler::new(WIRE_RATE, STT_RATE).process(utterance);
        let body = json!({"audio": base64::engine::general_purpose::STANDARD.encode(audio::bytes(&pcm))});
        let answer = self.http.post(&self.at).timeout(WRITES_WITHIN).json(&body).send().await.and_then(reqwest::Response::error_for_status);
        let said = answer.map_err(|e| e.without_url().to_string())?.json::<Value>().await.map_err(|e| e.without_url().to_string())?;
        said["text"].as_str().map(|t| t.trim().to_string()).ok_or_else(|| "it wrote nothing that can be read".into())
    }
}

/// Who writes down what the caller says: the model that holds the call, where one hears them itself. Aokie holds a booking
/// against the record, and a lesser hearing of it refused what the caller had plainly said and the model had understood.
/// Speech-to-text does where no model holds the call, or the one that does has no time for it.
#[derive(Clone)]
pub(super) struct Scribe {
    engines: Engines,
    call: String,
    model: Arc<Mutex<Option<Writer>>>,
}

impl Scribe {
    pub(super) fn new(engines: Engines, call: &str) -> Self {
        Self { engines, call: call.into(), model: Arc::default() }
    }

    /// The call is held by a model that writes, from now on, or by none.
    pub(super) fn model_is(&self, writer: Option<Writer>) {
        *self.model.lock().unwrap() = writer;
    }

    /// Whether a model that hears the caller itself holds the call: their words are for the record then, and decide nothing.
    pub(super) fn model_hears(&self) -> bool {
        self.model.lock().unwrap().is_some()
    }

    /// Which one that is.
    pub(super) fn model(&self) -> Option<String> {
        self.model.lock().unwrap().as_ref().map(|w| w.model.clone())
    }

    pub(super) async fn write(&self, utterance: &[i16]) -> Result<String, String> {
        let writer = self.model.lock().unwrap().clone();
        if let Some(writer) = writer {
            match writer.write(utterance).await {
                Ok(words) => return Ok(words),
                Err(e) => log::warn!("voice: {}: the model that holds the call did not write down what was said ({e}): speech-to-text does", self.call),
            }
        }
        self.engines.transcribe(utterance).await
    }
}

/// What the Agent's page has the model be on this call.
#[derive(Clone, Debug, Default, serde::Deserialize)]
pub struct Brief {
    pub instructions: String,
    #[serde(default)]
    pub tools: Value,
    #[serde(default)]
    pub temperature: Option<f64>,
}

impl Speaker {
    /// `model` at the live conversations of `sessions`.
    pub fn at(model: &str, sessions: &str, loaded: bool) -> Result<Self, String> {
        let http = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(5))
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self { model: model.into(), sessions: sessions.trim_end_matches('/').into(), loaded, voice: None, http })
    }

    /// The model called `name` in this computer's engines, asked now. Nothing is started.
    pub async fn find(name: &str) -> Result<Self, String> {
        let (gateway, discovery) = crate::ai::routes::engines_now().await?;
        Self::among(&gateway, &discovery, name)
    }

    /// The model called `name` in what the engines at `gateway` say they have.
    fn among(gateway: &str, discovery: &Value, name: &str) -> Result<Self, String> {
        let path = crate::ai::engine_services::endpoint_path(discovery, "omni").ok_or("the engines have no route for live conversations")?;
        let model = able(discovery).into_iter().find(|m| m.name == name).ok_or_else(|| format!("{name} is not a model here that hears and speaks itself"))?;
        Ok(Self::at(name, &format!("{gateway}{path}"), model.loaded)?.speaking(crate::voice::speaker_voices::chosen().asked()))
    }

    /// Where its live conversations are.
    #[cfg(test)]
    pub(super) fn at_url(&self) -> &str {
        &self.sessions
    }

    /// The same model, speaking in `voice` (as a conversation is asked for it).
    pub fn speaking(self, voice: Option<Value>) -> Self {
        Self { voice, ..self }
    }

    /// Have it loaded, and with the voice it is to speak in, so that the next call finds it so: a conversation begun, and
    /// let go of.
    pub fn load(self) {
        tokio::spawn(self.loading());
    }

    /// [`Speaker::load`], and whether it came to be loaded (or another was asked for meanwhile, which is loaded instead).
    fn loading(self) -> impl Future<Output = bool> + Send + 'static {
        static ASKED: AtomicU64 = AtomicU64::new(0);
        let mine = ASKED.fetch_add(1, Ordering::SeqCst) + 1;
        *LOADING.lock().unwrap() = Some(Loading { model: self.model.clone(), failed: None });
        async move {
            // (of several voices tried one after another, it is made ready for the last)
            let Some(loaded) = self.make_ready(|| ASKED.load(Ordering::SeqCst) == mine).await else { return true };
            let is = loaded.is_ok();
            match &loaded {
                Ok(()) => log::info!("voice: {} is loaded for calls", self.model),
                Err(e) => log::warn!("voice: {} is chosen for calls, and did not load: {e}", self.model),
            }
            // (another chosen meanwhile has this place)
            let mut loading = LOADING.lock().unwrap();
            if loading.as_ref().is_some_and(|l| l.model == self.model) {
                *loading = loaded.err().map(|e| Loading { model: self.model.clone(), failed: Some(e) });
            }
            is
        }
    }

    /// A conversation begun and ended, if it is still `wanted` once those before it are.
    pub(super) async fn make_ready(&self, wanted: impl Fn() -> bool) -> Option<Result<(), String>> {
        let _alone = READYING.lock().await;
        if !wanted() {
            return None;
        }
        Some(match self.begin(&Brief::default()).await {
            // (the model holds one conversation at a time: a call that waits for this one is not told that it is busy)
            Ok(begun) => Ok(begun.over().await),
            Err(e) => Err(e),
        })
    }

    /// A conversation begun: its instructions read, and it listens. One it is being made ready by is waited for: the call
    /// is the model's a moment later, and not refused.
    pub(super) async fn open(&self, brief: &Brief) -> Result<Conversation, String> {
        let _alone = READYING.lock().await;
        self.begin(brief).await
    }

    async fn begin(&self, brief: &Brief) -> Result<Conversation, String> {
        let mut body = json!({"model": self.model, "instructions": brief.instructions, "tools": if brief.tools.is_array() { brief.tools.clone() } else { json!([]) }});
        if let Some(t) = brief.temperature {
            body["temperature"] = json!(t);
        }
        if let Some(voice) = &self.voice {
            body["voice"] = voice.clone();
        }
        let answer = self.http.post(&self.sessions).json(&body).send().await.map_err(|e| format!("the engines did not answer: {e}"))?;
        if !answer.status().is_success() {
            let status = answer.status();
            let said = answer.json::<Value>().await.ok().and_then(|v| v.pointer("/error/message").and_then(Value::as_str).map(str::to_string));
            return Err(said.unwrap_or_else(|| format!("the engines answered {status}")));
        }
        let mut stream = Told { body: Box::pin(answer.bytes_stream()), rest: Vec::new() };
        let first = stream.next().await.ok_or("the conversation ended before it began")?;
        let id = first.get("id").and_then(Value::as_str).filter(|_| first["type"] == "session");
        let id = id.ok_or_else(|| first.get("message").and_then(Value::as_str).unwrap_or("the engines began no conversation").to_string())?;
        let at = format!("{}/{id}", self.sessions);
        let seconds = format!("{at}/units");

        let (tell, told) = mpsc::channel::<Value>(256);
        let (units, mut to_give) = mpsc::unbounded_channel::<Value>();
        let reading = tokio::spawn({
            let tell = tell.clone();
            async move {
                while let Some(event) = stream.next().await {
                    if tell.send(event).await.is_err() {
                        return;
                    }
                }
                let _ = tell.send(json!({"type": "error", "message": "the conversation ended"})).await;
            }
        });
        // (one after another: they are the call in order)
        let http = self.http.clone();
        let giving = tokio::spawn(async move {
            while let Some(unit) = to_give.recv().await {
                let given = http.post(&seconds).timeout(Duration::from_secs(10)).json(&unit).send().await.and_then(reqwest::Response::error_for_status);
                if let Err(e) = given {
                    let _ = tell.send(json!({"type": "error", "message": format!("a second of the call was not taken: {}", e.without_url())})).await;
                    return;
                }
            }
        });
        Ok(Conversation { model: self.model.clone(), told, units, tasks: [reading.abort_handle(), giving.abort_handle()], writer: Writer { model: self.model.clone(), http: self.http.clone(), at: format!("{at}/transcriptions") }, ends: self.http.delete(at).timeout(Duration::from_secs(5)) })
    }
}

/// Held while a conversation is begun, and while one that only makes the model ready lasts.
static READYING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// The model being loaded for calls, or why the last one was not.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Loading {
    pub model: String,
    pub failed: Option<String>,
}

static LOADING: Mutex<Option<Loading>> = Mutex::new(None);

pub fn loading() -> Option<Loading> {
    LOADING.lock().unwrap().clone()
}

/// How often the engines are looked at for the model that is to be loaded as OAIY starts, for how long, and how often it is
/// tried (it can be refused while the engines answer somebody, and a model that does not fit is not tried for ever).
const START_LOOKS: Duration = Duration::from_secs(3);
const START_WITHIN: Duration = Duration::from_secs(15 * 60);
const START_TRIES: usize = 3;

/// Load the model chosen for calls as OAIY starts, so that a restart does not change who answers the phone. Not while a call
/// is on: a call that has to do without it loads it afterwards.
pub fn load_at_start(hub: super::VoiceHub) {
    let free = move || crate::modules::is_enabled(crate::modules::PHONE) && hub.live_calls().is_empty() && loading().is_none_or(|l| l.failed.is_some());
    tokio::spawn(loaded_from_start(crate::voice::voices::speaker, free, crate::ai::routes::engines_and_state_now, START_LOOKS));
}

/// Loads the `chosen` model once the `engines` answer and what they start by themselves has loaded (the chat model chosen in
/// Engines, whose place it takes: asked before that, they refuse it). Whether it is loaded.
pub(super) async fn loaded_from_start<E>(chosen: impl Fn() -> Option<String>, free: impl Fn() -> bool, engines: impl Fn() -> E, every: Duration) -> bool
where
    E: Future<Output = Result<(String, Value, Value), String>>,
{
    let (began, mut tries) = (Instant::now(), 0);
    while tries < START_TRIES && began.elapsed() < START_WITHIN {
        // (longer after each try that failed)
        tokio::time::sleep(every * (1 + 5 * tries as u32)).await;
        let Some(name) = chosen() else { return false };
        if !free() {
            continue;
        }
        let Ok((gateway, discovery, state)) = engines().await else { continue };
        if state.pointer("/llm/state").and_then(Value::as_str) == Some("starting") {
            continue;
        }
        let Ok(speaker) = Speaker::among(&gateway, &discovery, &name) else { continue };
        if speaker.loaded {
            return true;
        }
        // (asked again: a call may have begun, or another been chosen, while the engines answered)
        if free() && chosen().as_deref() == Some(name.as_str()) {
            tries += 1;
            if speaker.loading().await {
                return true;
            }
        }
    }
    false
}

/// A language model of the engines that can hold a call.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Able {
    pub name: String,
    pub loaded: bool,
}

/// The models `discovery` (the engines') has that hear and speak themselves, their files here.
pub fn able(discovery: &Value) -> Vec<Able> {
    let says = |m: &Value, key: &str| m.get(key).and_then(Value::as_bool);
    let models = discovery.pointer("/models/llm").and_then(Value::as_array);
    let mut able = Vec::new();
    for m in models.into_iter().flatten().filter(|m| says(m, "speech") == Some(true) && says(m, "files_present") != Some(false)) {
        if let Some(name) = m.get("id").and_then(Value::as_str).filter(|n| !n.is_empty()) {
            able.push(Able { name: name.into(), loaded: says(m, "loaded") == Some(true) });
        }
    }
    able
}

/// The server-sent events of a conversation, as they come.
struct Told {
    body: std::pin::Pin<Box<dyn Stream<Item = reqwest::Result<axum::body::Bytes>> + Send>>,
    rest: Vec<u8>,
}

impl Told {
    async fn next(&mut self) -> Option<Value> {
        loop {
            while let Some(end) = self.rest.windows(2).position(|w| w == b"\n\n") {
                let event: Vec<u8> = self.rest.drain(..end + 2).collect();
                // (what is no event is a sign of life)
                if let Some(v) = event.strip_prefix(b"data: ").and_then(|d| serde_json::from_slice(d).ok()) {
                    return Some(v);
                }
            }
            self.rest.extend_from_slice(&self.body.next().await?.ok()?);
        }
    }
}

/// A conversation that has begun. Dropped, it is over.
pub(super) struct Conversation {
    pub model: String,
    told: mpsc::Receiver<Value>,
    units: mpsc::UnboundedSender<Value>,
    tasks: [tokio::task::AbortHandle; 2],
    writer: Writer,
    /// Said as it is over.
    ends: reqwest::RequestBuilder,
}

impl Drop for Conversation {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort();
        }
        // (its stream closed ends it too, once that is noticed: the model is for the next caller now)
        if let (Ok(here), Some(ends)) = (tokio::runtime::Handle::try_current(), self.ends.try_clone()) {
            here.spawn(async move { drop(ends.send().await) });
        }
    }
}

impl Conversation {
    pub(super) fn writer(&self) -> Writer {
        self.writer.clone()
    }

    /// Ends it, and waits until it has.
    async fn over(self) {
        if let Some(ends) = self.ends.try_clone() {
            let _ = ends.send().await;
        }
    }
}

/// What the call gives the model that holds it.
pub(super) enum To {
    /// The caller's sound, as the phone sent it.
    Heard(Vec<i16>),
    /// A line of the call's own: the greeting, a word while the owner is rung, the goodbye.
    Line(SpeakJob),
    /// What is being said, and what waits to be, is of an earlier epoch now.
    Cut,
    /// What its tool calls gave, by their ids.
    Results(Vec<(String, String)>),
    /// Something it is to know.
    Note(String),
    /// Whether it may speak of its own accord: not once an owner's device has the call.
    MaySpeak(bool),
}

/// What the call hears of it.
pub(super) enum From {
    /// It began a turn of its own, which the caller hears.
    Speaks,
    /// It said that the call is being put through (its words so far), which is the call's to say.
    Promised(String),
    /// It holds the call no longer; the lines it had not said, and what it was given since it left (and may be yet, until
    /// the call hears of this).
    Left { why: String, unsaid: Vec<SpeakJob>, rest: mpsc::UnboundedReceiver<To> },
}

struct Holding {
    stage: Stage,
    model: String,
    from: mpsc::UnboundedSender<From>,
    units: mpsc::UnboundedSender<Value>,
    /// A line that promises the owner is not the model's to say.
    promises_watched: bool,
    epoch: u64,
    may_speak: bool,
    ear: Resampler,
    heard: Vec<i16>,
    /// What goes with the next second.
    results: Vec<Value>,
    notes: Vec<String>,
    hush: bool,
    /// The call's lines: not given yet (and since when), given, and the one being said.
    waiting: VecDeque<(SpeakJob, Instant)>,
    given: VecDeque<SpeakJob>,
    line: Option<SpeakJob>,
    /// A turn is being said, and its words so far, when the caller hears it from, and whether any of its sound was there.
    turn: bool,
    said: String,
    /// The words of its last turn of its own, and when that was over.
    said_last: Option<(String, Instant)>,
    heard_from: Option<Instant>,
    sounded: bool,
    open: Option<OpenItem>,
    /// A turn's first sound, and when it goes.
    held: Vec<i16>,
    starts: Option<Instant>,
    /// Seconds given and dealt with; and the one that carries a cut, before which nothing it says is heard any more.
    sent: u64,
    done: u64,
    deaf_until: Option<u64>,
    last: Instant,
}

/// Hold the call with `talk` until the call is over (`to` closed) or the model leaves it.
pub(super) async fn hold(stage: Stage, mut talk: Conversation, mut to: mpsc::UnboundedReceiver<To>, from: mpsc::UnboundedSender<From>, promises_watched: bool) {
    let mut h = Holding {
        epoch: stage.epoch.load(Ordering::SeqCst),
        stage,
        model: talk.model.clone(),
        from,
        units: talk.units.clone(),
        promises_watched,
        may_speak: true,
        ear: Resampler::new(WIRE_RATE, STT_RATE),
        heard: Vec::new(),
        results: Vec::new(),
        notes: Vec::new(),
        hush: false,
        waiting: VecDeque::new(),
        given: VecDeque::new(),
        line: None,
        turn: false,
        said: String::new(),
        said_last: None,
        heard_from: None,
        sounded: false,
        open: None,
        held: Vec::new(),
        starts: None,
        sent: 0,
        done: 0,
        deaf_until: None,
        last: Instant::now(),
    };
    let why = loop {
        h.cut_if_stale().await;
        h.part().await;
        let wake = h.next_look();
        let left = tokio::select! {
            t = to.recv() => match t {
                Some(t) => {
                    h.given_by_the_call(t);
                    None
                }
                None => break None,
            },
            event = talk.told.recv() => match event {
                Some(event) => h.event(event).await.err(),
                None => Some("the conversation ended".into()),
            },
            _ = tokio::time::sleep_until(wake.into()) => {
                h.due().await;
                None
            }
        };
        if let Some(why) = left {
            break Some(why);
        }
        if h.sent - h.done > MOST_BEHIND {
            break Some(format!("it is {} seconds behind the call: this computer is too slow for it, or busy with something else", h.sent - h.done));
        }
    };
    drop(talk);
    h.leave(why, to).await;
}

/// What the model is to say of a line: its words, without the tags of a lightweight voice, which it would read out.
fn words(job: &SpeakJob) -> String {
    crate::voice::effects::without(&job.text).trim().to_string()
}

impl Holding {
    fn given_by_the_call(&mut self, t: To) {
        match t {
            To::Heard(samples) => {
                let samples = self.ear.process(&samples);
                self.heard.extend(samples);
                while self.heard.len() >= SECOND {
                    let second = self.heard.drain(..SECOND).collect::<Vec<_>>();
                    self.give(second);
                }
            }
            To::Line(mut job) => {
                // (a goodbye with no words in it ends the call all the same)
                if job.then_hangup.is_some() && words(&job).is_empty() {
                    job.text = DEFAULT_GOODBYE.into();
                }
                if job.epoch == self.stage.epoch.load(Ordering::SeqCst) && !words(&job).is_empty() {
                    let first = job.greeting && self.sent == 0;
                    self.waiting.push_back((job, Instant::now()));
                    // (the caller waits for it: a second of silence is given for it at once, theirs as it has passed)
                    if first {
                        self.give(vec![0; SECOND]);
                    }
                }
            }
            To::Cut => {}
            To::Results(results) => self.results.extend(results.into_iter().map(|(id, content)| json!({"id": id, "content": content}))),
            To::Note(note) => self.notes.push(note),
            To::MaySpeak(may) => self.may_speak = may,
        }
    }

    /// A second given to the model, with what waited for one.
    fn give(&mut self, pcm: Vec<i16>) {
        self.last = Instant::now();
        let mut say = Vec::new();
        while let Some((job, since)) = self.waiting.front() {
            // Not over the caller, as any line of the call's; the greeting has had its own wait.
            if !job.greeting && self.stage.caller.busy() && since.elapsed() < HOLD_MAX {
                break;
            }
            // (the turn it is saying may have the goodbye in it, and the line would come after the turn all the same)
            if job.then_hangup.is_some() && self.turn && self.line.is_none() {
                break;
            }
            say.push(words(job));
            self.given.extend(self.waiting.pop_front().map(|(job, _)| job));
        }
        self.sent += 1;
        let unit = json!({
            "audio": base64::engine::general_purpose::STANDARD.encode(audio::bytes(&pcm)),
            "results": std::mem::take(&mut self.results),
            "notes": std::mem::take(&mut self.notes),
            "say": say,
            "hush": std::mem::take(&mut self.hush),
        });
        // (gone, its end is among what is told)
        let _ = self.units.send(unit);
    }

    /// What the call has cut since is said no more: its item ends, and the model stops with the next second.
    async fn cut_if_stale(&mut self) {
        let now = self.stage.epoch.load(Ordering::SeqCst);
        if now == self.epoch {
            return;
        }
        self.epoch = now;
        self.waiting.retain(|(job, _)| job.epoch == now);
        self.stop_the_model();
        if let Some(item) = self.open.take() {
            self.stage.close(item, true).await;
        }
    }

    /// The call's end: after what it said last, where that was the goodbye it asked for, or else after the goodbye, which
    /// it is given to say at once, in a second of silence (nobody waits on the line for the second they are in to pass).
    async fn part(&mut self) {
        if self.turn || self.line.is_some() || !self.given.is_empty() {
            return;
        }
        let Some(goodbye) = self.waiting.front().filter(|(job, _)| job.then_hangup.is_some()).map(|(job, _)| words(job)) else { return };
        if !self.said_last.as_ref().is_some_and(|(said, at)| at.elapsed() < PARTED_WITHIN && parted(said, &goodbye)) {
            if !self.stage.caller.busy() {
                self.give(vec![0; SECOND]);
            }
            return;
        }
        let Some((job, _)) = self.waiting.pop_front() else { return };
        if self.open.is_none() {
            self.start().await;
        }
        if let (Some(item), Some(tool_call_id)) = (self.open.take(), &job.then_hangup) {
            {
                let mut ledger = self.stage.ledger.lock().unwrap();
                ledger.began(job.job, &item.id);
                ledger.went(job.job, item.samples * 1000 / WIRE_RATE as u64);
            }
            self.stage.hang_up(item, tool_call_id).await;
        }
    }

    /// Nothing more of what it is saying is heard, and it stops with the next second.
    fn stop_the_model(&mut self) {
        self.given.clear();
        self.let_line_go();
        self.turn_done();
        self.hush = true;
        self.deaf_until = Some(self.sent + 1);
    }

    /// The line being said, which it does not come to the end of. Was it the greeting, the caller may cut in from now on.
    fn let_line_go(&mut self) -> Option<SpeakJob> {
        let line = self.line.take();
        if line.as_ref().is_some_and(|l| l.greeting) {
            self.stage.speaking.lock().unwrap().quiet_until = None;
        }
        line
    }

    fn turn_done(&mut self) {
        self.turn = false;
        self.said.clear();
        self.held.clear();
        (self.starts, self.heard_from, self.sounded) = (None, None, false);
    }

    fn next_look(&self) -> Instant {
        // (an item stays open for as long as it plays: a cut can still take back what the phone has of it)
        let played = self.open.as_ref().filter(|_| !self.turn).map(OpenItem::played_by);
        [self.starts, played, Some(self.last + SILENT_FOR)].into_iter().flatten().min().unwrap_or_else(Instant::now)
    }

    async fn due(&mut self) {
        let now = Instant::now();
        if self.starts.is_some_and(|t| t <= now) {
            self.start().await;
        }
        if !self.turn && self.open.as_ref().is_some_and(|i| i.played_by() <= now) {
            if let Some(item) = self.open.take() {
                self.stage.close(item, false).await;
            }
        }
        if self.last + SILENT_FOR <= now {
            let mut second = std::mem::take(&mut self.heard);
            second.resize(SECOND, 0);
            self.give(second);
        }
    }

    /// An item open for what is said next, with the sound that waited for it.
    async fn start(&mut self) {
        self.starts = None;
        if self.open.is_none() {
            // Aokie plays one item at a time: whatever OAIY Voice was saying as the model came is played out first.
            while self.stage.current_item.lock().unwrap().is_some() {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            let until = self.stage.speaking.lock().unwrap().audible_until;
            if let Some(t) = until {
                tokio::time::sleep_until(t.into()).await;
            }
            self.open = Some(self.stage.open(self.epoch).await);
        }
        let held = std::mem::take(&mut self.held);
        self.play(&held).await;
    }

    async fn play(&mut self, samples: &[i16]) {
        let Some(item) = self.open.as_mut() else { return };
        for chunk in samples.chunks(WIRE_RATE as usize) {
            let _ = self.stage.out_tx.send(Message::Binary(audio::bytes(chunk))).await;
            let first = item.first_pcm.is_none();
            let from = item.sent(chunk.len(), Instant::now());
            self.heard_from.get_or_insert(from);
            if first {
                self.stage.ledger.lock().unwrap().item_began = Some((item.id.clone(), from));
            }
        }
    }

    /// Whether what it says now is dropped: a turn that a cut has ended, until the model has stopped.
    fn deaf_to(&mut self, kind: &str, event: &Value) -> bool {
        let (Some(until), now) = (self.deaf_until, self.done + 1) else { return false };
        if now > until {
            self.deaf_until = None;
            return false;
        }
        // (in the second that carries the cut it stops, or was silent; a line given with the cut is said)
        let stopped = now == until && (matches!(kind, "line" | "listening") || event["hushed"] == true);
        if stopped {
            self.deaf_until = None;
        }
        !stopped || kind == "turn_end"
    }

    async fn event(&mut self, event: Value) -> Result<(), String> {
        let kind = event["type"].as_str().unwrap_or("");
        let text = |key: &str| event[key].as_str().unwrap_or("").to_string();
        match kind {
            "done" => {
                self.done += 1;
                return Ok(());
            }
            "error" => return Err(text("message")),
            "tool_call" => {
                self.call(text("id"), text("name"), event["arguments"].clone());
                return Ok(());
            }
            "tool_call_unread" => {
                log::warn!("voice: {}: the model wrote a tool call that could not be read, and was told so: {}", self.stage.ids.call, text("message"));
                return Ok(());
            }
            _ if self.deaf_to(kind, &event) => return Ok(()),
            _ => {}
        }
        match kind {
            "speaking" => self.turn = true,
            "line" => {
                self.turn = true;
                self.line = self.given.pop_front();
                if let Some(job) = self.line.as_ref().filter(|j| j.greeting) {
                    log::info!("voice: {}: {} says the greeting ({} characters)", self.stage.ids.call, self.model, job.text.len());
                    self.stage.speaking.lock().unwrap().quiet_until = Some(Instant::now() + Duration::from_secs(60));
                }
            }
            "text" => {
                self.said.push_str(&text("text"));
                // (read as its words come, before their sound: what it promised is not heard whole)
                if self.line.is_none() && self.promises_watched && transfer::promises_transfer(&self.said) {
                    let said = std::mem::take(&mut self.said);
                    self.stop_the_model();
                    let _ = self.from.send(From::Promised(said));
                }
            }
            "audio" => {
                if self.line.is_none() && !self.may_speak {
                    self.stop_the_model();
                    return Ok(());
                }
                let pcm = base64::engine::general_purpose::STANDARD.decode(event["audio"].as_str().unwrap_or("")).unwrap_or_default();
                let samples = audio::samples(&pcm);
                if self.line.is_none() && !self.sounded && !samples.is_empty() {
                    let _ = self.from.send(From::Speaks);
                }
                self.sounded |= !samples.is_empty();
                if self.open.is_some() && self.starts.is_none() {
                    self.play(&samples).await;
                } else if !samples.is_empty() {
                    let lasts = Duration::from_millis(samples.len() as u64 * 1000 / WIRE_RATE as u64);
                    self.held.extend(samples);
                    self.starts.get_or_insert_with(|| Instant::now() + Duration::from_secs(1).saturating_sub(lasts) + CUSHION);
                }
            }
            "turn_end" => self.said_it().await,
            _ => {}
        }
        Ok(())
    }

    /// A turn is over: what was said, and what comes after it.
    async fn said_it(&mut self) {
        let line = self.line.take();
        let hangs_up = line.as_ref().is_some_and(|l| l.then_hangup.is_some());
        // (all of it is there: nothing to wait for. A goodbye hangs up though the model gave it no sound.)
        if self.starts.is_some() || (hangs_up && self.open.is_none()) {
            self.start().await;
        }
        let said = line.as_ref().map_or_else(|| self.said.trim().to_string(), |l| l.text.clone());
        if let Some(item) = self.open.as_mut().filter(|_| self.sounded && !said.is_empty()) {
            if let Some(job) = &line {
                let mut ledger = self.stage.ledger.lock().unwrap();
                ledger.began(job.job, &item.id);
                ledger.went(job.job, item.samples * 1000 / WIRE_RATE as u64);
            }
            if line.as_ref().is_some_and(|l| l.greeting) {
                self.stage.speaking.lock().unwrap().quiet_until = Some(item.played_by() - PLAYOUT_MARGIN);
            }
            if line.is_none() {
                self.said_last = Some((said.clone(), Instant::now()));
            }
            self.stage.said(item, said, self.heard_from);
        }
        self.turn_done();
        if let Some(tool_call_id) = line.and_then(|l| l.then_hangup) {
            if let Some(item) = self.open.take() {
                self.stage.hang_up(item, &tool_call_id).await;
            }
        }
    }

    /// A tool it called: the app's to run, once the words the caller said before it are written out (a booking is held
    /// against them).
    fn call(&self, id: String, name: String, arguments: Value) {
        let (hub, caller, call, model) = (self.stage.hub.clone(), self.stage.caller.clone(), self.stage.ids.call.clone(), self.model.clone());
        tokio::spawn(async move {
            let asked = Instant::now();
            while caller.busy() && asked.elapsed() < WORDS_WAIT {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            // (marked as heard a moment before the app is told them)
            tokio::time::sleep(Duration::from_millis(50)).await;
            hub.emit(json!({"type": "call.tool", "callId": call, "id": id, "name": name, "arguments": arguments, "model": model}));
        });
    }

    /// The end: of the call (nothing more is said), or of the model's part in it (`why`; what it had said is played out,
    /// and what it had not is OAIY Voice's to say).
    async fn leave(mut self, why: Option<String>, rest: mpsc::UnboundedReceiver<To>) {
        let Some(why) = why else {
            if let Some(item) = self.open.take() {
                let cut = item.epoch != self.stage.epoch.load(Ordering::SeqCst);
                self.stage.close(item, cut).await;
            }
            return;
        };
        let line = self.let_line_go();
        let heard_some = self.heard_from.is_some();
        // (a line that was broken off is said again whole only if none of it was heard; a goodbye still ends the call)
        let mut unsaid: Vec<SpeakJob> = line.into_iter().filter(|l| !heard_some || l.then_hangup.is_some()).collect();
        unsaid.extend(self.given.drain(..));
        unsaid.extend(self.waiting.drain(..).map(|(job, _)| job));
        if let Some(mut item) = self.open.take() {
            // (what it had said of a turn it did not finish was heard: the app goes on from it)
            let said = self.said.trim().to_string();
            if heard_some && !said.is_empty() {
                self.stage.said(&mut item, said, self.heard_from);
            }
            let played = item.played_by();
            tokio::time::sleep_until(played.into()).await;
            let cut = item.epoch != self.stage.epoch.load(Ordering::SeqCst);
            self.stage.close(item, cut).await;
        }
        let _ = self.from.send(From::Left { why, unsaid, rest });
    }
}
