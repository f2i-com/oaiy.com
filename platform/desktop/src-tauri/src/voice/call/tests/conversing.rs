//! A call held by a model that hears and speaks itself: a stand-in for the engines' live conversations, and Aokie's.
#![cfg(test)]

use super::*;
use base64::Engine as _;

/// A stand-in for the engines' live conversations. In each second it is given, it says the lines given with it, each
/// whole, or does what a test has planned for it next, or listens.
#[derive(Clone, Default)]
struct LiveModel {
    briefs: Arc<Mutex<Vec<Value>>>,
    units: Arc<Mutex<Vec<(Instant, Value)>>>,
    plan: Arc<Mutex<VecDeque<Vec<Value>>>>,
    /// The conversation's stream, once it has begun; taken, it ends.
    stream: Arc<Mutex<Option<mpsc::UnboundedSender<String>>>>,
    /// It answers no `POST` for a conversation with one.
    refuses: Arc<AtomicBool>,
    /// A conversation begins only after this long (its voice is made ready), in milliseconds.
    begins_after: Arc<AtomicU64>,
    /// The client has closed the stream.
    let_go: Arc<AtomicBool>,
    /// What it writes down next of what was said, by turns; it has no time to where there is none.
    writes: Arc<Mutex<VecDeque<String>>>,
    /// It does not come to the end of a line.
    breaks_off: Arc<AtomicBool>,
}

/// `ms` of sound, as the engines send it.
fn sound(ms: usize) -> Value {
    json!({"type": "audio", "audio": base64::engine::general_purpose::STANDARD.encode(audio::bytes(&tone(ms, 900.0)))})
}

fn says(text: &str, ms: usize, over: bool) -> Vec<Value> {
    let mut events = vec![json!({"type": "speaking", "sure": 0.9}), json!({"type": "text", "text": text}), sound(ms)];
    if over {
        events.push(json!({"type": "turn_end", "hushed": false}));
    }
    events
}

impl LiveModel {
    async fn serve(&self) -> converse::Speaker {
        use axum::extract::Path;
        use axum::response::IntoResponse;
        let (begun, given, writes) = (self.clone(), self.clone(), self.writes.clone());
        let app = axum::Router::new()
            .route(
                "/v1/omni/sessions",
                axum::routing::post(move |axum::Json(brief): axum::Json<Value>| async move {
                    if begun.refuses.load(Ordering::SeqCst) {
                        return (axum::http::StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({"error": {"message": "busy with something else"}}))).into_response();
                    }
                    // One conversation at a time, as the engines'.
                    if begun.stream.lock().unwrap().is_some() {
                        return (axum::http::StatusCode::SERVICE_UNAVAILABLE, axum::Json(json!({"error": {"message": "the model is on a call"}}))).into_response();
                    }
                    begun.briefs.lock().unwrap().push(brief);
                    let (tx, rx) = mpsc::unbounded_channel::<String>();
                    let _ = tx.send(json!({"type": "session", "id": "omni-1"}).to_string());
                    *begun.stream.lock().unwrap() = Some(tx);
                    tokio::time::sleep(Duration::from_millis(begun.begins_after.load(Ordering::SeqCst))).await;
                    struct LetGo(Arc<AtomicBool>);
                    impl Drop for LetGo {
                        fn drop(&mut self) {
                            self.0.store(true, Ordering::SeqCst);
                        }
                    }
                    let held = LetGo(begun.let_go.clone());
                    let events = futures_util::stream::unfold((rx, held), |(mut rx, held)| async move { rx.recv().await.map(|e| (Ok::<_, std::convert::Infallible>(format!("data: {e}\n\n")), (rx, held))) });
                    ([("content-type", "text/event-stream")], axum::body::Body::from_stream(events)).into_response()
                }),
            )
            .route(
                "/v1/omni/sessions/:id",
                axum::routing::delete({
                    let ended = self.stream.clone();
                    move || async move { drop(ended.lock().unwrap().take()) }
                }),
            )
            .route(
                "/v1/omni/sessions/:id/transcriptions",
                axum::routing::post(move |Path(id): Path<String>, axum::Json(said): axum::Json<Value>| async move {
                    // (16 kHz: a second of it is 32,000 bytes)
                    let sound = base64::engine::general_purpose::STANDARD.decode(said["audio"].as_str().unwrap()).unwrap();
                    assert!(id == "omni-1" && (16_000..200_000).contains(&sound.len()), "{} bytes", sound.len());
                    match writes.lock().unwrap().pop_front() {
                        Some(text) => axum::Json(json!({"text": text})).into_response(),
                        None => axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response(),
                    }
                }),
            )
            .route(
                "/v1/omni/sessions/:id/units",
                axum::routing::post(move |Path(id): Path<String>, axum::Json(unit): axum::Json<Value>| async move {
                    assert_eq!(id, "omni-1");
                    let mut events = Vec::new();
                    if unit["hush"] == true {
                        events.extend([json!({"type": "speaking", "sure": 0.1}), json!({"type": "turn_end", "hushed": true})]);
                    } else if let Some(planned) = given.plan.lock().unwrap().pop_front() {
                        events.extend(planned);
                    }
                    for line in unit["say"].as_array().into_iter().flatten() {
                        let mut said = says(line.as_str().unwrap(), 400, !given.breaks_off.load(Ordering::SeqCst));
                        said.insert(1, json!({"type": "line"}));
                        events.extend(said);
                    }
                    if events.is_empty() {
                        events.push(json!({"type": "listening", "sure": 0.01}));
                    }
                    events.push(json!({"type": "done", "seconds": 0.05, "tokens": 900}));
                    given.units.lock().unwrap().push((Instant::now(), unit));
                    if let Some(stream) = given.stream.lock().unwrap().as_ref() {
                        events.iter().for_each(|e| drop(stream.send(e.to_string())));
                    }
                    axum::http::StatusCode::ACCEPTED
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        converse::Speaker::at("minicpm-o", &format!("http://{addr}/v1/omni/sessions"), true).unwrap()
    }

    /// What it does in the seconds from now on, one each.
    fn then(&self, seconds: impl IntoIterator<Item = Vec<Value>>) {
        self.plan.lock().unwrap().extend(seconds);
    }

    fn units(&self) -> Vec<Value> {
        self.units.lock().unwrap().iter().map(|(_, u)| u.clone()).collect()
    }

    /// Waits for a second it was given that `is` so.
    async fn given(&self, what: &str, is: impl Fn(&Value) -> bool) -> Value {
        let until = Instant::now() + secs(8);
        loop {
            if let Some(u) = self.units().into_iter().find(|u| is(u)) {
                return u;
            }
            assert!(Instant::now() < until, "no second with {what}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

struct Held {
    aokie: Aokie,
    model: LiveModel,
}

impl Held {
    /// A call with the model chosen for it, up to its begin.
    async fn offered(model: LiveModel, fields: Value, setup: impl FnOnce(&VoiceHub)) -> Self {
        let speaker = model.serve().await;
        let speech = SpeechServer::new();
        let at = speech.serve().await;
        let engines = Engines::at(&at, &at).conversing(speaker);
        let hub = VoiceHub::new(engines.clone(), |_| None);
        hub.set_page_answers(true);
        setup(&hub);
        let mut aokie = Aokie::open_on(hub, speech, at, format!("call_{}", next_item("test")), fields, engines).await;
        aokie.begin(json!({"greetingDelayMs": 0}));
        let started = aokie.event("call.started", secs(3)).await.expect("the call began");
        assert_eq!(started["converse"]["model"], "minicpm-o", "{started}");
        Self { aokie, model }
    }

    async fn converse(&self) -> Result<Value, String> {
        let brief = converse::Brief { instructions: "You answer the bakery's phone.".into(), tools: json!([{"type": "function", "function": {"name": "finish_call"}}]), temperature: None };
        self.ask(|reply| CallCommand::Converse { brief, reply }).await
    }

    async fn ask<T>(&self, command: impl FnOnce(oneshot::Sender<Result<T, String>>) -> CallCommand) -> Result<T, String> {
        let (reply, answer) = oneshot::channel();
        assert!(self.aokie.hub.command(&self.aokie.call).expect("the call is listed").send(command(reply)).is_ok());
        answer.await.unwrap()
    }

    /// ...held by the model, its greeting said.
    async fn held() -> Self {
        Self::held_with(json!({}), |_| {}).await
    }

    async fn held_with(fields: Value, setup: impl FnOnce(&VoiceHub)) -> Self {
        let mut h = Self::offered(LiveModel::default(), fields, setup).await;
        assert_eq!(h.converse().await.unwrap()["model"], "minicpm-o");
        h.aokie.caller_live(tone(60_000, 40.0));
        let said = h.aokie.event("call.said", secs(5)).await.expect("the greeting was said");
        assert_eq!(said["text"], GREETING);
        h.aokie.text("formlogic.realtime.output_item_done", secs(3)).await.expect("and played out");
        h
    }
}

#[tokio::test]
async fn the_model_greets_the_caller_and_hears_the_call_a_second_at_a_time() {
    let mut h = Held::offered(LiveModel::default(), json!({}), |_| {}).await;
    // The greeting waits for it.
    assert!(h.aokie.first_audio(Duration::from_millis(400)).await.is_none());
    h.converse().await.unwrap();
    h.aokie.caller_live(tone(4_000, 40.0));
    let sent = h.aokie.sent_within(secs(3)).await;
    let kinds: Vec<&str> = sent.iter().map(|v| v["type"].as_str().unwrap_or("audio")).collect();
    assert_eq!(kinds, ["formlogic.realtime.output_item_started", "audio", "formlogic.realtime.output_transcript", "formlogic.realtime.output_item_done"]);
    assert_eq!((sent[2]["transcript"].as_str(), sent[1]["audio"].as_u64()), (Some(GREETING), Some(2 * 400 * 24)));
    assert!(sent[3].get("cancelled").is_none());
    assert!(h.aokie.speech.spoken().is_empty(), "OAIY Voice says nothing");
    // What it was given: its brief as the app has it, whole seconds at 16 kHz, the greeting to say, once.
    assert_eq!(h.model.briefs.lock().unwrap()[0]["instructions"], "You answer the bakery's phone.");
    let units = h.model.units();
    assert!((2..=4).contains(&units.len()), "{} seconds", units.len());
    for u in &units {
        assert_eq!(base64::engine::general_purpose::STANDARD.decode(u["audio"].as_str().unwrap()).unwrap().len(), 2 * 16_000);
    }
    assert_eq!(units.iter().filter(|u| u["say"] == json!([GREETING])).count(), 1);
    // The call over, so is its part.
    h.aokie.send(json!({"type": "formlogic.realtime.stop", "reason": "caller_hangup"}));
    h.aokie.event("call.ended", secs(3)).await.expect("the call ended");
    let until = Instant::now() + secs(3);
    while !h.model.let_go.load(Ordering::SeqCst) {
        assert!(Instant::now() < until, "the conversation was not let go");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn it_speaks_a_turn_as_one_item_and_the_caller_speaking_over_it_cuts_nothing() {
    let mut h = Held::held().await;
    h.aokie.speech.hears("No wait, the other one, please.");
    h.model.then([says("We have two left,", 880, false), says(" and I can keep", 1_000, false), says(" one for you.", 1_100, true)]);
    let (_, m) = tokio::time::timeout(secs(4), h.aokie.from_desktop.recv()).await.unwrap().unwrap();
    assert!(matches!(&m, Message::Text(t) if t.contains("output_item_started")), "{m:?}");
    // Two seconds of voice over it.
    h.aokie.caller(&[tone(2_000, 6_000.0), tone(1_000, 40.0)].concat());
    let sent = h.aokie.sent_within(secs(5)).await;
    let texts: Vec<&Value> = sent.iter().filter(|v| v.get("audio").is_none()).collect();
    assert!(texts.iter().all(|v| v["type"] != "formlogic.realtime.speech_started"), "{texts:?}");
    let transcript = texts.iter().find(|v| v["type"] == "formlogic.realtime.output_transcript").expect("the turn's words");
    assert_eq!(transcript["transcript"], "We have two left, and I can keep one for you.");
    assert_eq!(texts.iter().filter(|v| v["type"] == "formlogic.realtime.output_item_done").count(), 1);
    assert_eq!(sent.iter().filter_map(|v| v["audio"].as_u64()).sum::<u64>(), 2 * 24 * (880 + 1_000 + 1_100));
    // Their words are written out all the same, for the phone and the app.
    assert!(texts.iter().any(|v| v["type"] == "formlogic.realtime.input_transcript" && v["transcript"] == "No wait, the other one, please."));
    let told = h.aokie.events_within(Duration::from_millis(100)).await;
    assert!(told.iter().any(|e| e["type"] == "call.caller"), "{told:?}");
    assert!(told.iter().all(|e| e["type"] != "call.interrupted" && e["type"] != "call.dropped"), "{told:?}");
}

/// Aokie holds a booking against the record: the words are the model's, which heard them, and speech-to-text's only where it
/// has not the time. What it says is no speech is none.
#[tokio::test]
async fn the_record_of_what_the_caller_said_is_the_models_own() {
    let mut h = Held::held().await;
    h.aokie.speech.hears("yes one thing that's perfect");
    h.model.writes.lock().unwrap().extend(["Yes, one pm, that's perfect.".to_string(), String::new()]);
    let mut written = Vec::new();
    for _ in 0..3 {
        h.aokie.caller(&[tone(900, 6_000.0), tone(1_200, 40.0)].concat());
        let sent = h.aokie.sent_within(Duration::from_millis(1_500)).await;
        written.push(sent.iter().find(|v| v["type"] == "formlogic.realtime.input_transcript").map(|v| v["transcript"].as_str().unwrap().to_string()));
    }
    assert_eq!(written, [Some("Yes, one pm, that's perfect.".to_string()), None, Some("yes one thing that's perfect".to_string())]);
}

#[tokio::test]
async fn a_tool_it_calls_is_the_apps_to_run_after_the_callers_words_are_in() {
    let mut h = Held::held().await;
    h.aokie.speech.hears("Yes, Tuesday at three.");
    h.aokie.speech.hearing_takes(600);
    h.aokie.caller(&hello());
    h.model.then([vec![json!({"type": "listening", "sure": 0.1}), json!({"type": "tool_call", "id": "fc_call_000001", "name": "request_appointment", "arguments": {"day": "Tuesday"}})]]);
    let mut order = Vec::new();
    while order.len() < 2 {
        let e = tokio::time::timeout(secs(5), h.aokie.events.recv()).await.expect("both are told").unwrap();
        if e["type"] == "call.caller" || e["type"] == "call.tool" {
            order.push(e);
        }
    }
    assert_eq!((order[0]["type"].as_str(), order[0]["text"].as_str()), (Some("call.caller"), Some("Yes, Tuesday at three.")));
    assert_eq!((order[1]["name"].as_str(), order[1]["arguments"]["day"].as_str(), order[1]["id"].as_str()), (Some("request_appointment"), Some("Tuesday"), Some("fc_call_000001")));
    h.ask(|reply| CallCommand::Told { results: vec![("fc_call_000001".into(), "booked".into())], notes: vec!["The shop closes at five.".into()], reply }).await.unwrap();
    let u = h.model.given("the result", |u| u["results"].as_array().is_some_and(|r| !r.is_empty())).await;
    assert_eq!((&u["results"], &u["notes"]), (&json!([{"id": "fc_call_000001", "content": "booked"}]), &json!(["The shop closes at five."])));
    // Given once.
    h.model.given("nothing more", |u| u["results"] == json!([]) && u["notes"] == json!([])).await;
}

/// A page that is opened in the middle of a call hears from its events that a model holds it, and leaves the answering to it.
#[tokio::test]
async fn what_the_app_is_told_says_which_model_holds_the_call() {
    let mut h = Held::held().await;
    h.aokie.speech.hears("Do you have any rye?");
    h.aokie.caller(&hello());
    assert_eq!(h.aokie.event("call.caller", secs(3)).await.expect("their words")["model"], "minicpm-o");
    h.model.then([vec![json!({"type": "listening", "sure": 0.1}), json!({"type": "tool_call", "id": "fc_call_000001", "name": "lookup_business_data", "arguments": {}})]]);
    assert_eq!(h.aokie.event("call.tool", secs(4)).await.expect("the tool")["model"], "minicpm-o");
    h.model.stream.lock().unwrap().take();
    h.aokie.event("call.model_left", secs(4)).await.expect("it is gone");
    h.aokie.caller(&hello());
    assert!(h.aokie.event("call.caller", secs(4)).await.expect("their words").get("model").is_none());
}

/// `end_call`, as the app asks for it and the phone allows it: which call it is.
async fn finishes(h: &mut Held, goodbye: &str) -> Value {
    let (reply, finished) = oneshot::channel();
    h.aokie.hub.command(&h.aokie.call).unwrap().send(CallCommand::Finish { goodbye: goodbye.into(), reply }).unwrap();
    let asked = h.aokie.text("formlogic.realtime.tool_call", secs(3)).await.unwrap();
    assert_eq!(asked["name"], "finish_call");
    h.aokie.send(json!({"type": "formlogic.realtime.tool_result", "toolCallId": asked["toolCallId"], "ok": true, "output": {"accepted": true}}));
    assert_eq!(finished.await.unwrap().unwrap()["ok"], true);
    asked["toolCallId"].clone()
}

#[test]
fn a_goodbye_is_known_among_the_last_words() {
    let said = "I've requested Tuesday at nine, staff will confirm it. You're welcome, Jane. Have a good evening.";
    for goodbye in ["You're welcome, Jane. Have a good evening.", "Have a good evening, Jane!", "have a good evening"] {
        assert!(converse::parted(said, goodbye), "{goodbye}");
    }
    for goodbye in ["Thanks, Jane. We'll be in touch.", "Goodbye!", "", "I've requested Tuesday at nine."] {
        assert!(!converse::parted(said, goodbye), "{goodbye}");
    }
}

/// It says goodbye in the turn it ends the call in: the phone hangs up after that, and the caller is not told it twice,
/// whether the turn was still being said as the call's end was asked for, or was over.
#[tokio::test]
async fn a_goodbye_it_has_said_itself_is_not_said_again() {
    for over in [false, true] {
        let mut h = Held::held().await;
        h.model.then([says("It is requested.", 880, false), says(" Thanks, Jane.", 1_000, false), says(" Have a good evening!", 1_100, true)]);
        h.model.given("the turn", |_| h.model.plan.lock().unwrap().len() == if over { 0 } else { 2 }).await;
        let id = finishes(&mut h, "Thanks, Jane. Have a good evening.").await;
        let sent = h.aokie.sent_within(secs(6)).await;
        let texts: Vec<&Value> = sent.iter().filter(|v| v["type"] == "formlogic.realtime.output_transcript").collect();
        assert!(texts.len() <= 1 && texts.iter().all(|v| v["transcript"] == "It is requested. Thanks, Jane. Have a good evening!"), "{over}: {texts:?}");
        let last: Vec<&Value> = sent.iter().filter(|v| v.get("audio").is_none()).rev().take(2).collect();
        assert_eq!((&last[0]["type"], &last[0]["toolCallId"]), (&json!("formlogic.realtime.hangup_requested"), &id), "{over}: {sent:?}");
        assert_eq!(last[1]["type"], "formlogic.realtime.output_item_done", "{over}");
        assert!(h.model.units().iter().all(|u| !u["say"].to_string().contains("evening")), "{over}: it was not asked to say it");
    }
}

#[tokio::test]
async fn it_says_the_goodbye_and_then_the_phone_hangs_up() {
    let mut h = Held::held().await;
    let asked = json!({"toolCallId": finishes(&mut h, "Thanks, bye!").await});
    let mut last = Vec::new();
    for v in h.aokie.sent_within(secs(3)).await {
        last.push((v["type"].as_str().unwrap_or("audio").to_string(), v));
    }
    let kinds: Vec<&str> = last.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(kinds, ["formlogic.realtime.output_item_started", "audio", "formlogic.realtime.output_transcript", "formlogic.realtime.output_item_done", "formlogic.realtime.hangup_requested"]);
    assert_eq!((&last[2].1["transcript"], &last[4].1["toolCallId"]), (&json!("Thanks, bye!"), &asked["toolCallId"]));
    assert!(h.aokie.speech.spoken().is_empty());
}

#[tokio::test]
async fn oaiy_voice_answers_where_the_model_does_not_take_the_call() {
    // It refuses: said at once, and the app is told why.
    let refusing = LiveModel::default();
    refusing.refuses.store(true, Ordering::SeqCst);
    let mut h = Held::offered(refusing, json!({}), |_| {}).await;
    assert_eq!(h.converse().await.unwrap_err(), "busy with something else");
    let (after, _) = h.aokie.first_audio(secs(3)).await.expect("the greeting");
    assert!(after < secs(3), "{after:?}");
    assert_eq!(h.aokie.speech.spoken(), [GREETING]);
    assert!(h.converse().await.unwrap_err().contains("no model"), "it is not offered again");
    // The app never says what it is to be (one that does not know of it): not waited for longer than that.
    let mut h = Held::offered(LiveModel::default(), json!({}), |_| {}).await;
    let (after, _) = h.aokie.first_audio(secs(8)).await.expect("the greeting");
    assert!(after >= converse::ASKED_WITHIN && after < converse::ASKED_WITHIN + secs(2), "{after:?}");
    assert_eq!(h.aokie.speech.spoken(), [GREETING]);
    assert_eq!(h.aokie.say("How can I help?").await.map(|_| ()), Ok(()));
    // The app answers this one itself, and says so: the greeting is said at once.
    let mut h = Held::offered(LiveModel::default(), json!({}), |_| {}).await;
    assert!(h.ask(|reply| CallCommand::Converse { brief: serde_json::from_value(json!({"instructions": ""})).unwrap(), reply }).await.is_ok());
    let (after, _) = h.aokie.first_audio(secs(3)).await.expect("the greeting");
    assert!(after < converse::ASKED_WITHIN, "{after:?}");
    assert_eq!(h.aokie.speech.spoken(), [GREETING]);
}

#[tokio::test]
async fn a_model_that_fails_leaves_the_call_to_oaiy_voice() {
    let mut h = Held::held().await;
    h.model.then([says("Let me look that", 900, false)]);
    h.aokie.first_audio(secs(4)).await.expect("a turn begun, and heard");
    h.model.stream.lock().unwrap().take();
    let told = h.aokie.events_within(secs(3)).await;
    let kinds: Vec<&str> = told.iter().filter_map(|e| e["type"].as_str()).filter(|k| matches!(*k, "call.said" | "call.model_left" | "call.error")).collect();
    assert_eq!(kinds, ["call.said", "call.model_left"], "{told:?}");
    assert_eq!(told.iter().find(|e| e["type"] == "call.said").unwrap()["text"], "Let me look that");
    assert!(h.ask(|reply| CallCommand::Told { results: vec![], notes: vec!["x".into()], reply }).await.is_err());
    // From now on the app's words are OAIY Voice's to say.
    h.aokie.say("Sorry, where were we?").await.unwrap();
    assert!(h.aokie.first_audio(secs(3)).await.is_some());
    assert_eq!(h.aokie.speech.spoken(), ["Sorry, where were we?"]);
    assert!(!h.aokie.fence_broken.load(Ordering::SeqCst));
}

/// The caller has one more thing to ask as it says goodbye: the model is told that the call goes on, and is not cut
/// off by every cough from then on, as the goodbye was by their first sound.
#[tokio::test]
async fn a_goodbye_the_caller_spoke_over_is_not_the_end_of_the_call() {
    let mut h = Held::held().await;
    // (it is still at the goodbye as they begin)
    h.model.breaks_off.store(true, Ordering::SeqCst);
    finishes(&mut h, "Thanks for calling the bakery. Have a lovely evening, bye!").await;
    h.aokie.first_audio(secs(4)).await.expect("the goodbye, and heard");
    h.aokie.speech.hears("Oh, one more thing.");
    h.aokie.caller(&[tone(900, 6_000.0), tone(1_000, 40.0)].concat());
    h.aokie.event("call.interrupted", secs(3)).await.expect("they are let speak");
    h.model.given("the note", |u| u["notes"].to_string().contains("goodbye")).await;
    h.model.then([says("Of course, what is it?", 3_000, true)]);
    h.aokie.first_audio(secs(4)).await.expect("it goes on");
    h.aokie.caller(&[tone(200, 6_000.0), tone(1_000, 40.0)].concat());
    let sent = h.aokie.sent_within(secs(4)).await;
    assert!(sent.iter().all(|v| v["type"] != "formlogic.realtime.speech_started" && v["type"] != "formlogic.realtime.hangup_requested"), "{sent:?}");
    let done = sent.iter().find(|v| v["type"] == "formlogic.realtime.output_item_done").expect("it is said to its end");
    assert!(done.get("cancelled").is_none(), "{done}");
}

/// The call is to end just as the model fails: what it had said is still playing to the caller, and the phone is told to
/// hang up after the goodbye all the same.
#[tokio::test]
async fn a_goodbye_asked_for_as_the_model_leaves_is_said_and_ends_the_call() {
    let mut h = Held::held().await;
    h.model.then([says("Your table is booked for Friday at seven, and", 3_000, false)]);
    h.aokie.first_audio(secs(4)).await.expect("a turn begun, and heard");
    h.model.stream.lock().unwrap().take();
    tokio::time::sleep(Duration::from_millis(300)).await;
    h.aokie.say("You will have a text about it.").await.unwrap();
    let id = finishes(&mut h, "Thanks, bye!").await;
    let asked = h.aokie.text("formlogic.realtime.hangup_requested", secs(8)).await.expect("the phone hangs up");
    assert_eq!(asked["toolCallId"], id);
    assert_eq!(h.aokie.speech.spoken(), ["You will have a text about it.", "Thanks, bye!"]);
}

/// The caller cannot cut in on the greeting. It broke off with the model, and there is none any more.
#[tokio::test]
async fn a_greeting_that_broke_off_with_the_model_keeps_the_caller_from_nothing() {
    let model = LiveModel::default();
    model.breaks_off.store(true, Ordering::SeqCst);
    let mut h = Held::offered(model, json!({}), |_| {}).await;
    h.converse().await.unwrap();
    h.aokie.first_audio(secs(4)).await.expect("the greeting begun, and heard");
    h.model.stream.lock().unwrap().take();
    h.aokie.event("call.model_left", secs(4)).await.expect("it is gone");
    h.aokie.speech.lines_last(4_000);
    h.aokie.say("Sorry about that. What can I do for you today?").await.unwrap();
    h.aokie.first_audio(secs(4)).await.expect("OAIY Voice goes on");
    h.aokie.speech.hears("I would like to order a cake.");
    h.aokie.caller_live(saying(1_500));
    h.aokie.event("call.interrupted", secs(4)).await.expect("they can cut in");
}

/// What the caller says while the model reads its instructions is not in what it hears: the app is told which words those are.
#[tokio::test]
async fn words_said_before_the_model_was_on_the_line_are_marked_for_the_app() {
    let mut h = Held::offered(LiveModel::default(), json!({}), |_| {}).await;
    h.aokie.speech.hears("Hi, do you have any sourdough left?");
    h.aokie.caller(&hello());
    let words = h.aokie.event("call.caller", secs(3)).await.expect("their words");
    assert_eq!((&words["beforeModel"], &words["beforeGreeting"]), (&json!(true), &json!(true)), "{words}");
    h.converse().await.unwrap();
    h.aokie.event("call.said", secs(5)).await.expect("the greeting");
    h.aokie.text("formlogic.realtime.output_item_done", secs(3)).await.expect("played out");
    h.aokie.speech.hears("And a baguette, please.");
    h.aokie.caller(&hello());
    let words = h.aokie.event("call.caller", secs(3)).await.expect("their words");
    assert!(words.get("beforeModel").is_none(), "it heard these itself: {words}");
}

/// A lightweight voice's tags are for that voice: the model says the words alone. A goodbye with none still ends the call.
#[tokio::test]
async fn it_is_not_given_the_tags_of_a_lightweight_voice_to_read_out() {
    let greeting = "[excited] Hi, this is the bakery! [laugh] How can I help?";
    let mut h = Held::offered(LiveModel::default(), json!({"greeting": greeting}), |_| {}).await;
    h.converse().await.unwrap();
    h.aokie.caller_live(tone(60_000, 40.0));
    // (the app knows the greeting by its whole text)
    assert_eq!(h.aokie.event("call.said", secs(5)).await.unwrap()["text"], greeting);
    h.aokie.text("formlogic.realtime.output_item_done", secs(3)).await.unwrap();
    let id = finishes(&mut h, "[sigh]").await;
    let asked = h.aokie.text("formlogic.realtime.hangup_requested", secs(4)).await.expect("the phone hangs up");
    assert_eq!(asked["toolCallId"], id);
    let said: Vec<Value> = h.model.units().iter().flat_map(|u| u["say"].as_array().cloned().unwrap_or_default()).collect();
    assert_eq!(said, ["Hi, this is the bakery! How can I help?", DEFAULT_GOODBYE]);
}

#[tokio::test]
async fn a_hush_takes_back_what_the_phone_has_of_a_turn_and_stops_the_model() {
    let mut h = Held::held().await;
    h.model.then([says("One, two, three,", 1_000, false), says(" four, five, six,", 1_000, false), says(" seven.", 1_000, true)]);
    h.aokie.first_audio(secs(4)).await.expect("it speaks");
    h.aokie.hub.command(&h.aokie.call).unwrap().send(CallCommand::Hush).unwrap();
    let done = h.aokie.text("formlogic.realtime.output_item_done", secs(1)).await.expect("the item ends now");
    assert_eq!(done["cancelled"], true);
    h.model.given("the cut", |u| u["hush"] == true).await;
    h.model.plan.lock().unwrap().clear();
    // Nothing more of that turn is heard; a line given after the cut is.
    assert_eq!(h.aokie.say("One moment, please.").await.map(|_| ()), Ok(()));
    let said = h.aokie.event("call.said", secs(4)).await.unwrap();
    assert_eq!(said["text"], "One moment, please.");
    let sent = h.aokie.sent_within(secs(1)).await;
    assert_eq!(sent.iter().filter_map(|v| v["audio"].as_u64()).sum::<u64>(), 2 * 24 * 400, "{sent:?}");
    assert!(!h.aokie.fence_broken.load(Ordering::SeqCst));
}

#[tokio::test]
async fn a_line_that_carries_nothing_is_silence_to_it() {
    let h = Held::offered(LiveModel::default(), json!({}), |_| {}).await;
    h.converse().await.unwrap();
    // (no sound from the phone at all: the greeting is said, and the conversation is kept)
    h.model.given("the greeting", |u| u["say"] == json!([GREETING])).await;
    tokio::time::sleep(secs(3)).await;
    let units = h.model.units();
    assert!((3..=5).contains(&units.len()), "{} seconds", units.len());
}

/// A call on which the owner may be rung.
async fn transferable_held(timing: transfer::Timing) -> Held {
    let ring = crate::ring::Ring::in_memory(owner_settings(true));
    ring.set_presence(Arc::new(Here));
    ring.set_devices(crate::ring::testing::at_the_pc());
    Held::held_with(json!({"from": "+61491570006", "allowTransfer": true}), move |hub| {
        hub.set_ring(ring);
        hub.set_transfer_timing(timing);
    })
    .await
}

#[tokio::test]
async fn it_does_not_tell_the_caller_they_are_put_through_before_anyone_has_answered() {
    let mut h = transferable_held(quick()).await;
    h.model.then([says("Sure, I'm putting you through now.", 900, false), says(" Please hold.", 900, true)]);
    let replaced = h.aokie.event("call.line_replaced", secs(4)).await.expect("its promise is not said");
    assert_eq!((replaced["wanted"].as_str(), replaced["said"].as_str()), (Some("Sure, I'm putting you through now."), Some(transfer::WAIT_LINE)));
    let said = h.aokie.event("call.said", secs(4)).await.unwrap();
    assert_eq!(said["text"], transfer::WAIT_LINE);
    // None of the promise's sound went to the phone, and the model is told.
    let sent = h.aokie.sent_within(Duration::from_millis(600)).await;
    assert_eq!(sent.iter().filter_map(|v| v["audio"].as_u64()).sum::<u64>(), 2 * 24 * 400, "{sent:?}");
    h.model.given("the note", |u| u["notes"][0].as_str().is_some_and(|n| n.contains(transfer::WAIT_LINE))).await;
}

#[tokio::test]
async fn it_tells_the_caller_that_nobody_could_take_the_call_and_no_fixed_line_follows() {
    // (the model hears of it with the next second, and answers in it: well within the wait before the desktop's own offer)
    let mut h = transferable_held(transfer::Timing { offer_after: transfer::Timing::default().offer_after, ..quick() }).await;
    h.model.then([says("I'm sorry, they can't come to the phone.", 900, false), says(" Can I take a message?", 900, true)]);
    let declined = outcome(&h.aokie, "assist_1", "declined", None);
    h.aokie.send(declined);
    let mut said = h.aokie.events_within(secs(6)).await;
    said.retain(|e| e["type"] == "call.said");
    let said: Vec<&str> = said.iter().map(|e| e["text"].as_str().unwrap()).collect();
    assert_eq!(said, ["I'm sorry, they can't come to the phone. Can I take a message?"]);
}

#[tokio::test]
async fn once_the_owner_takes_the_call_it_says_only_that_they_are_being_connected() {
    // (a takeover that is being set up for as long as this looks)
    let mut h = transferable_held(transfer::Timing { setup_limit: secs(30), ..quick() }).await;
    h.model.then([says("While we wait, let me tell you", 1_000, false), says(" about our cakes,", 1_000, false), says(" which are", 1_000, false), says(" very good.", 1_000, true)]);
    h.aokie.first_audio(secs(4)).await.expect("it speaks");
    let accepted = outcome(&h.aokie, "assist_1", "accepted", None);
    h.aokie.send(accepted);
    let done = h.aokie.text("formlogic.realtime.output_item_done", secs(1)).await.unwrap();
    assert_eq!(done["cancelled"], true);
    let mut said = Vec::new();
    let mut told = h.aokie.events_within(secs(4)).await;
    told.retain(|e| e["type"] == "call.said");
    for e in &told {
        said.push(e["text"].as_str().unwrap().to_string());
    }
    assert_eq!(said.first().map(String::as_str), Some(transfer::CONNECTING_LINE), "{said:?}");
    assert!(said.iter().all(|t| t.contains("connecting") || t == transfer::CONNECTING_LINE), "{said:?}");
}

#[tokio::test]
async fn a_conversation_is_in_the_voice_chosen_and_a_call_waits_while_the_model_is_given_one() {
    let model = LiveModel::default();
    let speaker = model.serve().await;
    let brief = converse::Brief { instructions: "You answer the bakery's phone.".into(), ..Default::default() };
    let voices = |model: &LiveModel| model.briefs.lock().unwrap().iter().map(|b| b.get("voice").cloned()).collect::<Vec<_>>();
    // Its own is not asked for.
    drop(speaker.open(&brief).await.unwrap());
    assert_eq!(voices(&model), [None]);
    let until = Instant::now() + secs(3);
    while model.stream.lock().unwrap().is_some() {
        assert!(Instant::now() < until, "one let go of is ended");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // Another is chosen, which takes the model a while; a call comes in the middle of it.
    let voice = crate::voice::speaker_voices::Chosen { name: "Clara".into(), pitch: 2 }.asked();
    assert!(voice.is_some());
    let speaker = speaker.speaking(voice.clone());
    model.begins_after.store(300, Ordering::SeqCst);
    let ready = tokio::spawn({
        let speaker = speaker.clone();
        async move { speaker.make_ready(|| true).await }
    });
    while model.briefs.lock().unwrap().len() < 2 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    model.begins_after.store(0, Ordering::SeqCst);
    // (one chosen before that, and not any more, is not made ready first)
    let (call, passed_over) = tokio::join!(speaker.open(&brief), speaker.make_ready(|| false));
    let call = call.expect("the call has the model, once it is ready");
    assert_eq!((ready.await.unwrap(), passed_over), (Some(Ok(())), None));
    assert_eq!(voices(&model), [None, voice.clone(), voice]);
    let instructions = |i: usize| model.briefs.lock().unwrap()[i]["instructions"].clone();
    assert_eq!((instructions(1), instructions(2)), (json!(""), json!("You answer the bakery's phone.")));
    drop(call);
}

/// As OAIY starts: the engines are not there yet, then load the chat model chosen in them, and only then can be asked.
#[tokio::test]
async fn the_model_chosen_for_calls_is_loaded_as_oaiy_starts() {
    let model = LiveModel::default();
    let gateway = model.serve().await.at_url().strip_suffix("/v1/omni/sessions").unwrap().to_string();
    let engines = |state: &str, loaded: bool| {
        let discovery = json!({"endpoints": [{"name": "omni", "path": "/v1/omni/sessions"}], "models": {"llm": [{"id": "minicpm-o", "speech": true, "loaded": loaded}]}});
        Ok((gateway.clone(), discovery, json!({"llm": {"state": state}})))
    };
    let begun = || model.briefs.lock().unwrap().len();
    let every = Duration::from_millis(2);
    let chosen = || Some("minicpm-o".to_string());
    // (how often they were looked at, and what they said)
    let looks = AtomicU64::new(0);
    let starting = || {
        let look = looks.fetch_add(1, Ordering::SeqCst);
        assert_eq!(begun(), 0, "not asked before look {look}");
        std::future::ready(match look {
            0 | 1 => Err("OAIY's engines are not running".to_string()),
            2..=4 => engines("starting", false),
            _ => engines("ready", false),
        })
    };
    assert!(converse::loaded_from_start(chosen, || true, starting, every).await);
    assert_eq!((looks.load(Ordering::SeqCst), begun()), (6, 1));

    // Loaded already, or none chosen: nothing is asked of it.
    assert!(converse::loaded_from_start(chosen, || true, || std::future::ready(engines("ready", true)), every).await);
    assert!(!converse::loaded_from_start(|| None, || true, || std::future::ready(engines("ready", false)), every).await);
    assert_eq!(begun(), 1);

    // A call is on: it waits for the end of it.
    let waits = AtomicU64::new(0);
    let free = || waits.fetch_add(1, Ordering::SeqCst) >= 4;
    assert!(converse::loaded_from_start(chosen, free, || std::future::ready(engines("ready", false)), every).await);
    assert_eq!((waits.load(Ordering::SeqCst), begun()), (6, 2));

    // One that does not load is tried a few times, and not for ever.
    model.refuses.store(true, Ordering::SeqCst);
    let asked = AtomicU64::new(0);
    let refused = || {
        asked.fetch_add(1, Ordering::SeqCst);
        std::future::ready(engines("ready", false))
    };
    assert!(!converse::loaded_from_start(chosen, || true, refused, every).await);
    assert_eq!(asked.load(Ordering::SeqCst), 3);
}

/// A whole call with the real model, in real time: `OAIY_OMNI_CALL` names a JSON file of `{at, instructions, tools,
/// greeting, answers: {tool: text}, sound, voice: {name, pitch}}`, `at` the engines' `/v1/omni/sessions`, `sound` the
/// caller, 16 kHz WAV, and `voice` the one it speaks in (its own without it).
/// What each side does is printed, and what the caller hears is written beside the file. Nothing here is checked but
/// that the model takes the call and the phone is hung up.
#[tokio::test]
async fn the_real_model_holds_a_call() {
    let Ok(path) = std::env::var("OAIY_OMNI_CALL") else { return };
    let plan: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let text = |key: &str| plan[key].as_str().unwrap().to_string();
    let speech = SpeechServer::new();
    let at = speech.serve().await;
    let voice = serde_json::from_value::<crate::voice::speaker_voices::Chosen>(plan["voice"].clone()).ok().and_then(|v| v.asked());
    let engines = Engines::at(&at, &at).conversing(converse::Speaker::at("minicpm-o", &text("at"), true).unwrap().speaking(voice));
    let hub = VoiceHub::new(engines.clone(), |_| None);
    hub.set_page_answers(true);
    let mut h = Aokie::open_on(hub, speech, at, format!("call_{}", next_item("real")), json!({"greeting": plan["greeting"]}), engines).await;
    h.begin(json!({"greetingDelayMs": 0}));
    h.event("call.started", secs(3)).await.expect("the call began");
    let asked = Instant::now();
    let (reply, taken) = oneshot::channel();
    let brief = converse::Brief { instructions: text("instructions"), tools: plan["tools"].clone(), temperature: None };
    assert!(h.hub.command(&h.call).unwrap().send(CallCommand::Converse { brief, reply }).is_ok());
    // (the caller is on the line meanwhile)
    let wav = std::fs::read(text("sound")).unwrap();
    let caller = crate::voice::audio::Resampler::new(16_000, WIRE_RATE).process(&audio::samples(&wav[44..]));
    let began = h.caller_live(caller);
    taken.await.unwrap().expect("it takes the call");
    eprintln!("it took the call in {:.2} s", asked.elapsed().as_secs_f64());
    let at = |t: Instant| t.saturating_duration_since(began).as_secs_f64();
    let mut heard: Vec<i16> = Vec::new();
    let ended = loop {
        if began.elapsed() > secs(90) {
            break false;
        }
        tokio::select! {
            e = h.events.recv() => {
                let Ok(e) = e else { continue };
                eprintln!("{:6.2}  {}", at(Instant::now()), e);
                if e["type"] != "call.tool" {
                    continue;
                }
                let (hub, call, id, name) = (h.hub.clone(), h.call.clone(), e["id"].as_str().unwrap().to_string(), e["name"].as_str().unwrap().to_string());
                let content = plan["answers"][&name].as_str().unwrap_or("There is nothing about that.").to_string();
                let goodbye = e["arguments"]["goodbye"].as_str().unwrap_or("").to_string();
                tokio::spawn(async move {
                    if name == "end_call" {
                        let (reply, done) = oneshot::channel();
                        let _ = hub.command(&call).unwrap().send(CallCommand::Finish { goodbye, reply });
                        let _ = done.await;
                    }
                    let (reply, done) = oneshot::channel();
                    if let Some(to) = hub.command(&call) {
                        let _ = to.send(CallCommand::Told { results: vec![(id, content)], notes: vec![], reply });
                        let _ = done.await;
                    }
                });
            }
            Some((when, m)) = h.from_desktop.recv() => match m {
                Message::Binary(b) => {
                    // (an item plays as it comes, or after what is still playing)
                    let from = (at(when) * f64::from(WIRE_RATE)) as usize;
                    if heard.len() < from {
                        heard.resize(from, 0);
                    }
                    heard.extend(audio::samples(&b));
                }
                Message::Text(t) => {
                    let v: Value = serde_json::from_str(&t).unwrap();
                    eprintln!("{:6.2}  phone: {}", at(when), v);
                    if v["type"] == "formlogic.realtime.tool_call" {
                        h.send(json!({"type": "formlogic.realtime.tool_result", "toolCallId": v["toolCallId"], "ok": true, "output": {"accepted": true}}));
                    }
                    if v["type"] == "formlogic.realtime.hangup_requested" {
                        break true;
                    }
                }
                _ => {}
            },
        }
    };
    let (rate, bytes) = (WIRE_RATE as u32, audio::bytes(&heard));
    let mut out = Vec::new();
    out.extend(b"RIFF");
    out.extend((36 + bytes.len() as u32).to_le_bytes());
    out.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    out.extend(rate.to_le_bytes());
    out.extend((2 * rate).to_le_bytes());
    out.extend(b"\x02\0\x10\0data");
    out.extend((bytes.len() as u32).to_le_bytes());
    out.extend(bytes);
    std::fs::write(format!("{path}.wav"), out).unwrap();
    assert!(ended, "the call went on for a minute and a half");
}
