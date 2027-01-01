//! `oaiy-server speech ...`: speaking and hearing on a server, for a person with a terminal and nothing else.
//!
//! What the OAIY Voice card in Services does for a browser, over the same routes with the console credential
//! (`console_cli.rs`): choose the engine, install it, start it, and have it start with the server. The choice on a server
//! is the lightweight engine on the processor: 54 MB, many times faster than speech itself, and the graphics card stays
//! the models'.

use std::time::Duration;

use reqwest::Method;
use serde_json::{json, Value};

use super::console_cli::{fail, refusal, say, Io, EXIT_OK};
use super::console_models::Call;

const SERVICE: &str = "/api/services/oaiy-voice";

#[derive(Debug, PartialEq, Eq)]
pub enum Speech {
    /// What is set up, and whether it runs.
    Show,
    /// Set it up and start it: `cpu`, `webgpu` or `standard`.
    On(String),
    /// Stop it, now and at the next start.
    Off,
}

/// The engines by the names asked for here, in words.
const ENGINES: [(&str, &str); 3] = [
    ("cpu", "lightweight speech on the processor"),
    ("webgpu", "lightweight speech on the graphics card"),
    ("standard", "the full-size speech models"),
];

/// Run one command. `pause`: between two looks at an install or a start.
pub fn run(command: &Speech, call: Call<'_>, pause: Duration, io: &mut Io<'_>) -> i32 {
    let done = match command {
        Speech::Show => show(call, io),
        Speech::On(engine) => on(engine, call, pause, io),
        Speech::Off => off(call, io),
    };
    match done {
        Ok(()) => EXIT_OK,
        Err(why) => fail(io, why),
    }
}

/// The answer, or what the server said against it.
fn ask(call: Call<'_>, method: Method, path: &str, body: Option<Value>) -> Result<Value, String> {
    match call(method, path, body)? {
        (200..=299, v) => Ok(v),
        (status, v) => Err(v["error"].as_str().map_or_else(|| refusal(status, &v), str::to_string)),
    }
}

/// The speech service as the server lists it.
fn service(call: Call<'_>) -> Result<Value, String> {
    let all = ask(call, Method::GET, "/api/services", None)?;
    let found = all["services"].as_array().into_iter().flatten().find(|s| s["id"] == "oaiy-voice").cloned();
    found.ok_or_else(|| "this server has no OAIY Voice".into())
}

fn engine(service: &Value) -> &str {
    let name = service["voiceBackend"].as_str().unwrap_or("");
    ENGINES.iter().find(|(id, _)| *id == name).map_or("a speech program of your own", |(_, words)| words)
}

fn show(call: Call<'_>, io: &mut Io<'_>) -> Result<(), String> {
    let now = service(call)?;
    if now["status"] == "running" {
        say(io, format!("On: {}, at http://127.0.0.1:{}", engine(&now), now["port"]));
        say(io, if now["autostart"] == true { "It starts with the server." } else { "It does not start with the server: `speech on` sets that." });
    } else if now["installed"] == true {
        say(io, format!("Off ({}, {}). `speech on` starts it.", engine(&now), now["status"].as_str().unwrap_or("stopped")));
        if let Some(why) = now["error"].as_str() {
            say(io, format!("It last stopped with: {why}"));
        }
    } else {
        say(io, "Not set up. `speech on` downloads about 54 MB and starts it on the processor.");
    }
    Ok(())
}

fn on(wanted: &str, call: Call<'_>, pause: Duration, io: &mut Io<'_>) -> Result<(), String> {
    let Some((wanted, words)) = ENGINES.iter().find(|(id, _)| *id == wanted) else {
        return Err(format!("{wanted:?} is not a speech engine: cpu, webgpu or standard"));
    };
    let mut now = service(call)?;
    if now["voiceBackend"] != *wanted {
        if matches!(now["status"].as_str(), Some("running" | "starting")) {
            ask(call, Method::POST, &format!("{SERVICE}/stop"), None)?;
        }
        ask(call, Method::PUT, "/api/voice/backend", Some(json!({ "backend": wanted })))?;
        now = service(call)?;
    }
    if now["installed"] != true {
        say(io, format!("Setting up {words}..."));
        if now["status"] != "installing" {
            ask(call, Method::POST, &format!("{SERVICE}/install"), None)?;
        }
        now = until(call, pause, |s| s["status"] != "installing")?;
        if now["installed"] != true {
            return Err(format!("it was not installed: {}", now["error"].as_str().unwrap_or("the server's log says why")));
        }
    }
    if now["status"] != "running" {
        ask(call, Method::POST, &format!("{SERVICE}/start"), None)?;
        now = until(call, pause, |s| s["status"] != "starting")?;
        if now["status"] != "running" {
            return Err(format!("it did not start: {}", now["error"].as_str().unwrap_or("the server's log says why")));
        }
    }
    ask(call, Method::POST, &format!("{SERVICE}/autostart"), Some(json!({ "enabled": true })))?;
    say(io, format!("On: {words}, at http://127.0.0.1:{}. It starts with the server.", now["port"]));
    Ok(())
}

/// Look at the service until it is as asked.
fn until(call: Call<'_>, pause: Duration, done: impl Fn(&Value) -> bool) -> Result<Value, String> {
    loop {
        let now = service(call)?;
        if done(&now) {
            return Ok(now);
        }
        std::thread::sleep(pause);
    }
}

fn off(call: Call<'_>, io: &mut Io<'_>) -> Result<(), String> {
    ask(call, Method::POST, &format!("{SERVICE}/autostart"), Some(json!({ "enabled": false })))?;
    ask(call, Method::POST, &format!("{SERVICE}/stop"), None)?;
    say(io, "Off. What was downloaded stays: `speech on` starts it again.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// A command against a server that answers `answers` in order: its exit code, what it said, and what it asked.
    fn against(command: &Speech, answers: Vec<(u16, Value)>) -> (i32, String, Vec<String>) {
        let (answers, asked) = (RefCell::new(answers), RefCell::new(Vec::new()));
        let call = |m: Method, path: &str, body: Option<Value>| {
            asked.borrow_mut().push(format!("{m} {path}{}", body.map(|b| format!(" {b}")).unwrap_or_default()));
            Ok(answers.borrow_mut().remove(0))
        };
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let code = {
            let mut prompt = |_: &str| Err(std::io::Error::other("no terminal"));
            let mut io = Io { env: &|_| None, out: &mut out, err: &mut err, prompt: &mut prompt, euid: None };
            run(command, &call, Duration::ZERO, &mut io)
        };
        (code, String::from_utf8([out, err].concat()).unwrap(), asked.into_inner())
    }

    fn voice(backend: &str, installed: bool, status: &str) -> (u16, Value) {
        (200, json!({ "services": [{ "id": "other" }, { "id": "oaiy-voice", "voiceBackend": backend, "installed": installed, "status": status, "port": 8783, "error": null, "autostart": false }] }))
    }

    #[test]
    fn a_new_server_is_set_up_from_nothing() {
        let ok = || (200, json!({ "ok": true }));
        let (code, said, asked) = against(
            &Speech::On("cpu".into()),
            vec![voice("standard", false, "stopped"), ok(), voice("cpu", false, "stopped"), (202, Value::Null), voice("cpu", false, "installing"), voice("cpu", true, "stopped"), ok(), voice("cpu", true, "starting"), voice("cpu", true, "running"), ok()],
        );
        assert!(code == EXIT_OK && said.contains("On: lightweight speech on the processor, at http://127.0.0.1:8783"), "{said}");
        let changes: Vec<&String> = asked.iter().filter(|a| !a.starts_with("GET")).collect();
        assert_eq!(changes, [r#"PUT /api/voice/backend {"backend":"cpu"}"#, "POST /api/services/oaiy-voice/install", "POST /api/services/oaiy-voice/start", r#"POST /api/services/oaiy-voice/autostart {"enabled":true}"#]);
    }

    #[test]
    fn one_that_runs_is_stopped_before_its_engine_is_changed_and_else_left_alone() {
        let ok = || (200, json!({ "ok": true }));
        let (code, _, asked) = against(&Speech::On("webgpu".into()), vec![voice("cpu", true, "running"), ok(), ok(), voice("webgpu", true, "stopped"), ok(), voice("webgpu", true, "running"), ok()]);
        assert!(code == EXIT_OK && asked[1] == "POST /api/services/oaiy-voice/stop" && asked[2].starts_with("PUT /api/voice/backend"), "{asked:?}");
        let (code, _, asked) = against(&Speech::On("cpu".into()), vec![voice("cpu", true, "running"), ok()]);
        assert!(code == EXIT_OK && asked.len() == 2, "{asked:?}");
    }

    #[test]
    fn what_goes_wrong_is_said() {
        let (code, _, asked) = against(&Speech::On("loud".into()), vec![]);
        assert!(code != EXIT_OK && asked.is_empty());
        let mut broken = voice("cpu", false, "errored");
        broken.1["services"][1]["error"] = json!("the disk is full");
        let (code, said, _) = against(&Speech::On("cpu".into()), vec![voice("cpu", false, "stopped"), (202, Value::Null), broken]);
        assert!(code != EXIT_OK && said.contains("the disk is full"), "{said}");
        let (code, said, _) = against(&Speech::On("webgpu".into()), vec![voice("cpu", true, "stopped"), (400, json!({ "error": "Wait for the call to finish before switching voice engines." }))]);
        assert!(code != EXIT_OK && said.contains("Wait for the call"), "{said}");
    }

    #[test]
    fn it_says_how_it_stands_and_goes_off_for_good() {
        assert!(against(&Speech::Show, vec![voice("standard", false, "stopped")]).1.contains("Not set up"));
        assert!(against(&Speech::Show, vec![voice("cpu", true, "stopped")]).1.contains("Off (lightweight speech on the processor, stopped)"));
        assert!(against(&Speech::Show, vec![voice("cpu", true, "running")]).1.contains("does not start with the server"));
        let (code, _, asked) = against(&Speech::Off, vec![(200, json!({})), (200, json!({}))]);
        assert!(code == EXIT_OK && asked[0].ends_with(r#"autostart {"enabled":false}"#) && asked[1].ends_with("/stop"), "{asked:?}");
    }
}
