//! `oaiy-server models ...`: the AI models of the running server, for a person with a terminal and nothing else.
//!
//! What Engines' page does for a browser, over the server's own routes (`/api/engines/*`) with the console credential,
//! as the rest of the console does (`console_cli.rs`): what is here, what can be downloaded, and the one in use.

use std::time::Duration;

use reqwest::Method;
use serde_json::{json, Value};

use super::console_cli::{fail, refusal, say, Io, EXIT_OK};

#[derive(Debug, PartialEq, Eq)]
pub enum Models {
    /// What is here, and what can be downloaded.
    List,
    /// Download a model of the catalog, and wait for it.
    Get(String),
    /// Use a model that is here.
    Use(String),
}

/// One request to the server: its status and its answer.
pub type Call<'a> = &'a dyn Fn(Method, &str, Option<Value>) -> Result<(u16, Value), String>;

/// Run one command. `pause`: between two looks at a download.
pub fn run(command: &Models, call: Call<'_>, pause: Duration, io: &mut Io<'_>) -> i32 {
    let done = match command {
        Models::List => list(call, io),
        Models::Get(id) => get(id, call, pause, io),
        Models::Use(name) => choose(name, call, io),
    };
    match done {
        Ok(()) => EXIT_OK,
        Err(why) => fail(io, why),
    }
}

/// The answer, or what the server said against it (`{"error": "..."}` here, `{"error": {"code", "message"}}` of the
/// guard).
fn ask(call: Call<'_>, method: Method, path: &str, body: Option<Value>) -> Result<Value, String> {
    match call(method, path, body)? {
        (200, v) if v["running"] == false => Err("the AI engines are not running on this server: its log says why (OAIY_ENGINES=off leaves them off)".into()),
        (200, v) => Ok(v),
        (status, v) => Err(v["error"].as_str().map_or_else(|| refusal(status, &v), str::to_string)),
    }
}

/// A group of the engines' models, in words.
fn kind(group: &str) -> &str {
    match group {
        "llm" => "language",
        "image" => "pictures",
        "model3d" => "3D models",
        "sound" => "sound effects",
        "picture" => "picture tools",
        other => other,
    }
}

/// The models here: the group and the name of each.
fn here(defaults: &Value) -> Vec<(String, String)> {
    let Some(groups) = defaults["models"].as_object() else { return Vec::new() };
    groups
        .iter()
        .flat_map(|(group, names)| names.as_array().into_iter().flatten().filter_map(Value::as_str).map(move |n| (group.clone(), n.to_string())))
        .collect()
}

fn list(call: Call<'_>, io: &mut Io<'_>) -> Result<(), String> {
    let chosen = ask(call, Method::GET, "/api/engines/defaults", None)?;
    let catalog = ask(call, Method::GET, "/api/engines/catalog", None)?;
    let no_card = ask(call, Method::GET, "/api/engines", None).is_ok_and(|s| s["gpus"].as_array().is_some_and(Vec::is_empty));
    say(io, "On this server:");
    let here = here(&chosen);
    for (group, name) in &here {
        let used = if chosen["defaults"][group] == **name { ", in use" } else { "" };
        say(io, format!("  {name}  ({}{used})", kind(group)));
    }
    if here.is_empty() {
        say(io, "  none yet");
    }
    let models: Vec<&Value> = catalog["models"].as_array().into_iter().flatten().filter(|m| m["installed"] != true && m["unsupported"].as_str().unwrap_or("").is_empty()).collect();
    say(io, "\nTo download, with `models get <name>`:");
    if no_card {
        say(io, "  (there is no graphics card here: a language model of up to about 5 GB is the choice for a processor)");
    }
    for group in catalog["groups"].as_array().into_iter().flatten().filter_map(|g| g["id"].as_str()) {
        let mut of_it: Vec<&&Value> = models.iter().filter(|m| m["group"] == group).collect();
        of_it.sort_by(|a, b| size(a).total_cmp(&size(b)));
        for (i, m) in of_it.iter().enumerate() {
            if i == 0 {
                say(io, format!("  {}", kind(group)));
            }
            let (id, name) = (m["id"].as_str().unwrap_or("?"), m["name"].as_str().unwrap_or(""));
            let gated = if m["gated"] == true { "  (its licence is accepted on huggingface.co first)" } else { "" };
            say(io, format!("    {id:<28} {:>6.1} GB  {name}{gated}", size(m)));
        }
    }
    Ok(())
}

fn size(model: &Value) -> f64 {
    model["sizeGb"].as_f64().unwrap_or(0.0)
}

fn gb(bytes: &Value) -> f64 {
    bytes.as_f64().unwrap_or(0.0) / 1e9
}

fn get(id: &str, call: Call<'_>, pause: Duration, io: &mut Io<'_>) -> Result<(), String> {
    // (a catalog name is letters, digits, dots and dashes: anything else has no place in an address)
    if id.is_empty() || !id.bytes().all(|b| b.is_ascii_alphanumeric() || b".-_".contains(&b)) {
        return Err(format!("{id:?} is not a name of the catalog: `models` lists them"));
    }
    let plan = ask(call, Method::GET, &format!("/api/engines/downloads?plan={id}"), None)?;
    if plan["gated"] == true && plan["token"] != true {
        return Err(format!("{id} needs its licence accepted on huggingface.co, and then a Hugging Face token here: OAIY_HF_TOKEN in the server's settings, and a restart"));
    }
    let name = plan["name"].as_str().unwrap_or(id);
    say(io, format!("{name}: {:.1} GB to download, {:.0} GB free", gb(&plan["downloadBytes"]), gb(&plan["free"])));
    ask(call, Method::POST, "/api/engines/downloads", Some(json!({ "id": id })))?;
    say(io, "You can stop watching with Ctrl+C: the download goes on.");
    let mut tenths = 0;
    let last = loop {
        let all = ask(call, Method::GET, "/api/engines/downloads", None)?;
        let Some(now) = all["downloads"].as_array().into_iter().flatten().find(|d| d["id"] == id).cloned() else {
            return Err(format!("the download of {id} is not in the engines' list any more"));
        };
        match now["status"].as_str().unwrap_or("") {
            "done" => break now,
            "failed" => return Err(format!("the download failed: {}", now["error"].as_str().unwrap_or("no reason was given"))),
            "paused" | "cancelled" => return Err(format!("the download was {}. `models get {id}` goes on with it", now["status"].as_str().unwrap_or(""))),
            _ => {}
        }
        let (got, total) = (gb(&now["done"]), gb(&now["total"]));
        let at = if total > 0.0 { (got / total * 10.0) as u32 } else { 0 };
        if at > tenths {
            tenths = at;
            say(io, format!("  {}%  {got:.1} of {total:.1} GB  {:.0} MB/s", at * 10, now["speed"].as_f64().unwrap_or(0.0) / 1e6));
            let _ = io.out.flush();
        }
        std::thread::sleep(pause);
    };
    let added: Vec<&str> = last["added"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    say(io, format!("Here now: {}", if added.is_empty() { name.to_string() } else { added.join(", ") }));
    say(io, "`models` shows which one is in use, and `models use <name>` changes it.");
    Ok(())
}

fn choose(name: &str, call: Call<'_>, io: &mut Io<'_>) -> Result<(), String> {
    let chosen = ask(call, Method::GET, "/api/engines/defaults", None)?;
    let here = here(&chosen);
    // (the name in full, or the catalog's, which the name here begins with: `qwen3-4b` for `qwen3-4b-q4-k-m`)
    let catalogs = format!("{}-", name.to_ascii_lowercase().replace('.', "-"));
    let mut begins = here.iter().filter(|(_, n)| n.starts_with(&catalogs));
    let only = match (begins.next(), begins.next()) {
        (Some(one), None) => Some(one),
        _ => None,
    };
    let Some((group, name)) = here.iter().find(|(_, n)| n == name).or(only) else {
        let names: Vec<&str> = here.iter().map(|(_, n)| n.as_str()).collect();
        return Err(format!("{name:?} is not on this server. Here: {}", if names.is_empty() { "no model yet".to_string() } else { names.join(", ") }));
    };
    if chosen["defaults"][group] == **name {
        say(io, format!("{name} is in use already"));
        return Ok(());
    }
    ask(call, Method::PUT, "/api/engines/defaults", Some(json!({ "group": group, "model": name })))?;
    say(io, format!("{name} is the {} model now: the next request loads it", kind(group)));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    /// A command against a server that answers `answers` in order: its exit code, what it said, and what it asked.
    fn against(command: &Models, answers: Vec<(u16, Value)>) -> (i32, String, Vec<String>) {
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

    fn defaults() -> Value {
        json!({ "running": true, "defaults": { "llm": "small", "image": null }, "models": { "llm": ["small", "big"], "image": [] } })
    }

    #[test]
    fn the_list_says_what_is_here_and_what_can_be_had() {
        let model = |id: &str, gb: f64, more: Value| {
            let mut m = json!({ "id": id, "group": "llm", "name": id.to_uppercase(), "sizeGb": gb, "installed": false });
            m.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            m
        };
        let catalog = json!({ "running": true, "groups": [{ "id": "llm" }, { "id": "image" }], "models": [
            model("large", 20.0, json!({})), model("little", 2.5, json!({ "gated": true })), model("had", 1.0, json!({ "installed": true })), model("cannot", 1.0, json!({ "unsupported": "needs a card" })),
        ] });
        let (code, said, _) = against(&Models::List, vec![(200, defaults()), (200, catalog), (200, json!({ "running": true, "gpus": [] }))]);
        assert_eq!(code, EXIT_OK, "{said}");
        assert!(said.contains("small  (language, in use)") && said.contains("big  (language)") && said.contains("no graphics card"), "{said}");
        assert!(said.find("little").unwrap() < said.find("large").unwrap(), "the smallest first: {said}");
        assert!(said.contains("huggingface.co") && !said.contains("had ") && !said.contains("cannot") && !said.contains("pictures"), "{said}");
    }

    #[test]
    fn a_download_is_followed_to_its_end() {
        let at = |status: &str, done: f64| (200, json!({ "running": true, "downloads": [{ "id": "other", "status": "failed" }, { "id": "m-1", "status": status, "done": done, "total": 2e9, "speed": 5e7, "added": ["language model m-1"] }] }));
        let plan = (200, json!({ "id": "m-1", "name": "M 1", "gated": false, "downloadBytes": 2e9, "free": 9e10 }));
        let (code, said, asked) = against(&Models::Get("m-1".into()), vec![plan, at("queued", 0.0), at("downloading", 1e9), at("downloading", 1.01e9), at("adding", 2e9), at("done", 2e9)]);
        assert_eq!(code, EXIT_OK, "{said}");
        assert!(said.contains("2.0 GB to download, 90 GB free") && said.contains("50%  1.0 of 2.0 GB  50 MB/s") && said.contains("Here now: language model m-1"), "{said}");
        assert_eq!(said.matches("50%").count(), 1, "a line for each tenth: {said}");
        assert_eq!(asked[1], r#"POST /api/engines/downloads {"id":"m-1"}"#);
    }

    #[test]
    fn what_stops_a_download_is_said() {
        let plan = |gated: bool| (200, json!({ "name": "M", "gated": gated, "token": false, "downloadBytes": 1e9, "free": 1e10 }));
        let (code, said, asked) = against(&Models::Get("m".into()), vec![plan(true)]);
        assert!(code != EXIT_OK && said.contains("OAIY_HF_TOKEN") && asked.len() == 1, "{said}");
        let failed = json!({ "running": true, "downloads": [{ "id": "m", "status": "failed", "error": "the disk is full" }] });
        let (code, said, _) = against(&Models::Get("m".into()), vec![plan(false), (200, json!({})), (200, failed)]);
        assert!(code != EXIT_OK && said.contains("the disk is full"), "{said}");
        let (code, said, _) = against(&Models::Get("nothing".into()), vec![(404, json!({ "error": "there is no such model" }))]);
        assert!(code != EXIT_OK && said.contains("there is no such model"), "{said}");
        let (code, _, asked) = against(&Models::Get("../x?y".into()), vec![]);
        assert!(code != EXIT_OK && asked.is_empty());
        let (code, said, _) = against(&Models::List, vec![(200, json!({ "running": false }))]);
        assert!(code != EXIT_OK && said.contains("not running"), "{said}");
    }

    #[test]
    fn a_model_that_is_here_is_put_to_use() {
        let (code, said, asked) = against(&Models::Use("big".into()), vec![(200, defaults()), (200, json!({}))]);
        assert!(code == EXIT_OK && said.contains("big is the language model now"), "{said}");
        assert_eq!(asked[1], r#"PUT /api/engines/defaults {"group":"llm","model":"big"}"#);
        let several = json!({ "running": true, "defaults": { "llm": null }, "models": { "llm": ["qwen3-5-4b-q4-k-m", "qwen3-5-9b-q4-k-m"] } });
        let (_, _, asked) = against(&Models::Use("qwen3.5-9b".into()), vec![(200, several.clone()), (200, json!({}))]);
        assert_eq!(asked[1], r#"PUT /api/engines/defaults {"group":"llm","model":"qwen3-5-9b-q4-k-m"}"#, "the catalog's name");
        let (code, _, asked) = against(&Models::Use("qwen3.5".into()), vec![(200, several)]);
        assert!(code != EXIT_OK && asked.len() == 1, "one of two is not guessed");
        let (code, said, asked) = against(&Models::Use("small".into()), vec![(200, defaults())]);
        assert!(code == EXIT_OK && said.contains("already") && asked.len() == 1, "{said}");
        let (code, said, _) = against(&Models::Use("none".into()), vec![(200, defaults())]);
        assert!(code != EXIT_OK && said.contains("small, big"), "{said}");
    }
}
