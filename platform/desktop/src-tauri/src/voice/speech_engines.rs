//! What the lightweight speech engines are made of: which recogniser hears callers, and newer versions of it and of the
//! voice, taken from their own repositories without a new OAIY.
//!
//! The work itself (asking the repositories, checking what comes against the digests they publish, trying it before it is
//! used, going back) is the speech service's own, in `voice-updates.mjs`. This runs it: one thing at a time, never while a
//! call is on, and has OAIY Voice start again with what changed.

use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use super::lightweight::{self, Hears};
use super::{live_call_count, voice_error, VoiceHub};
use crate::services::registry::RegistryHandle;

/// The longest an update takes: some 36 MB on a slow line, and its trial.
const LONGEST: Duration = Duration::from_secs(20 * 60);

/// An engine is being changed, for as long as this is held. One at a time.
pub(crate) struct Changing(());

impl Changing {
    pub fn begin() -> Option<Self> {
        flag(|on| !on.swap(true, Ordering::AcqRel)).then_some(Self(()))
    }
}

impl Drop for Changing {
    fn drop(&mut self) {
        flag(|on| on.store(false, Ordering::Release));
    }
}

/// An engine is being updated: its files are not to be installed over, or taken away, meanwhile.
pub fn changing() -> bool {
    flag(|on| on.load(Ordering::Acquire))
}

/// Whether one is being changed. (Each test has its own: they run at once, in one program.)
fn flag<T>(with: impl FnOnce(&AtomicBool) -> T) -> T {
    #[cfg(not(test))]
    {
        static ON: AtomicBool = AtomicBool::new(false);
        with(&ON)
    }
    #[cfg(test)]
    {
        thread_local!(static ON: AtomicBool = const { AtomicBool::new(false) });
        ON.with(with)
    }
}

/// Run the speech service's program for `ask`, and what it says of the engines (the last line it writes).
async fn run(registry: &RegistryHandle, ask: &[&str]) -> Result<Value, String> {
    let (node, args, folder) = registry.lock().map_err(|_| "registry mutex poisoned")?.speech_program()?;
    let mut command = tokio::process::Command::new(node);
    command.args(args).args(ask).current_dir(folder);
    command.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    #[cfg(windows)]
    command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    let out = match tokio::time::timeout(LONGEST, command.output()).await {
        Ok(out) => out.map_err(|e| format!("the speech engines could not be looked at: {e}"))?,
        Err(_) => return Err("It took too long, and was stopped. What was used before still is.".into()),
    };
    let last = |bytes: &[u8]| String::from_utf8_lossy(bytes).lines().rev().map(str::trim).find(|l| !l.is_empty()).unwrap_or_default().to_string();
    if !out.status.success() {
        let why = last(&out.stderr);
        return Err(if why.is_empty() { "the speech engines could not be looked at".into() } else { why });
    }
    serde_json::from_str(&last(&out.stdout)).map_err(|_| "the speech engines gave no answer that can be read".into())
}

/// Something to do to the engines, by itself and with no call on; then OAIY Voice, where it runs, starts again with it.
/// `applied` says whether it did: a call that began meanwhile is not cut off, and what changed is used from the next start.
async fn change(hub: VoiceHub, ask: Vec<String>, hears: Option<Hears>) -> Result<Value, String> {
    let Some(_one) = Changing::begin() else {
        return Err("A speech engine is being changed already: wait for that to finish.".into());
    };
    if live_call_count() > 0 {
        return Err("Wait for the call to finish before changing the speech engines.".into());
    }
    let registry = hub.inner.engines.registry().ok_or("OAIY Voice is not on this computer")?;
    let engines = made(&registry, &ask, hears).await?;
    let applied = live_call_count() == 0;
    if applied {
        // (what changed is in place by now, whether or not the service comes back with it)
        let again = registry.lock().map_err(|_| "registry mutex poisoned")?.restart_speech();
        again.map_err(|e| format!("The change is made, but OAIY Voice did not start again: {e}"))?;
    }
    Ok(shown(engines, Some(applied)))
}

/// ...done by the speech service's program. Who hears callers is kept once that has gone well: what was answered with an
/// error is not in place when OAIY Voice starts the next time.
async fn made(registry: &RegistryHandle, ask: &[String], hears: Option<Hears>) -> Result<Value, String> {
    let ask: Vec<&str> = ask.iter().map(String::as_str).collect();
    let engines = run(registry, &ask).await?;
    if let Some(hears) = hears {
        lightweight::set_hears(hears)?;
    }
    Ok(engines)
}

fn shown(engines: Value, applied: Option<bool>) -> Value {
    json!({ "hears": lightweight::hears(), "engines": engines, "applied": applied })
}

fn answer(done: Result<Value, String>) -> Response {
    match done {
        Ok(shown) => Json(shown).into_response(),
        Err(e) => voice_error(StatusCode::BAD_REQUEST, "speech_engines", e),
    }
}

/// [`change`], gone through with even where the page that asked has been closed.
async fn changed(hub: VoiceHub, ask: Vec<String>, hears: Option<Hears>) -> Response {
    answer(tokio::spawn(change(hub, ask, hears)).await.unwrap_or_else(|e| Err(e.to_string())))
}

async fn look(hub: &VoiceHub, ask: &str) -> Response {
    let Some(registry) = hub.inner.engines.registry() else {
        return answer(Err("OAIY Voice is not on this computer".into()));
    };
    answer(run(&registry, &[ask]).await.map(|engines| shown(engines, None)))
}

/// `GET /api/voice/engines`: `{hears, engines: [{kind, name, version, shipped, updated, missing?, bytes?}]}`.
pub async fn list(State(hub): State<VoiceHub>) -> Response {
    look(&hub, "--versions").await
}

/// `POST /api/voice/engines/check`: the same, with `latest` (and its `bytes`) of each that its repository has a newer
/// version of, or `error` where that could not be asked.
pub async fn check(State(hub): State<VoiceHub>) -> Response {
    look(&hub, "--check").await
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Heard {
    hears: Hears,
}

/// `PUT /api/voice/engines {hears}`: who hears callers, from now on.
pub async fn choose(State(hub): State<VoiceHub>, Json(body): Json<Heard>) -> Response {
    changed(hub, vec!["--versions".into()], Some(body.hears)).await
}

fn known(kind: &str) -> bool {
    matches!(kind, "stt" | "tts" | "tinyasr")
}

/// `POST /api/voice/engines/:kind/update`: its newest version, or the one OAIY ships where none is here.
pub async fn update(State(hub): State<VoiceHub>, Path(kind): Path<String>) -> Response {
    if !known(&kind) {
        return voice_error(StatusCode::NOT_FOUND, "speech_engines", format!("no speech engine called {kind:?}"));
    }
    changed(hub, vec!["--update".into(), kind], None).await
}

/// `DELETE /api/voice/engines/:kind/update`: back to the version OAIY came with.
pub async fn restore(State(hub): State<VoiceHub>, Path(kind): Path<String>) -> Response {
    if !known(&kind) {
        return voice_error(StatusCode::NOT_FOUND, "speech_engines", format!("no speech engine called {kind:?}"));
    }
    changed(hub, vec!["--restore".into(), kind], None).await
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The page is told that the change was not made, so it is not: not after the next start either.
    #[tokio::test]
    async fn who_hears_stays_who_it_was_where_the_engines_cannot_be_looked_at() {
        crate::voice::voices::init(&crate::test_dirs::process_path("oaiy-network-voices"));
        let data = std::env::temp_dir().join(format!("oaiy-speech-engines-{}", uuid::Uuid::new_v4()));
        let registry = crate::services::registry::Registry::init(data.clone(), data.join("models"), Vec::new()).unwrap();
        let registry = std::sync::Arc::new(std::sync::Mutex::new(registry));
        assert_eq!(lightweight::hears(), Hears::TinyAsr);
        let refused = made(&registry, &["--versions".into()], Some(Hears::Stt)).await.unwrap_err();
        assert!(refused.contains("Choose a lightweight engine"), "{refused}");
        assert_eq!(lightweight::hears(), Hears::TinyAsr);
        std::fs::remove_dir_all(data).unwrap();
    }
}
