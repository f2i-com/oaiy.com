//! Leases: one holder at a time for a job several pages could each do.
//!
//! Every OAIY page follows the same event ring, so without this two of them
//! (OAIY's own window and the app open in a browser tab) would both answer the
//! same text message. A page that answers holds the `answer-texts` lease and
//! renews it while it runs; a page that does not hold it leaves the job alone.
//! OAIY's own window asks with `prefer`, and takes the lease over.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::extract::Path;
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::Json;
use serde::Deserialize;
use serde_json::json;

/// The longest a lease is granted for: a holder that stops renewing loses it this soon.
const MAX_TTL_MS: u64 = 120_000;

#[derive(Clone, Debug, PartialEq)]
pub struct Lease {
    pub holder: String,
    pub expires_at_ms: u64,
}

static LEASES: Mutex<Option<HashMap<String, Lease>>> = Mutex::new(None);
static CLOCK_EPOCH: OnceLock<Instant> = OnceLock::new();

/// Monotonic milliseconds since this process's first lease check, immune to NTP/DST/clock jumps.
fn now_ms() -> u64 {
    CLOCK_EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn wall_now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Take or renew `name` for `holder`: granted when it is free, expired, already
/// the holder's, or `prefer` is set (taken over). Returns the lease as it now stands.
pub fn take(leases: &mut HashMap<String, Lease>, name: &str, holder: &str, ttl_ms: u64, prefer: bool, now: u64) -> (bool, Lease) {
    let ttl = ttl_ms.clamp(1_000, MAX_TTL_MS);
    let free = match leases.get(name) {
        None => true,
        Some(l) => l.holder == holder || l.expires_at_ms <= now,
    };
    if free || prefer {
        let lease = Lease { holder: holder.to_string(), expires_at_ms: now + ttl };
        leases.insert(name.to_string(), lease.clone());
        (true, lease)
    } else {
        (false, leases[name].clone())
    }
}

/// Who holds `name` now (None when no one does, or their lease lapsed).
pub fn holder(name: &str) -> Option<String> {
    let guard = LEASES.lock().unwrap_or_else(|e| e.into_inner());
    let lease = guard.as_ref()?.get(name)?;
    (lease.expires_at_ms > now_ms()).then(|| lease.holder.clone())
}

/// Let go of `names`, whoever holds them (their module was turned off). The names let go.
pub fn drop_for(leases: &mut HashMap<String, Lease>, names: &[&str]) -> Vec<String> {
    names.iter().filter(|n| leases.remove(**n).is_some()).map(|n| n.to_string()).collect()
}

/// Let go of `names` on this desktop: a module turned off takes its leases with it.
pub fn drop_names(names: &[&str]) {
    let mut guard = LEASES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(leases) = guard.as_mut() {
        for name in drop_for(leases, names) {
            log::info!("lease {name} let go: its module is off");
        }
    }
}

/// Give `name` up, if `holder` has it.
pub fn release(leases: &mut HashMap<String, Lease>, name: &str, holder: &str) -> bool {
    if leases.get(name).is_some_and(|l| l.holder == holder) {
        leases.remove(name);
        true
    } else {
        false
    }
}

/// Who was last told that a lease is another's: (lease, asker) and whose it was. A page that is refused asks again every
/// ten seconds for as long as it is open, and each time was a warning in the log: six a minute, a tab, that said nothing new.
#[derive(Default)]
struct Refusals(HashMap<(String, String), String>);

impl Refusals {
    /// The most kept (a page's name is new each time it loads): past it, all are forgotten and said once more.
    const MOST: usize = 200;

    /// Whether refusing `asker` the lease `name` for `why` (its holder, or the module that is off) is news: said the
    /// first time, and again when who has it changed.
    fn is_news(&mut self, name: &str, asker: &str, why: &str) -> bool {
        let key = (name.to_string(), asker.to_string());
        if self.0.get(&key).is_some_and(|before| before == why) {
            return false;
        }
        if self.0.len() >= Self::MOST {
            self.0.clear();
        }
        self.0.insert(key, why.to_string());
        true
    }

    /// `asker` was granted it: a refusal after this is news.
    fn granted(&mut self, name: &str, asker: &str) {
        self.0.remove(&(name.to_string(), asker.to_string()));
    }
}

fn refusals() -> std::sync::MutexGuard<'static, Refusals> {
    static REFUSALS: OnceLock<Mutex<Refusals>> = OnceLock::new();
    REFUSALS.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TakeLease {
    holder: String,
    #[serde(default)]
    ttl_ms: Option<u64>,
    #[serde(default)]
    prefer: bool,
    /// Give it up rather than take it.
    #[serde(default)]
    release: bool,
}

fn valid_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 64 && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
}

/// `POST /api/bridge/leases/:name {holder, ttlMs?, prefer?, release?}` →
/// `{name, granted, holder, expiresAtMs}`.
pub async fn take_lease(Path(name): Path<String>, Json(body): Json<TakeLease>) -> axum::response::Response {
    if !valid_name(&name) || body.holder.is_empty() || body.holder.len() > 200 {
        return (StatusCode::BAD_REQUEST, Json(json!({"error": {"code": "invalid_request", "message": "a lease name (letters, digits, - _ .) and a holder"}}))).into_response();
    }
    // A module's lease (answering calls or texts: the phone's) is not granted while the module is off.
    if let Some(module) = crate::modules::lease_module(&name) {
        if !body.release && !crate::modules::is_enabled(module.id) {
            if refusals().is_news(&name, &body.holder, module.id) {
                log::info!("lease {name} refused for {}: module {} is disabled", body.holder, module.id);
            }
            return crate::modules::disabled_response(module.id);
        }
    }
    let mut guard = LEASES.lock().unwrap_or_else(|e| e.into_inner());
    let leases = guard.get_or_insert_with(HashMap::new);
    if body.release {
        let released = release(leases, &name, &body.holder);
        drop(guard);
        if released {
            log::info!("lease {name} released by {}", body.holder);
        }
        if name == crate::agent_tasks::ANSWER_TASKS {
            crate::agent_tasks::page_closed(&body.holder);
        }
        return (StatusCode::OK, Json(json!({"name": name, "released": released}))).into_response();
    }
    if name == crate::agent_tasks::ANSWER_TASKS {
        crate::agent_tasks::page_asked(&body.holder);
    }
    let now = now_ms();
    let prior_active_holder = leases
        .get(&name)
        .filter(|l| l.expires_at_ms > now)
        .map(|l| l.holder.clone());
    let ttl_ms = body.ttl_ms.unwrap_or(30_000);
    let (granted, lease) = take(leases, &name, &body.holder, ttl_ms, body.prefer, now);
    let remaining_ms = lease.expires_at_ms.saturating_sub(now);
    let wall_expires_at_ms = wall_now_ms().saturating_add(remaining_ms);
    if granted && prior_active_holder.as_deref() != Some(lease.holder.as_str()) {
        log::info!(
            "lease {name} granted to {} (ttl {} ms{})",
            lease.holder,
            remaining_ms,
            if prior_active_holder.is_some() { ", taken over" } else { "" },
        );
    }
    if granted {
        refusals().granted(&name, &body.holder);
    } else if refusals().is_news(&name, &body.holder, &lease.holder) {
        log::info!("lease {name} not given to {}: {} has it", body.holder, lease.holder);
    }
    (StatusCode::OK, Json(json!({"name": name, "granted": granted, "holder": lease.holder, "expiresAtMs": wall_expires_at_ms}))).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_holder_at_a_time_until_it_lapses_or_is_taken_over() {
        let mut l = HashMap::new();
        assert!(take(&mut l, "answer-texts", "tab", 30_000, false, 1_000).0);
        // Another page is refused while the first holds it…
        let (granted, lease) = take(&mut l, "answer-texts", "window", 30_000, false, 2_000);
        assert!(!granted);
        assert_eq!(lease.holder, "tab");
        // …the holder renews it…
        assert!(take(&mut l, "answer-texts", "tab", 30_000, false, 20_000).0);
        // …it lapses when not renewed…
        assert!(take(&mut l, "answer-texts", "window", 30_000, false, 60_000).0);
        // …and OAIY's own window takes it over when it prefers to.
        assert!(take(&mut l, "answer-texts", "tab", 30_000, false, 61_000).0 == false);
        assert!(take(&mut l, "answer-texts", "tab", 30_000, true, 62_000).0);
        assert!(release(&mut l, "answer-texts", "tab"));
        assert!(!release(&mut l, "answer-texts", "tab"));
    }

    #[test]
    fn a_page_refused_again_and_again_is_said_once() {
        let mut r = Refusals::default();
        assert!(r.is_news("answer-texts", "tab", "window"));
        assert!(!r.is_news("answer-texts", "tab", "window"), "ten seconds later, nothing new");
        assert!(r.is_news("answer-calls", "tab", "window"), "another lease");
        assert!(r.is_news("answer-texts", "tab two", "window"), "another page");
        assert!(r.is_news("answer-texts", "tab", "window two"), "another holder");
        r.granted("answer-texts", "tab");
        assert!(r.is_news("answer-texts", "tab", "window two"), "it had it in between");
        for n in 0..3 * Refusals::MOST {
            r.is_news("answer-texts", &format!("page {n}"), "window");
        }
        assert!(r.0.len() <= Refusals::MOST, "a page's name is new each time it loads: not kept for ever");
    }

    #[test]
    fn turning_the_phone_off_frees_its_leases() {
        let mut l = HashMap::new();
        assert!(take(&mut l, "answer-calls", "window", 30_000, false, 1_000).0);
        assert!(take(&mut l, "answer-texts", "tab", 30_000, false, 1_000).0);
        assert!(take(&mut l, "answer-tasks", "window", 30_000, false, 1_000).0);
        let phone = crate::modules::def(crate::modules::PHONE).unwrap();
        let mut freed = drop_for(&mut l, phone.leases);
        freed.sort();
        assert_eq!(freed, vec!["answer-calls", "answer-texts"]);
        assert!(l.contains_key("answer-tasks"), "flows' tasks are core: kept");
        // Free now: the next page to ask (once the phone is back) gets them at once.
        assert!(take(&mut l, "answer-calls", "tab", 30_000, false, 2_000).0);
    }

    async fn ask(name: &str, holder: &str, release: bool) -> (StatusCode, serde_json::Value) {
        let body = TakeLease { holder: holder.into(), ttl_ms: Some(30_000), prefer: false, release };
        let resp = take_lease(Path(name.to_string()), Json(body)).await;
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), 1 << 16).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null))
    }

    #[tokio::test]
    async fn a_lease_of_a_turned_off_module_is_not_granted() {
        let holder = format!("test-{}", std::process::id());
        {
            let _off = crate::modules::test_gate::enable(&[]);
            let (status, body) = ask("answer-calls", &holder, false).await;
            assert_eq!(status, StatusCode::CONFLICT);
            assert_eq!(body["error"]["code"], "module_disabled");
            let (status, _) = ask("answer-texts", &holder, false).await;
            assert_eq!(status, StatusCode::CONFLICT);
            // A core lease is granted whatever is off, and letting go is always allowed.
            let (status, body) = ask("answer-tasks", &holder, false).await;
            assert_eq!((status, body["granted"].clone()), (StatusCode::OK, serde_json::json!(true)));
            assert_eq!(crate::agent_tasks::times_asked(&holder), 1, "the page is heard: it is there");
            let (status, _) = ask("answer-calls", &holder, true).await;
            assert_eq!(status, StatusCode::OK);
        }
        let _on = crate::modules::test_gate::enable(&[crate::modules::PHONE]);
        let (status, body) = ask("answer-calls", &holder, false).await;
        assert_eq!((status, body["granted"].clone()), (StatusCode::OK, serde_json::json!(true)));
        ask("answer-calls", &holder, true).await;
        ask("answer-tasks", &holder, true).await;
        assert_eq!(crate::agent_tasks::times_asked(&holder), 1, "letting go is not asking");
    }

    #[test]
    fn a_lease_lasts_at_most_two_minutes() {
        let mut l = HashMap::new();
        let (_, lease) = take(&mut l, "x", "a", 10_000_000, false, 0);
        assert_eq!(lease.expires_at_ms, MAX_TTL_MS);
        assert!(!valid_name("a/b"));
        assert!(valid_name("answer-texts"));
    }
}
