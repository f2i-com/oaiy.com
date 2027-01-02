//! The worker's life and the GPU lease, through the plugin's own HTTP API with a stub worker
//! (`examples/stub-avatar-worker.rs`) and a stub of OAIY's GPU broker.

use crate::detect::PluginEnv;
use crate::engine::AvatarManager;
use crate::util::{bool_or, random_id, str_or, LogRing};
use oaiy_engine::http::{fetch, respond, serve};
use oaiy_engine::json::Json;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const PORTRAIT: &str = "data:image/png;base64,iVBORw0KGgo=";

struct Bench {
    mgr: Arc<AvatarManager>,
    dir: PathBuf,
    addr: String,
    broker: Arc<Mutex<Vec<String>>>,
    stop: Arc<AtomicBool>,
}

impl Bench {
    fn new(config: &str) -> Self {
        let dir = std::env::temp_dir().join(random_id("oaiy-avatar-life-"));
        std::fs::create_dir_all(dir.join("packs")).unwrap();
        std::fs::write(dir.join("config.json"), format!(r#"{{"models":{{"right":{{"generator":"longcat"}}}}{config}}}"#)).unwrap();
        let exe = std::env::consts::EXE_SUFFIX;
        // (in the profile's folder, which is further up from this test's program since Cargo 1.101 than before it)
        let name = format!("examples/stub-avatar-worker{exe}");
        let stub = std::env::current_exe().unwrap().ancestors().map(|dir| dir.join(&name)).find(|p| p.is_file()).unwrap_or_else(|| name.into());
        let worker = dir.join(format!("oaiy-avatar-worker{exe}"));
        std::fs::copy(&stub, &worker).unwrap_or_else(|e| panic!("{} (a full `cargo test` builds it, one test by name does not): {e}", stub.display()));

        let broker = Arc::new(Mutex::new(Vec::new()));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let broker_addr = listener.local_addr().unwrap().to_string();
        let seen = Arc::clone(&broker);
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let seen = Arc::clone(&seen);
                std::thread::spawn(move || {
                    serve(stream, |req, w| {
                        seen.lock().unwrap().push(req.route().trim_start_matches("/broker/").to_string());
                        respond(w, 200, "application/json", b"{}", true)?;
                        Ok(true)
                    })
                });
            }
        });
        let env = PluginEnv {
            plugin_dir: dir.clone(),
            data_dir: dir.clone(),
            config_root: dir.clone(),
            config_path: None,
            models_dir: None,
            engines_dir: None,
            gateway: None,
            gpu_broker: Some((broker_addr, "/broker".into(), "tok".into())),
        };
        assert_eq!(env.worker_bin(), worker, "a test never starts a real worker");
        let mgr = Arc::new(AvatarManager::new(env, Arc::new(LogRing::new(64))));
        let stop = Arc::new(AtomicBool::new(false));
        let addr = crate::spawn_http_server(Arc::clone(&mgr), String::new(), Arc::clone(&stop)).unwrap();
        Self { mgr, dir, addr, broker, stop }
    }

    fn call(&self, method: &str, path: &str, body: &str) -> (u16, Json) {
        let resp = fetch(&self.addr, method, path, &[], body.as_bytes(), Duration::from_secs(4)).unwrap_or_else(|e| panic!("{method} {path}: {e}"));
        (resp.status, Json::parse(&resp.body(1 << 20).unwrap()).unwrap())
    }

    fn flag(&self, name: &str, on: bool) {
        let file = self.dir.join(name);
        if on { std::fs::write(file, b"").unwrap() } else { let _ = std::fs::remove_file(file); }
    }

    /// What every worker was asked so far, in order.
    fn asked(&self) -> Vec<String> {
        let calls = std::fs::read_to_string(self.dir.join("calls.txt")).unwrap_or_default();
        calls.lines().filter_map(|l| l.split_once(' ')).map(|(_, op)| op.to_string()).collect()
    }

    fn wait(&self, what: &str, done: impl Fn() -> bool) {
        let start = Instant::now();
        while !done() {
            assert!(start.elapsed() < Duration::from_secs(8), "never {what}; asked {:?}, broker {:?}", self.asked(), self.broker.lock().unwrap());
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// Whether the host has the GPU back: it was taken at least once and the last word was a release.
    fn gpu_is_free(&self) -> bool {
        self.broker.lock().unwrap().last().is_some_and(|c| c == "release")
    }

    fn worker_loaded(&self) -> bool {
        bool_or(self.mgr.status().get("worker").unwrap(), "loaded", false)
    }

    fn start_bake(&self) -> String {
        let (status, job) = self.call("POST", "/v1/avatars/packs?async=1", &format!(r#"{{"portrait":"{PORTRAIT}","transparent":false,"use_tts_calibration":false}}"#));
        assert_eq!(status, 202);
        str_or(&job, "id", "").to_string()
    }

    fn job(&self, id: &str) -> Json {
        self.call("GET", &format!("/v1/avatars/packs/jobs/{id}"), "").1
    }

    fn start_live(&self) -> String {
        let (status, s) = self.call("POST", "/v1/avatars/sessions", &format!(r#"{{"portrait":"{PORTRAIT}","render_mode":"live"}}"#));
        assert_eq!(status, 200, "{}", s.to_json());
        str_or(&s, "id", "").to_string()
    }

    /// A warm worker nobody uses: a live session, started and ended.
    fn warm(&self) {
        let id = self.start_live();
        self.call("DELETE", &format!("/v1/avatars/sessions/{id}"), "");
        self.wait("ended", || self.asked().iter().any(|c| c == "end_session") && self.worker_loaded());
    }

    fn packs_on_disk(&self) -> usize {
        std::fs::read_dir(self.dir.join("packs")).unwrap().count()
    }
}

impl Drop for Bench {
    fn drop(&mut self) {
        self.flag("hold", false);
        self.stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(&self.addr);
        self.mgr.shutdown();
        for _ in 0..100 {
            if std::fs::remove_dir_all(&self.dir).is_ok() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

#[test]
fn a_bake_whose_worker_fails_gives_the_gpu_back() {
    for broken in ["fail-load", "die"] {
        let b = Bench::new("");
        b.flag(broken, true);
        let id = b.start_bake();
        b.wait("failed", || str_or(&b.job(&id), "status", "") == "failed");
        b.wait("released", || b.gpu_is_free());
        assert!(!b.worker_loaded(), "{broken}");
        assert_eq!(b.packs_on_disk(), 0, "{broken}: a failed bake leaves no half pack");
    }
    // The same for a live session.
    let b = Bench::new("");
    b.flag("fail-load", true);
    let (status, _) = b.call("POST", "/v1/avatars/sessions", &format!(r#"{{"portrait":"{PORTRAIT}","render_mode":"live"}}"#));
    assert_eq!(status, 500);
    b.wait("released", || b.gpu_is_free());
}

#[test]
fn a_finished_bake_gives_the_gpu_back_and_a_kept_worker_does_not() {
    let b = Bench::new("");
    let id = b.start_bake();
    b.wait("completed", || str_or(&b.job(&id), "status", "") == "completed");
    b.wait("released", || b.gpu_is_free());
    assert!(!b.worker_loaded());
    assert_eq!(b.packs_on_disk(), 1);
    b.warm();
    assert!(!b.gpu_is_free(), "the worker still holds the card");
    let (status, reply) = b.call("POST", "/internal/unload", "{}");
    assert_eq!((status, bool_or(&reply, "ok", false), bool_or(&reply, "unloaded", false)), (200, true, true));
    assert!(b.gpu_is_free() && !b.worker_loaded());
    // Nothing is loaded now, so there is nothing left to give back: that is not a failure.
    let (_, reply) = b.call("POST", "/internal/unload", "{}");
    assert!(bool_or(&reply, "ok", false) && bool_or(&reply, "unloaded", false), "{}", reply.to_json());
}

#[test]
fn unload_during_a_bake_answers_at_once_and_says_why_not() {
    let b = Bench::new("");
    b.flag("hold", true);
    let id = b.start_bake();
    b.wait("baking", || b.asked().iter().any(|c| c == "baking"));
    let start = Instant::now();
    let (status, reply) = b.call("POST", "/internal/unload", "{}");
    assert!(start.elapsed() < Duration::from_secs(3));
    assert_eq!((status, bool_or(&reply, "ok", true), bool_or(&reply, "busy", false)), (200, false, true));
    assert!(str_or(&reply, "error", "").contains("pack is being created"), "{}", reply.to_json());
    let (status, reply) = b.call("POST", "/v1/avatars/unload", "{}");
    assert_eq!(status, 409, "{}", reply.to_json());
    b.flag("hold", false);
    b.wait("completed", || str_or(&b.job(&id), "status", "") == "completed");
}

#[test]
fn closing_the_plugin_ends_a_worker_in_the_middle_of_a_bake() {
    let b = Bench::new("");
    b.flag("hold", true);
    b.start_bake();
    b.wait("baking", || b.asked().iter().any(|c| c == "baking"));
    let start = Instant::now();
    b.mgr.shutdown();
    assert!(start.elapsed() < Duration::from_millis(2500), "OAIY waits three seconds, then ends the plugin and leaves the worker behind");
    let beats = || std::fs::metadata(b.dir.join("beat")).map_or(0, |m| m.len());
    let before = beats();
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(beats(), before, "the worker is still running");
    b.wait("released", || b.gpu_is_free());
}

#[test]
fn a_clip_ends_the_warm_worker_first_and_a_live_session_refuses_one() {
    let b = Bench::new("");
    let clip = format!(r#"{{"portrait":"{PORTRAIT}","seconds":1}}"#);
    let live = b.start_live();
    let (status, reply) = b.call("POST", "/v1/avatars/generations", &clip);
    assert_eq!(status, 409, "{}", reply.to_json());
    b.call("DELETE", &format!("/v1/avatars/sessions/{live}"), "");
    b.wait("ended", || b.asked().iter().any(|c| c == "end_session") && b.worker_loaded());

    let (_, job) = b.call("POST", "/v1/avatars/generations", &clip);
    let path = format!("/v1/avatars/generations/{}", str_or(&job, "id", ""));
    b.wait("completed", || str_or(&b.call("GET", &path, "").1, "status", "") == "completed");
    let asked = b.asked();
    let at = |op: &str| asked.iter().position(|c| c == op).unwrap_or_else(|| panic!("no {op} in {asked:?}"));
    assert!(at("shutdown") < at("clip"), "two copies of the model do not fit: {asked:?}");
    b.wait("released", || b.gpu_is_free());
    assert!(!b.worker_loaded());
}

#[test]
fn a_cancelled_bake_stops_now_and_leaves_nothing_behind() {
    let b = Bench::new("");
    b.flag("hold", true);
    let first = b.start_bake();
    b.wait("baking", || b.asked().iter().any(|c| c == "baking"));
    let queued = b.start_bake();
    let cancel = |id: &str| b.call("DELETE", &format!("/v1/avatars/packs/jobs/{id}"), "");
    // The one still waiting never starts, and the one at work goes on.
    let (status, job) = cancel(&queued);
    assert_eq!((status, str_or(&job, "status", "")), (200, "cancelled"));
    assert_eq!(str_or(&b.job(&first), "status", ""), "running");

    let (status, job) = cancel(&first);
    assert_eq!((status, str_or(&job, "status", "")), (200, "cancelled"));
    b.wait("released", || b.gpu_is_free());
    b.wait("cleared", || b.packs_on_disk() == 0);
    std::thread::sleep(Duration::from_millis(100));
    for id in [&first, &queued] {
        assert_eq!(str_or(&b.job(id), "status", ""), "cancelled", "a cancelled job never comes back");
        assert_eq!(cancel(id).0, 409);
    }
    assert_eq!(b.asked().iter().filter(|c| *c == "bake_pack").count(), 1);
    assert_eq!(cancel("pjob_none").0, 404);
    // The next one works as usual.
    b.flag("hold", false);
    let id = b.start_bake();
    b.wait("completed", || str_or(&b.job(&id), "status", "") == "completed");
}

#[test]
fn a_worker_nobody_uses_is_let_go() {
    let b = Bench::new(r#","worker_idle_unload_secs":1"#);
    b.mgr.watch_idle_worker(Duration::from_millis(20));
    // A live session keeps its worker, however long nobody speaks.
    let id = b.start_live();
    std::thread::sleep(Duration::from_millis(1300));
    assert!(b.worker_loaded());
    b.call("DELETE", &format!("/v1/avatars/sessions/{id}"), "");
    b.wait("unloaded", || !b.worker_loaded() && b.gpu_is_free());
    assert_eq!(b.asked().last().unwrap(), "shutdown");

    let kept = Bench::new(r#","worker_idle_unload_secs":0"#);
    kept.mgr.watch_idle_worker(Duration::from_millis(20));
    kept.warm();
    std::thread::sleep(Duration::from_millis(200));
    assert!(kept.worker_loaded(), "0 keeps it until something asks for the GPU");
}

#[test]
fn a_saved_pack_plays_at_once_while_another_is_being_made() {
    let b = Bench::new("");
    let id = b.start_bake();
    b.wait("completed", || str_or(&b.job(&id), "status", "") == "completed");
    let pack = str_or(b.job(&id).get("pack").unwrap(), "id", "").to_string();
    b.flag("hold", true);
    let id = b.start_bake();
    b.wait("baking", || b.asked().iter().filter(|c| *c == "baking").count() == 2);
    let start = Instant::now();
    let (status, s) = b.call("POST", "/v1/avatars/sessions", &format!(r#"{{"pack_id":"{pack}"}}"#));
    assert_eq!(status, 200, "{}", s.to_json());
    assert!(start.elapsed() < Duration::from_secs(2));
    assert_eq!(str_or(&b.job(&id), "status", ""), "running");
}

#[test]
fn a_live_session_takes_no_file_names_as_references() {
    let b = Bench::new("");
    std::fs::write(b.dir.join("config.json"), r#"{"models":{"left":{"generator":"vidu"}}}"#).unwrap();
    let id = b.start_live();
    let refs = |path: &str, what: &str| b.call("POST", path, &format!(r#"{{"references":["{what}"],"text":"Hi."}}"#)).0;
    for path in [format!("/v1/avatars/sessions/{id}/references"), format!("/v1/avatars/sessions/{id}/speak")] {
        for name in ["portrait.png", "//server/share/a.png", "data:x"] {
            assert_eq!(refs(&path, name), 400, "{path} {name}");
        }
    }
    assert!(!b.asked().iter().any(|c| c == "set_references"));
    assert_eq!(refs(&format!("/v1/avatars/sessions/{id}/references"), PORTRAIT), 200);
    b.wait("told", || b.asked().iter().any(|c| c == "set_references"));
}

#[test]
fn a_session_that_was_ended_does_not_refuse_what_comes_next() {
    let b = Bench::new("");
    b.flag("hold-prompt", true);
    let live = b.start_live();
    // The session's worker is in the middle of something when it is ended.
    let (status, _) = b.call("POST", &format!("/v1/avatars/sessions/{live}/prompt"), r#"{"prompt":"Smile."}"#);
    assert_eq!(status, 200);
    b.wait("told", || b.asked().iter().any(|c| c == "set_prompt"));
    b.call("DELETE", &format!("/v1/avatars/sessions/{live}"), "");
    let (status, job) = b.call("POST", "/v1/avatars/generations", &format!(r#"{{"portrait":"{PORTRAIT}","seconds":1}}"#));
    assert!((200..300).contains(&status), "{}", job.to_json());
    b.flag("hold-prompt", false);
    let path = format!("/v1/avatars/generations/{}", str_or(&job, "id", ""));
    b.wait("completed", || str_or(&b.call("GET", &path, "").1, "status", "") == "completed");
    b.wait("released", || b.gpu_is_free());
}

#[test]
fn two_sessions_started_together_leave_one() {
    let b = Bench::new("");
    let id = b.start_bake();
    b.wait("completed", || str_or(&b.job(&id), "status", "") == "completed");
    let pack = str_or(b.job(&id).get("pack").unwrap(), "id", "").to_string();
    b.flag("hold-start", true);
    std::thread::scope(|s| {
        let live = s.spawn(|| b.start_live());
        b.wait("starting", || b.asked().iter().any(|c| c == "start_session"));
        let (status, played) = b.call("POST", "/v1/avatars/sessions", &format!(r#"{{"pack_id":"{pack}"}}"#));
        assert_eq!(status, 200, "{}", played.to_json());
        let (_, _, told) = b.mgr.subscribe(str_or(&played, "id", "")).unwrap();
        b.flag("hold-start", false);
        let live = live.join().unwrap();
        assert_eq!(b.call("GET", &format!("/v1/avatars/sessions/{live}"), "").0, 200);
        // Nobody can end it any more, so it is ended.
        let until = Instant::now() + Duration::from_secs(3);
        while !matches!(told.recv_timeout(Duration::from_secs(1)), Ok(crate::engine::StreamEvent::Ended(_))) {
            assert!(Instant::now() < until, "the first session goes on for ever");
        }
    });
}
