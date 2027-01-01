//! A browser of this computer's (Chrome, Edge, Brave or Chromium), started for the Agent and spoken to over its DevTools
//! protocol: the process, its clean profile, and the one socket every command goes through.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::{broadcast, mpsc, oneshot};
use tokio_tungstenite::tungstenite::{protocol::WebSocketConfig, Message};

/// A browser to start by its path, before those found: for a computer that keeps one somewhere else. Set where OAIY is
/// started, and by no request.
const NAMED: &str = "OAIY_WEB_BROWSER";
const START_TIME: Duration = Duration::from_secs(25);
const ANSWER_TIME: Duration = Duration::from_secs(30);
/// The longest thing it may say at once: a page's text, or a picture of it. Past it the socket ends, and every
/// conversation's pages with it.
const MOST_SAID: usize = 64 << 20;

/// A browser on this computer: what it is called, and its program.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub name: String,
    pub path: PathBuf,
}

/// The browser the Agent would use, if there is one.
pub fn find() -> Option<Program> {
    if let Some(path) = std::env::var_os(NAMED).map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(Program { name: path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), path });
    }
    places().into_iter().find(|(_, p)| p.is_file()).map(|(name, path)| Program { name: name.into(), path }).or_else(playwrights)
}

#[cfg(windows)]
fn places() -> Vec<(&'static str, PathBuf)> {
    let roots: Vec<PathBuf> = ["ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"].iter().filter_map(std::env::var_os).map(PathBuf::from).collect();
    let programs = [
        ("Chrome", r"Google\Chrome\Application\chrome.exe"),
        ("Edge", r"Microsoft\Edge\Application\msedge.exe"),
        ("Brave", r"BraveSoftware\Brave-Browser\Application\brave.exe"),
        ("Chromium", r"Chromium\Application\chrome.exe"),
    ];
    programs.iter().flat_map(|(name, rel)| roots.iter().map(move |r| (*name, r.join(rel)))).collect()
}

#[cfg(target_os = "macos")]
fn places() -> Vec<(&'static str, PathBuf)> {
    let mut roots = vec![PathBuf::from("/Applications")];
    roots.extend(std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Applications")));
    let programs = [
        ("Chrome", "Google Chrome.app/Contents/MacOS/Google Chrome"),
        ("Edge", "Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
        ("Brave", "Brave Browser.app/Contents/MacOS/Brave Browser"),
        ("Chromium", "Chromium.app/Contents/MacOS/Chromium"),
    ];
    programs.iter().flat_map(|(name, rel)| roots.iter().map(move |r| (*name, r.join(rel)))).collect()
}

#[cfg(not(any(windows, target_os = "macos")))]
fn places() -> Vec<(&'static str, PathBuf)> {
    let programs = [
        ("Chrome", "google-chrome"),
        ("Chrome", "google-chrome-stable"),
        ("Chromium", "chromium"),
        ("Chromium", "chromium-browser"),
        ("Edge", "microsoft-edge"),
        ("Brave", "brave-browser"),
    ];
    let paths: Vec<PathBuf> = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    programs.iter().flat_map(|(name, program)| paths.iter().map(move |d| (*name, d.join(program)))).collect()
}

/// The Chromium Playwright fetched for this user (the flows' browser), the newest: for a server with no other.
fn playwrights() -> Option<Program> {
    let (root, inside): (PathBuf, &[&str]) = if cfg!(windows) {
        (PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("ms-playwright"), &["chrome-win64/chrome.exe", "chrome-win/chrome.exe"])
    } else if cfg!(target_os = "macos") {
        (PathBuf::from(std::env::var_os("HOME")?).join("Library/Caches/ms-playwright"), &["chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing", "chrome-mac/Chromium.app/Contents/MacOS/Chromium"])
    } else {
        (PathBuf::from(std::env::var_os("HOME")?).join(".cache/ms-playwright"), &["chrome-linux64/chrome", "chrome-linux/chrome"])
    };
    let build = |p: &Path| p.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix("chromium-")).and_then(|n| n.parse::<u32>().ok());
    let mut builds: Vec<(u32, PathBuf)> = std::fs::read_dir(root).ok()?.flatten().filter_map(|e| Some((build(&e.path())?, e.path()))).collect();
    builds.sort();
    builds.iter().rev().flat_map(|(_, dir)| inside.iter().map(move |i| dir.join(i))).find(|p| p.is_file()).map(|path| Program { name: "Chromium".into(), path })
}

/// Something the browser said by itself: in which page's session (none: of the browser's own), what, and its details.
#[derive(Clone, Debug)]
pub struct Event {
    pub session: Option<String>,
    pub method: String,
    pub params: Value,
}

type Pending = Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>>;

pub struct Browser {
    /// In a window of its own on the screen.
    pub shown: bool,
    out: mpsc::UnboundedSender<Message>,
    pending: Pending,
    next: AtomicU64,
    events: broadcast::Sender<Event>,
    gone: Arc<AtomicBool>,
    child: Mutex<Option<tokio::process::Child>>,
    tree: Mutex<Option<crate::services::job_object::Tree>>,
    profile: Mutex<Option<Profile>>,
}

/// A browser's folder, deleted when this is dropped, once the browser lets go of it: also where its start was given up.
struct Profile(PathBuf);

/// Delete a browser's folder that an OAIY before this one left, in its own time: that browser may still be ending.
pub fn delete_left(folder: PathBuf) {
    drop(Profile(folder));
}

/// Delete `folder` within `most`, or not.
fn deleted(folder: &Path, most: Duration) -> bool {
    let began = std::time::Instant::now();
    loop {
        if std::fs::remove_dir_all(folder).is_ok() || !folder.exists() {
            return true;
        }
        if began.elapsed() >= most {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        let folder = std::mem::take(&mut self.0);
        if !folder.exists() {
            return;
        }
        std::thread::spawn(move || {
            // (Windows takes its time to end a browser on a busy computer: 18 seconds were seen)
            if !deleted(&folder, Duration::from_secs(90)) {
                log::warn!("the Agent's browser profile {} could not be deleted", folder.display());
            }
        });
    }
}

/// What it is started with: a profile of its own, nothing it does by itself (updates, sync, first-run pages, extensions),
/// and no way out but the one each conversation's pages are given ([`super::proxy`]): the browser's own requests go to a
/// port nothing listens on.
fn arguments(profile: &Path, shown: bool) -> Vec<String> {
    let mut args: Vec<String> = [
        "--remote-debugging-port=0",
        "--no-first-run",
        "--no-default-browser-check",
        "--no-service-autorun",
        "--disable-background-networking",
        "--disable-breakpad",
        "--disable-component-update",
        "--disable-client-side-phishing-detection",
        "--disable-default-apps",
        "--disable-domain-reliability",
        "--disable-extensions",
        "--disable-sync",
        "--disable-search-engine-choice-screen",
        "--disable-features=Translate,MediaRouter,OptimizationHints,AutofillServerCommunication,msEdgeFirstRunExperience",
        // (a page's calls to another browser would go past the proxy, and tell it this computer's addresses; the first is
        // its name now, the second what it was, which Chrome 159 takes and does not heed)
        "--webrtc-ip-handling-policy=disable_non_proxied_udp",
        "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
        "--metrics-recording-only",
        "--password-store=basic",
        "--use-mock-keychain",
        "--mute-audio",
        "--window-size=1280,900",
        "--proxy-server=http://127.0.0.1:9",
        "--proxy-bypass-list=<-loopback>",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    args.push(format!("--user-data-dir={}", profile.display()));
    if !shown {
        args.push("--headless=new".into());
    }
    args.push("about:blank".into());
    args
}

impl Browser {
    pub async fn start(program: Program, profile: PathBuf, shown: bool) -> Result<Browser, String> {
        std::fs::create_dir_all(&profile).map_err(|e| format!("the browser's folder could not be made: {e}"))?;
        let profile = Profile(profile);
        let mut cmd = tokio::process::Command::new(&program.path);
        cmd.args(arguments(&profile.0, shown)).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        #[cfg(unix)]
        cmd.process_group(0);
        let mut child = cmd.spawn().map_err(|e| format!("{} could not be started: {e}", program.name))?;
        let tree = child.id().map(crate::services::job_object::adopt_tree);
        let Some(stderr) = child.stderr.take() else { return Err("the browser could not be listened to".into()) };
        let mut lines = BufReader::new(stderr).lines();
        // It says where it listens on its error output, and what went wrong there too.
        let mut last: VecDeque<String> = VecDeque::new();
        let address = tokio::time::timeout(START_TIME, async {
            while let Ok(Some(line)) = lines.next_line().await {
                if let Some(at) = line.strip_prefix("DevTools listening on ") {
                    return Some(at.trim().to_string());
                }
                if last.len() >= 4 {
                    last.pop_front();
                }
                last.push_back(line.chars().take(300).collect());
            }
            None
        })
        .await
        .ok()
        .flatten();
        let Some(address) = address else {
            let _ = child.start_kill();
            let said = last.into_iter().filter(|l| !l.trim().is_empty()).collect::<Vec<_>>().join(" / ");
            return Err(format!("{} did not start{}", program.name, if said.is_empty() { String::new() } else { format!(": {said}") }));
        };
        // (read on, so that it never waits for its error output to be taken)
        tokio::spawn(async move { while let Ok(Some(_)) = lines.next_line().await {} });
        let limits = WebSocketConfig { max_message_size: Some(MOST_SAID), max_frame_size: Some(MOST_SAID), ..Default::default() };
        let (socket, _) = match tokio::time::timeout(START_TIME, tokio_tungstenite::connect_async_with_config(address.as_str(), Some(limits), false)).await {
            Ok(Ok(s)) => s,
            _ => {
                let _ = child.start_kill();
                return Err(format!("{} started and could not be spoken to", program.name));
            }
        };
        let (mut write, mut read) = socket.split();
        let (out, mut outgoing) = mpsc::unbounded_channel::<Message>();
        let (events, _) = broadcast::channel(1024);
        let pending = Pending::default();
        let gone = Arc::new(AtomicBool::new(false));
        tokio::spawn(async move {
            while let Some(m) = outgoing.recv().await {
                if write.send(m).await.is_err() {
                    break;
                }
            }
        });
        let (waiting, told, ended) = (Arc::clone(&pending), events.clone(), Arc::clone(&gone));
        tokio::spawn(async move {
            while let Some(Ok(m)) = read.next().await {
                let Message::Text(text) = m else { continue };
                let Ok(mut v) = serde_json::from_str::<Value>(&text) else { continue };
                if let Some(id) = v.get("id").and_then(Value::as_u64) {
                    let answer = match v.get("error") {
                        Some(e) => Err(e.get("message").and_then(Value::as_str).unwrap_or("refused").to_string()),
                        None => Ok(v.get_mut("result").map(Value::take).unwrap_or(Value::Null)),
                    };
                    if let Some(tx) = waiting.lock().unwrap_or_else(|p| p.into_inner()).remove(&id) {
                        let _ = tx.send(answer);
                    }
                } else if let Some(method) = v.get("method").and_then(Value::as_str).map(str::to_string) {
                    let session = v.get("sessionId").and_then(Value::as_str).map(str::to_string);
                    let _ = told.send(Event { session, method, params: v.get_mut("params").map(Value::take).unwrap_or(Value::Null) });
                }
            }
            // Ended, by itself or by the person who closed its window: who waits is told.
            ended.store(true, Ordering::SeqCst);
            waiting.lock().unwrap_or_else(|p| p.into_inner()).clear();
            let _ = told.send(Event { session: None, method: "gone".into(), params: Value::Null });
        });
        let browser = Browser { shown, out, pending, next: AtomicU64::new(1), events, gone, child: Mutex::new(Some(child)), tree: Mutex::new(tree), profile: Mutex::new(Some(profile)) };
        browser.call(None, "Target.setDiscoverTargets", json!({"discover": true})).await?;
        Ok(browser)
    }

    pub fn is_gone(&self) -> bool {
        self.gone.load(Ordering::SeqCst)
    }

    pub fn events(&self) -> broadcast::Receiver<Event> {
        self.events.subscribe()
    }

    /// A command, in a page's `session` or to the browser itself, and what it answered.
    pub async fn call(&self, session: Option<&str>, method: &str, params: Value) -> Result<Value, String> {
        if self.is_gone() {
            return Err(CLOSED.into());
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap_or_else(|p| p.into_inner()).insert(id, tx);
        let mut asked = json!({"id": id, "method": method, "params": params});
        if let Some(s) = session {
            asked["sessionId"] = json!(s);
        }
        if self.out.send(Message::Text(asked.to_string())).is_err() {
            return Err(CLOSED.into());
        }
        match tokio::time::timeout(ANSWER_TIME, rx).await {
            Ok(Ok(answer)) => answer,
            Ok(Err(_)) => Err(CLOSED.into()),
            Err(_) => {
                self.pending.lock().unwrap_or_else(|p| p.into_inner()).remove(&id);
                Err("the page does not answer: it may be busy, or stuck".into())
            }
        }
    }
}

pub const CLOSED: &str = "the browser was closed";

impl Browser {
    /// End it now.
    fn kill(&self) {
        if let Some(mut child) = self.child.lock().unwrap_or_else(|p| p.into_inner()).take() {
            #[cfg(unix)]
            if let Some(pid) = child.id() {
                // (its renderers are in the group it was started as the head of)
                unsafe { libc::kill(-(pid as i32), libc::SIGKILL) };
            }
            let _ = child.start_kill();
        }
        drop(self.tree.lock().unwrap_or_else(|p| p.into_inner()).take());
    }

    /// End it and delete its folder before this returns, for an OAIY that is closing: no thread of its own is left to.
    pub fn end(&self) {
        self.kill();
        if let Some(profile) = self.profile.lock().unwrap_or_else(|p| p.into_inner()).take() {
            deleted(&profile.0, Duration::from_secs(3));
        }
    }
}

impl Drop for Browser {
    fn drop(&mut self) {
        self.kill();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_started_signed_out_in_a_profile_of_its_own_with_no_way_out_but_the_one_it_is_given() {
        let args = arguments(Path::new("/tmp/p1"), false);
        for needed in ["--user-data-dir=/tmp/p1", "--headless=new", "--remote-debugging-port=0", "--disable-sync", "--disable-extensions", "--proxy-server=http://127.0.0.1:9", "--proxy-bypass-list=<-loopback>", "--webrtc-ip-handling-policy=disable_non_proxied_udp"] {
            assert!(args.iter().any(|a| a == needed), "{needed}");
        }
        // Nothing that hides what it is, or that weakens it.
        for never in ["--no-sandbox", "--disable-web-security", "--ignore-certificate-errors", "--user-agent", "--disable-blink-features"] {
            assert!(!args.iter().any(|a| a.starts_with(never)), "{never}");
        }
        assert!(!arguments(Path::new("/tmp/p1"), true).iter().any(|a| a.starts_with("--headless")));
    }
}
