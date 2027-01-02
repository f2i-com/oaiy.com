//! The person's own Chrome (or Edge, Brave, ...), for the Agent to use where they chose that: a line to OAIY's extension in
//! it (`extension/`), which they load themselves and join to this OAIY with a code it shows.
//!
//! - **Only from this computer, and only that extension.** The listener is on the loopback address alone, turns away every
//!   origin but the extension's, and each side proves to the other that it has the code before a word is taken: the code
//!   itself never crosses the line ([`proof`]). It listens only while the person's Chrome is chosen and a code is given.
//! - **Nothing but the Agent's tabs.** The extension lets this side at the tabs it opened for the Agent and the one the
//!   person handed over, and at the commands those need: no cookies, no storage, no other tab.
//! - **They are signed in there**, so more is asked of them than in the Agent's own browser ([`super::browser`]).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};
use futures_util::{SinkExt, StreamExt};
use hmac::{Hmac, Mac};
use serde_json::{json, Value};
use tokio::net::{TcpListener, TcpStream};
use tokio_tungstenite::tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tokio_tungstenite::tungstenite::{http::StatusCode, Message};
use tokio_tungstenite::WebSocketStream;

use super::wire::{self, Wire};

/// Where it listens: the first that is free (`extension/link.js` has the same list).
pub const PORTS: [u16; 3] = [17971, 17961, 17951];
/// The extension's origin: its id comes from the `key` in its manifest, wherever it is loaded from.
const ORIGIN: &str = "chrome-extension://miegdjfbikmcgneildpcehhiihlnlngo";
const GREET_TIME: Duration = Duration::from_secs(10);
const MANIFEST: &[u8] = include_bytes!("extension/manifest.json");
/// The extension, as it is written where the person loads it from.
const FILES: [(&str, &[u8]); 10] = [
    ("manifest.json", MANIFEST),
    ("background.js", include_bytes!("extension/background.js")),
    ("link.js", include_bytes!("extension/link.js")),
    ("popup.html", include_bytes!("extension/popup.html")),
    ("popup.css", include_bytes!("extension/popup.css")),
    ("popup.js", include_bytes!("extension/popup.js")),
    ("icons/16.png", include_bytes!("extension/icons/16.png")),
    ("icons/32.png", include_bytes!("extension/icons/32.png")),
    ("icons/48.png", include_bytes!("extension/icons/48.png")),
    ("icons/128.png", include_bytes!("extension/icons/128.png")),
];

/// The person's browser, joined.
pub struct Line {
    pub wire: Arc<Wire>,
    /// What it calls itself: "Google Chrome".
    pub browser: String,
}

pub struct Chrome {
    /// The code's secret, in a file of its own ([`crate::secret_file`]): shown once, as it is made.
    key_file: PathBuf,
    /// The extension's files, for the browser to load.
    folder: PathBuf,
    line: Mutex<Option<Arc<Line>>>,
    /// Held while one that has shown the code is let in: one browser at a time.
    joining: tokio::sync::Mutex<()>,
    serving: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// That whoever says it has `secret`: over the numbers each side made up for this one connection, the side that speaks
/// (`who`), and the port it is on, so that what stands on one of the ports cannot pass what is said on to another.
fn proof(secret: &str, who: &str, port: u16, first: &str, second: &str) -> Option<Hmac<sha2::Sha256>> {
    let key = URL_SAFE_NO_PAD.decode(secret).ok().filter(|k| k.len() == 32)?;
    let mut mac = <Hmac<sha2::Sha256> as Mac>::new_from_slice(&key).ok()?;
    mac.update(format!("{who}\n{port}\n{first}\n{second}").as_bytes());
    Some(mac)
}

fn random() -> Result<String, String> {
    let mut bytes = [0u8; 32];
    getrandom::getrandom(&mut bytes).map_err(|e| format!("this computer gave no random numbers: {e}"))?;
    Ok(URL_SAFE_NO_PAD.encode(bytes))
}

impl Chrome {
    pub fn new(dir: &Path) -> Arc<Chrome> {
        Arc::new(Chrome { key_file: dir.join("web-chrome.key"), folder: dir.join("chrome-extension"), line: Mutex::default(), joining: Default::default(), serving: Mutex::default() })
    }

    fn secret(&self) -> Option<String> {
        std::fs::read_to_string(&self.key_file).ok().map(|k| k.trim().to_string()).filter(|k| !k.is_empty())
    }

    /// Whether a code was given to a browser.
    pub fn has_code(&self) -> bool {
        self.secret().is_some()
    }

    /// The browser that is joined now.
    pub fn line(&self) -> Option<Arc<Line>> {
        lock(&self.line).clone().filter(|l| !l.wire.is_gone())
    }

    /// A new code, and the extension written where the person's browser can load it. Whatever had the code before is let go.
    pub fn new_code(&self) -> Result<String, String> {
        self.write_out()?;
        let secret = random()?;
        crate::secret_file::write(&self.key_file, &secret).map_err(|e| format!("the code could not be kept: {e}"))?;
        self.hang_up();
        Ok(format!("oaiy-{secret}"))
    }

    /// No browser has a code from now on.
    pub fn forget(&self) -> Result<(), String> {
        match std::fs::remove_file(&self.key_file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(format!("the code could not be removed: {e}")),
            _ => {}
        }
        self.hang_up();
        Ok(())
    }

    fn hang_up(&self) {
        if let Some(line) = lock(&self.line).take() {
            line.wire.hang_up();
        }
    }

    /// Where the extension is, for the person to load: in OAIY's data, which stays where it is when OAIY is updated.
    pub fn folder(&self) -> &Path {
        &self.folder
    }

    /// The extension of this OAIY, in its folder.
    fn write_out(&self) -> Result<(), String> {
        let failed = |e: std::io::Error| format!("the extension could not be written to {}: {e}", self.folder.display());
        std::fs::create_dir_all(self.folder.join("icons")).map_err(failed)?;
        for (name, bytes) in FILES {
            let to = self.folder.join(name);
            if std::fs::read(&to).ok().as_deref() != Some(bytes) {
                std::fs::write(&to, bytes).map_err(failed)?;
            }
        }
        Ok(())
    }

    /// The version of the extension that is in this OAIY.
    pub fn version() -> String {
        serde_json::from_slice::<Value>(MANIFEST).ok().and_then(|m| m["version"].as_str().map(str::to_string)).unwrap_or_default()
    }

    /// Listen for the person's browser while `on` and a code is given, and not otherwise. The extension is there to be
    /// loaded from the moment their browser is chosen.
    pub fn serve(self: &Arc<Self>, on: bool) {
        if on {
            if let Err(e) = self.write_out() {
                log::warn!("{e}");
            }
        }
        let on = on && self.has_code();
        let mut serving = lock(&self.serving);
        if !on {
            if let Some(task) = serving.take() {
                task.abort();
            }
            self.hang_up();
        } else if serving.as_ref().is_none_or(|t| t.is_finished()) {
            if let Ok(rt) = tokio::runtime::Handle::try_current() {
                *serving = Some(rt.spawn(Arc::clone(self).listen(PORTS.to_vec())));
            }
        }
    }

    async fn listen(self: Arc<Self>, ports: Vec<u16>) {
        loop {
            for &port in &ports {
                if let Ok(listener) = TcpListener::bind(("127.0.0.1", port)).await {
                    self.accept(listener).await;
                }
            }
            // (each is another program's just now)
            log::warn!("none of the ports {ports:?} is free for the person's Chrome to join OAIY on");
            tokio::time::sleep(Duration::from_secs(30)).await;
        }
    }

    async fn accept(self: &Arc<Self>, listener: TcpListener) {
        let port = listener.local_addr().map_or(0, |a| a.port());
        let few = Arc::new(tokio::sync::Semaphore::new(4));
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                tokio::time::sleep(Duration::from_millis(200)).await;
                continue;
            };
            let Ok(turn) = Arc::clone(&few).try_acquire_owned() else { continue };
            let me = Arc::clone(self);
            tokio::spawn(async move {
                let _turn = turn;
                if let Ok(Err(e)) = tokio::time::timeout(GREET_TIME, me.greet(stream, port)).await {
                    log::info!("a browser did not join OAIY: {e}");
                }
            });
        }
    }

    async fn greet(&self, stream: TcpStream, port: u16) -> Result<(), String> {
        #[allow(clippy::result_large_err)]
        let ours = |asked: &Request, answer: Response| -> Result<Response, ErrorResponse> {
            if asked.headers().get("origin").is_some_and(|o| o.as_bytes() == ORIGIN.as_bytes()) {
                return Ok(answer);
            }
            let mut no = ErrorResponse::new(None);
            *no.status_mut() = StatusCode::FORBIDDEN;
            Err(no)
        };
        let mut socket = tokio_tungstenite::accept_hdr_async_with_config(stream, ours, Some(wire::limits())).await.map_err(|e| e.to_string())?;
        let hello = heard(&mut socket).await?;
        let theirs = hello["nonce"].as_str().filter(|n| n.len() == 43).ok_or("it did not greet as the extension does")?;
        let secret = self.secret().ok_or("no code is given to a browser")?;
        let (mine, off) = (random()?, "the code kept here is not one");
        let shown = URL_SAFE_NO_PAD.encode(proof(&secret, "oaiy", port, theirs, &mine).ok_or(off)?.finalize().into_bytes());
        say(&mut socket, json!({"nonce": mine, "proof": shown})).await?;
        let said = heard(&mut socket).await?;
        let given = said["proof"].as_str().and_then(|p| URL_SAFE_NO_PAD.decode(p).ok()).unwrap_or_default();
        if proof(&secret, "chrome", port, &mine, theirs).ok_or(off)?.verify_slice(&given).is_err() {
            say(&mut socket, json!({"refused": "code"})).await?;
            return Err("it does not have the code".into());
        }
        let _one = self.joining.lock().await;
        if self.line().is_some() {
            say(&mut socket, json!({"refused": "another"})).await?;
            return Err("another browser is joined already".into());
        }
        // (the code was changed, or this turned off, meanwhile)
        if self.secret().as_deref() != Some(secret.as_str()) {
            return Err("the code is no longer the one given".into());
        }
        say(&mut socket, json!({"ready": true, "extension": Chrome::version()})).await?;
        let browser: String = hello["browser"].as_str().unwrap_or("Chrome").chars().filter(|c| c.is_alphanumeric() || " .-".contains(*c)).take(40).collect();
        *lock(&self.line) = Some(Arc::new(Line { wire: Wire::over(socket), browser }));
        // (or just now: it is not kept)
        if self.secret().as_deref() != Some(secret.as_str()) {
            self.hang_up();
            return Err("the code is no longer the one given".into());
        }
        Ok(())
    }
}

async fn heard(socket: &mut WebSocketStream<TcpStream>) -> Result<Value, String> {
    while let Some(m) = socket.next().await {
        match m.map_err(|e| e.to_string())? {
            Message::Text(t) if t.len() < 4096 => return serde_json::from_str(&t).map_err(|e| e.to_string()),
            Message::Ping(_) | Message::Pong(_) => {}
            _ => break,
        }
    }
    Err("it hung up".into())
}

async fn say(socket: &mut WebSocketStream<TcpStream>, what: Value) -> Result<(), String> {
    socket.send(Message::Text(what.to_string())).await.map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio_tungstenite::tungstenite::client::IntoClientRequest;

    /// A line as the extension makes it, from `origin`, with `secret`: what OAIY said last, and the socket where it said yes.
    async fn join(port: u16, origin: &str, secret: &str) -> Result<(Value, WebSocketStream<TcpStream>), String> {
        let mut asked = format!("ws://127.0.0.1:{port}/").into_client_request().unwrap();
        asked.headers_mut().insert("origin", origin.parse().unwrap());
        let stream = TcpStream::connect(("127.0.0.1", port)).await.map_err(|e| e.to_string())?;
        let (mut socket, _) = tokio_tungstenite::client_async(asked, stream).await.map_err(|e| e.to_string())?;
        let mine = random().unwrap();
        say(&mut socket, json!({"hello": 1, "nonce": mine, "version": "1.0.0", "browser": "Test <b>Chrome</b>"})).await?;
        let first = heard(&mut socket).await?;
        let theirs = first["nonce"].as_str().unwrap().to_string();
        let shown = URL_SAFE_NO_PAD.decode(first["proof"].as_str().unwrap()).unwrap();
        if proof(secret, "oaiy", port, &mine, &theirs).unwrap().verify_slice(&shown).is_err() {
            return Err("not OAIY".into());
        }
        let back = URL_SAFE_NO_PAD.encode(proof(secret, "chrome", port, &theirs, &mine).unwrap().finalize().into_bytes());
        say(&mut socket, json!({"proof": back})).await?;
        Ok((heard(&mut socket).await?, socket))
    }

    /// A folder of a test's own, gone with it.
    struct Folder(PathBuf);

    impl Folder {
        fn new() -> Folder {
            let dir = std::env::temp_dir().join(format!("oaiy-chrome-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&dir).unwrap();
            Folder(dir)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    async fn listening(chrome: &Arc<Chrome>) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let chrome = Arc::clone(chrome);
        tokio::spawn(async move { chrome.accept(listener).await });
        port
    }

    #[tokio::test]
    async fn only_the_extension_with_the_code_is_let_in_and_one_at_a_time() {
        let dir = Folder::new();
        let chrome = Chrome::new(&dir.0);
        let port = listening(&chrome).await;
        let code = chrome.new_code().unwrap();
        let secret = code.strip_prefix("oaiy-").unwrap();
        assert_eq!(code.len(), 48);
        // Another page, another extension, and a program that says nothing of where it is from.
        for origin in ["http://localhost:17972", "https://example.com", "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "null"] {
            assert!(join(port, origin, secret).await.unwrap_err().contains("403"), "{origin}");
        }
        // One with another code learns from the first answer that this is not the OAIY it was joined to.
        assert_eq!(join(port, ORIGIN, &random().unwrap()).await.unwrap_err(), "not OAIY");
        assert!(chrome.line().is_none());
        let (said, _first) = join(port, ORIGIN, secret).await.unwrap();
        assert_eq!(said, json!({"ready": true, "extension": Chrome::version()}));
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(chrome.line().unwrap().browser, "Test bChromeb");
        assert_eq!(join(port, ORIGIN, secret).await.unwrap().0, json!({"refused": "another"}));
        // A new code lets the one before go, and the old one no longer opens.
        let new = chrome.new_code().unwrap();
        assert!(chrome.line().is_none() && new != code);
        assert_eq!(join(port, ORIGIN, secret).await.unwrap_err(), "not OAIY");
        let (said, _second) = join(port, ORIGIN, new.strip_prefix("oaiy-").unwrap()).await.unwrap();
        assert_eq!(said["ready"], json!(true));
        chrome.forget().unwrap();
        assert!(!chrome.has_code() && join(port, ORIGIN, secret).await.is_err());
    }

    /// What is relayed from one port to another is refused: the port is part of what each side shows.
    #[test]
    fn a_proof_is_of_its_port_its_side_and_its_numbers() {
        let (secret, a, b) = (random().unwrap(), random().unwrap(), random().unwrap());
        let of = |who: &str, port, x: &str, y: &str| proof(&secret, who, port, x, y).unwrap().finalize().into_bytes();
        let one = of("oaiy", 17971, &a, &b);
        assert_eq!(one, of("oaiy", 17971, &a, &b));
        for other in [of("oaiy", 17961, &a, &b), of("chrome", 17971, &a, &b), of("oaiy", 17971, &b, &a)] {
            assert_ne!(one, other);
        }
        assert!(proof("short", "oaiy", 1, &a, &b).is_none());
    }

    #[test]
    fn the_extension_is_written_whole_with_the_id_that_is_let_in() {
        let dir = Folder::new();
        let chrome = Chrome::new(&dir.0);
        chrome.new_code().unwrap();
        for (name, bytes) in FILES {
            assert_eq!(std::fs::read(chrome.folder().join(name)).unwrap(), bytes, "{name}");
        }
        // Every file it has is one that is written.
        let here = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/web/extension");
        let names = |d: PathBuf| std::fs::read_dir(d).unwrap().flatten().filter(|e| e.path().is_file()).count();
        assert_eq!(names(here.clone()) + names(here.join("icons")), FILES.len());
        // A browser makes the id of the key: the first half of its SHA-256, each hex digit as a letter from a to p.
        use sha2::Digest as _;
        let manifest: Value = serde_json::from_slice(MANIFEST).unwrap();
        let key = base64::engine::general_purpose::STANDARD.decode(manifest["key"].as_str().unwrap()).unwrap();
        let id: String = sha2::Sha256::digest(&key)[..16].iter().flat_map(|b| [b >> 4, b & 15]).map(|n| (b'a' + n) as char).collect();
        assert_eq!(ORIGIN, format!("chrome-extension://{id}"));
        // It asks for no site's data, and for nothing beyond what is said of it.
        assert_eq!(manifest["permissions"], json!(["alarms", "contextMenus", "debugger", "search", "storage", "tabGroups", "tabs"]));
        assert_eq!(manifest["host_permissions"], json!(["http://127.0.0.1/*"]));
        let link = std::str::from_utf8(FILES[2].1).unwrap();
        assert!(link.contains(&format!("PORTS = {PORTS:?}")));
    }
}
