//! The Agent's way to the web: a page read as text ([`net`]), a search ([`search`]), and a real browser it drives
//! ([`browser`]), for a model that is asked about something it was never taught, or that has changed since.
//!
//! What holds for all three:
//!
//! - **Nothing of this computer's or its network's.** Every address is resolved here, checked, and connected to as it was
//!   checked; a redirect, a picture on a page and a socket a page opens are each checked the same ([`net::resolve`],
//!   [`proxy`]). A page that says "now open 192.168.1.1" gets nowhere.
//! - **The Agent's `/internet` rules are kept here too** ([`net::Gate`]), for what a page loads by itself.
//! - **The browser is nobody's.** It runs signed out, in a profile made for the one conversation and deleted with it. It
//!   fills no password, card or file box, saves no download, and a form with the person's details in it is sent only when
//!   the person said so ([`browser`]). Or it is the person's own Chrome, where they chose that and joined it ([`chrome`]):
//!   they are then asked before each site, and before a press that does something in their name.
//! - **A site that turns automated readers away is taken at its word.** A bot check is said as what it is; nothing here
//!   answers one, or dresses up as a person's browser to avoid it.

pub mod browser;
mod cdp;
pub mod chrome;
pub mod net;
mod proxy;
pub mod routes;
pub mod search;
mod wire;

use std::path::PathBuf;
use std::sync::{Arc, OnceLock, RwLock};

use serde::{Deserialize, Serialize};

/// What the owner chose (Agent, Settings): kept in `web.json`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Settings {
    /// Their own SearXNG's address, searched instead of DuckDuckGo. The one address here that may be on their network.
    pub searxng: String,
    /// The Agent's browser in a window they can watch, where there is a screen.
    pub show_browser: bool,
    /// The person's own Chrome, joined to OAIY, rather than a clean browser of the Agent's own.
    pub chrome: bool,
}

pub struct Web {
    file: PathBuf,
    /// The owner's key for Brave's search, in a file of its own ([`crate::secret_file`]): said to nobody.
    key_file: PathBuf,
    settings: RwLock<Settings>,
    /// When DuckDuckGo last asked that a person answer it: it is left alone for a while then.
    pub(crate) refused: std::sync::Mutex<Option<std::time::Instant>>,
    pub(crate) browser: browser::Browsers,
    pub(crate) chrome: Arc<chrome::Chrome>,
}

static SHARED: OnceLock<Arc<Web>> = OnceLock::new();

/// Open the settings in `dir`, once, and clear what a browser left there when OAIY last ended without closing it.
pub fn init(dir: &std::path::Path) {
    SHARED.get_or_init(|| {
        let web = Web::open(dir);
        web.chrome.serve(web.settings().chrome);
        Arc::new(web)
    });
}

pub fn shared() -> Option<Arc<Web>> {
    SHARED.get().cloned()
}

/// OAIY is closing: end the Agent's browser, and delete what it kept.
pub fn stop() {
    if let Some(web) = SHARED.get() {
        web.browser.stop();
    }
}

impl Web {
    pub fn open(dir: &std::path::Path) -> Web {
        let file = dir.join("web.json");
        let settings = std::fs::read(&file).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        Web { file, key_file: dir.join("web-search.key"), settings: RwLock::new(settings), refused: Default::default(), browser: browser::Browsers::new(dir.join("web-browser")), chrome: chrome::Chrome::new(dir) }
    }

    pub fn settings(&self) -> Settings {
        self.settings.read().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// The browser for what is asked: the person's own, where they chose it and somebody is there to be asked.
    pub(crate) fn browser_for(&self, attended: bool, can_show: bool) -> Result<browser::Use, String> {
        let settings = self.settings();
        if !(settings.chrome && attended) {
            return Ok(browser::Use::Own { show: can_show && settings.show_browser });
        }
        self.chrome.line().map(browser::Use::Theirs).ok_or_else(|| "the person chose their own Chrome for you to use, and it is not connected to OAIY now. Ask them to open Chrome and look at its OAIY button, or to choose a browser of your own in OAIY's Settings, Agent".into())
    }

    pub(crate) fn brave_key(&self) -> Option<String> {
        std::fs::read_to_string(&self.key_file).ok().map(|k| k.trim().to_string()).filter(|k| !k.is_empty())
    }

    /// Keep `new`, checked (what is wrong with it otherwise), and `brave_key` where one is given (empty: none from now on).
    pub fn set(&self, mut new: Settings, brave_key: Option<&str>) -> Result<Settings, String> {
        new.searxng = new.searxng.trim().trim_end_matches('/').to_string();
        if !new.searxng.is_empty() {
            search::searxng_base(&new.searxng)?;
        }
        match brave_key.map(str::trim) {
            None => {}
            Some("") => match std::fs::remove_file(&self.key_file) {
                Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(format!("the key could not be removed: {e}")),
                _ => {}
            },
            Some(key) if key.len() > 200 || !key.bytes().all(|b| b.is_ascii_graphic()) => return Err("that is not a key as Brave gives one".into()),
            Some(key) => crate::secret_file::write(&self.key_file, key).map_err(|e| format!("the key could not be kept: {e}"))?,
        }
        let value = serde_json::to_value(&new).map_err(|e| e.to_string())?;
        crate::control::write_atomic(&self.file, &value)?;
        *self.settings.write().unwrap_or_else(|p| p.into_inner()) = new.clone();
        self.chrome.serve(new.chrome);
        Ok(new)
    }
}
