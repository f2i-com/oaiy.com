//! The dashboard in a browser, served by `oaiy-server` itself (design ACC-15): the sign-in page and the pages behind it.
//!
//! The files are the dashboard's own build for a server (`npm run build:server`), in `resources/dashboard` beside the
//! program. They hold nothing secret: everything they show comes from `/api/`, behind the guard, on the session cookie.
//!
//! - **Where.** Only at the dashboard's own name, the one host whose cookies the login sets: the public host behind a
//!   proxy (https), or `dash.oaiy.localhost` on this computer (which every browser takes to the computer it runs on, so
//!   it works through `ssh -L` too). `localhost` and `127.0.0.1` have no cookies: a page asked for there is sent on to
//!   that name. Everywhere else, a network address on a `lan` install among them, there is no page: plain HTTP over a
//!   network carries no password.
//! - **What.** The files that were there when the server started, by their exact paths, and the one page for the
//!   addresses it has ([`PAGES`]). A path is looked up, never joined to a folder, so none leads out of it.
//! - **How.** No other site can frame it, and it runs its own scripts only ([`CSP`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Router;

use crate::auth::guard::{Guard, PageHost};
use crate::auth::presets::App;

/// The addresses that are the one page: what the console and the login name (`auth::login`, `auth::console_cli`).
const PAGES: [&str; 4] = ["/", "/setup", "/login", "/auth/link"];

/// Its own scripts, styles and requests, and nothing from anywhere else. (React writes `style` attributes; pictures
/// and recordings the API answered are shown from `blob:` and `data:` addresses.)
const CSP: &str = "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self' data:; \
img-src 'self' data: blob:; media-src 'self' data: blob:; connect-src 'self'; frame-src 'self'; manifest-src 'self'; \
base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// A file kept in memory: what it is served as, and whether its name changes with what is in it.
struct File {
    kind: &'static str,
    bytes: axum::body::Bytes,
    lasting: bool,
}

struct Pages {
    files: HashMap<String, File>,
    guard: Arc<Guard>,
}

/// The folder of the pages beside this program; in a debug build, else the repository's own build of them.
pub fn folder() -> Option<PathBuf> {
    let beside = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join("resources").join("dashboard")));
    let repository = cfg!(debug_assertions).then(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("dist-server"));
    beside.into_iter().chain(repository).find(|d| d.join("index.html").is_file())
}

/// `app` with the pages in `folder`: what no route answers, and is not the API's, is looked for there.
pub fn serve_from(app: Router, folder: &Path, guard: Arc<Guard>) -> std::io::Result<Router> {
    let mut files = HashMap::new();
    read_into(&mut files, folder, "")?;
    log::info!("pages: the dashboard's {} files are served from {}", files.len(), folder.display());
    let pages = Arc::new(Pages { files, guard });
    Ok(app.fallback_service(Router::new().fallback(page).with_state(pages)))
}

/// Every file below `dir`, by the path it is asked for. (A link is not followed: what is served is what was packed.)
fn read_into(files: &mut HashMap<String, File>, dir: &Path, at: &str) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let Ok(name) = entry.file_name().into_string() else { continue };
        let path = format!("{at}/{name}");
        let what = entry.file_type()?;
        if what.is_dir() {
            read_into(files, &entry.path(), &path)?;
        } else if let (true, Some(kind)) = (what.is_file(), kind_of(&name)) {
            // (the build names what is in `assets` after its contents)
            let lasting = at.starts_with("/assets");
            files.insert(path, File { kind, bytes: std::fs::read(entry.path())?.into(), lasting });
        }
    }
    Ok(())
}

/// What a file is served as; none for one that is no part of a page (a source map, a note).
fn kind_of(name: &str) -> Option<&'static str> {
    Some(match name.rsplit_once('.')?.1 {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "webmanifest" => "application/manifest+json",
        _ => return None,
    })
}

async fn page(State(pages): State<Arc<Pages>>, req: Request) -> Response {
    let path = req.uri().path();
    let is_api = path == "/api" || path.starts_with("/api/");
    if is_api || !matches!(*req.method(), Method::GET | Method::HEAD) {
        return StatusCode::NOT_FOUND.into_response();
    }
    match pages.guard.page_host(&req) {
        Some(PageHost::App(App::Dash)) => {
            let found = pages.files.get(if PAGES.contains(&path) { "/index.html" } else { path });
            found.map_or_else(|| StatusCode::NOT_FOUND.into_response(), |f| answer(f, req.method() == Method::HEAD))
        }
        // (the page's name on this computer: `#…` stays the browser's own, so a sign-in link's code goes along)
        Some(PageHost::ThisComputer { port }) if PAGES.contains(&path) => {
            let to = format!("http://dash.oaiy.localhost:{port}{path}");
            (StatusCode::TEMPORARY_REDIRECT, [(header::LOCATION, to), (header::CACHE_CONTROL, "no-store".into())]).into_response()
        }
        _ => StatusCode::NOT_FOUND.into_response(),
    }
}

fn answer(file: &File, head: bool) -> Response {
    let mut response = Response::new(if head { Body::empty() } else { Body::from(file.bytes.clone()) });
    let headers = response.headers_mut();
    let mut set = |name: header::HeaderName, value: &'static str| headers.insert(name, HeaderValue::from_static(value));
    set(header::CONTENT_TYPE, file.kind);
    set(header::CACHE_CONTROL, if file.lasting { "public, max-age=31536000, immutable" } else { "no-cache" });
    set(header::CONTENT_SECURITY_POLICY, CSP);
    set(header::X_CONTENT_TYPE_OPTIONS, "nosniff");
    set(header::X_FRAME_OPTIONS, "DENY");
    set(header::REFERRER_POLICY, "no-referrer");
    set(header::HeaderName::from_static("cross-origin-opener-policy"), "same-origin");
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from(file.bytes.len()));
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::clock::ManualClock;
    use crate::auth::guard::GuardConfig;
    use crate::auth::mode::AccessMode;
    use crate::auth::store::AuthStore;
    use axum::extract::ConnectInfo;
    use crate::secret_file::testing::TempDir;
    use std::net::SocketAddr;
    use tower::ServiceExt;

    const PROXIED: [(&str, &str); 1] = [("OAIY_PUBLIC_URL", "https://dash.example.com")];

    /// A server with a built dashboard of three files, a note that is no part of it, and an API route of its own.
    fn server(env: &'static [(&'static str, &'static str)]) -> (Router, TempDir) {
        let dir = TempDir::new("pages");
        std::fs::create_dir_all(dir.0.join("assets")).unwrap();
        for (name, text) in [("index.html", "<title>OAIY</title>"), ("favicon.svg", "<svg/>"), ("assets/a-1.js", "1"), ("notes.txt", "mine")] {
            std::fs::write(dir.0.join(name), text).unwrap();
        }
        let clock = Arc::new(ManualClock::new(1_790_000_000_000));
        let store = Arc::new(AuthStore::memory(clock.clone()));
        let (config, _) = GuardConfig::from_env(&|n| env.iter().find(|(k, _)| *k == n).map(|(_, v)| v.to_string()), false, false, 41000);
        let guard = Arc::new(Guard::new(AccessMode::Scoped, config, store, None, None, clock));
        let app = Router::new().route("/api/health", axum::routing::get(|| async { "up" }));
        (serve_from(app, &dir.0, guard).unwrap(), dir)
    }

    async fn ask(app: &Router, method: &str, host: &str, path: &str, peer: &str, proto: Option<&str>) -> Response {
        let mut req = Request::builder().method(method).uri(path).header("host", host);
        if let Some(p) = proto {
            req = req.header("x-forwarded-proto", p).header("x-forwarded-for", "203.0.113.9");
        }
        let mut req = req.body(Body::empty()).unwrap();
        req.extensions_mut().insert(ConnectInfo(peer.parse::<SocketAddr>().unwrap()));
        app.clone().oneshot(req).await.unwrap()
    }

    const ME: &str = "127.0.0.1:50000";
    const DASH: &str = "dash.oaiy.localhost:41000";

    #[tokio::test]
    async fn the_dashboards_own_name_has_the_page_and_its_files() {
        let (app, _dir) = server(&[]);
        for path in PAGES {
            let r = ask(&app, "GET", DASH, path, ME, None).await;
            assert_eq!((r.status().as_u16(), r.headers()["content-type"].to_str().unwrap()), (200, "text/html; charset=utf-8"), "{path}");
            assert!(r.headers()["content-security-policy"].to_str().unwrap().contains("frame-ancestors 'none'"));
            assert_eq!(r.headers()["cache-control"], "no-cache");
            assert_eq!(axum::body::to_bytes(r.into_body(), 99).await.unwrap(), "<title>OAIY</title>");
        }
        let r = ask(&app, "GET", DASH, "/assets/a-1.js", ME, None).await;
        assert!(r.status().is_success() && r.headers()["cache-control"].to_str().unwrap().contains("immutable"));
        let head = ask(&app, "HEAD", DASH, "/favicon.svg", ME, None).await;
        assert_eq!((head.status().as_u16(), &head.headers()["content-length"]), (200, &HeaderValue::from(6)));
        assert!(ask(&app, "GET", DASH, "/api/health", ME, None).await.status().is_success(), "the API is answered as before");
    }

    #[tokio::test]
    async fn nothing_else_is_served() {
        let (app, _dir) = server(&[]);
        for path in ["/notes.txt", "/nothing", "/assets/", "/assets/../index.html", "/..%2findex.html", "/api", "/api/nothing", "//index.html"] {
            assert_eq!(ask(&app, "GET", DASH, path, ME, None).await.status(), 404, "{path}");
        }
        assert_eq!(ask(&app, "POST", DASH, "/", ME, None).await.status(), 404);
        // (another name, another app's, a network address; and one that claims a proxy where there is none)
        for host in ["evil.example.com", "agent.oaiy.localhost:41000", "192.168.1.5:41000"] {
            assert_eq!(ask(&app, "GET", host, "/", ME, None).await.status(), 404, "{host}");
        }
        assert_eq!(ask(&app, "GET", DASH, "/", ME, Some("https")).await.status(), 404);
    }

    #[tokio::test]
    async fn this_computers_other_names_send_a_page_on_to_it() {
        let (app, _dir) = server(&[]);
        for host in ["127.0.0.1:41000", "localhost:41000"] {
            let r = ask(&app, "GET", host, "/auth/link", ME, None).await;
            assert_eq!((r.status().as_u16(), r.headers()["location"].to_str().unwrap()), (307, "http://dash.oaiy.localhost:41000/auth/link"));
            assert_eq!(ask(&app, "GET", host, "/assets/a-1.js", ME, None).await.status(), 404);
        }
        // (through `ssh -L 9000:…`: the port is the one the browser used)
        assert_eq!(ask(&app, "GET", "127.0.0.1:9000", "/", ME, None).await.headers()["location"], "http://dash.oaiy.localhost:9000/");
    }

    #[tokio::test]
    async fn a_public_host_has_it_over_https_alone() {
        let (app, _dir) = server(&PROXIED);
        assert_eq!(ask(&app, "GET", "dash.example.com", "/", ME, Some("https")).await.status(), 200);
        for proto in [Some("http"), None] {
            assert_eq!(ask(&app, "GET", "dash.example.com", "/", ME, proto).await.status(), 404, "{proto:?}");
        }
        assert_eq!(ask(&app, "GET", "dash.example.com", "/", "203.0.113.7:1", Some("https")).await.status(), 404, "a proxy nobody named");
    }
}
