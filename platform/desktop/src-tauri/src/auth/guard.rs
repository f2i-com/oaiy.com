//! Guard v2: the request pipeline of the design (3.5), keyed on `(Method, MatchedPath)`.
//!
//! One guard decides every request in one of two ways, by the access mode:
//!
//! - `scoped` and `shadow`: the new pipeline for every route.
//! - `legacy`: the new pipeline for the routes the access model adds (the rows of the table with
//!   `since: 2`), and today's `origin_guard`, unchanged, for every other request, including a request
//!   for a route that does not exist. See [`Guard::claims`]. Nothing about a route that existed before
//!   the model changes in this mode: not its status, not its body, not its headers.
//!
//! The pipeline, in order (an in-process request, one made by code in this process with no socket, has
//! no `Host`, no peer and no `Origin`, so the steps that read them are skipped for it):
//!
//! 0. on a proxy-only listener, a peer that is neither a trusted proxy nor this machine: `403
//!    direct_access_refused`, for any method and any path (`GET`/`HEAD /api/health` alone is let by);
//! 1. a method other than `GET HEAD POST PUT PATCH DELETE OPTIONS`: `405`;
//! 2. `Host` not in the allow-list: `421 misdirected_host` (except `GET`/`HEAD /api/health`);
//! 3. the effective client address (trusted proxies);
//! 4. a forwarded header on a local install: `421 proxy_detected`; a bearer from a public address on a
//!    LAN listener: `403 plaintext_from_public_address`; the channel (`X-Forwarded-Proto`: the last entry
//!    of the header, across its lines, as for `X-Forwarded-For`);
//! 5. `OPTIONS`: public (the CORS layer answers it, once the steps above, which it asks the guard for
//!    before it answers a preflight, `Guard::refuses_before_a_preflight`, have let it by: `OPTIONS
//!    /api/health` is the one path it does not ask about, which stays what it was);
//! 6. classify `(Method, MatchedPath)`; a route with no row is `403 unclassified_route`;
//! 7. the credential: `Authorization: Bearer`, strictly parsed (`400 bad_request`);
//! 8. the failed-bearer throttle (`429`), before any lookup;
//! 9. verify: the environment token (the `cli` preset), or a token of the grammar from the store; the
//!    kind rules (`desk`, `run` and `con` only from a direct loopback peer) and the origin binding;
//! 10. authorize by class and mode (`403 insufficient_scope`, `403 elevation_required`, ...);
//! 11. the principal goes on the request as an extension and the handler runs;
//! 12. `Cache-Control: no-store` and `X-Content-Type-Options: nosniff` on the answer.
//!
//! Credentials that are not credentials here, and fail closed: the process-wide internal token and a
//! legacy `oaiypat_<64 hex>` pairing token do not authenticate (`401 token_invalid`); the migration of the
//! latter into the store is a later step. A flow's process is given a credential of its own in these
//! modes in place of the former (`auth::runtime::run_credential`).

use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use axum::extract::{ConnectInfo, MatchedPath, Request};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};

use super::audit::AuditLog;
use super::bearer_throttle::{BearerThrottle, ThrottleFile};
use super::clientip::{client_ip, ClientIp, TrustedProxies};
use super::clock::Clock;
use super::exposure_checks::{forwarded_header, is_loopback, is_public_address};
use super::host::{
    channel, expected_origin, forwarded_proto, Channel, HostClass, HostName, HostPolicy,
    ProxyMisconfigured,
};
use super::mode::{AccessMode, Exposure};
use super::presets::App;
use super::principal::{ControlLevel, Principal, PrincipalKind};
use super::routes::{
    lookup, pattern_existed_before, pattern_is_public, route_class, Class, DeskRole, Verb,
};
use super::scopes::{is_auth_scope, is_dangerous, is_reserved};
use super::store::{AuthError, AuthStore};
use super::token;

/// The methods the API serves.
fn is_served_method(m: &Method) -> bool {
    matches!(
        *m,
        Method::GET
            | Method::HEAD
            | Method::POST
            | Method::PUT
            | Method::PATCH
            | Method::DELETE
            | Method::OPTIONS
    )
}

/// Who a request came from at the socket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Peer {
    Socket(SocketAddr),
    /// Made by code in this process with no socket (the control tools' calls through the router).
    InProcess,
}

impl Peer {
    pub fn ip(self) -> Option<IpAddr> {
        match self {
            Peer::Socket(a) => Some(a.ip()),
            Peer::InProcess => None,
        }
    }

    pub fn is_loopback(self) -> bool {
        self.ip().is_some_and(is_loopback)
    }
}

/// What the guard learned about a request, put on it for the handlers (`GET /api/auth/info` says it back).
#[derive(Clone, Debug)]
pub struct RequestInfo {
    pub peer: Peer,
    /// The effective client address, as text.
    pub client_ip: String,
    /// The throttle's key for it.
    pub client_key: String,
    pub via_trusted_proxy: bool,
    /// `https` when a trusted proxy said so, else `http`.
    pub proto: &'static str,
    /// The `Host` as the server understood it.
    pub host: String,
    pub host_class: Option<HostClass>,
    pub channel: Channel,
}

/// Where a page (not the API) was asked for ([`Guard::page_host`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageHost {
    /// The host of one of the apps: its own public name behind the proxy, or its name on this computer.
    App(App),
    /// `localhost` or an address of this computer, at the port the browser used (an `ssh -L` may give it another).
    ThisComputer { port: u16 },
}

/// What `GET /api/health` adds to its answer (`access` and `storage`), put on every request by the guard.
#[derive(Clone, Copy, Debug)]
pub struct HealthExtras {
    pub access: &'static str,
    pub storage: &'static str,
}

// ---- the answer to a refused request ----------------------------------------------------------

/// A request refused: `{"error":{"code","message"}}` and, next to it, whatever the code adds.
#[derive(Clone, Debug)]
pub struct Denial {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
    pub extra: Vec<(&'static str, Value)>,
    pub headers: Vec<(&'static str, String)>,
    /// The noise event this refusal is counted as, if it is counted.
    pub noise: Option<&'static str>,
}

impl Denial {
    pub fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Denial {
        Denial {
            status,
            code,
            message: message.into(),
            extra: Vec::new(),
            headers: Vec::new(),
            noise: None,
        }
    }

    fn with(mut self, key: &'static str, value: Value) -> Denial {
        self.extra.push((key, value));
        self
    }

    fn header(mut self, name: &'static str, value: String) -> Denial {
        self.headers.push((name, value));
        self
    }

    fn counted(mut self, event: &'static str) -> Denial {
        self.noise = Some(event);
        self
    }

    pub fn bad_request(message: impl Into<String>) -> Denial {
        Denial::new(StatusCode::BAD_REQUEST, "bad_request", message)
    }

    pub fn invalid_request(message: impl Into<String>) -> Denial {
        Denial::new(StatusCode::BAD_REQUEST, "invalid_request", message)
    }

    pub fn auth_required() -> Denial {
        Denial::new(
            StatusCode::UNAUTHORIZED,
            "auth_required",
            "This route needs a credential.",
        )
        .header("www-authenticate", "Bearer realm=\"oaiy\"".into())
    }

    /// No owner login exists yet (design 4.7.1): the answer of an install in setup-only mode.
    pub fn setup_required() -> Denial {
        Denial::new(
            StatusCode::UNAUTHORIZED,
            "setup_required",
            "No owner login exists yet: run `oaiy-server auth setup-code` on the server, or `oaiy-server auth init`.",
        )
        .header("www-authenticate", "Bearer realm=\"oaiy\"".into())
    }

    /// From a credential that was presented and was not accepted.
    pub fn from_auth_error(e: &AuthError) -> Denial {
        let status = StatusCode::UNAUTHORIZED;
        let message = match e {
            AuthError::Invalid => "The credential is not valid.",
            AuthError::Expired => "The credential has expired.",
            AuthError::Revoked { .. } => "The credential has been revoked.",
            AuthError::SessionEnded { .. } => "The session has ended.",
        };
        let mut d = Denial::new(status, e.code(), message).header(
            "www-authenticate",
            "Bearer realm=\"oaiy\", error=\"invalid_token\"".into(),
        );
        if let Some(reason) = e.reason() {
            d = d.with("reason", json!(reason));
        }
        d
    }

    pub fn insufficient_scope(required: &str) -> Denial {
        Denial::new(
            StatusCode::FORBIDDEN,
            "insufficient_scope",
            format!("This credential does not hold {required}."),
        )
        .with("required", json!(required))
        .header(
            "www-authenticate",
            format!("Bearer realm=\"oaiy\", error=\"insufficient_scope\", scope=\"{required}\""),
        )
    }

    pub fn elevation_required() -> Denial {
        Denial::new(
            StatusCode::FORBIDDEN,
            "elevation_required",
            "Confirm with your password first.",
        )
        .with("elevate", json!("/api/auth/elevate"))
    }

    pub fn origin_mismatch(message: impl Into<String>) -> Denial {
        Denial::new(StatusCode::FORBIDDEN, "origin_mismatch", message).counted("auth.denied")
    }

    pub fn unclassified_route() -> Denial {
        Denial::new(
            StatusCode::FORBIDDEN,
            "unclassified_route",
            "This route has no access rule, so it is refused.",
        )
        .counted("auth.denied")
    }

    pub fn misdirected_host() -> Denial {
        Denial::new(
            StatusCode::MISDIRECTED_REQUEST,
            "misdirected_host",
            "This server does not answer to that Host.",
        )
        .counted("auth.denied")
    }

    pub fn proxy_detected() -> Denial {
        Denial::new(StatusCode::MISDIRECTED_REQUEST, "proxy_detected", "A forwarded header reached an install that is not behind a proxy: set OAIY_PUBLIC_URL.").counted("auth.denied")
    }

    /// A connection that is neither from a trusted proxy nor from this machine, to a server that is configured
    /// to be reached only through its proxy (design 4.4, 4.5.5 rule 4).
    pub fn direct_access_refused() -> Denial {
        Denial::new(
            StatusCode::FORBIDDEN,
            "direct_access_refused",
            "This server answers only its reverse proxy: use its public address.",
        )
        .counted("auth.denied")
    }

    pub fn plaintext_from_public_address() -> Denial {
        Denial::new(
            StatusCode::FORBIDDEN,
            "plaintext_from_public_address",
            "A bearer token over plain HTTP from a public address is refused.",
        )
        .counted("auth.denied")
    }

    pub fn rate_limited(retry_after_s: u64) -> Denial {
        Denial::new(
            StatusCode::TOO_MANY_REQUESTS,
            "rate_limited",
            "Too many failed credentials from this address.",
        )
        .with("retryAfterSeconds", json!(retry_after_s))
        .header("retry-after", retry_after_s.to_string())
    }

    pub fn not_found() -> Denial {
        Denial::new(
            StatusCode::NOT_FOUND,
            "not_found",
            "There is no such route.",
        )
    }

    pub fn method_not_allowed() -> Denial {
        Denial::new(
            StatusCode::METHOD_NOT_ALLOWED,
            "method_not_allowed",
            "That method is not served.",
        )
    }

    /// The answer to an `OPTIONS` that is not a CORS preflight: `204`, no body, and nothing that tells one
    /// path from another.
    pub fn options_answered() -> Denial {
        Denial::new(StatusCode::NO_CONTENT, "options", "")
    }

    pub fn proxy_misconfigured() -> Denial {
        Denial::new(
            StatusCode::BAD_REQUEST,
            "proxy_misconfigured",
            "The proxy says http for an https host: fix its X-Forwarded-Proto.",
        )
        .counted("auth.denied")
    }

    pub fn into_response(self) -> Response {
        if self.status == StatusCode::NO_CONTENT {
            // A `204` has no body. And an empty `Allow`, on every one: the router adds the `Allow` of the
            // methods a route has to what a method it has no handler for gets (it keeps one that is there),
            // which would tell a path that exists from one that does not.
            let mut response = StatusCode::NO_CONTENT.into_response();
            let h = response.headers_mut();
            h.insert(header::ALLOW, HeaderValue::from_static(""));
            h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
            h.insert(
                "x-content-type-options",
                HeaderValue::from_static("nosniff"),
            );
            return response;
        }
        let body = {
            let mut o = serde_json::Map::new();
            o.insert(
                "error".into(),
                json!({ "code": self.code, "message": self.message }),
            );
            for (k, v) in self.extra {
                o.insert(k.into(), v);
            }
            Value::Object(o)
        };
        let mut response = (self.status, axum::Json(body)).into_response();
        let h = response.headers_mut();
        for (name, value) in self.headers {
            if let (Ok(n), Ok(v)) = (
                HeaderName::from_bytes(name.as_bytes()),
                HeaderValue::from_str(&value),
            ) {
                h.insert(n, v);
            }
        }
        h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
        h.insert(
            "x-content-type-options",
            HeaderValue::from_static("nosniff"),
        );
        response
    }
}

/// The routes an install with no owner still answers (design 4.7.1): health, what says whether there is a login and
/// what the session is, and the ways to make one (setup, and the login and link routes, which answer `409
/// setup_required` themselves, so that a login never says whether a setup exists in any other way). `HEAD` is a
/// `GET`.
#[cfg(feature = "web")]
fn setup_only_open(method: &Method, pattern: &str) -> bool {
    matches!(
        (method.as_str(), pattern),
        (
            "GET" | "HEAD",
            "/api/health" | "/api/auth/info" | "/api/auth/session"
        ) | (
            "POST",
            "/api/auth/setup" | "/api/auth/login" | "/api/auth/link"
        )
    )
}

// ---- authorization: the class of the route against the principal ------------------------------

/// What the guard concludes for a route's class and a principal.
#[derive(Debug)]
pub enum Verdict {
    Allow,
    /// `shadow` mode let a non-dangerous scope mismatch through: the scope it lacked.
    ShadowAllow {
        scope: &'static str,
    },
    Deny(Denial),
}

fn desk_role(app: Option<App>) -> Option<DeskRole> {
    match app? {
        App::Dash => Some(DeskRole::Dashboard),
        App::Agent => Some(DeskRole::Agent),
        App::Flows => Some(DeskRole::Flows),
    }
}

/// Decide by the route's class (design 4.3). `principal` is `None` for an anonymous request.
pub fn authorize(class: &Class, principal: Option<&Principal>, mode: AccessMode) -> Verdict {
    match class {
        Class::Public => return Verdict::Allow,
        Class::Unclassified => return Verdict::Deny(Denial::unclassified_route()),
        _ => {}
    }
    let Some(p) = principal else {
        return Verdict::Deny(Denial::auth_required());
    };
    match class {
        Class::Public | Class::Unclassified => unreachable!("handled above"),
        Class::AnyCredential => Verdict::Allow,
        Class::Console => {
            if p.kind == PrincipalKind::Console {
                Verdict::Allow
            } else {
                Verdict::Deny(Denial::insufficient_scope("console").counted("auth.denied"))
            }
        }
        Class::Session { elevate } => {
            if p.kind != PrincipalKind::Session {
                Verdict::Deny(Denial::insufficient_scope("session").counted("auth.denied"))
            } else if *elevate && !p.elevated {
                Verdict::Deny(Denial::elevation_required())
            } else {
                Verdict::Allow
            }
        }
        Class::Desk { roles } => {
            if p.kind == PrincipalKind::Desk && desk_role(p.app).is_some_and(|r| roles.contains(&r))
            {
                Verdict::Allow
            } else {
                Verdict::Deny(Denial::insufficient_scope("desk").counted("auth.denied"))
            }
        }
        Class::Scope(scope) => {
            if p.has(scope) {
                // A dangerous scope on a cookie session needs a step-up; every other kind of credential
                // holds it only because it was made with one.
                if is_dangerous(scope) && p.kind == PrincipalKind::Session && !p.elevated {
                    Verdict::Deny(Denial::elevation_required())
                } else {
                    Verdict::Allow
                }
            } else if mode == AccessMode::Shadow && !is_dangerous(scope) {
                Verdict::ShadowAllow { scope }
            } else {
                Verdict::Deny(Denial::insufficient_scope(scope).counted("auth.denied"))
            }
        }
    }
}

/// Whether a route's scope MUST still be strictly enforced against exact `principal.scopes`
/// (plus elevation) even for an in-process MCP tool subrequest ([`crate::control::tools::McpDispatch`]).
/// Preserves privilege-escalation boundaries for all dangerous, reserved, `auth.*`,
/// `calls.settings`, `calls.manage`, and `agent.settings` routes.
fn mcp_requires_exact_scope(scope: &str) -> bool {
    is_dangerous(scope)
        || is_reserved(scope)
        || is_auth_scope(scope)
        || matches!(scope, "calls.settings" | "calls.manage" | "agent.settings")
}

/// Authorize an in-process MCP tool subrequest (`McpDispatch` with `Peer::InProcess`).
///
/// Allows `control.read` to authorize non-dangerous, non-reserved read routes (`GET`/`HEAD`)
/// and `control.project` to authorize non-dangerous, non-reserved project routes, while
/// strictly enforcing exact `principal.scopes` + elevation for every `is_dangerous()`,
/// `is_reserved()`, `auth.*`, `calls.settings`, `calls.manage`, `agent.settings`, and
/// non-scope route class.
fn authorize_mcp_dispatch(
    class: &Class,
    method: &Method,
    principal: Option<&Principal>,
    mode: AccessMode,
) -> Verdict {
    let base = authorize(class, principal, mode);
    if matches!(base, Verdict::Allow) {
        return base;
    }
    if let (Class::Scope(scope), Some(p)) = (class, principal) {
        if !mcp_requires_exact_scope(scope) {
            let level = p.control_level();
            let is_read = matches!(*method, Method::GET | Method::HEAD);
            if (is_read && level >= ControlLevel::Read) || level == ControlLevel::Project {
                return Verdict::Allow;
            }
        }
    }
    base
}

// ---- configuration ----------------------------------------------------------------------------

/// What the guard needs to know about the install.
#[derive(Clone, Debug)]
pub struct GuardConfig {
    pub exposure: Exposure,
    /// The desktop (a window, no server UI) rather than `oaiy-server`.
    pub gui: bool,
    pub port: u16,
    pub trusted: TrustedProxies,
    pub hosts: HostPolicy,
    /// `OAIY_ALLOW_PUBLIC_PLAINTEXT=1`.
    pub allow_public_plaintext: bool,
    /// The proxy-only shape (design 4.5.5 rule 4): a bind beyond loopback behind a named proxy. A direct peer
    /// that is neither a trusted proxy nor this machine is `403 direct_access_refused`.
    pub proxy_only: bool,
}

/// `https://host[:port]` with no path, query or fragment, as a host.
fn https_origin_host(url: &str) -> Option<HostName> {
    let rest = super::exposure::strip_https_scheme(url.trim())?;
    if rest.is_empty() || rest.contains(['/', '?', '#', '@']) {
        return None;
    }
    HostName::parse(rest)
}

/// What the desktop does not read from its environment: it is never behind a proxy (design 3.4: the desktop's
/// API is on loopback only), so none of these can make it a proxied install.
const DESKTOP_IGNORES: [&str; 5] = [
    "OAIY_PUBLIC_URL",
    "OAIY_AGENT_URL",
    "OAIY_FLOWS_URL",
    "OAIY_TRUSTED_PROXIES",
    "OAIY_ALLOW_PUBLIC_PLAINTEXT",
];

impl GuardConfig {
    /// The settings of a server that passed the startup rules (`auth::exposure`): nothing left to read leniently.
    pub fn from_config(config: &super::exposure::Config, gui: bool) -> GuardConfig {
        let loopback_apps = !gui && config.exposure == Exposure::Local;
        GuardConfig {
            exposure: config.exposure,
            gui,
            port: config.port,
            trusted: config.trusted.clone(),
            hosts: HostPolicy::new(
                config.exposure,
                config.port,
                config.allowed_hosts.clone(),
                config.public.clone(),
                loopback_apps,
            ),
            allow_public_plaintext: config.allow_public_plaintext,
            proxy_only: config.proxy_only(),
        }
    }

    /// Read the settings of 4.13 from the environment (`env`), leniently: what cannot be read is
    /// ignored and named in the warnings. This is the desktop's way (it starts whatever it is given) and the
    /// tests'; `oaiy-server` applies the startup rules of `auth::exposure` first and uses
    /// [`GuardConfig::from_config`]. The desktop ignores the settings of a proxy altogether, and says so.
    pub fn from_env(
        env: &dyn Fn(&str) -> Option<String>,
        bind_all: bool,
        gui: bool,
        port: u16,
    ) -> (GuardConfig, Vec<String>) {
        let mut warnings = Vec::new();
        let get = |name: &str| {
            if gui && DESKTOP_IGNORES.contains(&name) {
                return None;
            }
            env(name)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        if gui {
            for name in DESKTOP_IGNORES {
                if env(name).is_some_and(|v| !v.trim().is_empty()) {
                    warnings.push(format!(
                        "{name} is ignored: the desktop's API is on this machine only and is never behind a proxy"
                    ));
                }
            }
        }
        let public_url = get("OAIY_PUBLIC_URL");
        let exposure = Exposure::compute(bind_all, public_url.is_some());
        let mut public: BTreeMap<HostName, App> = BTreeMap::new();
        for (var, app) in [
            ("OAIY_PUBLIC_URL", App::Dash),
            ("OAIY_AGENT_URL", App::Agent),
            ("OAIY_FLOWS_URL", App::Flows),
        ] {
            if let Some(url) = get(var) {
                match https_origin_host(&url) {
                    Some(h) if !h.is_loopback_name() => {
                        public.insert(h, app);
                    }
                    _ => warnings.push(format!("{var}={url:?} is not https://<host>[:port] with no path (or has a loopback host): ignored")),
                }
            }
        }
        let trusted = match get("OAIY_TRUSTED_PROXIES") {
            Some(list) => {
                let (t, rejected) = TrustedProxies::parse_list(&list);
                for r in rejected {
                    warnings.push(format!(
                        "OAIY_TRUSTED_PROXIES: {r:?} is not an address or a network: ignored"
                    ));
                }
                t
            }
            None if public_url.is_some() => TrustedProxies::loopback(),
            None => TrustedProxies::none(),
        };
        let mut extra = BTreeSet::new();
        if let Some(list) = get("OAIY_ALLOWED_HOSTS") {
            for entry in list.split(',').map(str::trim).filter(|e| !e.is_empty()) {
                match HostName::parse(entry) {
                    Some(h) => {
                        extra.insert(h);
                    }
                    None => warnings.push(format!(
                        "OAIY_ALLOWED_HOSTS: {entry:?} is not host[:port]: ignored"
                    )),
                }
            }
        }
        let loopback_apps = !gui && exposure == Exposure::Local;
        let hosts = HostPolicy::new(exposure, port, extra, public, loopback_apps);
        let allow_public_plaintext = get("OAIY_ALLOW_PUBLIC_PLAINTEXT").as_deref() == Some("1");
        // Fail toward the stricter shape: a bind beyond loopback behind a public URL refuses direct peers.
        let proxy_only = exposure == Exposure::Proxied && bind_all;
        (
            GuardConfig {
                exposure,
                gui,
                port,
                trusted,
                hosts,
                allow_public_plaintext,
                proxy_only,
            },
            warnings,
        )
    }
}

// ---- the guard --------------------------------------------------------------------------------

/// The guard.
pub struct Guard {
    mode: AccessMode,
    config: GuardConfig,
    store: Arc<AuthStore>,
    static_token: Option<String>,
    throttle: BearerThrottle,
    audit: Option<Arc<AuditLog>>,
    clock: Arc<dyn Clock>,
    /// Where the throttle is kept between runs (`scoped` and `shadow`; `legacy` touches no disk).
    throttle_file: Mutex<Option<ThrottleFile>>,
    /// When a forwarded header on a local install was last audited and logged (once a minute), how many
    /// lines that made.
    proxy_detected_at: AtomicU64,
    proxy_detected_lines: AtomicU64,
    /// A trusted proxy that says `http` for a public host is audited once.
    proxy_misconfigured_noted: AtomicBool,
    /// When a trusted proxy's unusable `X-Forwarded-For` was last logged (once a minute), how many lines.
    fell_back_at: AtomicU64,
    fell_back_lines: AtomicU64,
    /// When a trusted proxy's request with no `X-Forwarded-For` was last logged (once a minute), how many lines.
    no_xff_at: AtomicU64,
    no_xff_lines: AtomicU64,
    /// The web login, when this server has one: it turns on the session cookie and setup-only mode.
    #[cfg(feature = "web")]
    login: std::sync::OnceLock<std::sync::Weak<dyn super::session::LoginFacts>>,
}

/// The least time between two lines of a kind that anonymous traffic can make.
const NOTE_EVERY_MS: u64 = 60_000;

/// Whether a line of a kind that `last` last wrote may be written now, and if so record it: at most one a
/// minute, however much traffic asks.
fn once_a_minute(last: &AtomicU64, now: u64) -> bool {
    let before = last.load(Ordering::Relaxed);
    (before == 0 || now.saturating_sub(before) >= NOTE_EVERY_MS)
        && last
            .compare_exchange(before, now.max(1), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
}

/// A request refused, and where it came from (the address and host it is counted against).
struct Refusal {
    denial: Denial,
    ip: String,
    host: String,
}

/// What `admit` learned, for the handlers.
struct Admitted {
    principal: Option<Principal>,
    info: Option<RequestInfo>,
}

impl Guard {
    pub fn new(
        mode: AccessMode,
        config: GuardConfig,
        store: Arc<AuthStore>,
        static_token: Option<String>,
        audit: Option<Arc<AuditLog>>,
        clock: Arc<dyn Clock>,
    ) -> Guard {
        let static_token = static_token
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());
        // The shape of design 4.1: `oaiy-server` refuses to start with a token that fails it (exit 78), and every
        // other embedding (the desktop) ignores the token, with a line saying so. `legacy` keeps today's guard for
        // the routes that existed before the model, which took any token, so it keeps the token too, and says
        // what will change.
        let static_token = match static_token {
            Some(t) => match super::token::check_static_token_shape(&t) {
                Ok(()) => Some(t),
                Err(shape) if mode.is_enforcing() => {
                    log::warn!("auth: OAIY_SERVER_TOKEN is ignored: {}", shape.message());
                    None
                }
                Err(shape) => {
                    log::warn!(
                        "auth: {}: it is accepted while the access mode is legacy and ignored once it is scoped",
                        shape.message()
                    );
                    Some(t)
                }
            },
            None => None,
        };
        store.set_static_present(static_token.is_some());
        Guard {
            mode,
            config,
            store,
            static_token,
            throttle: BearerThrottle::new(clock.clone()),
            audit,
            clock,
            throttle_file: Mutex::new(None),
            proxy_detected_at: AtomicU64::new(0),
            proxy_detected_lines: AtomicU64::new(0),
            proxy_misconfigured_noted: AtomicBool::new(false),
            fell_back_at: AtomicU64::new(0),
            fell_back_lines: AtomicU64::new(0),
            no_xff_at: AtomicU64::new(0),
            no_xff_lines: AtomicU64::new(0),
            #[cfg(feature = "web")]
            login: std::sync::OnceLock::new(),
        }
    }

    /// Keep the throttle in `file` from now on, starting from what it held (`saved`): a block survives a
    /// restart and a kill.
    pub fn keep_throttle_in(&self, file: ThrottleFile, saved: Option<&Value>) {
        if let Some(saved) = saved {
            self.throttle.restore(saved);
        }
        *self.throttle_file.lock().unwrap_or_else(|e| e.into_inner()) = Some(file);
    }

    /// Write the throttle if it changed since the last write (the periodic upkeep asks every few seconds, and
    /// shutdown asks once more). A write that fails is logged and tried again next time.
    pub fn flush_throttle(&self) {
        if self.throttle.take_dirty() {
            self.write_throttle_file();
        }
    }

    fn write_throttle_file(&self) {
        let file = self.throttle_file.lock().unwrap_or_else(|e| e.into_inner());
        let Some(file) = file.as_ref() else {
            return;
        };
        if let Err(e) = file.save(self.throttle.snapshot()) {
            log::warn!("auth: the throttle could not be written: {e}");
            self.throttle.set_dirty();
        }
    }

    /// What `throttle.json` held under `key` when it was read: the state of a limiter that is not the bearer
    /// throttle (the web login's, under `login`). `None` when no file is kept (`legacy`, a test) or it held none.
    pub fn saved_throttle_state(&self, key: &str) -> Option<Value> {
        self.throttle_file
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()?
            .saved(key)
    }

    /// Give the throttle file the state of another limiter and write the file now, with the bearer throttle's own.
    /// The file has one writer, this guard: what the login keeps in it goes through here, so neither writer can
    /// put back an older state of the other.
    pub fn keep_throttle_state(&self, key: &str, state: Value) {
        {
            let file = self.throttle_file.lock().unwrap_or_else(|e| e.into_inner());
            let Some(file) = file.as_ref() else {
                return;
            };
            file.set(key, state);
        }
        // The write below carries the bearer state as well: nothing is left to write for the next upkeep.
        self.throttle.take_dirty();
        self.write_throttle_file();
    }

    /// How many lines of each kind the guard has written on its own account (for the tests): a forwarded
    /// header on a local install, and a trusted proxy's `X-Forwarded-For` it could not use.
    pub fn note_counts(&self) -> (u64, u64) {
        (
            self.proxy_detected_lines.load(Ordering::Relaxed),
            self.fell_back_lines.load(Ordering::Relaxed),
        )
    }

    /// A forwarded header reached an install that is not behind a proxy (`421 proxy_detected`): one audit
    /// line and one log line naming `OAIY_PUBLIC_URL` a minute at the most, whatever the traffic.
    fn note_proxy_detected(&self, header: &str, ip: &str, host: &str) {
        if !once_a_minute(&self.proxy_detected_at, self.clock.now_ms()) {
            return;
        }
        self.proxy_detected_lines.fetch_add(1, Ordering::Relaxed);
        log::warn!(
            "auth: a request carried a {header} header, and this install is not behind a proxy: refused; if there is one, set OAIY_PUBLIC_URL (and OAIY_TRUSTED_PROXIES)"
        );
        if let Some(audit) = &self.audit {
            audit.critical(
                "proxy.detected",
                None,
                &super::audit::Context {
                    ip: Some(ip),
                    host: Some(host),
                    ua: None,
                },
                json!({ "header": header }),
            );
        }
    }

    /// A trusted proxy said `http` for a public host: its configuration is wrong. Audited once.
    fn note_proxy_misconfigured(&self, ip: &str, host: &str) {
        if self.proxy_misconfigured_noted.swap(true, Ordering::Relaxed) {
            return;
        }
        log::warn!("auth: a trusted proxy sent X-Forwarded-Proto http for an https host: fix the proxy's X-Forwarded-Proto");
        if let Some(audit) = &self.audit {
            audit.critical(
                "proxy.misconfigured",
                None,
                &super::audit::Context {
                    ip: Some(ip),
                    host: Some(host),
                    ua: None,
                },
                json!({}),
            );
        }
    }

    /// A trusted proxy forwarded a request for a public host with no `X-Forwarded-For` at all: one log line a minute
    /// (design 6, "proxy misconfigured").
    fn note_no_forwarded_for(&self, peer: IpAddr) {
        if !once_a_minute(&self.no_xff_at, self.clock.now_ms()) {
            return;
        }
        self.no_xff_lines.fetch_add(1, Ordering::Relaxed);
        log::warn!(
            "auth: the trusted proxy {peer} forwarded a request with no X-Forwarded-For: its address stands for every client behind it (they share its limits); make the proxy send the client's address in X-Forwarded-For (nginx: proxy_set_header X-Forwarded-For $remote_addr)"
        );
    }

    /// How many lines of the missing-`X-Forwarded-For` kind the guard has written (for the tests).
    pub fn no_forwarded_for_lines(&self) -> u64 {
        self.no_xff_lines.load(Ordering::Relaxed)
    }

    /// A trusted proxy's `X-Forwarded-For` could not be used, so its address stands for every client behind
    /// it (they share its limits): one log line a minute.
    fn note_fell_back(&self, peer: IpAddr) {
        if !once_a_minute(&self.fell_back_at, self.clock.now_ms()) {
            return;
        }
        self.fell_back_lines.fetch_add(1, Ordering::Relaxed);
        log::warn!(
            "auth: the X-Forwarded-For of the trusted proxy {peer} could not be used: its address stands for every client behind it; check the proxy and OAIY_TRUSTED_PROXIES"
        );
    }

    /// Install the web login: from now on a request with no `Authorization` header is authenticated by the session
    /// cookie of its host, and an anonymous request to a route that needs a credential is `401 setup_required`
    /// while there is no owner. Once; a second call is ignored. The guard holds the login weakly: the login holds
    /// the guard, and the owner of both is whatever serves the routes.
    #[cfg(feature = "web")]
    pub fn install_login(&self, login: std::sync::Weak<dyn super::session::LoginFacts>) {
        let _ = self.login.set(login);
    }

    /// The installed web login, if there is one and it is still there.
    #[cfg(feature = "web")]
    pub fn login(&self) -> Option<Arc<dyn super::session::LoginFacts>> {
        self.login.get().and_then(std::sync::Weak::upgrade)
    }

    /// Whether an owner login exists (`GET /api/auth/info`): false on an install with no web login.
    pub fn login_configured(&self) -> bool {
        #[cfg(feature = "web")]
        if let Some(login) = self.login() {
            return login.owner_configured();
        }
        false
    }

    /// `active`, `expired` or `none` (`GET /api/auth/info`): `none` on an install with no web login.
    pub fn setup_code_status(&self) -> &'static str {
        #[cfg(feature = "web")]
        if let Some(login) = self.login() {
            return login.setup_code_status();
        }
        "none"
    }

    pub fn mode(&self) -> AccessMode {
        self.mode
    }

    pub fn config(&self) -> &GuardConfig {
        &self.config
    }

    pub fn store(&self) -> &Arc<AuthStore> {
        &self.store
    }

    pub fn audit(&self) -> Option<&Arc<AuditLog>> {
        self.audit.as_ref()
    }

    pub fn throttle(&self) -> &BearerThrottle {
        &self.throttle
    }

    pub fn health_extras(&self) -> HealthExtras {
        HealthExtras {
            access: self.mode.name(),
            storage: self.store.storage().name(),
        }
    }

    /// Whether this guard decides the request (see the module documentation): always in `scoped` and
    /// `shadow`; in `legacy` only for a route the access model adds. A request for a route that existed
    /// before (any method of it: a method the table adds to an old route is the old guard's too), and a
    /// request for a route that does not exist, are the old guard's.
    pub fn claims(&self, req: &Request) -> bool {
        if self.mode.is_enforcing() {
            return true;
        }
        let Some(matched) = req.extensions().get::<MatchedPath>() else {
            return false;
        };
        let Some(verb) = Verb::of_method(req.method()) else {
            return false;
        };
        lookup(verb, matched.as_str())
            .is_some_and(|row| row.since == 2 && !pattern_existed_before(matched.as_str()))
    }

    fn note(&self, event: &str, ip: &str, host: &str) {
        if let Some(audit) = &self.audit {
            audit.noise(event, ip, host);
        }
    }

    /// Decide `req`: refuse it, or put the principal and the request's facts on it and run the handler.
    pub async fn handle(&self, mut req: Request, next: Next) -> Response {
        let path = req.uri().path().to_owned();
        match self.admit(&req) {
            Ok(admitted) => {
                if let Some(info) = admitted.info {
                    req.extensions_mut().insert(info);
                }
                if let Some(p) = admitted.principal {
                    req.extensions_mut().insert(p);
                }
                let under_api = path.starts_with("/api/");
                let mut response = next.run(req).await;
                if under_api {
                    let h = response.headers_mut();
                    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
                    h.insert(
                        "x-content-type-options",
                        HeaderValue::from_static("nosniff"),
                    );
                }
                response
            }
            Err(refusal) => {
                if let Some(event) = refusal.denial.noise {
                    self.note(event, &refusal.ip, &refusal.host);
                }
                refusal.denial.into_response()
            }
        }
    }

    /// What the front door of the listener says to an `OPTIONS` request before the CORS layer answers it, which
    /// the layer does without the guard (it sits outside it, so that an app can read the refusal it gets): the
    /// refusals that are made of the connection alone and come first for every other method, the proxy-only
    /// listener's `403 direct_access_refused` and the rest of what steps 0 to 5 refuse (the Host, a proxy that says
    /// http, a forwarded header on a local install, a bearer from a public address on a lan one). `None` is a request
    /// the door lets by: the layer answers it. `GET /api/health` and `HEAD` of it are the probe that passes the
    /// door from anywhere; `OPTIONS /api/health` is not asked here either, and is what it was (a preflight is
    /// answered, a bare `OPTIONS` is judged by the Host like every other request).
    pub fn refuses_before_a_preflight(&self, req: &Request) -> Option<Response> {
        if req.method() != Method::OPTIONS || req.uri().path() == "/api/health" {
            return None;
        }
        match self.admit(req) {
            Ok(_) => None,
            // The one refusal that is a `204` is the answer to an `OPTIONS` that got past everything above it.
            Err(refusal) if refusal.denial.status == StatusCode::NO_CONTENT => None,
            Err(refusal) => {
                if let Some(event) = refusal.denial.noise {
                    self.note(event, &refusal.ip, &refusal.host);
                }
                Some(refusal.denial.into_response())
            }
        }
    }

    /// Which page's host `req` was sent to, for what is no part of the API (`crate::pages`): no credential is read, and
    /// the host is judged as every request's is (step 2). `None` where no page is served: a host that is not ours, a
    /// network address (a `lan` install has no page over plain HTTP), a proxy in front of an install that was told of
    /// none, or one that did not say `https` for a public host.
    pub fn page_host(&self, req: &Request) -> Option<PageHost> {
        let peer = req.extensions().get::<ConnectInfo<SocketAddr>>()?.0.ip();
        let forwarded = forwarded_header(req.headers()).is_some();
        if self.config.exposure == Exposure::Local && forwarded {
            return None;
        }
        let text = req.headers().get(header::HOST).and_then(|v| v.to_str().ok());
        let host = text.and_then(HostName::parse)?;
        let class = self.config.hosts.classify(&host, peer.is_loopback() && !forwarded).ok()?;
        let lines: Vec<Option<&str>> = req.headers().get_all("x-forwarded-proto").iter().map(|v| v.to_str().ok()).collect();
        let trusted = self.config.trusted.contains(peer);
        let over = channel(&self.config.hosts, &host, trusted, forwarded_proto(&lines), peer.is_loopback(), forwarded).ok()?;
        match class {
            HostClass::Public(app) | HostClass::LoopbackApp(app) => (over == Channel::Secure).then_some(PageHost::App(app)),
            HostClass::Loopback if self.config.exposure == Exposure::Local => Some(PageHost::ThisComputer { port: host.port.unwrap_or(80) }),
            _ => None,
        }
    }

    /// Steps 0 to 10. On a refusal, the client address and host to count it against.
    fn admit(&self, req: &Request) -> Result<Admitted, Box<Refusal>> {
        let peer = req
            .extensions()
            .get::<ConnectInfo<SocketAddr>>()
            .map_or(Peer::InProcess, |c| Peer::Socket(c.0));
        let method = req.method().clone();
        let path = req.uri().path().to_owned();
        let matched = req
            .extensions()
            .get::<MatchedPath>()
            .map(|m| m.as_str().to_owned());
        let host_text = req
            .headers()
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned)
            .or_else(|| req.uri().authority().map(|a| a.to_string()));
        let fail = |d: Denial, ip: &str| -> Box<Refusal> {
            Box::new(Refusal {
                denial: d,
                ip: ip.to_string(),
                host: host_text.clone().unwrap_or_default(),
            })
        };
        let peer_text = peer
            .ip()
            .map(|i| i.to_string())
            .unwrap_or_else(|| "in-process".into());

        let is_health_probe = matches!(method, Method::GET | Method::HEAD) && path == "/api/health";
        // 0. Proxy-only (design 4.5.5 rule 4): bound beyond loopback and told who the proxy is. A connection that is
        // neither from that proxy nor from this machine (the CLI on the server, `oaiy-server auth ...`, a check
        // inside a container: a loopback peer with no forwarded header) did not come through it, and is refused
        // first, before the method is read (`TRACE` is a 403 from it, as everything is), whatever the request says
        // in its headers, and for any path: the pages a later step serves are behind the same door. A probe of
        // `GET /api/health` is exempt, as it is from the Host check. (An `OPTIONS` reaches this the same way: the
        // CORS layer asks the guard first, `Guard::refuses_before_a_preflight`.)
        if self.config.proxy_only && !is_health_probe {
            if let Some(peer_ip) = peer.ip() {
                let direct = peer.is_loopback() && forwarded_header(req.headers()).is_none();
                if !direct && !self.config.trusted.contains(peer_ip) {
                    return Err(fail(Denial::direct_access_refused(), &peer_text));
                }
            }
        }
        // 1. methods
        if !is_served_method(&method) {
            return Err(fail(Denial::method_not_allowed(), &peer_text));
        }
        // A path outside the API that no route answers is not under the guard (there is nothing to guard).
        if matched.is_none() && !path.starts_with("/api/") && path != "/api" {
            return Ok(Admitted {
                principal: None,
                info: None,
            });
        }
        let headers = req.headers().clone();
        let forwarded = forwarded_header(&headers);
        let direct_loopback = peer.is_loopback() && forwarded.is_none();

        // 2-4. the address side of the request (skipped for a request with no socket)
        let mut info = RequestInfo {
            peer,
            client_ip: peer_text.clone(),
            client_key: peer_text.clone(),
            via_trusted_proxy: false,
            proto: "http",
            host: host_text.clone().unwrap_or_default(),
            host_class: None,
            channel: Channel::Insecure,
        };
        if let Some(peer_ip) = peer.ip() {
            let host = host_text.as_deref().and_then(HostName::parse);
            match (&host, is_health_probe) {
                (Some(h), _) => match self.config.hosts.classify(h, direct_loopback) {
                    Ok(class) => info.host_class = Some(class),
                    Err(_) if is_health_probe => {}
                    Err(_) => return Err(fail(Denial::misdirected_host(), &peer_text)),
                },
                (None, true) => {}
                (None, false) => return Err(fail(Denial::misdirected_host(), &peer_text)),
            }
            // A header line that cannot be read as text is not skipped: it stands for an entry that is not an
            // address, and one of those means nothing in the header can be believed (design 4.5.4).
            let xff: Vec<&str> = headers
                .get_all("x-forwarded-for")
                .iter()
                .map(|v| v.to_str().unwrap_or("\u{fffd}"))
                .collect();
            let client: ClientIp = client_ip(peer_ip, &xff, &self.config.trusted);
            info.client_ip = client.ip.to_string();
            info.client_key = client.key.clone();
            let peer_is_trusted = self.config.trusted.contains(peer_ip);
            info.via_trusted_proxy = client.via_proxy || peer_is_trusted;
            if client.fell_back {
                self.note_fell_back(peer_ip);
            }
            // A trusted peer that forwards a public host with no `X-Forwarded-For` is a proxy that names no client: every
            // client behind it is that one address (they share its limits: five wrong logins from anyone block the
            // owner). The CLI on this machine reaches the port by a loopback name, so it is not this.
            if peer_is_trusted
                && xff.is_empty()
                && matches!(info.host_class, Some(HostClass::Public(_)))
            {
                self.note_no_forwarded_for(peer_ip);
            }
            if self.config.exposure == Exposure::Local {
                if let Some(header) = forwarded {
                    self.note_proxy_detected(header, &info.client_ip, &info.host);
                    return Err(fail(Denial::proxy_detected(), &info.client_ip));
                }
            }
            if self.config.exposure == Exposure::Lan
                && headers.contains_key(header::AUTHORIZATION)
                && is_public_address(peer_ip)
                && !self.config.allow_public_plaintext
            {
                return Err(fail(
                    Denial::plaintext_from_public_address(),
                    &info.client_ip,
                ));
            }
            // The last entry of the header, across its lines: what a proxy that adds to it says, and never what a
            // client wrote before it (the first line of two, the first entry of a list). As the client address is.
            let xfp_lines: Vec<Option<&str>> = headers
                .get_all("x-forwarded-proto")
                .iter()
                .map(|v| v.to_str().ok())
                .collect();
            let xfp = forwarded_proto(&xfp_lines);
            if let Some(h) = &host {
                match channel(
                    &self.config.hosts,
                    h,
                    self.config.trusted.contains(peer_ip),
                    xfp,
                    peer.is_loopback(),
                    forwarded.is_some(),
                ) {
                    Ok(c) => info.channel = c,
                    Err(ProxyMisconfigured) => {
                        self.note_proxy_misconfigured(&info.client_ip, &info.host);
                        return Err(fail(Denial::proxy_misconfigured(), &info.client_ip));
                    }
                }
            }
            if self.config.trusted.contains(peer_ip)
                && xfp
                    .map(|p| p.trim().eq_ignore_ascii_case("https"))
                    .unwrap_or(false)
            {
                info.proto = "https";
            }
        }
        let (ip_for_noise, host_for_noise) = (info.client_ip.clone(), info.host.clone());
        let fail = move |d: Denial| -> Box<Refusal> {
            Box::new(Refusal {
                denial: d,
                ip: ip_for_noise.clone(),
                host: host_for_noise.clone(),
            })
        };

        // 5. OPTIONS needs no credential, and no route's handler runs for it: the CORS layer answers
        // preflights, and a bare one (no `Origin`, no `Access-Control-Request-Method`) is answered here with
        // the same `204` whether the path exists or not (a handler such as the engine gateway's would run
        // for it, and `405` next to `404` would say which paths exist). Only a route that is public
        // altogether is passed on, since what its router would say is public already.
        if method == Method::OPTIONS {
            if matched.as_deref().is_some_and(pattern_is_public) {
                return Ok(Admitted {
                    principal: None,
                    info: Some(info),
                });
            }
            return Err(fail(Denial::options_answered()));
        }

        // 6. classify by the route axum matched
        let class = match &matched {
            Some(m) => route_class(&method, m),
            None => Class::Unclassified,
        };
        let no_route = matched.is_none();

        // An in-process subrequest (such as MCP's Desk calling the local router on behalf of an
        // already-authenticated caller) carries the caller's verified Principal as a request
        // extension; honor it ONLY when there is no socket peer (`Peer::InProcess`) and it is a
        // non-legacy principal. Step 10 still enforces the target route's scopes, flow-run limits,
        // and dangerous/elevation checks against that principal.
        let forwarded_principal = if peer == Peer::InProcess {
            req.extensions()
                .get::<Principal>()
                .filter(|p| p.kind != PrincipalKind::Legacy)
                .cloned()
        } else {
            None
        };
        let mcp_dispatch = peer == Peer::InProcess
            && req
                .extensions()
                .get::<crate::control::McpDispatch>()
                .is_some();

        // Setup-only mode (design 4.7.1): an install with a web login and no owner answers an UNAUTHENTICATED caller
        // only the short list of routes that say whether there is a login and make one, and 401 `setup_required` to
        // everything else, however public the model would have that route be (the bridge's pairing and capabilities
        // are not open to anyone until there is an owner to pair with). A caller that presents a credential is not
        // the stranger this is for: it is judged by the guard as it is everywhere else (the operator's static token
        // reaches capability discovery and the pairing routes on an install that has no owner yet, as it reaches
        // the protected routes), and a credential that is not valid is what it is anywhere (`401 token_invalid`, a
        // `429`), not `setup_required`.
        #[cfg(feature = "web")]
        if class == Class::Public && !no_route && self.in_setup_only() && forwarded_principal.is_none() {
            if let Some(m) = &matched {
                if !setup_only_open(&method, m) {
                    if !headers.contains_key(header::AUTHORIZATION) {
                        return Err(fail(Denial::setup_required()));
                    }
                    match self.authenticate(
                        &headers,
                        &method,
                        &info,
                        direct_loopback,
                        self.throttle_applies(peer),
                    ) {
                        Ok(Some(_)) => {}
                        Ok(None) => return Err(fail(Denial::setup_required())),
                        Err(denial) => return Err(fail(denial)),
                    }
                }
            }
        }

        // 7-9. the credential, if there is one
        let principal = if class == Class::Public {
            None
        } else if let Some(p) = forwarded_principal {
            Some(p)
        } else {
            self.authenticate(
                &headers,
                &method,
                &info,
                direct_loopback,
                self.throttle_applies(peer),
            )
            .map_err(&fail)?
        };

        // A route that is not there: 404 for someone who is who they say they are, 401 for a stranger.
        if no_route {
            return Err(fail(if principal.is_some() {
                Denial::not_found()
            } else {
                self.setup_only(Denial::auth_required())
            }));
        }

        // 10. authorize
        //
        // A flow's own credential stands in for the internal token `legacy` hands a flow, and that token was never a
        // credential on a route the access model added (`Guard::claims`): a scope it holds does not reach further in
        // these modes than the run reaches there.
        if let (Some(p), Some(m)) = (&principal, &matched) {
            if p.is_flow_run() && !pattern_existed_before(m) {
                return Err(fail(
                    Denial::new(
                        StatusCode::FORBIDDEN,
                        "insufficient_scope",
                        "A flow's own credential does not reach this route.",
                    )
                    .counted("auth.denied"),
                ));
            }
        }
        let verdict = if mcp_dispatch {
            authorize_mcp_dispatch(&class, &method, principal.as_ref(), self.mode)
        } else {
            authorize(&class, principal.as_ref(), self.mode)
        };
        match verdict {
            Verdict::Allow => Ok(Admitted {
                principal,
                info: Some(info),
            }),
            Verdict::ShadowAllow { scope } => {
                self.note("auth.shadow_denied", &info.client_ip, &info.host);
                log::warn!("auth: shadow mode allowed {method} {path} without the scope {scope}");
                Ok(Admitted {
                    principal,
                    info: Some(info),
                })
            }
            Verdict::Deny(d) => Err(fail(if principal.is_none() {
                self.setup_only(d)
            } else {
                d
            })),
        }
    }

    /// An install with a web login and no owner is in setup-only mode (design 4.7.1): an anonymous caller of a
    /// route that needs a credential is told to set up instead of to sign in. Bearer credentials are unaffected
    /// (they never reach this; nor does a valid one on a public route, see the gate in `admit`), and every other
    /// refusal stands as it is.
    fn setup_only(&self, denial: Denial) -> Denial {
        #[cfg(feature = "web")]
        if denial.code == "auth_required" && self.in_setup_only() {
            return Denial::setup_required();
        }
        denial
    }

    /// Whether this is a server with a web login and no owner yet.
    #[cfg(feature = "web")]
    fn in_setup_only(&self) -> bool {
        self.login().is_some_and(|l| !l.owner_configured())
    }

    /// The failed-bearer throttle does not apply to loopback peers of a local install: a desktop's own
    /// windows and a local script cannot be blocked by it.
    fn throttle_applies(&self, peer: Peer) -> bool {
        !(self.config.exposure == Exposure::Local && peer.is_loopback()) && peer != Peer::InProcess
    }

    /// Steps 7 to 9: `Ok(None)` for an anonymous request.
    fn authenticate(
        &self,
        headers: &HeaderMap,
        method: &Method,
        info: &RequestInfo,
        direct_loopback: bool,
        throttled: bool,
    ) -> Result<Option<Principal>, Denial> {
        let values: Vec<&[u8]> = headers
            .get_all(header::AUTHORIZATION)
            .iter()
            .map(|v| v.as_bytes())
            .collect();
        let presented = match token::bearer_or_static(&values, self.static_token.as_deref()) {
            // No bearer: the session cookie of the host's app, on an install with a web login. A bearer wins over
            // a cookie, so this is reached only without an `Authorization` header.
            Ok(None) => {
                #[cfg(feature = "web")]
                return super::session::authenticate_cookie(self, headers, method, info);
                #[cfg(not(feature = "web"))]
                {
                    let _ = (method, info);
                    return Ok(None);
                }
            }
            Ok(Some(t)) => t,
            Err(e) => return Err(Denial::bad_request(e.message())),
        };
        // 8. a blocked address is refused before any lookup
        if throttled {
            if let Some(retry) = self.throttle.blocked_for(&info.client_key) {
                self.note("bearer.blocked", &info.client_ip, &info.host);
                return Err(Denial::rate_limited(retry));
            }
        }
        // 9. the environment token, then the store
        let principal = if self
            .static_token
            .as_deref()
            .is_some_and(|want| token::secrets_equal(want.as_bytes(), presented.as_bytes()))
        {
            Principal::static_token()
        } else {
            match self.store.authenticate(presented, Some(&info.client_ip)) {
                Ok(p) => p,
                Err(e) => {
                    if e == AuthError::Invalid && throttled {
                        self.throttle.record_failure(&info.client_key);
                        self.note("bearer.failed", &info.client_ip, &info.host);
                    }
                    return Err(Denial::from_auth_error(&e));
                }
            }
        };
        self.check_binding(&principal, headers, info, direct_loopback)?;
        Ok(Some(principal))
    }

    /// The kind rules and the origin binding (design 4.5.3).
    fn check_binding(
        &self,
        p: &Principal,
        headers: &HeaderMap,
        info: &RequestInfo,
        direct_loopback: bool,
    ) -> Result<(), Denial> {
        // `desk`, `run` and `con` credentials are worth something only on the machine they were made on.
        if p.kind.needs_direct_loopback() && !direct_loopback {
            return Err(Denial::origin_mismatch("This credential works only from the machine it was made on, with no proxy in between."));
        }
        let origin = headers.get(header::ORIGIN).map(|v| v.to_str().ok());
        if p.is_bound() {
            match origin {
                Some(Some(o)) => {
                    if !p.origins.iter().any(|b| b == o) {
                        return Err(Denial::origin_mismatch(
                            "This credential is bound to another origin.",
                        ));
                    }
                }
                // An Origin that is not text is not one of ours.
                Some(None) => {
                    return Err(Denial::origin_mismatch(
                        "This credential is bound to another origin.",
                    ))
                }
                // No Origin: only a same-origin GET carries none, and then it must be for the bound origin.
                None => {
                    let same_origin = headers.get("sec-fetch-site").and_then(|v| v.to_str().ok())
                        == Some("same-origin");
                    let host = HostName::parse(&info.host);
                    let expected = host.map(|h| expected_origin(&h, info.channel));
                    if !(same_origin && expected.is_some_and(|e| p.origins.contains(&e))) {
                        return Err(Denial::origin_mismatch(
                            "This credential is bound to an origin, and the request names none.",
                        ));
                    }
                }
            }
        } else if origin.is_some() {
            // A token that leaked into a web page is useless from that page.
            return Err(Denial::origin_mismatch(
                "This credential belongs to a native client: a browser cannot use it.",
            ));
        }
        Ok(())
    }
}

/// A `Router` layer: `axum::middleware::from_fn_with_state(guard, scoped_guard)` makes the new guard the
/// only one (`scoped` and `shadow` modes).
pub async fn scoped_guard(
    axum::extract::State(guard): axum::extract::State<Arc<Guard>>,
    req: Request,
    next: Next,
) -> Response {
    guard.handle(req, next).await
}

/// CORS and Private Network Access for the `scoped` and `shadow` modes (`auth/cors.rs`), outside the guard so
/// that a paired app can read the refusal it gets. A preflight is answered here, without a credential, `204`,
/// once the front door of the listener has let it by (`Guard::refuses_before_a_preflight`: a listener that
/// answers only its proxy answers no preflight of anyone else, and a Host that is not the server's is refused, as
/// for any request); a route with no row, and an origin no live credential is bound to, get no headers.
pub async fn scoped_cors(
    axum::extract::State(guard): axum::extract::State<Arc<Guard>>,
    req: Request,
    next: Next,
) -> Response {
    use super::cors;
    if let Some(refusal) = guard.refuses_before_a_preflight(&req) {
        return refusal;
    }
    let method = req.method().clone();
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|o| o.to_str().ok())
        .map(str::to_owned);
    let matched = req
        .extensions()
        .get::<MatchedPath>()
        .map(|m| m.as_str().to_owned());
    let asks_pna = cors::asks_private_network(req.headers());
    // The live credentials' origins are only looked up for a request that has an Origin.
    let allowed = |origin: &Option<String>| {
        if origin.is_some() {
            guard.store().allowed_origins()
        } else {
            Default::default()
        }
    };
    if cors::is_preflight(&method, req.headers()) {
        let decision = match cors::preflight_method(req.headers()) {
            Some(asked) => cors::decide(
                &asked,
                matched.as_deref(),
                origin.as_deref(),
                &allowed(&origin),
                asks_pna,
            ),
            None => cors::Cors::default(),
        };
        let mut response = StatusCode::NO_CONTENT.into_response();
        decision.apply(response.headers_mut());
        return response;
    }
    // A bare `OPTIONS` (one that is not a preflight) gets no CORS headers, whatever the path: what they say
    // depends on the route, and the answer must not tell a path that exists from one that does not (the guard
    // answers it `204`, the same for both).
    let decision = if method == Method::OPTIONS {
        cors::Cors::default()
    } else {
        cors::decide(
            &method,
            matched.as_deref(),
            origin.as_deref(),
            &allowed(&origin),
            asks_pna,
        )
    };
    let mut response = next.run(req).await;
    decision.apply(response.headers_mut());
    response
}

#[cfg(test)]
mod pure_tests {
    use super::*;
    use crate::auth::presets::Preset;
    use crate::auth::scopes::ScopeSet;

    fn principal(kind: PrincipalKind, scopes: ScopeSet) -> Principal {
        Principal {
            id: "0123456789abcdef".into(),
            kind,
            label: "t".into(),
            scopes,
            origins: vec![],
            app: None,
            elevated: false,
            chain: vec![],
            persisted: false,
            expires_ms: None,
            preset: None,
            legacy_import: false,
        }
    }

    fn denied(v: Verdict) -> Denial {
        match v {
            Verdict::Deny(d) => d,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_public_route_needs_nothing() {
        for mode in [AccessMode::Legacy, AccessMode::Scoped, AccessMode::Shadow] {
            assert!(matches!(
                authorize(&Class::Public, None, mode),
                Verdict::Allow
            ));
        }
    }

    #[test]
    fn a_route_with_no_row_is_refused_for_everyone_in_every_mode() {
        // Fail closed: even the owner's desk credential.
        let p = principal(PrincipalKind::Desk, ScopeSet::all());
        for mode in [AccessMode::Legacy, AccessMode::Scoped, AccessMode::Shadow] {
            for who in [None, Some(&p)] {
                let d = denied(authorize(&Class::Unclassified, who, mode));
                assert_eq!(
                    (d.status, d.code),
                    (StatusCode::FORBIDDEN, "unclassified_route")
                );
            }
        }
    }

    #[test]
    fn an_anonymous_request_to_a_route_that_needs_a_credential_is_401_auth_required() {
        for class in [
            Class::AnyCredential,
            Class::Console,
            Class::Session { elevate: false },
            Class::Desk {
                roles: &[DeskRole::Dashboard],
            },
            Class::Scope("system.read"),
            Class::Scope("plugins.install"),
        ] {
            for mode in [AccessMode::Legacy, AccessMode::Scoped, AccessMode::Shadow] {
                let d = denied(authorize(&class, None, mode));
                assert_eq!(
                    (d.status, d.code),
                    (StatusCode::UNAUTHORIZED, "auth_required"),
                    "{class:?} {mode:?}"
                );
                assert!(d
                    .headers
                    .iter()
                    .any(|(n, v)| *n == "www-authenticate" && v == "Bearer realm=\"oaiy\""));
            }
        }
    }

    #[test]
    fn a_scope_is_held_exactly_or_refused_with_the_scope_named() {
        let p = principal(PrincipalKind::Pat, ScopeSet::of(&["ai.read", "ai.use"]));
        assert!(matches!(
            authorize(&Class::Scope("ai.read"), Some(&p), AccessMode::Scoped),
            Verdict::Allow
        ));
        let d = denied(authorize(
            &Class::Scope("flows.write"),
            Some(&p),
            AccessMode::Scoped,
        ));
        assert_eq!(
            (d.status, d.code),
            (StatusCode::FORBIDDEN, "insufficient_scope")
        );
        assert!(d
            .extra
            .iter()
            .any(|(k, v)| *k == "required" && v == "flows.write"));
        assert!(d.headers.iter().any(|(n, v)| *n == "www-authenticate"
            && v == "Bearer realm=\"oaiy\", error=\"insufficient_scope\", scope=\"flows.write\""));
        // A scope is not a prefix: `ai` and `ai.*` are not `ai.read`.
        let narrow = principal(PrincipalKind::Pat, ScopeSet::of(&["ai.use"]));
        assert!(
            denied(authorize(
                &Class::Scope("ai.read"),
                Some(&narrow),
                AccessMode::Scoped
            ))
            .code
                == "insufficient_scope"
        );
    }

    #[test]
    fn shadow_lets_only_a_non_dangerous_scope_mismatch_through() {
        let p = principal(PrincipalKind::Pat, ScopeSet::of(&["system.read"]));
        // Allowed and logged: a scope that is not dangerous.
        assert!(matches!(
            authorize(&Class::Scope("flows.write"), Some(&p), AccessMode::Shadow),
            Verdict::ShadowAllow {
                scope: "flows.write"
            }
        ));
        // Refused exactly as in scoped: a dangerous scope.
        for dangerous in [
            "plugins.install",
            "services.define",
            "flows.approve",
            "auth.manage",
            "control.admin",
        ] {
            let d = denied(authorize(
                &Class::Scope(dangerous),
                Some(&p),
                AccessMode::Shadow,
            ));
            assert_eq!(d.code, "insufficient_scope", "{dangerous}");
        }
        // And scoped refuses both.
        assert_eq!(
            denied(authorize(
                &Class::Scope("flows.write"),
                Some(&p),
                AccessMode::Scoped
            ))
            .code,
            "insufficient_scope"
        );
        // Shadow never touches authentication: no credential is still 401.
        assert_eq!(
            denied(authorize(
                &Class::Scope("flows.write"),
                None,
                AccessMode::Shadow
            ))
            .code,
            "auth_required"
        );
        // A credential that holds the scope is simply allowed and not logged as a mismatch.
        let holds = principal(PrincipalKind::Pat, ScopeSet::of(&["flows.write"]));
        assert!(matches!(
            authorize(
                &Class::Scope("flows.write"),
                Some(&holds),
                AccessMode::Shadow
            ),
            Verdict::Allow
        ));
    }

    #[test]
    fn a_dangerous_scope_on_a_session_needs_a_step_up_and_on_nothing_else_does() {
        let mut session = principal(PrincipalKind::Session, Preset::Owner.scopes());
        let d = denied(authorize(
            &Class::Scope("plugins.install"),
            Some(&session),
            AccessMode::Scoped,
        ));
        assert_eq!(
            (d.status, d.code),
            (StatusCode::FORBIDDEN, "elevation_required")
        );
        assert!(d
            .extra
            .iter()
            .any(|(k, v)| *k == "elevate" && v == "/api/auth/elevate"));
        // Also in shadow: elevation is enforced exactly as in scoped.
        assert_eq!(
            denied(authorize(
                &Class::Scope("plugins.install"),
                Some(&session),
                AccessMode::Shadow
            ))
            .code,
            "elevation_required"
        );
        session.elevated = true;
        assert!(matches!(
            authorize(
                &Class::Scope("plugins.install"),
                Some(&session),
                AccessMode::Scoped
            ),
            Verdict::Allow
        ));
        // A non-dangerous scope needs none.
        session.elevated = false;
        assert!(matches!(
            authorize(
                &Class::Scope("flows.write"),
                Some(&session),
                AccessMode::Scoped
            ),
            Verdict::Allow
        ));
        // A desk credential and a native token that hold a dangerous scope were made with one.
        let desk = principal(PrincipalKind::Desk, Preset::Owner.scopes());
        assert!(matches!(
            authorize(
                &Class::Scope("plugins.install"),
                Some(&desk),
                AccessMode::Scoped
            ),
            Verdict::Allow
        ));
        let native = principal(PrincipalKind::Pat, ScopeSet::of(&["plugins.install"]));
        assert!(matches!(
            authorize(
                &Class::Scope("plugins.install"),
                Some(&native),
                AccessMode::Scoped
            ),
            Verdict::Allow
        ));
        // A session that lacks the scope is told so, not asked for a password.
        let agent_session = principal(PrincipalKind::Session, Preset::Agent.scopes());
        assert_eq!(
            denied(authorize(
                &Class::Scope("plugins.install"),
                Some(&agent_session),
                AccessMode::Scoped
            ))
            .code,
            "insufficient_scope"
        );
    }

    #[test]
    fn the_console_desk_and_session_classes_take_only_their_own_kind() {
        let console = principal(PrincipalKind::Console, ScopeSet::all());
        let pat = principal(PrincipalKind::Pat, ScopeSet::all());
        let session = principal(PrincipalKind::Session, ScopeSet::all());
        let mut desk = principal(PrincipalKind::Desk, ScopeSet::all());
        desk.app = Some(App::Agent);
        assert!(matches!(
            authorize(&Class::Console, Some(&console), AccessMode::Scoped),
            Verdict::Allow
        ));
        for other in [&pat, &session, &desk] {
            assert_eq!(
                denied(authorize(&Class::Console, Some(other), AccessMode::Scoped)).code,
                "insufficient_scope"
            );
        }
        assert!(matches!(
            authorize(
                &Class::Session { elevate: false },
                Some(&session),
                AccessMode::Scoped
            ),
            Verdict::Allow
        ));
        for other in [&pat, &console, &desk] {
            assert_eq!(
                denied(authorize(
                    &Class::Session { elevate: false },
                    Some(other),
                    AccessMode::Scoped
                ))
                .code,
                "insufficient_scope"
            );
        }
        assert_eq!(
            denied(authorize(
                &Class::Session { elevate: true },
                Some(&session),
                AccessMode::Scoped
            ))
            .code,
            "elevation_required"
        );
        let dashboard_only = Class::Desk {
            roles: &[DeskRole::Dashboard],
        };
        let any_desk = Class::Desk {
            roles: &[DeskRole::Dashboard, DeskRole::Agent, DeskRole::Flows],
        };
        assert!(matches!(
            authorize(&any_desk, Some(&desk), AccessMode::Scoped),
            Verdict::Allow
        ));
        assert_eq!(
            denied(authorize(&dashboard_only, Some(&desk), AccessMode::Scoped)).code,
            "insufficient_scope",
            "the Agent's desk is not the dashboard's"
        );
        assert_eq!(
            denied(authorize(&any_desk, Some(&pat), AccessMode::Scoped)).code,
            "insufficient_scope"
        );
        // Any credential means any.
        for p in [&pat, &console, &session, &desk] {
            assert!(matches!(
                authorize(&Class::AnyCredential, Some(p), AccessMode::Scoped),
                Verdict::Allow
            ));
        }
    }

    #[test]
    fn every_denial_has_the_status_and_code_of_the_design() {
        let table: Vec<(Denial, u16, &str)> = vec![
            (Denial::bad_request("x"), 400, "bad_request"),
            (Denial::invalid_request("x"), 400, "invalid_request"),
            (Denial::auth_required(), 401, "auth_required"),
            (
                Denial::from_auth_error(&AuthError::Invalid),
                401,
                "token_invalid",
            ),
            (
                Denial::from_auth_error(&AuthError::Expired),
                401,
                "token_expired",
            ),
            (
                Denial::from_auth_error(&AuthError::Revoked { reason: "revoked" }),
                401,
                "token_revoked",
            ),
            (
                Denial::from_auth_error(&AuthError::SessionEnded { reason: "idle" }),
                401,
                "session_expired",
            ),
            (Denial::insufficient_scope("x.y"), 403, "insufficient_scope"),
            (Denial::elevation_required(), 403, "elevation_required"),
            (Denial::origin_mismatch("x"), 403, "origin_mismatch"),
            (Denial::unclassified_route(), 403, "unclassified_route"),
            (
                Denial::plaintext_from_public_address(),
                403,
                "plaintext_from_public_address",
            ),
            (Denial::not_found(), 404, "not_found"),
            (Denial::method_not_allowed(), 405, "method_not_allowed"),
            (Denial::misdirected_host(), 421, "misdirected_host"),
            (Denial::proxy_detected(), 421, "proxy_detected"),
            (Denial::proxy_misconfigured(), 400, "proxy_misconfigured"),
            (Denial::rate_limited(7), 429, "rate_limited"),
        ];
        for (d, status, code) in table {
            assert_eq!((d.status.as_u16(), d.code), (status, code));
        }
    }

    #[tokio::test]
    async fn a_denial_is_the_error_body_with_the_extras_beside_it_and_never_cached() {
        let response = Denial::rate_limited(42).into_response();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(response.headers().get("retry-after").unwrap(), "42");
        assert_eq!(response.headers().get("cache-control").unwrap(), "no-store");
        assert_eq!(
            response.headers().get("x-content-type-options").unwrap(),
            "nosniff"
        );
        let body = axum::body::to_bytes(response.into_body(), 4096)
            .await
            .unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], "rate_limited");
        assert!(v["error"]["message"].as_str().unwrap().len() > 5);
        assert_eq!(v["retryAfterSeconds"], 42);
        // A token-invalid answer carries its reason and the challenge.
        let r = Denial::from_auth_error(&AuthError::SessionEnded {
            reason: "parent_ended",
        })
        .into_response();
        assert_eq!(
            r.headers().get("www-authenticate").unwrap(),
            "Bearer realm=\"oaiy\", error=\"invalid_token\""
        );
        let v: Value =
            serde_json::from_slice(&axum::body::to_bytes(r.into_body(), 4096).await.unwrap())
                .unwrap();
        assert_eq!(
            (v["error"]["code"].as_str(), v["reason"].as_str()),
            (Some("session_expired"), Some("parent_ended"))
        );
    }

    #[test]
    fn a_denial_names_no_secret() {
        for d in [
            Denial::from_auth_error(&AuthError::Invalid),
            Denial::auth_required(),
            Denial::insufficient_scope("x.y"),
            Denial::origin_mismatch("x"),
        ] {
            assert!(
                !d.message.contains("oaiy") || d.message.contains("OAIY"),
                "{}",
                d.message
            );
        }
    }

    fn cfg(vars: &[(&str, &str)], bind_all: bool, gui: bool) -> (GuardConfig, Vec<String>) {
        let map: BTreeMap<String, String> = vars
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        GuardConfig::from_env(&move |name| map.get(name).cloned(), bind_all, gui, 17972)
    }

    #[test]
    fn the_settings_are_read_from_the_environment_of_4_13() {
        let (c, w) = cfg(&[], false, false);
        assert!(w.is_empty());
        assert_eq!(c.exposure, Exposure::Local);
        assert!(
            c.trusted.is_empty(),
            "no proxy is trusted by default on a local install"
        );
        assert!(!c.allow_public_plaintext);
        let (c, w) = cfg(
            &[
                ("OAIY_PUBLIC_URL", "https://dash.example.com"),
                ("OAIY_AGENT_URL", "https://agent.example.com:8443"),
                ("OAIY_FLOWS_URL", "https://flows.example.com"),
            ],
            false,
            false,
        );
        assert!(w.is_empty(), "{w:?}");
        assert_eq!(c.exposure, Exposure::Proxied);
        assert!(
            c.trusted.contains("127.0.0.1".parse().unwrap()),
            "a proxied install trusts a proxy on loopback by default"
        );
        assert!(!c.trusted.contains("10.0.0.1".parse().unwrap()));
        let (c, _) = cfg(
            &[
                ("OAIY_PUBLIC_URL", "https://dash.example.com"),
                ("OAIY_TRUSTED_PROXIES", "10.0.0.0/8"),
            ],
            true,
            false,
        );
        assert!(
            c.trusted.contains("10.1.1.1".parse().unwrap())
                && !c.trusted.contains("127.0.0.1".parse().unwrap()),
            "the setting replaces the default"
        );
        let (c, _) = cfg(&[], true, false);
        assert_eq!(c.exposure, Exposure::Lan);
        let (c, _) = cfg(&[("OAIY_ALLOW_PUBLIC_PLAINTEXT", "1")], true, false);
        assert!(c.allow_public_plaintext);
        let (c, _) = cfg(&[("OAIY_ALLOW_PUBLIC_PLAINTEXT", "true")], true, false);
        assert!(!c.allow_public_plaintext, "only exactly 1");
    }

    #[test]
    fn a_setting_that_cannot_be_read_is_ignored_and_named() {
        let (c, w) = cfg(
            &[
                ("OAIY_PUBLIC_URL", "http://dash.example.com"),
                ("OAIY_AGENT_URL", "https://agent.example.com/path"),
                ("OAIY_FLOWS_URL", "https://localhost"),
                ("OAIY_TRUSTED_PROXIES", "10.0.0.0/8, nonsense"),
                ("OAIY_ALLOWED_HOSTS", "ok.example:9000, bad host"),
            ],
            false,
            false,
        );
        assert_eq!(w.len(), 5, "{w:?}");
        for named in [
            "OAIY_PUBLIC_URL",
            "OAIY_AGENT_URL",
            "OAIY_FLOWS_URL",
            "nonsense",
            "bad host",
        ] {
            assert!(w.iter().any(|x| x.contains(named)), "{named} not in {w:?}");
        }
        // A public URL that was set but unreadable still makes the install proxied (fail toward the stricter rules).
        assert_eq!(c.exposure, Exposure::Proxied);
    }
}
