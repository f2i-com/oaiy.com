//! The web over HTTP, for the Agent's page (`agent.serve`, its own scope) and its settings:
//!
//!   GET  /api/web            → {settings, braveKey: whether one is kept, browser: {name} | null, canShow}
//!   PUT  /api/web/settings   {searxng, showBrowser, braveKey?: a new one, or "" for none} → the same, checked
//!   POST /api/web/fetch      {url, language, gate}  → {url, status, contentType, body (base64), cut}
//!   POST /api/web/search     {query, period, language, gate} → the same, with `engine`
//!   POST /api/web/browser    {session, action, ...} → the page after it, or {needsApproval}
//!
//! What a site refused, or is refused, is a 422 with `web_failed` and words the Agent can be told.

use std::sync::Arc;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post, put};
use axum::{Json, Router};
use base64::Engine as _;
use serde::Deserialize;
use serde_json::{json, Value};

use super::browser::Ask;
use super::net::{self, Gate, Page};
use super::{cdp, search, shared, Settings, Web};

pub fn router() -> Router {
    Router::new()
        .route("/api/web", get(overview))
        .route("/api/web/settings", put(settings))
        .route("/api/web/fetch", post(fetch))
        .route("/api/web/search", post(find))
        .route("/api/web/browser", post(browse))
}

fn fail(status: StatusCode, code: &str, message: &str) -> Response {
    (status, Json(json!({"error": {"code": code, "message": message}}))).into_response()
}

fn refused(message: String) -> Response {
    fail(StatusCode::UNPROCESSABLE_ENTITY, "web_failed", &message)
}

fn web() -> Result<Arc<Web>, Response> {
    shared().ok_or_else(|| fail(StatusCode::SERVICE_UNAVAILABLE, "web_unavailable", "the web is not open to the Agent here"))
}

/// Whether there is a screen for a browser's window: OAIY's own window has one, and a server none to speak of.
const CAN_SHOW: bool = cfg!(feature = "gui");

async fn overview() -> Response {
    let web = match web() { Ok(w) => w, Err(r) => return r };
    Json(json!({"settings": web.settings(), "braveKey": web.brave_key().is_some(), "browser": cdp::find().map(|p| json!({"name": p.name})), "canShow": CAN_SHOW})).into_response()
}

#[derive(Deserialize)]
struct New {
    #[serde(flatten)]
    settings: Settings,
    #[serde(default, rename = "braveKey")]
    brave_key: Option<String>,
}

async fn settings(Json(new): Json<New>) -> Response {
    let web = match web() { Ok(w) => w, Err(r) => return r };
    match web.set(new.settings, new.brave_key.as_deref()) {
        Ok(_) => overview().await,
        Err(e) => fail(StatusCode::BAD_REQUEST, "bad_settings", &e),
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Wanted {
    url: String,
    query: String,
    period: Option<String>,
    language: String,
    gate: Gate,
}

fn said(page: Page) -> Value {
    json!({"url": page.url, "status": page.status, "contentType": page.content_type, "cut": page.cut, "body": base64::engine::general_purpose::STANDARD.encode(page.body)})
}

async fn fetch(Json(w): Json<Wanted>) -> Response {
    let url = match net::page_url(&w.url) { Ok(u) => u, Err(e) => return refused(e) };
    match net::get(url, net::MOST_BYTES, net::Asked { gate: &w.gate, lang: &w.language, own: false, key: None }).await {
        Ok(page) => Json(said(page)).into_response(),
        Err(e) => refused(e),
    }
}

async fn find(Json(w): Json<Wanted>) -> Response {
    let web = match web() { Ok(w) => w, Err(r) => return r };
    match search::search(&w.query, w.period.as_deref(), &web, &w.gate, &w.language).await {
        Ok(found) => {
            let mut answer = said(found.page);
            answer["engine"] = json!(found.engine);
            Json(answer).into_response()
        }
        Err(e) => refused(e),
    }
}

async fn browse(Json(ask): Json<Ask>) -> Response {
    let web = match web() { Ok(w) => w, Err(r) => return r };
    let show = CAN_SHOW && web.settings().show_browser;
    match web.browser.act(ask, show).await {
        Ok(page) => Json(page).into_response(),
        Err(e) => refused(e),
    }
}
