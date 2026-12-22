//! HTTP surface for the Bridge Protocol v1.
//!
//! Mounted alongside the existing `/api/*` routes as its own `Router` with its
//! own state, so `http.rs` only has to merge it.
//!
//! | Route | Does |
//! |---|---|
//! | `GET  /api/bridge/capabilities` | what this runtime can do right now |
//! | `POST /api/bridge/runs` | reserve a run (idempotent) |
//! | `GET  /api/bridge/runs` | claimable runs oldest first; `?status=` for history, newest first |
//! | `GET  /api/bridge/runs/:id` | one run |
//! | `POST /api/bridge/runs/:id/claim` | single-winner claim |
//! | `POST /api/bridge/runs/:id/cancel` | request cancellation |
//! | `GET  /api/bridge/deadletters` | events that produced no work |
//! | `POST /api/bridge/deadletters/:id/redrive` | re-dispatch one |
//! | `GET  /api/plugins` | installed plugins + state + reason + package trust |
//! | `POST /api/plugins/:id/trust` | trust this exact unsigned package (privileged; takes only the id) |
//! | `POST /api/bridge/connectors/:id/request` | gated connector command |
//!
//! # Status codes carry meaning here
//!
//! The protocol distinguishes outcomes a caller must branch on, so they get
//! distinct codes rather than a uniform 200 with a status field:
//!
//! - `201` a run was reserved and will execute.
//! - `200` **with `idempotent: true`** — this key already existed, nothing new ran.
//! - `409` the claim was lost, the run is already terminal, or a loop guard
//!   refused it. All three mean "do not proceed", and all three are things a
//!   correct caller can hit under normal concurrency.
//! - `422` a loop guard refused. Distinguished from a lost claim because the
//!   caller should stop retrying rather than back off.
//!
//! Collapsing these into 200 is how a consumer ends up treating "someone else is
//! already running this" as "I should run it".

use axum::{
    extract::{Path, State},
    http::StatusCode,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::deadletters::DeadLetterHandle;
use super::ledger::{
    ClaimOutcome, LedgerHandle, LineageRef, ReserveOutcome, RunRequest, RunStatus, Runtime,
};
use crate::http::BRIDGE_PROTOCOL;
use crate::plugins::registry::PluginRegistryHandle;
use crate::plugins::{CallError, ForwardError, CONNECTOR_TIMEOUT};

#[derive(Clone)]
pub struct BridgeState {
    pub ledger: LedgerHandle,
    /// Events that arrived and produced no work.
    pub dead: DeadLetterHandle,
    pub plugins: PluginRegistryHandle,
    /// The live-process side of the plugin story: start/stop, health, and the
    /// gated forwarding path. Shares `plugins` and `ledger` with this state.
    pub host: std::sync::Arc<crate::plugins::PluginHost>,
    pub flows: std::sync::Arc<super::worker::FlowStore>,
    /// Pairing: minting + validating the tokens an untrusted-origin consumer
    /// uses to reach privileged routes. Shared with the HTTP auth guard.
    pub pairing: super::pairing::PairingHandle,
    /// Stable per-install id, echoed in discovery so a consumer can tell two
    /// machines apart in run history.
    pub device_id: String,
    /// The Node runtime the bundled CLI runs under — reported by readiness so a
    /// missing runtime is distinguishable from a missing CLI.
    pub node: Option<crate::services::node_runtime::NodeHandle>,
}

/// `caller` per `protocol/v1/caller.schema.json`.
///
/// Only `product` is read. The rest is stored and echoed but never parsed — see
/// the protocol's genericity note. `deny_unknown_fields` is deliberate: it is
/// what makes FormLogic's `appContext` a 400 rather than a silently ignored field
/// that leaves the caller thinking it passed scope information.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Caller {
    pub product: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tenant_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LineageBody {
    #[serde(default)]
    pub root_run_id: Option<String>,
    #[serde(default)]
    pub parent_run_id: Option<String>,
    #[serde(default)]
    pub binding_id: Option<String>,
    #[serde(default)]
    pub depth: u32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RunRequestBody {
    pub protocol: String,
    pub caller: Caller,
    #[serde(default)]
    pub flow_id: Option<String>,
    #[serde(default)]
    pub graph: Option<serde_json::Value>,
    #[serde(default)]
    pub input: Option<serde_json::Value>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub mode: Option<String>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    pub correlation_id: String,
    pub idempotency_key: String,
    #[serde(default)]
    pub lineage: Option<LineageBody>,
    #[serde(default)]
    pub trigger_event: Option<String>,
    /// Run history's Run again (the desktop's own window, as `oaiy-desktop`): the run this one runs again. Its flow,
    /// inputs and time limit are that run's, from its record, and so is its confinement
    /// ([`super::worker::outside_input`]): a run again of a run with outside input is confined as that run was.
    #[serde(default)]
    pub again: Option<String>,
}

/// Why a request was rejected before it reached the ledger.
#[derive(Debug, PartialEq, Eq)]
pub enum RequestRejection {
    ProtocolMismatch { got: String },
    NoFlow,
    BothFlowAndGraph,
    EmptyIdempotencyKey,
    UnknownMode { got: String },
    /// `input` that is not an object of the flow's inputs by name: it reached the CLI, which refused it, and the run
    /// failed "CLI exit 1" (retryable) with a temporary file's path for its reason.
    InputNotObject,
}

impl RequestRejection {
    pub fn message(&self) -> String {
        match self {
            // Naming what we speak matters: a consumer seeing only "unsupported"
            // has to guess whether to upgrade or downgrade.
            RequestRejection::ProtocolMismatch { got } => format!(
                "unsupported protocol {got:?}; this runtime speaks {BRIDGE_PROTOCOL}"
            ),
            RequestRejection::NoFlow => "one of flowId or graph is required".into(),
            RequestRejection::BothFlowAndGraph => {
                "flowId and graph are mutually exclusive; send one".into()
            }
            RequestRejection::EmptyIdempotencyKey => {
                "idempotencyKey must be a non-empty, stable key for this logical event".into()
            }
            RequestRejection::UnknownMode { got } => {
                format!("unknown mode {got:?}; expected sync, async or queued")
            }
            RequestRejection::InputNotObject => {
                "input must be an object: each of the flow's inputs by its name (or leave it out)".into()
            }
        }
    }
}

/// Validate a run request. Pure, so the rules are directly testable.
pub fn validate(body: &RunRequestBody) -> Result<(), RequestRejection> {
    if body.protocol != BRIDGE_PROTOCOL {
        return Err(RequestRejection::ProtocolMismatch {
            got: body.protocol.clone(),
        });
    }
    match (&body.flow_id, &body.graph) {
        (None, None) => return Err(RequestRejection::NoFlow),
        (Some(_), Some(_)) => return Err(RequestRejection::BothFlowAndGraph),
        _ => {}
    }
    if body.idempotency_key.trim().is_empty() {
        return Err(RequestRejection::EmptyIdempotencyKey);
    }
    if let Some(mode) = &body.mode {
        if !matches!(mode.as_str(), "sync" | "async" | "queued") {
            return Err(RequestRejection::UnknownMode { got: mode.clone() });
        }
    }
    if body.input.as_ref().is_some_and(|i| !i.is_object() && !i.is_null()) {
        return Err(RequestRejection::InputNotObject);
    }
    Ok(())
}

fn to_run_request(body: &RunRequestBody) -> RunRequest {
    let lineage = body
        .lineage
        .as_ref()
        .map(|l| LineageRef {
            root_run_id: l.root_run_id.clone(),
            parent_run_id: l.parent_run_id.clone(),
            binding_id: l.binding_id.clone(),
            depth: l.depth,
        })
        .unwrap_or_default();
    RunRequest {
        caller_product: body.caller.product.clone(),
        flow_id: body.flow_id.clone(),
        inline_graph: body.graph.is_some(),
        input: body.input.clone(),
        timeout_ms: body.timeout_ms.map(|t| t.min(super::worker::MAX_TIMEOUT_MS)),
        mode: body.mode.clone().unwrap_or_else(|| "async".into()),
        correlation_id: body.correlation_id.clone(),
        idempotency_key: body.idempotency_key.clone(),
        lineage,
        trigger_event: body.trigger_event.clone(),
        caller_label: body.caller.label.clone(),
    }
}

/// The closed error taxonomy from `protocol/v1/error.schema.json`. A plugin may
/// name one of these; anything else the host authors itself.
fn is_taxonomy_code(code: &str) -> bool {
    matches!(
        code,
        "invalid_request"
            | "invalid_flow"
            | "flow_not_found"
            | "capability_denied"
            | "capability_unavailable"
            | "connection_missing"
            | "node_failed"
            | "timeout"
            | "cancelled"
            | "runtime_unavailable"
            | "internal"
    )
}

fn bridge_error(status: StatusCode, code: &str, message: String) -> axum::response::Response {
    (
        status,
        Json(json!({ "error": { "code": code, "message": message } })),
    )
        .into_response()
}

// ---------------------------------------------------------------------------

async fn capabilities(State(st): State<BridgeState>, public: Option<axum::Extension<crate::http::PublicView>>) -> impl IntoResponse {
    // A caller with no token and no trusted origin (any website, this route being open and CORS `*`) gets what discovery is
    // for and no more: which connector commands there are and the closed `reason` codes. Not this install's id, which
    // would follow a person from site to site, and not the words of a failure, which name paths with the user name in them.
    // FormLogic's detection reads `capabilities[].id` and `.available` alone, with or without its token.
    let public = public.is_some();
    // Plugin-contributed connector commands are real capabilities, so discovery
    // must reflect the plugin's live state — a stopped plugin's commands are
    // listed as unavailable WITH a reason rather than omitted, so a caller can
    // tell "installed but stopped" from "never heard of it".
    let mut caps: Vec<serde_json::Value> = Vec::new();
    // This desktop's own flows connector, always there (what it runs is the flows shared with apps).
    for cmd in super::flow_connector::COMMANDS {
        caps.push(json!({ "id": format!("connector.{}.{cmd}", super::flow_connector::CONNECTOR), "available": true }));
    }

    if let Ok(mut reg) = st.plugins.lock() {
        // Scan here too, not only in `/api/plugins`.
        //
        // Without this, a fresh process reports ZERO capabilities until something
        // else happens to hit the plugins route — and discovery is the documented
        // FIRST call, so a consumer doing the right thing would conclude the
        // plugin was not installed. Discovery must not depend on call order.
        // `scan` preserves live state, so this cannot disturb a running plugin.
        reg.scan();
        for rec in reg.list() {
            let Some(m) = rec.manifest.as_ref() else {
                continue;
            };
            let usable = rec.state.accepts_commands();
            for conn in &m.connectors {
                for cmd in &conn.commands {
                    let id = format!("connector.{}.{}", conn.id, cmd);
                    if usable {
                        caps.push(json!({ "id": id, "available": true, "pluginId": rec.id }));
                    } else {
                        // The reason comes from the state, not a guess. Reporting
                        // `plugin_crashed` for a plugin that was never started
                        // tells someone their software broke when it is idle.
                        let reason = rec
                            .state
                            .unavailable_reason(rec.user_disabled)
                            .unwrap_or("service_stopped");
                        // `detail` must be actionable — the protocol requires it —
                        // so the registry's reason is prefixed with what to DO,
                        // rather than shipped alone as a bare status line.
                        let detail = match rec.reason.as_deref().filter(|_| !public) {
                            Some(r) => format!(
                                "The {} plugin is not running ({r}) Start it in OAIY Desktop → Plugins.",
                                rec.id
                            ),
                            None => format!(
                                "The {} plugin is {:?}. Start it in OAIY Desktop → Plugins.",
                                rec.id, rec.state
                            ),
                        };
                        caps.push(json!({
                            "id": id,
                            "available": false,
                            "reason": reason,
                            "detail": detail,
                            "pluginId": rec.id,
                        }));
                    }
                }
            }
        }
    }

    let mut answer = json!({
        "protocol": BRIDGE_PROTOCOL,
        "runtime": "desktop",
        "capabilities": caps,
    });
    if !public {
        answer["deviceId"] = json!(st.device_id);
    }
    Json(answer)
}

/// Whether a request carries this process's own credential (the Agent's tools call the router in-process with it).
fn from_this_process(headers: &axum::http::HeaderMap) -> bool {
    let internal = crate::internal_token();
    !internal.is_empty()
        && headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .is_some_and(|t| t.trim() == internal)
}

async fn create_run(
    State(st): State<BridgeState>,
    headers: axum::http::HeaderMap,
    own_window: Option<axum::Extension<crate::http::OwnWindow>>,
    principal: Option<axum::Extension<crate::auth::principal::Principal>>,
    req_info: Option<axum::Extension<crate::auth::guard::RequestInfo>>,
    Json(body): Json<RunRequestBody>,
) -> axum::response::Response {
    if let Err(rej) = validate(&body) {
        return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", rej.message());
    }
    let principal = principal.map(|axum::Extension(p)| p);
    let in_process = req_info
        .as_ref()
        .is_some_and(|axum::Extension(i)| i.peer == crate::auth::guard::Peer::InProcess);
    let is_agent_caller = from_this_process(&headers)
        || principal.as_ref().is_some_and(|p| {
            (matches!(
                p.kind,
                crate::auth::principal::PrincipalKind::Desk
                    | crate::auth::principal::PrincipalKind::Session
            ) && p.app == Some(crate::auth::presets::App::Agent))
                || (in_process
                    && !matches!(
                        p.kind,
                        crate::auth::principal::PrincipalKind::Pat
                            | crate::auth::principal::PrincipalKind::Legacy
                    ))
        });
    // The Agent's runs are the person's and run unconfined (worker::outside_input): the name is the Agent's alone.
    if body.caller.product == super::worker::AGENT_PRODUCT && !is_agent_caller {
        return bridge_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            format!("caller.product {:?} is this desktop's own Agent; name your app or service instead", super::worker::AGENT_PRODUCT),
        );
    }
    let is_desktop_caller = own_window.is_some()
        || from_this_process(&headers)
        || principal.as_ref().is_some_and(|p| {
            (matches!(
                p.kind,
                crate::auth::principal::PrincipalKind::Desk
                    | crate::auth::principal::PrincipalKind::Session
            ) && p.app == Some(crate::auth::presets::App::Dash))
                || (in_process
                    && !matches!(
                        p.kind,
                        crate::auth::principal::PrincipalKind::Pat
                            | crate::auth::principal::PrincipalKind::Legacy
                    ))
        });
    // So are the desktop's own window's (Run history's Run again): the name is the window's alone.
    if body.caller.product == super::worker::DESKTOP_PRODUCT && !is_desktop_caller {
        return bridge_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            format!("caller.product {:?} is this desktop's own window; name your app or service instead", super::worker::DESKTOP_PRODUCT),
        );
    }
    let mut req = to_run_request(&body);
    // The window's runs are Run history's Run again, each of a run this desktop keeps: what it runs, on what, and
    // whether confined is that run's record's to say, never the page's. The page sent the old run's input as the
    // window's own, so a webhook's or a text's input that confinement had stopped ran again with the whole disk and
    // network of the person.
    let mut confined = false;
    if body.caller.product == super::worker::DESKTOP_PRODUCT || body.again.is_some() {
        let refuse = |message: String| bridge_error(StatusCode::BAD_REQUEST, "invalid_request", message);
        if body.caller.product != super::worker::DESKTOP_PRODUCT {
            return refuse(format!("again is Run history's Run again, caller.product {:?}, alone", super::worker::DESKTOP_PRODUCT));
        }
        let Some(again) = body.again.as_deref().filter(|a| !a.is_empty()) else {
            return refuse(format!("caller.product {:?} runs a run again: name it in again", super::worker::DESKTOP_PRODUCT));
        };
        let original = { st.ledger.lock().ok().and_then(|l| l.get(again)) };
        let Some(original) = original else {
            return bridge_error(StatusCode::NOT_FOUND, "invalid_request", format!("unknown run {again}"));
        };
        if original.flow_id.is_none() || original.flow_id != body.flow_id {
            return refuse(format!("run {again} is not a run of {:?} that this desktop keeps the flow of", body.flow_id.as_deref().unwrap_or("")));
        }
        req.input = original.input.clone();
        req.timeout_ms = original.timeout_ms;
        confined = super::worker::outside_input(&original);
    }
    // Pictures given inline go to the engines now and the run keeps their references (its record keeps its input).
    if let Some(input) = req.input.take() {
        req.input = tokio::task::spawn_blocking(move || super::pictures::referenced(input)).await.ok();
    }
    // Block-scoped: this handler awaits below, and a std MutexGuard anywhere in
    // the async fn's state — even one already drop()ed — makes the future !Send
    // and the whole route fail to compile as a handler. The guard must
    // provably end before the first await.
    // (on a blocking thread: reserving writes the journal and syncs it to disk, and now and then rewrites it whole,
    // which must not hold up the async runtime's own threads)
    let reserving = {
        let (ledger, req) = (st.ledger.clone(), req.clone());
        tokio::task::spawn_blocking(move || {
            ledger.lock().map(|mut l| if confined { l.reserve_confined(&req) } else { l.reserve(&req) }).map_err(|_| ())
        })
        .await
    };
    let outcome = match reserving {
        Ok(Ok(o)) => o,
        _ => return bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "run ledger lock poisoned".into()),
    };

    match outcome {
        ReserveOutcome::Reserved(rec) => {
            if req.mode == "sync" {
                // `sync` means the caller wants the terminal result, and the
                // protocol says so — the first cut validated the mode and then
                // ignored it, returning 201 Queued, which made sync
                // indistinguishable from async and broke every caller that
                // trusted the contract. Poll the ledger (the worker executes on
                // its own thread) up to the run's own budget plus scheduling
                // slack.
                // (a run that names no budget has the worker's own, not a shorter one here: waiting 30 s for a
                // run allowed 120 answered "still running" for a run that went on to finish)
                let budget = req.timeout_ms.map_or(super::worker::DEFAULT_TIMEOUT, std::time::Duration::from_millis)
                    + std::time::Duration::from_secs(5);
                // Counted from when the run starts: one queued behind another (the worker runs one at a time) had
                // spent its wait in the queue and was answered "still running", to finish a moment later. A run
                // still queued after a whole budget is answered so too.
                let mut deadline = std::time::Instant::now() + budget;
                let mut started = false;
                loop {
                    tokio::time::sleep(std::time::Duration::from_millis(150)).await;
                    let current = { st.ledger.lock().ok().and_then(|l| l.get(&rec.run_id)) };
                    if !started && current.as_ref().is_some_and(|r| r.started_at_ms.is_some()) {
                        started = true;
                        deadline = deadline.max(std::time::Instant::now() + budget);
                    }
                    match current {
                        Some(r) if r.status.is_terminal() => {
                            return (StatusCode::OK, Json(r)).into_response();
                        }
                        _ if std::time::Instant::now() >= deadline => {
                            // Honest partial answer: accepted, still running.
                            // 202 rather than 200 so a schema-driven caller can
                            // tell "result" from "still waiting".
                            let latest = { st.ledger.lock().ok().and_then(|l| l.get(&rec.run_id)) }
                                .unwrap_or_else(|| rec.clone());
                            return (StatusCode::ACCEPTED, Json(latest)).into_response();
                        }
                        _ => {}
                    }
                }
            }
            (StatusCode::CREATED, Json(rec)).into_response()
        }
        // 200, not 201: nothing was created and nothing will execute. The flag is
        // what stops a caller treating a dedupe as a fresh run.
        ReserveOutcome::Duplicate(mut rec) => {
            rec.idempotent = true;
            (StatusCode::OK, Json(rec)).into_response()
        }
        // 422 rather than 409: a guard refusal will never succeed on retry, so
        // the caller should stop rather than back off.
        ReserveOutcome::Refused { reason } => bridge_error(
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid_request",
            format!("refused by a loop guard: {reason}"),
        ),
    }
}

async fn get_run(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    match st.ledger.lock() {
        Ok(l) => match l.get(&id) {
            Some(rec) => (StatusCode::OK, Json(rec)).into_response(),
            None => bridge_error(
                StatusCode::NOT_FOUND,
                "invalid_request",
                format!("unknown run {id}"),
            ),
        },
        Err(_) => bridge_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "run ledger lock poisoned".into(),
        ),
    }
}

#[derive(Debug, Deserialize)]
struct RunsQuery {
    /// Comma-separated statuses, or `all`. Absent keeps the historical
    /// queued-only behaviour that pollers depend on.
    status: Option<String>,
    limit: Option<usize>,
    /// History only: the runs asked before this time (a run's `reservedAt`, RFC 3339), so a view pages back past its
    /// first answer. With `beforeRun`, the run the page before ended on: the runs asked in the same millisecond that
    /// come after it in history are on this page too, none twice.
    before: Option<String>,
    #[serde(rename = "beforeRun")]
    before_run: Option<String>,
    /// History only: the runs whose flow (by id or name), who asked, event, state, error, ids or inputs hold this text,
    /// whatever their case. The search of run history, asked of every run kept rather than the page shown.
    q: Option<String>,
    /// History only: one flow's runs alone, by its id.
    #[serde(rename = "flowId")]
    flow_id: Option<String>,
}

/// Whether a run is one a history search for `needle` (lower case) finds: its flow's id or `flow_name`, who asked
/// (product and label), its event, its state, its error, its run and correlation ids, and its inputs (the first 4,000
/// characters of them, as the view searched them).
fn run_matches(r: &crate::bridge::ledger::RunRecord, needle: &str, flow_name: Option<&str>) -> bool {
    let input = r.input.as_ref().map(|i| i.to_string().chars().take(4000).collect::<String>()).unwrap_or_default();
    let status = serde_json::to_value(r.status).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
    let error = r.error.as_ref().map(|e| {
        let code = serde_json::to_value(e.code).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default();
        format!("{code} {} {}", e.message, e.detail.as_deref().unwrap_or(""))
    });
    [
        r.flow_id.as_deref().unwrap_or(""),
        flow_name.unwrap_or(""),
        &r.caller_product,
        r.caller.as_ref().and_then(|c| c.label.as_deref()).unwrap_or(""),
        r.trigger_event.as_deref().unwrap_or(""),
        &status,
        &status.replace('_', " "),
        error.as_deref().unwrap_or(""),
        &r.run_id,
        &r.correlation_id,
        &input,
    ]
    .iter()
    .any(|field| field.to_lowercase().contains(needle))
}

/// The most rows one request will return, whatever `limit` asks for. The ledger
/// holds 20k runs and every record carries its input and output — serialising
/// the lot in one response is a memory spike, not a feature.
const MAX_RUNS_PAGE: usize = 200;

/// Parse `status=failed,timed_out` into the enum. An unrecognised name is an
/// error rather than an empty filter: silently returning "no runs" for a typo
/// reads exactly like "nothing failed", which is the one answer that must never
/// be wrong here.
fn parse_statuses(raw: &str) -> Result<Vec<RunStatus>, String> {
    if raw.trim().eq_ignore_ascii_case("all") {
        return Ok(Vec::new());
    }
    let names: Vec<&str> = raw.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    // `status=` or `status=,,,` named nothing. An empty Vec means "no filter"
    // downstream, so accepting it would answer a request for SOME runs with ALL
    // of them — a screen titled "Failed runs" listing successes. That is the
    // same silent-wrongness as an unknown name, pointing the other way.
    if names.is_empty() {
        return Err("status must name at least one state, or be `all`".into());
    }
    names
        .into_iter()
        .map(|s| match s.to_ascii_lowercase().as_str() {
            "queued" => Ok(RunStatus::Queued),
            "running" => Ok(RunStatus::Running),
            "succeeded" => Ok(RunStatus::Succeeded),
            "failed" => Ok(RunStatus::Failed),
            "timed_out" => Ok(RunStatus::TimedOut),
            "cancelled" => Ok(RunStatus::Cancelled),
            other => Err(format!("unknown status `{other}`")),
        })
        .collect()
}

/// `GET /api/bridge/runs` — queued runs by default (what a worker polls), or
/// history when `status` is given.
/// Forget finished runs. Queued and running work is kept — see
/// [`crate::bridge::ledger::Ledger::clear_history`].
async fn clear_runs(State(st): State<BridgeState>) -> axum::response::Response {
    match st.ledger.lock() {
        Ok(mut l) => {
            let cleared = l.clear_history();
            (StatusCode::OK, Json(json!({ "cleared": cleared, "total": l.len() }))).into_response()
        }
        Err(_) => bridge_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "the run ledger lock is poisoned".to_string(),
        ),
    }
}

async fn queued_runs(
    State(st): State<BridgeState>,
    axum::extract::Query(q): axum::extract::Query<RunsQuery>,
) -> axum::response::Response {
    let limit = q.limit.unwrap_or(100).min(MAX_RUNS_PAGE);
    let statuses = match q.status.as_deref().map(parse_statuses).transpose() {
        Ok(s) => s,
        Err(msg) => return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", msg),
    };

    // History's cursor and search, read before the ledger is locked (the flows' names come off the disk).
    let before = match q.before.as_deref().map(str::trim).filter(|b| !b.is_empty()) {
        None => None,
        Some(raw) => match chrono::DateTime::parse_from_rfc3339(raw) {
            Ok(at) => Some(crate::bridge::ledger::HistoryCursor {
                reserved_at_ms: at.timestamp_millis().max(0) as u64,
                run_id: q.before_run.clone().filter(|r| !r.is_empty()),
            }),
            Err(_) => return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", format!("before must be a run's reservedAt (RFC 3339), not {raw:?}")),
        },
    };
    let needle = q.q.as_deref().map(str::trim).filter(|n| !n.is_empty()).map(str::to_lowercase);
    let flow_pick = q.flow_id.clone().filter(|f| !f.is_empty());
    if statuses.is_none() && (before.is_some() || needle.is_some() || flow_pick.is_some()) {
        return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", "before, q and flowId page and search history: give status too (a state, or all)".into());
    }
    let names: std::collections::HashMap<String, String> = if needle.is_some() {
        st.flows.listed().into_iter().filter_map(|f| Some((f.id, f.name?))).collect()
    } else {
        std::collections::HashMap::new()
    };

    match st.ledger.lock() {
        Ok(l) => {
            // No filter asked for: the original contract, oldest first, because a
            // claimer wants the longest-waiting run — not the newest.
            let (runs, counts, more) = match statuses {
                None => (l.queued(limit), None, None),
                Some(s) => {
                    let (runs, more) = l.history(limit, &s, before.as_ref(), |r| {
                        flow_pick.as_deref().map_or(true, |f| r.flow_id.as_deref() == Some(f))
                            && needle.as_deref().map_or(true, |n| run_matches(r, n, r.flow_id.as_deref().and_then(|id| names.get(id)).map(String::as_str)))
                    });
                    (runs, Some(l.status_counts()), Some(more))
                }
            };
            let mut body = json!({ "runs": runs, "total": l.len() });
            if let Some(more) = more {
                // (older runs this filter and search find, past this page: what "Show more" asks for, with `before`)
                body["more"] = json!(more);
            }
            if let Some(counts) = counts {
                // Keyed by the same snake_case names the filter accepts.
                let by_status: serde_json::Map<String, serde_json::Value> = counts
                    .into_iter()
                    .filter_map(|(k, v)| {
                        let key = serde_json::to_value(k).ok()?;
                        Some((key.as_str()?.to_string(), json!(v)))
                    })
                    .collect();
                body["byStatus"] = serde_json::Value::Object(by_status);
            }
            (StatusCode::OK, Json(body)).into_response()
        }
        Err(_) => bridge_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "run ledger lock poisoned".into(),
        ),
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ClaimBody {
    #[serde(default)]
    runtime: Option<String>,
    #[serde(default)]
    worker: Option<String>,
}

async fn claim_run(
    State(st): State<BridgeState>,
    Path(id): Path<String>,
    body: Option<Json<ClaimBody>>,
) -> axum::response::Response {
    let (runtime, worker) = match body {
        Some(Json(b)) => (
            match b.runtime.as_deref() {
                Some("browser") => Runtime::Browser,
                Some("cli") => Runtime::Cli,
                Some("cloud") => Runtime::Cloud,
                _ => Runtime::Desktop,
            },
            b.worker.unwrap_or_else(|| "oaiy-desktop".into()),
        ),
        None => (Runtime::Desktop, "oaiy-desktop".to_string()),
    };

    let mut ledger = match st.ledger.lock() {
        Ok(l) => l,
        Err(_) => {
            return bridge_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal",
                "run ledger lock poisoned".into(),
            )
        }
    };
    match ledger.claim(&id, runtime, &worker) {
        ClaimOutcome::Claimed(rec) => (StatusCode::OK, Json(rec)).into_response(),
        // 409 with the winner named: "someone else has it" is a normal outcome
        // under concurrency, and naming the holder makes it diagnosable.
        ClaimOutcome::AlreadyClaimed { claimed_by } => bridge_error(
            StatusCode::CONFLICT,
            "invalid_request",
            format!(
                "run {id} is already claimed by {}",
                claimed_by.unwrap_or_else(|| "another worker".into())
            ),
        ),
        ClaimOutcome::NotClaimable { status } => bridge_error(
            StatusCode::CONFLICT,
            "invalid_request",
            format!("run {id} is {status:?} and cannot be claimed"),
        ),
        ClaimOutcome::Unknown => bridge_error(
            StatusCode::NOT_FOUND,
            "invalid_request",
            format!("unknown run {id}"),
        ),
    }
}

async fn cancel_run(
    State(st): State<BridgeState>,
    Path(id): Path<String>,
) -> axum::response::Response {
    let mut ledger = match st.ledger.lock() {
        Ok(l) => l,
        Err(_) => {
            return bridge_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal",
                "run ledger lock poisoned".into(),
            )
        }
    };
    match ledger.request_cancel(&id) {
        // 202 for a running run: cancellation is a REQUEST. Returning 200 would
        // imply the work had stopped, and a node mid-HTTP-call has not.
        Ok(RunStatus::Running) => (
            StatusCode::ACCEPTED,
            Json(json!({ "runId": id, "status": "running", "cancelRequested": true })),
        )
            .into_response(),
        Ok(status) => (
            StatusCode::OK,
            Json(json!({ "runId": id, "status": status })),
        )
            .into_response(),
        Err(e) => bridge_error(StatusCode::CONFLICT, "invalid_request", e),
    }
}

async fn list_plugins(State(st): State<BridgeState>) -> axum::response::Response {
    match st.plugins.lock() {
        Ok(mut reg) => {
            // Rescan on read so a plugin dropped into the folder appears without
            // a restart. `scan` preserves live state, so this cannot knock a
            // running plugin back to Installed.
            let report = reg.scan();
            // A plugin dropped in (or its manifest changed) can bring or take a module.
            crate::modules::refresh(&reg);
            crate::modules::poke();
            (
                StatusCode::OK,
                Json(json!({
                    "plugins": reg.list(),
                    "root": reg.root().display().to_string(),
                    "scan": { "added": report.added, "unchanged": report.unchanged, "invalid": report.invalid },
                })),
            )
                .into_response()
        }
        Err(_) => bridge_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "plugin registry lock poisoned".into(),
        ),
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ConnectorBody {
    command: String,
    /// The command's arguments, forwarded to the plugin (or read by `oaiy-flows`).
    #[serde(default)]
    payload: Option<serde_json::Value>,
    #[serde(default)]
    idempotency_key: Option<String>,
}

/// Map a connector-forwarding failure onto the bridge error taxonomy.
///
/// Shared by the raw connector route and the service-action route so the two
/// cannot drift — a plugin failure must read identically however it was reached.
fn forward_error_response(e: ForwardError) -> axum::response::Response {
    match e {
        ForwardError::Refused(refusal) => {
            let status = match refusal.code() {
                "capability_denied" => StatusCode::FORBIDDEN,
                "invalid_request" => StatusCode::BAD_REQUEST,
                _ => StatusCode::SERVICE_UNAVAILABLE,
            };
            bridge_error(status, refusal.code(), refusal.message())
        }
        ForwardError::NotRunning { plugin_id } => bridge_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "capability_unavailable",
            format!(
                "The {plugin_id} plugin stopped between the gate check and the call.                  Start it in OAIY Desktop → Plugins."
            ),
        ),
        ForwardError::Call(CallError::Timeout { method, waited }) => bridge_error(
            StatusCode::GATEWAY_TIMEOUT,
            "timeout",
            format!("the plugin did not answer {method} within {:.0}s", waited.as_secs_f32()),
        ),
        ForwardError::Call(CallError::Plugin { message, typed, .. }) => {
            // The plugin's typed code passes through only if it is IN the closed
            // taxonomy. A plugin is untrusted, and `error.code` is the field a
            // consumer branches on — echoing an arbitrary string lets a plugin
            // emit `capability_denied` (a verdict the host never made) or a code
            // outside the enum. Anything unrecognised becomes node_failed.
            let code = match typed.as_deref() {
                Some(t) if is_taxonomy_code(t) => t,
                _ => "node_failed",
            };
            bridge_error(StatusCode::BAD_GATEWAY, code, message)
        }
        ForwardError::Call(e) => {
            bridge_error(StatusCode::BAD_GATEWAY, "runtime_unavailable", e.to_string())
        }
        ForwardError::Internal(m) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", m),
    }
}

async fn connector_request(
    State(st): State<BridgeState>,
    Path(connector_id): Path<String>,
    Json(body): Json<ConnectorBody>,
) -> axum::response::Response {
    // This desktop's flows, as a connector of its own (`super::flow_connector`): a FormLogic automation's
    // `connector_request` node, or a paired app, runs a flow shared with apps. Never forwarded to a plugin.
    if connector_id == super::flow_connector::CONNECTOR {
        let st = st.clone();
        let payload = body.payload.unwrap_or(serde_json::Value::Null);
        let result = tokio::task::spawn_blocking(move || {
            super::flow_connector::answer(&st.ledger, &st.flows, st.node.as_ref(), &body.command, &payload, body.idempotency_key.as_deref())
        })
        .await;
        return match result {
            Ok(Ok(value)) => (StatusCode::OK, Json(json!({ "ok": true, "result": value }))).into_response(),
            Ok(Err((status, code, message))) => bridge_error(StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST), code, message),
            Err(join) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", format!("the flow connector failed: {join}")),
        };
    }
    // The host gates first (state, allow-list, journalling), forwards second.
    // Run on a blocking thread: the plugin RPC legitimately takes seconds and
    // must not park an async executor thread for the duration.
    let host = st.host.clone();
    let result = tokio::task::spawn_blocking(move || {
        host.forward_connector(
            &connector_id,
            &body.command,
            body.payload,
            body.idempotency_key.as_deref(),
            CONNECTOR_TIMEOUT,
        )
    })
    .await;

    match result {
        Ok(Ok(value)) => (StatusCode::OK, Json(json!({ "ok": true, "result": value }))).into_response(),
        Ok(Err(e)) => forward_error_response(e),
        Err(join) => bridge_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            format!("forwarding task failed: {join}"),
        ),
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct FinishBody {
    status: String,
    #[serde(default)]
    output: Option<serde_json::Value>,
    #[serde(default)]
    error: Option<crate::bridge::ledger::RunError>,
    /// The worker finishing it: the one that claimed it (claim's own default when neither names one).
    #[serde(default)]
    worker: Option<String>,
}

/// Finalise a run an EXTERNAL claimer executed.
///
/// The desktop's own worker finishes its runs in-process, which is why this
/// route did not exist at first — and its absence made `mode: "queued"` a trap:
/// a browser could claim a run and then had no way to ever record its outcome,
/// so the run sat `running` forever, immune even to cancellation (which only
/// flags; the finisher is whoever executes). The claim/finish pair is only a
/// pair if both halves are reachable.
async fn finish_run(
    State(st): State<BridgeState>,
    Path(id): Path<String>,
    Json(body): Json<FinishBody>,
) -> axum::response::Response {
    let status = match body.status.as_str() {
        "succeeded" => RunStatus::Succeeded,
        "failed" => RunStatus::Failed,
        "timed_out" => RunStatus::TimedOut,
        "cancelled" => RunStatus::Cancelled,
        other => {
            return bridge_error(
                StatusCode::BAD_REQUEST,
                "invalid_request",
                format!("{other:?} is not a terminal status (succeeded | failed | timed_out | cancelled)"),
            )
        }
    };
    // Only the worker holding the claim finishes the run: verify `claimed_by` and finish atomically
    // under the SAME ledger lock so a worker claiming the run in between cannot have it hijacked.
    let worker = body.worker.clone().unwrap_or_else(|| "oaiy-desktop".into());
    // (on a blocking thread, as reserving is: finishing writes the journal and syncs it)
    let ledger = st.ledger.clone();
    let finished = tokio::task::spawn_blocking(move || {
        ledger
            .lock()
            .map(|mut l| {
                if let Some(holder) = l.get(&id).and_then(|r| r.claimed_by).filter(|h| *h != worker) {
                    return Err(format!(
                        "run {id} is claimed by {holder}, not {worker}: only its claimer finishes it"
                    ));
                }
                l.finish(&id, status, body.output, body.error)
            })
            .map_err(|_| ())
    })
    .await;
    let Ok(Ok(finished)) = finished else {
        return bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "run ledger lock poisoned".into());
    };
    match finished {
        Ok(rec) => (StatusCode::OK, Json(rec)).into_response(),
        // The ledger's refusals here are all conflicts: already terminal, a
        // failure with no error, an unknown run. 409 tells the claimer its view
        // of the run is stale — re-read, don't retry blindly.
        Err(e) => bridge_error(StatusCode::CONFLICT, "invalid_request", e),
    }
}

// ------- plugin lifecycle -------

/// A success body for control routes, instead of 204 No Content.
///
/// A bare 204 is correct HTTP and a trap for browser clients: a fetch wrapper
/// that parses every reply as JSON sees an empty body, fails to parse, and
/// reports a transport error — so a start that WORKED is shown to the user as a
/// failure. A tiny body costs nothing and removes the whole class of bug.
fn ok_body() -> axum::response::Response {
    (StatusCode::OK, Json(serde_json::json!({ "ok": true }))).into_response()
}

async fn start_plugin(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    let host = st.host.clone();
    // Blocking: spawn + handshake can take the full HANDSHAKE_TIMEOUT.
    match tokio::task::spawn_blocking(move || host.start(&id)).await {
        Ok(Ok(())) => StatusCode::NO_CONTENT.into_response(),
        Ok(Err(e)) => bridge_error(StatusCode::CONFLICT, "capability_unavailable", e),
        Err(e) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

async fn stop_plugin(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    let host = st.host.clone();
    match tokio::task::spawn_blocking(move || host.stop(&id)).await {
        Ok(Ok(())) => ok_body(),
        Ok(Err(e)) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e),
        Err(e) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

#[derive(Debug, Deserialize)]
struct LogsQuery {
    tail: Option<usize>,
}

async fn plugin_logs(
    State(st): State<BridgeState>,
    Path(id): Path<String>,
    axum::extract::Query(q): axum::extract::Query<LogsQuery>,
) -> axum::response::Response {
    match st.host.logs(&id, q.tail) {
        Some(lines) => (StatusCode::OK, Json(json!({ "lines": lines }))).into_response(),
        // Not running is not an error - logs simply do not exist yet. An empty
        // list keeps a UI polling logs from erroring the moment a plugin stops.
        None => (StatusCode::OK, Json(json!({ "lines": [] }))).into_response(),
    }
}

#[derive(Debug, Deserialize)]
struct EnableBody {
    enabled: bool,
}

async fn set_plugin_enabled(
    State(st): State<BridgeState>,
    Path(id): Path<String>,
    Json(body): Json<EnableBody>,
) -> axum::response::Response {
    if !body.enabled {
        // Disabling a running plugin stops it first - a disabled-but-running
        // plugin would keep serving commands the user just declined.
        let host = st.host.clone();
        let id2 = id.clone();
        let _ = tokio::task::spawn_blocking(move || host.turn_off(&id2)).await;
    }
    match st.plugins.lock() {
        Ok(mut reg) => {
            if body.enabled {
                reg.set_user_disabled(&id, false);
            }
            // Turned off, its modules go now (and their leases with them); turned on, they are back.
            crate::modules::refresh(&reg);
            crate::modules::poke();
            match reg.get(&id) {
                Some(rec) => (StatusCode::OK, Json(rec.clone())).into_response(),
                None => bridge_error(
                    StatusCode::NOT_FOUND,
                    "invalid_request",
                    format!("no plugin named {id:?}"),
                ),
            }
        }
        Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "registry lock poisoned".into()),
    }
}

// ------- runtime readiness -------

/// `GET /api/bridge/status` — is this runtime actually able to run a flow?
///
/// `/api/health` deliberately answers a different question: it asserts identity
/// ("this really is OAIY Desktop") and is open so discovery works. It says
/// nothing about READINESS, so the only way to learn the flow runtime was
/// unusable was to submit a run and get `runtime_unavailable` back. This reports
/// the things that actually stop work: whether the CLI resolves, how deep the
/// queue is, and which plugins are not serving.
///
/// A restricted read — it names plugins and queue state, which is not for an
/// arbitrary remote page.
async fn runtime_status(State(st): State<BridgeState>) -> axum::response::Response {
    // Same resolution a real run performs, so this cannot report ready while a
    // run would fail (or the reverse).
    let cli = crate::bridge::worker::cli_status();
    let cli_kind = match &cli {
        Some(crate::bridge::worker::CliInvocation::Node { .. }) => "node",
        Some(crate::bridge::worker::CliInvocation::Binary { .. }) => "binary",
        None => "missing",
    };
    // And what that CLI RUNS flows on. Read from the probe's cache only — a
    // probe is a child process that hashes and compiles the engine, and this
    // handler is polled every few seconds by the UI. A cold cache is reported
    // as `unknown` and filled on a thread of its own (the worker also fills it
    // at start), so the next poll has the answer.
    let node_exe = st.node.as_ref().and_then(|n| n.resolve());
    let engine = cli
        .as_ref()
        .map(|c| crate::bridge::worker::cached_engine_probe(c, node_exe.as_deref()));
    if let (Some(c), Some(None)) = (&cli, &engine) {
        crate::bridge::worker::warm_engine_probe(c.clone(), node_exe.clone());
    }
    let engine_ready = matches!(engine, Some(Some(crate::bridge::worker::EngineProbe::Ready(_))));
    let engine_json = match &engine {
        Some(Some(crate::bridge::worker::EngineProbe::Ready(id))) => json!({
            "name": id.name, "release": id.release, "status": "ready",
        }),
        Some(Some(crate::bridge::worker::EngineProbe::Unavailable { reason })) => json!({
            "name": serde_json::Value::Null, "release": serde_json::Value::Null,
            "status": "unavailable", "reason": reason,
        }),
        // No CLI at all, or a cache still cold: nothing is known yet.
        _ => json!({
            "name": serde_json::Value::Null, "release": serde_json::Value::Null, "status": "unknown",
        }),
    };

    // `failed` is carried here so Overview can point at the run history without
    // paging it — a machine where flows are quietly failing should say so on the
    // first screen rather than only on the one you have to think to open.
    // And when the newest of them ended (`lastFailedAt`): Overview tells "failed since you last looked" by it, which a
    // count could not do once runs were cleared or the oldest let go.
    let (queued, total_runs, failed_runs, last_failed) = match st.ledger.lock() {
        Ok(l) => {
            let counts = l.status_counts();
            let failed = counts.get(&RunStatus::Failed).copied().unwrap_or(0)
                + counts.get(&RunStatus::TimedOut).copied().unwrap_or(0);
            (
                counts.get(&RunStatus::Queued).copied().unwrap_or(0),
                l.len(),
                failed,
                l.last_failed_ms(),
            )
        }
        Err(_) => (0, 0, 0, None),
    };
    let last_failed_at = last_failed
        .and_then(|ms| chrono::DateTime::from_timestamp_millis(ms as i64))
        .map(|at| at.to_rfc3339_opts(chrono::SecondsFormat::Millis, true));

    let plugins: Vec<serde_json::Value> = match st.plugins.lock() {
        Ok(mut reg) => {
            reg.scan();
            reg.list()
                .into_iter()
                .map(|r| {
                    json!({ "id": r.id, "state": r.state, "reason": r.reason,
                            "servesCommands": r.state.accepts_commands() })
                })
                .collect()
        }
        Err(_) => Vec::new(),
    };
    let plugins_serving = plugins
        .iter()
        .filter(|p| p.get("servesCommands").and_then(serde_json::Value::as_bool) == Some(true))
        .count();

    // The bundled CLI is a Node script, so a resolved CLI is not enough: without
    // a Node runtime the spawn fails and the run dies with a confusing error.
    let node = st.node.as_ref().map(|n| n.snapshot());
    let node_ok = node.as_ref().map(|n| n.available).unwrap_or(true);
    // Ready means a run would work: a CLI, a Node to start it with, and that
    // CLI answering that it runs flows on ZIPP. A resolved CLI whose engine is
    // missing fails every run `runtime_unavailable`; saying "ready" over that
    // sends the user hunting for a link problem.
    //
    // The probe's `Ready` answer is not kept for ever on this claim's account:
    // a RUN that comes back `Unavailable` replaces it (worker.rs,
    // `remember_run_refusal`), so an engine that broke under an unchanged
    // `oaiy.mjs` — a quarantined or half-replaced wasm — turns this to
    // `unavailable` on the next poll rather than at the next restart.
    let ready = cli.is_some() && node_ok && engine_ready;
    (
        StatusCode::OK,
        Json(json!({
            "ready": ready,
            "deviceId": st.device_id,
            "flowRuntime": {
                "cliResolved": cli.is_some(),
                "cliKind": cli_kind,
                "engine": engine_json,
                // The fix, in the response, so a caller does not have to go
                // looking for what "not resolved" means.
                // Name the ACTUAL blocker: "no CLI", "no Node to run it with"
                // and "a CLI without its engine" need different fixes, and
                // conflating them sends the user the wrong way.
                "detail": if cli.is_none() {
                    Some("Install the `oaiy` CLI so it is on PATH, or set OAIY_CLI to the path of cli/bin/oaiy.mjs.".to_string())
                } else if !node_ok {
                    Some("A Node runtime is required to run the bundled CLI — install it from OAIY Desktop, or put node on PATH.".to_string())
                } else if let Some(Some(crate::bridge::worker::EngineProbe::Unavailable { reason })) = &engine {
                    Some(format!(
                        "the OAIY CLI does not run user logic on ZIPP: {reason}. {}",
                        crate::bridge::worker::engine_fix_hint()
                    ))
                } else if !engine_ready {
                    Some("checking which engine the OAIY CLI runs flows on…".to_string())
                } else {
                    None
                },
            },
            "nodeRuntime": node,
            "runs": { "queued": queued, "known": total_runs, "failed": failed_runs, "lastFailedAt": last_failed_at },
            "plugins": { "serving": plugins_serving, "total": plugins.len(), "detail": plugins },
        })),
    )
        .into_response()
}

// ------- plugin-contributed service definitions -------

/// Every service definition contributed by an installed plugin, with provenance.
fn collect_definitions(st: &BridgeState) -> Vec<crate::plugins::definitions::ServiceDefinition> {
    let Ok(mut reg) = st.plugins.lock() else { return Vec::new() };
    // Discovery must not depend on call order (the same reason capabilities
    // scans): a fresh process should list definitions on the first request.
    reg.scan();
    let mut out = Vec::new();
    for rec in reg.list() {
        // A plugin that is still running when its folder stops verifying keeps its
        // manifest (its process was started from it), but the definition files are read
        // from that folder now, and a swapped one could point an action at another of
        // the plugin's commands. Nothing is offered from a package that does not verify.
        if rec.refused_by_trust() {
            continue;
        }
        if let Some(m) = rec.manifest.as_ref() {
            out.extend(crate::plugins::definitions::load_for_plugin(&rec.dir, m));
        }
    }
    out
}

/// `GET /api/services/definitions` — the invocable action surfaces plugins add.
async fn list_service_definitions(State(st): State<BridgeState>) -> axum::response::Response {
    let defs = collect_definitions(&st);
    (StatusCode::OK, Json(json!({ "definitions": defs }))).into_response()
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct InvokeBody {
    #[serde(default)]
    input: Option<serde_json::Value>,
    #[serde(default)]
    idempotency_key: Option<String>,
}

/// `POST /api/services/actions/:definition_id/:action_id/invoke`
///
/// Resolves the action to the plugin connector command it declares and forwards
/// it down the ORDINARY gated path — same capability check, same journalling
/// rule. A definition is a documented facade, not a way around the gate.
async fn invoke_service_action(
    State(st): State<BridgeState>,
    Path((definition_id, action_id)): Path<(String, String)>,
    body: Option<Json<InvokeBody>>,
) -> axum::response::Response {
    let body = body.map(|Json(b)| b).unwrap_or_default();
    let defs = collect_definitions(&st);
    let Some(def) = defs.iter().find(|d| d.id == definition_id) else {
        return bridge_error(
            StatusCode::NOT_FOUND,
            "invalid_request",
            format!("no service definition {definition_id:?}"),
        );
    };
    let Some(action) = def.action(&action_id) else {
        return bridge_error(
            StatusCode::NOT_FOUND,
            "invalid_request",
            format!("{definition_id:?} has no action {action_id:?}"),
        );
    };
    if action.transport.kind != "plugin-command" {
        return bridge_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            format!("action {action_id:?} uses an unsupported transport {:?}", action.transport.kind),
        );
    }
    let Some(command) = action.transport.command.clone() else {
        return bridge_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            format!("action {action_id:?} declares no command"),
        );
    };

    let host = st.host.clone();
    let connector_id = def.plugin_id.clone();
    let payload = body.input;
    let key = body.idempotency_key;
    let timeout = action
        .timeout_ms
        .map(std::time::Duration::from_millis)
        .unwrap_or(CONNECTOR_TIMEOUT);
    let result = tokio::task::spawn_blocking(move || {
        host.forward_connector(&connector_id, &command, payload, key.as_deref(), timeout)
    })
    .await;

    match result {
        Ok(Ok(value)) => (StatusCode::OK, Json(json!({ "ok": true, "result": value }))).into_response(),
        Ok(Err(e)) => forward_error_response(e),
        Err(e) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

// ------- plugin install / uninstall -------

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct InstallBody {
    /// A path ON THIS MACHINE: a plugin directory, or a `.tar.gz` of one.
    /// Deliberately not a URL — this route installs native code, and fetching
    /// that from the network would make it a remote-code-install primitive.
    source: String,
}

/// `POST /api/plugins/install` — install (or replace) a plugin from a local path.
///
/// PRIVILEGED: installing a plugin means installing native code that the host
/// will supervise, so a paired web page must never reach this — only OAIY's own
/// window or a token holder (see `is_ai_exec_path`'s sibling classification in
/// http.rs).
async fn install_plugin(
    State(st): State<BridgeState>,
    Json(body): Json<InstallBody>,
) -> axum::response::Response {
    let raw = body.source.trim();
    // Strip matching surrounding quotes (e.g. Windows Explorer "Copy as path").
    let unquoted = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
        .unwrap_or(raw)
        .trim();
    let source = std::path::PathBuf::from(unquoted);
    if source.as_os_str().is_empty() {
        return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", "a source path is required".into());
    }
    let (root, trust) = match st.plugins.lock() {
        Ok(reg) => (reg.root().to_path_buf(), reg.trust()),
        Err(_) => {
            return bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "plugin registry lock poisoned".into())
        }
    };

    // A running plugin holds its executable open, so replacing it would fail mid-way (or, on a Mac, leave it running
    // from a folder taken away under it). The install stops the plugin it replaces once the package is unpacked and
    // its id known, a folder's or an archive's alike, and starts it again after: the new one, or the old one put back
    // where the swap failed. Left stopped, an update of the phone plugin ended its calls until someone pressed Start,
    // under a toast that said "Updated".
    let host = st.host.clone();
    let installed = tokio::task::spawn_blocking(move || {
        let mut was_running = None;
        let installed = crate::plugins::install::install_from_path_stopping(&source, &root, &trust, |id| {
            // (or was about to: one between a crash and its restart, which this stop takes away, as well)
            if host.kept_running(id) {
                was_running = Some(id.to_string());
            }
            let _ = host.stop(id);
        });
        let again = was_running.map(|id| start_again(&host, &id, &installed));
        (installed, again)
    })
    .await;

    match installed {
        Ok((Ok(out), again)) => {
            // Pick the new plugin up immediately rather than on the next poll.
            let mut setup = None;
            if let Ok(mut reg) = st.plugins.lock() {
                reg.scan();
                crate::modules::refresh(&reg);
                setup = reg.get(&out.id).and_then(crate::setup::declared).cloned();
            }
            crate::modules::poke();
            let mut reply = install_reply(&out, setup.as_ref());
            match again {
                Some(Ok(())) => reply["restarted"] = json!(true),
                Some(Err(why)) => reply["notRestarted"] = json!(why),
                None => {}
            }
            (StatusCode::OK, Json(reply)).into_response()
        }
        Ok((Err(e), again)) => bridge_error(StatusCode::BAD_REQUEST, "invalid_request", match again {
            Some(Ok(())) => format!("{e}; the plugin was started again as it was"),
            Some(Err(why)) => format!("{e}; and {why}"),
            None => e,
        }),
        Err(e) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

/// A plugin an install stopped (`id`, which was running), started again: the new package where it was installed,
/// else the one it replaced, which the install put back. Not a new package that may not run yet (unsigned, in a
/// release build, and not trusted by the person): that is said, and the person trusts it first. The start
/// verifies the package again from its bytes whichever it is ([`crate::plugins::PluginHost::start`]). Why it was not
/// started, where it was not.
fn start_again(
    host: &std::sync::Arc<crate::plugins::PluginHost>,
    id: &str,
    installed: &Result<crate::plugins::install::Installed, String>,
) -> Result<(), String> {
    if let Ok(out) = installed {
        if !out.trust.allows_launch() {
            let why = out.trust.reason.as_deref().unwrap_or("it is not trusted to run").trim_end_matches('.');
            return Err(format!("{id} was not started again: its new package does not run until you trust it in Plugins ({why})"));
        }
    }
    host.start(id).map_err(|e| format!("{id} was not started again: {e}"))
}

/// What an install answers: the plugin installed, and when it declares a
/// setup, its version and title, so the window that installed it can open
/// its setup wizard (or, for an update, nudge when the version went up).
/// And what its package was found to be, so the window can say a plugin that
/// will not start until it is trusted is not broken.
fn install_reply(out: &crate::plugins::install::Installed, setup: Option<&crate::plugins::manifest::SetupDecl>) -> serde_json::Value {
    let mut reply = json!({
        "id": out.id,
        "name": out.name,
        "version": out.version,
        "replaced": out.replaced,
        "trust": out.trust,
    });
    if let Some(setup) = setup {
        reply["setup"] = json!({ "version": setup.version, "title": setup.title });
    }
    reply
}

/// `DELETE /api/plugins/:id` — stop a plugin and remove it from disk. PRIVILEGED.
async fn uninstall_plugin(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    let root = match st.plugins.lock() {
        Ok(reg) => reg.root().to_path_buf(),
        Err(_) => {
            return bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "plugin registry lock poisoned".into())
        }
    };
    let host = st.host.clone();
    let id2 = id.clone();
    let removed = tokio::task::spawn_blocking(move || {
        // Stop first: on Windows the running executable pins its own directory.
        let _ = host.stop(&id2);
        crate::plugins::install::uninstall(&id2, &root)
    })
    .await;

    match removed {
        Ok(Ok(())) => {
            if let Ok(mut reg) = st.plugins.lock() {
                reg.forget(&id);
                reg.scan();
                crate::modules::refresh(&reg);
            }
            crate::modules::poke();
            StatusCode::NO_CONTENT.into_response()
        }
        Ok(Err(e)) => bridge_error(StatusCode::NOT_FOUND, "invalid_request", e),
        Err(e) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

/// `POST /api/plugins/:id/trust` — trust this exact, unsigned package. PRIVILEGED.
///
/// The one thing a person can do about a plugin a release build holds back because it
/// has no signature. It takes the plugin's id and nothing else: the folder is the one the
/// registry already holds for that id, and no path, URL or body from a caller is read,
/// so it cannot be pointed at something the person did not install. What it records is a
/// digest of every file in that folder (see `plugins::trust`): any change ends the trust.
///
/// A package that carries a signature is refused (409): it is verified or quarantined by
/// that signature, and no click turns a failed one into a good one.
async fn trust_plugin(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    let (dir, trust) = {
        let mut reg = match st.plugins.lock() {
            Ok(r) => r,
            Err(_) => {
                return bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "plugin registry lock poisoned".into())
            }
        };
        reg.scan();
        let Some(rec) = reg.get(&id) else {
            return bridge_error(StatusCode::NOT_FOUND, "invalid_request", format!("no plugin named {id:?}"));
        };
        if rec.trust.is_none() {
            // Its manifest could not be loaded, so there is no plugin to trust.
            return bridge_error(
                StatusCode::CONFLICT,
                "invalid_request",
                format!("{id} cannot be trusted: {}", rec.reason.clone().unwrap_or_else(|| "its manifest is invalid".into())),
            );
        }
        (rec.dir.clone(), reg.trust())
    };

    // Reads and hashes every file of the package: off the async threads, and with no
    // registry lock held.
    let plugin_id = id.clone();
    let trusted = tokio::task::spawn_blocking(move || trust.trust_local(&dir, &plugin_id)).await;
    match trusted {
        Ok(Ok(_)) => match st.plugins.lock() {
            Ok(mut reg) => {
                // Brought in now, not on the next poll: it can be started.
                reg.scan();
                crate::modules::refresh(&reg);
                crate::modules::poke();
                match reg.get(&id) {
                    Some(rec) => (StatusCode::OK, Json(rec.clone())).into_response(),
                    None => bridge_error(StatusCode::NOT_FOUND, "invalid_request", format!("no plugin named {id:?}")),
                }
            }
            Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "plugin registry lock poisoned".into()),
        },
        Ok(Err(e)) => bridge_error(StatusCode::CONFLICT, "invalid_request", e),
        Err(e) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

// ------- plugin-contributed UI -------

/// Content type for a plugin UI asset, by extension. Deliberately a small
/// allow-list: anything else is served as an opaque download rather than
/// something the webview will execute.
fn ui_content_type(path: &str) -> &'static str {
    let ext = path.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        _ => "application/octet-stream",
    }
}

/// `asset` of the plugin at `dir`, from where it really is: a plain path can still lead out of the folder through a link in
/// it, and a package nobody signed has no list of files to be held to.
fn read_under(dir: &std::path::Path, asset: &str) -> Result<Vec<u8>, (StatusCode, String)> {
    let unreadable = |e: std::io::Error| (StatusCode::NOT_FOUND, format!("cannot read {asset:?}: {e}"));
    let root = std::fs::canonicalize(dir).map_err(unreadable)?;
    let file = std::fs::canonicalize(dir.join(asset)).map_err(unreadable)?;
    if !file.starts_with(&root) {
        return Err((StatusCode::FORBIDDEN, format!("{asset:?} is not under the plugin's folder")));
    }
    std::fs::read(&file).map_err(unreadable)
}

/// `GET /api/plugins/:id/ui/:screen/*path` — serve one plugin-shipped UI asset.
///
/// A plugin may contribute screens (`manifest.ui.screens[]`): static HTML/CSS/JS
/// that the desktop hosts in an iframe, so a plugin can ship its own interface
/// (the Aokie plugin's "AI Receptionist", for example) instead of being limited
/// to the generic Plugins card.
///
/// Only files the screen DECLARES in its `files` list are served. That, not path
/// arithmetic, is the real guard: a traversal string simply won't be in the
/// allow-list, and neither will the plugin's own executables, DLLs or manifest.
/// The path is additionally held to the rule of a signed package's paths
/// ([`crate::plugins::trust::plain_package_path`]) whatever the manifest said, and
/// what is read must really be under the plugin's folder.
async fn plugin_ui_asset(
    State(st): State<BridgeState>,
    Path((id, screen, asset)): Path<(String, String, String)>,
) -> axum::response::Response {
    // Cheap structural rejects before touching the registry. Not just `/` and `..`: on
    // Windows `dir.join` with a drive path throws `dir` away, and such a string was in the
    // allow-list of any manifest that listed it.
    let asset = asset.replace('\\', "/");
    if crate::plugins::trust::plain_package_path(&asset).is_err() {
        return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", "invalid asset path".into());
    }

    let (dir, declared, trust, signed) = {
        let mut reg = match st.plugins.lock() {
            Ok(r) => r,
            Err(_) => {
                return bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "plugin registry lock poisoned".into())
            }
        };
        // The registry is populated lazily by scan(). Scan only on a MISS: an
        // iframe pulls a dozen assets per screen and rescanning each time would
        // stat the whole plugins tree over and over — but a screen must still
        // load in a fresh process that has not listed plugins yet, rather than
        // depending on which route the UI happened to call first.
        if reg.get(&id).is_none() {
            reg.scan();
        }
        let Some(rec) = reg.get(&id) else {
            return bridge_error(StatusCode::NOT_FOUND, "invalid_request", format!("no plugin {id:?}"));
        };
        // A screen is code the dashboard runs, from a folder on disk. A plugin whose
        // package does not verify (one that was running when its folder changed keeps its
        // manifest, and so still names its screens) serves none of it: what it says of
        // itself is what the listing says, and the two must not disagree.
        if rec.refused_by_trust() {
            let why = rec.trust.as_ref().and_then(|t| t.reason.clone()).unwrap_or_else(|| "its package is not trusted".into());
            return bridge_error(StatusCode::FORBIDDEN, "capability_unavailable", format!("the screens of {id:?} are not served: {why}"));
        }
        let signed = rec.trust.as_ref().is_some_and(|t| t.state == crate::plugins::TrustState::Verified);
        // The declared file list for THIS screen, from the manifest's `ui` block
        // (retained verbatim in `extra`, since the host has no other opinion on it).
        let files: Vec<String> = rec
            .manifest
            .as_ref()
            .and_then(|m| m.extra.get("ui"))
            .and_then(|ui| ui.get("screens"))
            .and_then(|s| s.as_array())
            .and_then(|screens| {
                screens
                    .iter()
                    .find(|s| s.get("id").and_then(|v| v.as_str()) == Some(screen.as_str()))
            })
            .and_then(|s| s.get("files"))
            .and_then(|f| f.as_array())
            .map(|f| f.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
            .unwrap_or_default();
        (rec.dir.clone(), files, reg.trust(), signed)
    };

    if declared.is_empty() {
        return bridge_error(
            StatusCode::NOT_FOUND,
            "invalid_request",
            format!("plugin {id:?} declares no screen {screen:?}"),
        );
    }
    if !declared.iter().any(|f| f.replace('\\', "/") == asset) {
        return bridge_error(
            StatusCode::FORBIDDEN,
            "capability_denied",
            format!("{asset:?} is not declared by screen {screen:?}"),
        );
    }

    // Read once, off the async threads. From a package that carries a signature the file
    // is served only if it is exactly what was signed: the scan's answer can be a few
    // seconds old, and a file swapped since then (with its size and time put back) is
    // not one it could tell. A package nobody signed has nothing to compare with; it was
    // let through above by its own verdict (a developer build, or the person's trust).
    let served = {
        let (dir, asset, id) = (dir.clone(), asset.clone(), id.clone());
        tokio::task::spawn_blocking(move || match trust.read_signed_file(&dir, &id, &asset) {
            Ok(Some(bytes)) => Ok(bytes),
            Ok(None) if signed => Err((StatusCode::FORBIDDEN, format!("the signature of {id:?} is gone, so {asset:?} cannot be checked"))),
            Ok(None) => read_under(&dir, &asset),
            Err(why) => Err((StatusCode::FORBIDDEN, why)),
        })
        .await
    };
    match served {
        Ok(Ok(bytes)) => (
            StatusCode::OK,
            [
                (axum::http::header::CONTENT_TYPE, ui_content_type(&asset)),
                // Plugin assets change when the plugin is updated, never mid-run.
                (axum::http::header::CACHE_CONTROL, "no-cache"),
            ],
            bytes,
        )
            .into_response(),
        Ok(Err((status, why))) => {
            let code = if status == StatusCode::FORBIDDEN { "capability_unavailable" } else { "invalid_request" };
            bridge_error(status, code, why)
        }
        Err(e) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e.to_string()),
    }
}

// ------- triggers -------

#[derive(Debug, Deserialize)]
struct DeadQuery {
    limit: Option<usize>,
}

async fn list_dead_letters(
    State(st): State<BridgeState>,
    axum::extract::Query(q): axum::extract::Query<DeadQuery>,
) -> axum::response::Response {
    match st.dead.lock() {
        Ok(d) => (
            StatusCode::OK,
            Json(json!({ "deadLetters": d.list(q.limit.unwrap_or(100).min(200)), "total": d.len() })),
        )
            .into_response(),
        Err(_) => bridge_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "dead-letter queue lock poisoned".into(),
        ),
    }
}

/// Re-dispatch one dead letter against the current bindings.
///
/// `200` either way — the interesting part is `reserved`, because a redrive that
/// legitimately fails again (the guard still refuses, the binding is still
/// broken) is not a request error. Reporting it as one would have callers
/// retrying a thing that will never work.
///
/// On a blocking thread: a redrive is a full dispatch, and a dispatch decides
/// its conditions on ZIPP — which takes a process-wide lock and, if no child is
/// up, starts one. That is seconds of blocking, and it must not sit on a tokio
/// worker.
async fn redrive_dead_letter(
    State(st): State<BridgeState>,
    Path(id): Path<String>,
) -> axum::response::Response {
    let host = st.host.clone();
    let wanted = id.clone();
    let redriven = match tokio::task::spawn_blocking(move || host.redrive(&id)).await {
        Ok(r) => r,
        Err(e) => {
            return bridge_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal",
                format!("the redrive did not run: {e}"),
            )
        }
    };
    match redriven {
        Some((outcomes, reserved)) => (
            StatusCode::OK,
            Json(json!({ "reserved": reserved, "outcomes": outcomes })),
        )
            .into_response(),
        None => bridge_error(
            StatusCode::NOT_FOUND,
            "invalid_request",
            format!("unknown dead letter {wanted}"),
        ),
    }
}

async fn delete_dead_letter(
    State(st): State<BridgeState>,
    Path(id): Path<String>,
) -> axum::response::Response {
    match st.dead.lock() {
        Ok(mut d) => {
            if d.remove(&id) {
                StatusCode::NO_CONTENT.into_response()
            } else {
                bridge_error(
                    StatusCode::NOT_FOUND,
                    "invalid_request",
                    format!("unknown dead letter {id}"),
                )
            }
        }
        Err(_) => bridge_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal",
            "dead-letter queue lock poisoned".into(),
        ),
    }
}

async fn list_triggers(State(st): State<BridgeState>) -> axum::response::Response {
    match st.host.triggers.lock() {
        Ok(t) => (StatusCode::OK, Json(json!({ "bindings": t.list() }))).into_response(),
        Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "trigger store lock poisoned".into()),
    }
}

/// Save a trigger binding, checking its condition first.
///
/// The condition is JavaScript, and the only thing that can honestly say
/// whether it parses is the engine that will run it. That engine is a child
/// process behind a process-wide lock, so it is asked on a blocking thread and
/// BEFORE `st.host.triggers` is locked — holding the store's lock across a
/// script host that may be starting would stall `GET /api/bridge/triggers`,
/// whose whole job is to answer immediately.
///
/// An expression the engine refuses is a 400, not a saved binding with a
/// warning: a binding that cannot be evaluated looks correct in the list and is
/// incapable of ever firing, which is the trigger bug that is hardest to find.
/// Refusing it puts the error where the mistake is. An engine that could not be
/// REACHED is different — that is our problem, not the author's — so the binding
/// is saved and the answer says it went unchecked. Nothing unsafe follows:
/// dispatch decides every condition on ZIPP too, and fails closed.
///
/// One that is switched off is saved whatever its condition is, and the answer
/// says what is wrong with it: a trigger stored with one that does not parse
/// could not be switched off otherwise.
async fn upsert_trigger(
    State(st): State<BridgeState>,
    Json(mut binding): Json<crate::bridge::triggers::TriggerBinding>,
) -> axum::response::Response {
    use crate::bridge::conditions::CheckOutcome;

    let mut warning: Option<String> = None;
    // Stored as the next start will read it: every start rewrites a bare `event` in a condition to `event.data`
    // (triggers::migrate_condition), so one saved bare changed meaning at the next start, the envelope becoming its
    // data. Rewritten now, said to the caller, and the same before and after a restart.
    if let Some(rewritten) = binding.condition.as_deref().and_then(crate::bridge::triggers::migrate_condition) {
        warning = Some(format!("condition stored as {rewritten:?}: a bare event reads the event's data"));
        binding.condition = Some(rewritten);
    }
    if let Some(expr) = crate::bridge::triggers::condition_of(&binding).map(str::to_string) {
        let scripts = st.host.script_evaluator();
        let source = expr.clone();
        let checked = tokio::task::spawn_blocking(move || {
            crate::bridge::conditions::check(scripts.as_ref(), &source)
        })
        .await
        .unwrap_or_else(|e| CheckOutcome::Unchecked(format!("the check did not run: {e}")));
        let unsure = match checked {
            CheckOutcome::Parses => None,
            CheckOutcome::Rejected(why) if binding.enabled => {
                return bridge_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request",
                    format!("condition cannot be evaluated ({why}): {expr}"),
                )
            }
            CheckOutcome::Rejected(why) => Some(format!("condition cannot be evaluated ({why}), so it cannot be switched on")),
            CheckOutcome::Unchecked(why) => Some(format!("condition not checked: {why}")),
        };
        if let Some(unsure) = unsure {
            warning = Some(match warning.take() {
                Some(w) => format!("{w}; {unsure}"),
                None => unsure,
            })
        }
    }

    match st.host.triggers.lock() {
        Ok(mut t) => match t.upsert(binding) {
            Ok(()) => {
                let mut body = json!({ "bindings": t.list() });
                if let Some(warning) = warning {
                    body["warning"] = serde_json::Value::String(warning);
                }
                (StatusCode::OK, Json(body)).into_response()
            }
            Err(e) => bridge_error(StatusCode::BAD_REQUEST, "invalid_request", e),
        },
        Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "trigger store lock poisoned".into()),
    }
}

async fn delete_trigger(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    match st.host.triggers.lock() {
        Ok(mut t) => match t.remove(&id) {
            Ok(true) => StatusCode::NO_CONTENT.into_response(),
            Ok(false) => bridge_error(StatusCode::NOT_FOUND, "invalid_request", format!("no binding {id:?}")),
            Err(e) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", e),
        },
        Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "trigger store lock poisoned".into()),
    }
}

// ------- events (polling) -------

#[derive(Debug, Deserialize)]
struct EventsQuery {
    #[serde(default)]
    since: u64,
    limit: Option<usize>,
}

async fn poll_events(
    State(st): State<BridgeState>,
    axum::extract::Query(q): axum::extract::Query<EventsQuery>,
) -> axum::response::Response {
    let (events, next) = st.host.events_page(q.since, q.limit.unwrap_or(100).min(500));
    (StatusCode::OK, Json(json!({ "events": events, "next": next }))).into_response()
}

// ------- flows -------

async fn list_flows(State(st): State<BridgeState>) -> axum::response::Response {
    // A macro is said to be one (`macro: true`): the editor keeps the person's macros here for the flows that use
    // them, and a list of flows names it as the part it is, not as one more flow.
    let flows: Vec<serde_json::Value> = st
        .flows
        .listed()
        .into_iter()
        .map(|f| {
            let mut entry = json!({ "flowId": f.id, "name": f.name.unwrap_or_else(|| f.id.clone()) });
            if f.is_macro {
                entry["macro"] = json!(true);
            }
            entry
        })
        .collect();
    (StatusCode::OK, Json(json!({ "flows": flows }))).into_response()
}

async fn put_flow(
    State(st): State<BridgeState>,
    Path(id): Path<String>,
    body: String,
) -> axum::response::Response {
    match st.flows.put(&id, &body) {
        Ok(_) => (StatusCode::OK, Json(json!({ "flowId": id }))).into_response(),
        Err(e) => bridge_error(StatusCode::BAD_REQUEST, "invalid_request", e),
    }
}

/// A stored flow, as it was put (the agent reads a tool flow's inputs from it).
async fn get_flow(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    match st.flows.get(&id) {
        Some(body) => ([(axum::http::header::CONTENT_TYPE, "application/json")], body).into_response(),
        None => bridge_error(StatusCode::NOT_FOUND, "invalid_request", format!("no flow {id:?}")),
    }
}

async fn delete_flow(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    match st.flows.delete(&id) {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => bridge_error(StatusCode::NOT_FOUND, "invalid_request", format!("no flow {id:?}")),
        Err(e) => bridge_error(StatusCode::BAD_REQUEST, "invalid_request", e),
    }
}

// ------- pairing -------

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct PairingRequestBody {
    /// Consuming product, e.g. "formlogic". Displayed to the user; not trusted.
    product: String,
    #[serde(default)]
    label: Option<String>,
    /// What it asks for: `apps` (the default) or `agent` (`pairing::PairingAccess`).
    #[serde(default)]
    access: Option<String>,
}

/// Raise a pairing request. UNAUTHENTICATED by design — its only power is to put
/// a prompt in front of the user, who is the actual trust boundary. The response
/// carries the code the consumer shows so the user can confirm it matches the
/// prompt. The Origin (a real browser cannot forge it) is captured for the
/// prompt.
async fn create_pairing(
    State(st): State<BridgeState>,
    headers: axum::http::HeaderMap,
    Json(body): Json<PairingRequestBody>,
) -> axum::response::Response {
    use super::pairing::{asking_origin, is_product_name, shown_label, PairingAccess, MAX_LABEL_CHARS, MAX_PRODUCT_CHARS};
    if body.product.trim().is_empty() {
        return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", "product is required".into());
    }
    // (both are shown in the prompt: nothing real is longer, and a page must not fill the window with one)
    if body.product.chars().count() > MAX_PRODUCT_CHARS {
        return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", format!("product is longer than {MAX_PRODUCT_CHARS} characters"));
    }
    // (the asker's own word, shown beside the address it really asks from: a short name cannot be written to read as an address)
    if !is_product_name(&body.product) {
        return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", "product is a short name: lower-case letters, digits, '.', '_' and '-'".into());
    }
    if body.label.as_deref().is_some_and(|l| l.chars().count() > MAX_LABEL_CHARS) {
        return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", format!("label is longer than {MAX_LABEL_CHARS} characters"));
    }
    let label = shown_label(body.label);
    let access = match body.access.as_deref() {
        None => PairingAccess::Apps,
        Some(name) => match PairingAccess::by_name(name) {
            Some(access) => access,
            None => return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", format!("access {name:?} is not apps or agent")),
        },
    };
    // A program on this computer sends no Origin and is asked about as one. A request that does send one names the
    // page that asks, or is refused: `null` (a sandboxed frame, a file) and a header that is no page's address name none.
    let origin = match headers.get(axum::http::header::ORIGIN) {
        None => Ok(None),
        Some(sent) => sent.to_str().map_err(|_| "the Origin of the request is not a page's address").and_then(|sent| asking_origin(Some(sent))),
    };
    let origin = match origin {
        Ok(origin) => origin,
        Err(why) => return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", why.into()),
    };
    // OAIY's own windows are handed their token and never ask to pair. A request under one of their names (the form
    // Windows gives them: `http://oaiy.localhost`, which a page served from this computer's port 80 has too) comes from
    // something else that has the name, and its prompt would read "From http://oaiy.localhost": OAIY itself, to
    // whoever reads it, with a grant for that page at the end of it.
    if origin.as_deref().is_some_and(crate::http::is_name_only_origin) {
        let why = "a page under the name of one of OAIY's own windows cannot be paired: OAIY's windows are not paired, and nothing else may ask as one";
        return bridge_error(StatusCode::BAD_REQUEST, "invalid_request", why.into());
    }
    match st.pairing.lock() {
        Ok(mut mgr) => match mgr.request_for(&body.product, label, origin, access) {
            Ok(req) => (
                StatusCode::CREATED,
                Json(json!({ "pairingId": req.pairing_id, "code": req.code, "status": req.status, "access": req.access })),
            )
                .into_response(),
            Err(why) => bridge_error(StatusCode::TOO_MANY_REQUESTS, "rate_limited", why),
        },
        Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "pairing lock poisoned".into()),
    }
}

/// The consumer polls for approval. Open — a pairingId is an unguessable handle,
/// and the token is only ever returned to whoever holds it. Returns the status
/// and, once approved, the token for the consumer to store. Re-fetchable by the
/// id-holder until the request ages out (so a dropped response can retry), not
/// single-use — the unguessable id and the TTL bound the exposure.
async fn poll_pairing(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    match st.pairing.lock() {
        Ok(mut mgr) => match mgr.poll(&id) {
            Some(req) => (
                StatusCode::OK,
                Json(json!({ "status": req.status, "token": req.token, "product": req.product, "access": req.access })),
            )
                .into_response(),
            None => bridge_error(StatusCode::NOT_FOUND, "invalid_request", format!("unknown pairing {id}")),
        },
        Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "pairing lock poisoned".into()),
    }
}

/// Pending requests for the approval UI. PRIVILEGED — only OAIY's own webview (or
/// a token holder) may see who is asking and act on it.
async fn list_pending_pairings(State(st): State<BridgeState>) -> axum::response::Response {
    match st.pairing.lock() {
        Ok(mut mgr) => (StatusCode::OK, Json(json!({ "pending": mgr.pending() }))).into_response(),
        Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "pairing lock poisoned".into()),
    }
}

/// Approve a pending request — the user's trust act. PRIVILEGED.
async fn approve_pairing(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    match st.pairing.lock() {
        Ok(mut mgr) => match mgr.approve(&id) {
            // The token is not returned here — the requester collects it by
            // polling, so it only travels to whoever holds the pairingId.
            Ok(_) => StatusCode::NO_CONTENT.into_response(),
            Err(e) => bridge_error(StatusCode::CONFLICT, "invalid_request", e),
        },
        Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "pairing lock poisoned".into()),
    }
}

/// Deny a pending request. PRIVILEGED.
async fn deny_pairing(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    match st.pairing.lock() {
        Ok(mut mgr) => match mgr.deny(&id) {
            Ok(()) => ok_body(),
            Err(e) => bridge_error(StatusCode::NOT_FOUND, "invalid_request", e),
        },
        Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "pairing lock poisoned".into()),
    }
}

/// The apps currently paired, secret-free. PRIVILEGED.
async fn list_paired(State(st): State<BridgeState>) -> axum::response::Response {
    match st.pairing.lock() {
        Ok(mut mgr) => (StatusCode::OK, Json(json!({ "paired": mgr.paired() }))).into_response(),
        Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "pairing lock poisoned".into()),
    }
}

/// Revoke a granted token by its public id (unpair). PRIVILEGED.
async fn revoke_pairing(State(st): State<BridgeState>, Path(id): Path<String>) -> axum::response::Response {
    match st.pairing.lock() {
        Ok(mut mgr) => {
            if mgr.revoke(&id) {
                StatusCode::NO_CONTENT.into_response()
            } else {
                bridge_error(StatusCode::NOT_FOUND, "invalid_request", format!("no paired app {id}"))
            }
        }
        Err(_) => bridge_error(StatusCode::INTERNAL_SERVER_ERROR, "internal", "pairing lock poisoned".into()),
    }
}

/// The largest request a run or a connector command takes: a run's inputs may be pictures given inline (Image to
/// image takes up to 10, a few MB of data URL each, stored with the engines before the flow runs), past axum's 2 MB.
const RUN_INPUT_LIMIT: usize = 64 << 20;

/// The bridge router, ready to `.merge()` into the main app.
pub fn router(state: BridgeState) -> Router {
    Router::new()
        .route("/api/bridge/capabilities", get(capabilities))
        .route("/api/bridge/leases/:name", post(super::leases::take_lease))
        .route("/api/bridge/status", get(runtime_status))
        .route(
            "/api/bridge/runs",
            get(queued_runs).post(create_run).delete(clear_runs).layer(axum::extract::DefaultBodyLimit::max(RUN_INPUT_LIMIT)),
        )
        .route("/api/bridge/runs/:id", get(get_run))
        .route("/api/bridge/runs/:id/claim", post(claim_run))
        .route("/api/bridge/runs/:id/finish", post(finish_run))
        .route("/api/bridge/runs/:id/cancel", post(cancel_run))
        .route("/api/bridge/deadletters", get(list_dead_letters))
        .route(
            "/api/bridge/deadletters/:id",
            axum::routing::delete(delete_dead_letter),
        )
        .route("/api/bridge/deadletters/:id/redrive", post(redrive_dead_letter))
        .route("/api/plugins", get(list_plugins))
        .route(
            "/api/bridge/connectors/:id/request",
            post(connector_request).layer(axum::extract::DefaultBodyLimit::max(RUN_INPUT_LIMIT)),
        )
        .route("/api/plugins/:id/start", post(start_plugin))
        .route("/api/plugins/:id/stop", post(stop_plugin))
        .route("/api/plugins/:id/logs", get(plugin_logs))
        // Install / remove a plugin. Privileged (see http.rs): this installs
        // native code the host will supervise.
        .route("/api/plugins/install", post(install_plugin))
        .route("/api/plugins/:id", axum::routing::delete(uninstall_plugin))
        // Trust this exact unsigned package. Privileged, and takes only the id.
        .route("/api/plugins/:id/trust", post(trust_plugin))
        // Service definitions a plugin contributes (its invocable action surface).
        .route("/api/services/definitions", get(list_service_definitions))
        .route(
            "/api/services/actions/:definition_id/:action_id/invoke",
            post(invoke_service_action),
        )
        // Plugin-contributed UI: static assets the desktop hosts in an iframe.
        // Open GET (an iframe navigation cannot carry a bearer), but restricted
        // to the files the screen declares — see plugin_ui_asset.
        .route("/api/plugins/:id/ui/:screen/*path", get(plugin_ui_asset))
        .route("/api/plugins/:id/enabled", post(set_plugin_enabled))
        .route("/api/bridge/triggers", get(list_triggers).post(upsert_trigger))
        .route("/api/bridge/triggers/:id", axum::routing::delete(delete_trigger))
        .route("/api/bridge/events", get(poll_events))
        .route("/api/bridge/flows", get(list_flows))
        .route(
            "/api/bridge/flows/:id",
            // (a flow may hold pictures, in an input's value or a file input: one past axum's 2 MB was refused, a
            // flow the editor saved never reaching the desktop)
            axum::routing::put(put_flow).delete(delete_flow).get(get_flow).layer(axum::extract::DefaultBodyLimit::max(RUN_INPUT_LIMIT)),
        )
        .route("/api/bridge/pairing", get(list_pending_pairings).post(create_pairing))
        .route("/api/bridge/pairing/:id", get(poll_pairing))
        .route("/api/bridge/pairing/:id/approve", post(approve_pairing))
        .route("/api/bridge/pairing/:id/deny", post(deny_pairing))
        .route("/api/bridge/pairings", get(list_paired))
        .route("/api/bridge/pairings/:id", axum::routing::delete(revoke_pairing))
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(json_str: &str) -> Result<RunRequestBody, serde_json::Error> {
        serde_json::from_str(json_str)
    }

    fn valid() -> RunRequestBody {
        body(&format!(
            r#"{{"protocol":"{BRIDGE_PROTOCOL}","caller":{{"product":"formlogic"}},
                "flowId":"f","correlationId":"c","idempotencyKey":"k"}}"#
        ))
        .expect("fixture must parse")
    }

    #[test]
    fn a_well_formed_request_validates() {
        assert!(validate(&valid()).is_ok());
    }

    #[test]
    fn an_install_says_the_setup_version_when_the_plugin_declares_one() {
        let out = crate::plugins::install::Installed {
            id: "aokie".into(),
            name: "Aokie Phone Bridge".into(),
            version: "0.1.0".into(),
            dir: std::path::PathBuf::from("plugins/aokie"),
            replaced: false,
            trust: crate::plugins::PackageTrust {
                state: crate::plugins::TrustState::Verified,
                publisher: Some("Aokie".into()),
                key_id: Some("fl-aokie-2026a".into()),
                version: Some("0.1.0".into()),
                reason: None,
                trusted_at: None,
            },
        };
        let plain = install_reply(&out, None);
        assert_eq!(
            plain,
            json!({
                "id": "aokie", "name": "Aokie Phone Bridge", "version": "0.1.0", "replaced": false,
                "trust": { "state": "verified", "publisher": "Aokie", "keyId": "fl-aokie-2026a", "version": "0.1.0" },
            })
        );
        let setup = crate::plugins::manifest::SetupDecl { version: 2, title: "Set up the AI Receptionist".into(), steps: vec![] };
        let with = install_reply(&out, Some(&setup));
        assert_eq!(with["setup"], json!({ "version": 2, "title": "Set up the AI Receptionist" }));
        assert!(with.get("dir").is_none(), "the folder (and the OS username in it) stays on the desktop");
    }

    #[test]
    fn a_foreign_protocol_is_refused_and_says_what_we_speak() {
        let mut b = valid();
        b.protocol = "oaiy-bridge/2".into();
        let msg = validate(&b).unwrap_err().message();
        assert!(msg.contains("oaiy-bridge/2"), "{msg}");
        assert!(
            msg.contains(BRIDGE_PROTOCOL),
            "a consumer seeing only 'unsupported' has to guess which way to move: {msg}"
        );
    }

    #[test]
    fn neither_flow_nor_graph_is_refused() {
        let mut b = valid();
        b.flow_id = None;
        assert_eq!(validate(&b).unwrap_err(), RequestRejection::NoFlow);
    }

    #[test]
    fn both_flow_and_graph_is_refused() {
        let mut b = valid();
        b.graph = Some(json!({"nodes": []}));
        assert_eq!(
            validate(&b).unwrap_err(),
            RequestRejection::BothFlowAndGraph
        );
    }

    #[test]
    fn a_blank_idempotency_key_is_refused() {
        // A whitespace key would pass a naive is_empty check and then dedupe
        // every unrelated run against itself.
        for k in ["", "   ", "\t"] {
            let mut b = valid();
            b.idempotency_key = k.into();
            assert_eq!(
                validate(&b).unwrap_err(),
                RequestRejection::EmptyIdempotencyKey,
                "{k:?}"
            );
        }
    }

    #[test]
    fn the_history_filter_accepts_the_protocols_own_status_names() {
        assert_eq!(parse_statuses("failed").unwrap(), vec![RunStatus::Failed]);
        assert_eq!(
            parse_statuses("failed, timed_out ,cancelled").unwrap(),
            vec![RunStatus::Failed, RunStatus::TimedOut, RunStatus::Cancelled]
        );
        // `all` is the explicit "no filter", distinct from omitting the param
        // (which keeps the queued-only default a worker polls).
        assert!(parse_statuses("all").unwrap().is_empty());
    }

    #[test]
    fn a_filter_that_names_nothing_is_an_error_not_everything() {
        // An empty Vec means "no filter" downstream, so accepting `status=`
        // would answer a request for SOME runs with ALL of them — the panel
        // headed "Failed runs" listing successes. Asking for nothing and
        // getting everything is the worst possible reading.
        assert!(parse_statuses("").is_err());
        assert!(parse_statuses("   ").is_err());
        assert!(parse_statuses(",,,").is_err());
        assert!(parse_statuses(" , , ").is_err());
        // `all` remains the explicit, deliberate way to say "no filter".
        assert!(parse_statuses("all").unwrap().is_empty());
    }

    #[test]
    fn an_unknown_status_is_an_error_not_an_empty_result() {
        // A typo must not answer "no runs failed" — that is indistinguishable
        // from good news, and it is the one thing this view exists to report.
        let err = parse_statuses("failedd").unwrap_err();
        assert!(err.contains("failedd"), "{err}");
        assert!(parse_statuses("succeeded,nonsense").is_err());
    }

    #[test]
    fn input_that_is_not_an_object_is_refused() {
        for input in [json!("text"), json!([1, 2]), json!(3)] {
            let mut b = valid();
            b.input = Some(input.clone());
            assert_eq!(validate(&b), Err(RequestRejection::InputNotObject), "{input}");
        }
        let mut b = valid();
        b.input = Some(json!({ "Prompt": "x" }));
        assert!(validate(&b).is_ok());
    }

    #[test]
    fn an_unknown_mode_is_refused() {
        let mut b = valid();
        b.mode = Some("eventually".into());
        assert!(matches!(
            validate(&b).unwrap_err(),
            RequestRejection::UnknownMode { .. }
        ));
        for good in ["sync", "async", "queued"] {
            let mut b = valid();
            b.mode = Some(good.into());
            assert!(validate(&b).is_ok(), "{good}");
        }
    }

    #[test]
    fn formlogics_app_context_is_a_parse_error_not_a_silent_drop() {
        // The genericity guarantee, enforced at the edge. Ignoring the field
        // would leave a caller believing it had passed scope information.
        let err = body(&format!(
            r#"{{"protocol":"{BRIDGE_PROTOCOL}","caller":{{"product":"formlogic"}},
                "appContext":{{"appSlug":"receptionist"}},
                "flowId":"f","correlationId":"c","idempotencyKey":"k"}}"#
        ))
        .expect_err("appContext must be refused");
        assert!(err.to_string().contains("appContext"), "{err}");
    }

    #[test]
    fn an_unknown_caller_field_is_a_parse_error() {
        let err = body(&format!(
            r#"{{"protocol":"{BRIDGE_PROTOCOL}","caller":{{"product":"formlogic","appSlug":"x"}},
                "flowId":"f","correlationId":"c","idempotencyKey":"k"}}"#
        ))
        .expect_err("an unknown caller field must be refused");
        assert!(err.to_string().contains("appSlug"), "{err}");
    }

    #[test]
    fn opaque_caller_fields_are_accepted_and_preserved() {
        let b = body(&format!(
            r#"{{"protocol":"{BRIDGE_PROTOCOL}",
                "caller":{{"product":"formlogic","tenantId":"u_8814","scopeId":"app:receptionist","label":"Acme"}},
                "flowId":"f","correlationId":"c","idempotencyKey":"k"}}"#
        ))
        .expect("opaque fields are legitimate");
        assert_eq!(b.caller.scope_id.as_deref(), Some("app:receptionist"));
        assert_eq!(b.caller.tenant_id.as_deref(), Some("u_8814"));
    }

    #[test]
    fn lineage_is_carried_into_the_ledger_request() {
        let b = body(&format!(
            r#"{{"protocol":"{BRIDGE_PROTOCOL}","caller":{{"product":"formlogic"}},
                "flowId":"f","correlationId":"c","idempotencyKey":"k",
                "lineage":{{"rootRunId":"r","parentRunId":"p","bindingId":"b","depth":3}},
                "triggerEvent":"flow.succeeded"}}"#
        ))
        .expect("parse");
        let req = to_run_request(&b);
        // Without this the loop guards have nothing to work with, and a cycle
        // runs until the depth cap it can no longer see.
        assert_eq!(req.lineage.root_run_id.as_deref(), Some("r"));
        assert_eq!(req.lineage.binding_id.as_deref(), Some("b"));
        assert_eq!(req.lineage.depth, 3);
        assert_eq!(req.trigger_event.as_deref(), Some("flow.succeeded"));
    }

    #[test]
    fn a_request_without_lineage_is_a_direct_invocation() {
        let req = to_run_request(&valid());
        assert!(req.lineage.binding_id.is_none());
        assert_eq!(req.lineage.depth, 0);
    }

    #[test]
    fn every_rejection_explains_itself() {
        for r in [
            RequestRejection::ProtocolMismatch { got: "x".into() },
            RequestRejection::NoFlow,
            RequestRejection::BothFlowAndGraph,
            RequestRejection::EmptyIdempotencyKey,
            RequestRejection::UnknownMode { got: "x".into() },
            RequestRejection::InputNotObject,
        ] {
            let m = r.message();
            assert!(m.len() > 15, "too terse: {m:?}");
            assert!(!m.starts_with("error"), "lead with the problem: {m:?}");
        }
    }
    // --- saving a trigger: the condition is checked by the engine ----------

    mod saving_a_trigger {
        use super::super::*;
        use crate::bridge::conditions::testing::{guest, FakeHost};
        use crate::bridge::script_host::{HostError, ScriptBatch};
        use serde_json::Value;
        use std::sync::Arc;

        struct Sandbox(std::path::PathBuf);
        impl Sandbox {
            fn new(tag: &str) -> Self {
                use std::sync::atomic::{AtomicU32, Ordering};
                static N: AtomicU32 = AtomicU32::new(0);
                let n = N.fetch_add(1, Ordering::Relaxed);
                let p = std::env::temp_dir()
                    .join(format!("oaiy-routes-{tag}-{}-{n}", std::process::id()));
                let _ = std::fs::remove_dir_all(&p);
                std::fs::create_dir_all(&p).unwrap();
                Self(p)
            }
        }
        impl Drop for Sandbox {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        fn state(tag: &str, evaluator: Arc<dyn ScriptBatch>) -> (Sandbox, BridgeState) {
            let sb = Sandbox::new(tag);
            let st = crate::build_bridge_state(
                sb.0.join("plugins"),
                sb.0.clone(),
                "device".into(),
                None,
            );
            st.host.set_script_evaluator(evaluator);
            (sb, st)
        }

        fn binding(condition: Option<&str>) -> crate::bridge::triggers::TriggerBinding {
            crate::bridge::triggers::TriggerBinding {
                id: "b1".into(),
                event: "aokie.call.incoming".into(),
                flow_id: "f".into(),
                mode: crate::bridge::triggers::BindingMode::Async,
                enabled: true,
                condition: condition.map(str::to_string),
                input_map: Default::default(),
                sort_order: 0,
            }
        }

        async fn read(response: axum::response::Response) -> (StatusCode, Value) {
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
        }

        #[tokio::test]
        async fn a_condition_the_engine_refuses_is_a_400_and_is_not_saved() {
            // A binding whose condition will never parse looks correct in the
            // list and is incapable of ever firing — the trigger bug that is
            // hardest to find. Refusing it where the mistake was made is the
            // whole point; saving it with a warning is not.
            let refusing =
                Arc::new(FakeHost::by_source(|_| Err(guest("expected one expression, and \";\" follows it"))));
            let (_sb, st) = state("refused", refusing);

            let (status, body) =
                read(upsert_trigger(State(st.clone()), Json(binding(Some("1); x = (1")))).await).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(body["error"]["code"], "invalid_request");
            assert!(
                body["error"]["message"].as_str().unwrap().contains("expected one expression"),
                "the author needs the engine's own reason: {body}"
            );
            assert!(st.host.triggers.lock().unwrap().list().is_empty(), "nothing was saved");
        }

        #[tokio::test]
        async fn a_trigger_whose_condition_the_engine_refuses_can_still_be_switched_off() {
            // Stored before conditions were checked, or by an engine that read them otherwise: it is on, starts nothing, and
            // every way to switch it off sends it back with its condition.
            let refusing = Arc::new(FakeHost::by_source(|_| Err(guest("expected one expression"))));
            let (_sb, st) = state("refused-off", refusing);
            st.host.triggers.lock().unwrap().upsert(binding(Some("1); x = (1"))).unwrap();

            let mut off = binding(Some("1); x = (1"));
            off.enabled = false;
            let (status, body) = read(upsert_trigger(State(st.clone()), Json(off)).await).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert!(body["warning"].as_str().unwrap().contains("expected one expression"), "and it is still told: {body}");
            let stored = st.host.triggers.lock().unwrap().list()[0].clone();
            assert_eq!((stored.enabled, stored.condition.as_deref()), (false, Some("1); x = (1")));

            // On again is refused as ever.
            let (status, _) = read(upsert_trigger(State(st.clone()), Json(binding(Some("1); x = (1")))).await).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert!(!st.host.triggers.lock().unwrap().list()[0].enabled);
        }

        #[tokio::test]
        async fn an_engine_that_cannot_be_reached_saves_and_says_so() {
            // Not the author's fault, so not the author's 400. Saving is safe:
            // dispatch decides every condition on ZIPP too, and fails closed, so
            // an unchecked condition still cannot fire.
            let down = Arc::new(FakeHost::down("the CLI is not installed"));
            let (_sb, st) = state("unchecked", down);

            let (status, body) = read(
                upsert_trigger(State(st.clone()), Json(binding(Some("event.data.x === 1")))).await,
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            let warning = body["warning"].as_str().expect("a warning: {body}");
            assert!(warning.starts_with("condition not checked:"), "{warning}");
            assert!(warning.contains("the CLI is not installed"), "{warning}");
            assert_eq!(st.host.triggers.lock().unwrap().list().len(), 1, "and it was saved");
        }

        #[tokio::test]
        async fn a_condition_the_engine_compiles_saves_without_a_warning() {
            let ok = Arc::new(FakeHost::always(Value::Null));
            let (_sb, st) = state("clean", ok);
            let (status, body) = read(
                upsert_trigger(State(st.clone()), Json(binding(Some("event.data.x === 1")))).await,
            )
            .await;
            assert_eq!(status, StatusCode::OK);
            assert!(body.get("warning").is_none(), "nothing went wrong: {body}");
            assert_eq!(body["bindings"].as_array().unwrap().len(), 1);
        }

        #[tokio::test]
        async fn a_binding_with_no_condition_never_asks_the_engine() {
            let ok = Arc::new(FakeHost::always(Value::Null));
            let (_sb, st) = state("nocond", ok.clone());
            let (status, _) = read(upsert_trigger(State(st.clone()), Json(binding(None))).await).await;
            assert_eq!(status, StatusCode::OK);
            assert_eq!(ok.calls(), 0);
        }

        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn the_trigger_store_is_not_locked_while_the_engine_is_asked() {
            // `evaluate` takes a process-wide lock and may spawn a child. Holding
            // the trigger store's lock across that would stall every read of the
            // binding list behind an engine that is starting.
            let slow = Arc::new(FakeHost::raw(|_| {
                std::thread::sleep(std::time::Duration::from_millis(1500));
                Err(HostError::Unavailable { reason: "slow".into(), retry_after: None })
            }));
            let (_sb, st) = state("unlocked", slow);

            let saving = {
                let st = st.clone();
                tokio::spawn(async move {
                    upsert_trigger(State(st), Json(binding(Some("event.data.x === 1")))).await
                })
            };
            // Give the save a moment to get as far as the check.
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;

            let started = std::time::Instant::now();
            let (status, _) = read(list_triggers(State(st.clone())).await).await;
            assert_eq!(status, StatusCode::OK);
            assert!(
                started.elapsed() < std::time::Duration::from_millis(500),
                "listing waited {:?} — the store was locked across the engine call",
                started.elapsed()
            );
            saving.await.unwrap();
        }
    }

    // --- trusting a package nobody signed ------------------------------------

    mod trusting_a_plugin {
        use super::super::*;
        use crate::plugins::registry::PluginRegistry;
        use crate::plugins::trust::tests::{fill, TestKey};
        use crate::plugins::trust::{Publishers, TrustPolicy, TrustService};
        use axum::body::Body;
        use axum::http::{Method, Request};
        use serde_json::Value;
        use std::path::PathBuf;
        use tower::ServiceExt as _;

        pub(super) struct Sandbox(pub(super) PathBuf);
        impl Sandbox {
            fn new(tag: &str) -> Self {
                use std::sync::atomic::{AtomicU32, Ordering};
                static N: AtomicU32 = AtomicU32::new(0);
                let n = N.fetch_add(1, Ordering::Relaxed);
                let p = std::env::temp_dir().join(format!("oaiy-routes-trust-{tag}-{}-{n}", std::process::id()));
                let _ = std::fs::remove_dir_all(&p);
                std::fs::create_dir_all(&p).unwrap();
                Self(p)
            }
        }
        impl Drop for Sandbox {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        /// The bridge over a registry that holds a release build's rules. The host does not
        /// start plugins at boot (as `build_bridge_state`'s would), so a plugin the test puts
        /// on disk is started by the test and by nothing else.
        pub(super) fn release_state(tag: &str, publishers: Publishers) -> (Sandbox, BridgeState) {
            state_under(tag, TrustPolicy::release(), publishers)
        }

        /// The same under `policy`.
        pub(super) fn state_under(tag: &str, policy: TrustPolicy, publishers: Publishers) -> (Sandbox, BridgeState) {
            let sb = Sandbox::new(tag);
            let root = sb.0.join("plugins");
            std::fs::create_dir_all(&root).unwrap();
            let trust = TrustService::new(policy, publishers, root.join("trusted-plugins.json"));
            let plugins: PluginRegistryHandle = std::sync::Arc::new(std::sync::Mutex::new(PluginRegistry::with_trust(root, trust)));
            let ledger = crate::bridge::ledger::new_handle();
            let dead = crate::bridge::deadletters::open_handle(sb.0.join("deadletters.jsonl"));
            let triggers: crate::plugins::TriggerStoreHandle =
                std::sync::Arc::new(std::sync::Mutex::new(crate::plugins::TriggerStore::load(sb.0.join("triggers.json"))));
            let host = crate::plugins::PluginHost::assemble(plugins.clone(), ledger.clone(), triggers, dead.clone(), "0.0.0-test".into(), true);
            let st = BridgeState {
                ledger,
                dead,
                plugins,
                host,
                flows: std::sync::Arc::new(crate::bridge::worker::FlowStore::new(sb.0.join("flows"))),
                pairing: crate::bridge::pairing::open_handle(sb.0.join("pairings.json")),
                device_id: "device".into(),
                node: None,
            };
            (sb, st)
        }

        /// An unsigned plugin the demo fixtures make, under `plugins/<id>`, with the id in its manifest.
        fn unsigned_plugin(sb: &Sandbox, id: &str) -> PathBuf {
            let dir = sb.0.join("plugins").join(id);
            std::fs::create_dir_all(&dir).unwrap();
            fill(&dir);
            let manifest = std::fs::read_to_string(dir.join("manifest.json")).unwrap().replace("\"id\":\"demo\"", &format!("\"id\":\"{id}\""));
            std::fs::write(dir.join("manifest.json"), manifest).unwrap();
            dir
        }

        async fn read(response: axum::response::Response) -> (StatusCode, Value) {
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
        }

        fn trust_of(st: &BridgeState, id: &str) -> Option<crate::plugins::TrustState> {
            let mut reg = st.plugins.lock().unwrap();
            reg.scan();
            reg.get(id).and_then(|r| r.trust.as_ref().map(|t| t.state))
        }

        #[tokio::test]
        async fn trusting_an_unsigned_plugin_lets_it_be_started_and_answers_with_the_record() {
            let (sb, st) = release_state("trust-ok", Publishers::default());
            unsigned_plugin(&sb, "demo");
            assert_eq!(trust_of(&st, "demo"), Some(crate::plugins::TrustState::Unsigned));
            assert!(st.host.start("demo").unwrap_err().contains("Not signed"), "held back until trusted");

            let (status, body) = read(trust_plugin(State(st.clone()), Path("demo".into())).await).await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!(body["trust"]["state"], "trusted-local");
            assert_eq!(body["state"], "installed", "brought in now: it can be started");
            assert_eq!(body["manifest"]["id"], "demo");
            assert_eq!(trust_of(&st, "demo"), Some(crate::plugins::TrustState::TrustedLocal));
            // Started, it is past the trust check (the stub cannot run, so it is the launch that fails).
            let err = st.host.start("demo").unwrap_err();
            assert!(!err.contains("Not signed") && !err.contains("was not started"), "{err}");
        }

        #[tokio::test]
        async fn an_unknown_signed_or_broken_plugin_cannot_be_trusted() {
            let (sb, st) = release_state("trust-refused", Publishers::default());
            // Nothing by that name.
            let (status, _) = read(trust_plugin(State(st.clone()), Path("ghost".into())).await).await;
            assert_eq!(status, StatusCode::NOT_FOUND);
            // A path in the id's place is just an id nobody has.
            for id in ["..", "../demo", "C:\\plugins\\demo", "demo/../demo"] {
                let (status, _) = read(trust_plugin(State(st.clone()), Path(id.into())).await).await;
                assert_eq!(status, StatusCode::NOT_FOUND, "{id}");
            }
            // One that carries a signature is judged by it.
            let dir = unsigned_plugin(&sb, "signed");
            TestKey::generate("k").sign(&dir, "signed-plugin", "1.0.0");
            let (status, body) = read(trust_plugin(State(st.clone()), Path("signed".into())).await).await;
            assert_eq!(status, StatusCode::CONFLICT, "{body}");
            assert!(body["error"]["message"].as_str().unwrap().contains("cannot be trusted by hand"), "{body}");
            assert_eq!(trust_of(&st, "signed"), Some(crate::plugins::TrustState::Quarantined));
            // One with a manifest that does not load has no plugin to trust.
            let broken = sb.0.join("plugins").join("broken");
            std::fs::create_dir_all(&broken).unwrap();
            std::fs::write(broken.join("manifest.json"), b"{ not json").unwrap();
            let (status, body) = read(trust_plugin(State(st.clone()), Path("broken".into())).await).await;
            assert_eq!(status, StatusCode::CONFLICT, "{body}");
        }

        async fn send(app: &Router, path: &str, headers: &[(&str, &str)], body: Option<Value>) -> (StatusCode, Value) {
            let mut req = Request::builder().method(Method::POST).uri(path);
            for (k, v) in headers {
                req = req.header(*k, *v);
            }
            if body.is_some() {
                req = req.header("content-type", "application/json");
            }
            read(app.clone().oneshot(req.body(body.map_or_else(Body::empty, |b| Body::from(b.to_string()))).unwrap()).await.unwrap()).await
        }

        /// A run kept in the ledger, as `product` asked for it.
        fn kept_run(st: &BridgeState, product: &str, key: &str, input: Value) -> crate::bridge::ledger::RunRecord {
            let req = RunRequest {
                caller_product: product.into(),
                flow_id: Some("not-a-flow".into()),
                inline_graph: false,
                input: Some(input),
                timeout_ms: Some(30_000),
                mode: "queued".into(),
                correlation_id: "c".into(),
                idempotency_key: key.into(),
                lineage: Default::default(),
                trigger_event: None,
                caller_label: None,
            };
            match st.ledger.lock().unwrap().reserve(&req) {
                ReserveOutcome::Reserved(r) => r,
                other => panic!("{other:?}"),
            }
        }

        /// Run history's Run again is the person's, run unconfined: the name `oaiy-desktop` is taken from the desktop's own
        /// window alone (its webview's origin, on a desktop with a window), as `oaiy-agent` is from this process alone.
        #[tokio::test]
        async fn only_the_desktops_own_window_runs_as_it() {
            let (_sb, st) = release_state("own-window", Publishers::default());
            let mine = kept_run(&st, "oaiy-agent", "mine", json!({}));
            let run = || Some(json!({"protocol": "oaiy-bridge/1", "caller": {"product": "oaiy-desktop"}, "flowId": "not-a-flow",
                "correlationId": "c-1", "idempotencyKey": "k-1", "again": mine.run_id}));
            let refused = |body: &Value| body.to_string().contains("this desktop's own window");
            let gui = crate::http::tightened_for_tests(router(st.clone()), None, true);
            // A caller with no origin is refused by the guard as before; a page on this computer's other ports is let
            // through it, and refused the name.
            let (status, _) = send(&gui, "/api/bridge/runs", &[], run()).await;
            assert_eq!(status, StatusCode::FORBIDDEN);
            let (status, body) = send(&gui, "/api/bridge/runs", &[("Origin", "http://127.0.0.1:3000")], run()).await;
            assert!(status == StatusCode::BAD_REQUEST && refused(&body), "{status} {body}");
            // The window itself: taken (the flow is then looked for).
            let (status, body) = send(&gui, "/api/bridge/runs", &own_window(), run()).await;
            assert!(status == StatusCode::CREATED && !refused(&body), "{status} {body}");
            // On Windows the window's origin is a name a page on this computer's port 80 has too: the name alone is not
            // the window, and is let through no more than any other website.
            if cfg!(windows) {
                let (status, _) = send(&gui, "/api/bridge/runs", &[("Origin", OWN_WINDOW)], run()).await;
                assert_eq!(status, StatusCode::FORBIDDEN, "the window's name with no token");
            }
            // An install with a token set for its CLI: the token from the window's origin is the window, and the token
            // alone is a program, which is not.
            let keyed = crate::http::tightened_for_tests(router(st.clone()), Some("t".into()), true);
            // (the same run asked for again, so it is answered with the one already made: taken, as the window's)
            let (status, body) = send(&keyed, "/api/bridge/runs", &[("Origin", OWN_WINDOW), ("Authorization", "Bearer t")], run()).await;
            assert!(status == StatusCode::OK && !refused(&body), "{status} {body}");
            let (status, body) = send(&keyed, "/api/bridge/runs", &[("Authorization", "Bearer t")], run()).await;
            assert!(status == StatusCode::BAD_REQUEST && refused(&body), "{status} {body}");
            // A headless server has no window, and an Origin there is anyone's to send.
            let headless = crate::http::tightened_for_tests(router(st), Some("t".into()), false);
            let (status, body) = send(&headless, "/api/bridge/runs", &[("Origin", OWN_WINDOW), ("Authorization", "Bearer t")], run()).await;
            assert!(refused(&body), "{status} {body}");
        }

        /// The desktop's own window's origin on this system (`tauri://localhost` elsewhere is an impostor's on Windows).
        const OWN_WINDOW: &str = if cfg!(windows) { "http://tauri.localhost" } else { "tauri://localhost" };

        /// What the desktop's own window sends: its origin, and on Windows (where that origin is only a name) the token
        /// the desktop handed it.
        fn own_window() -> Vec<(&'static str, &'static str)> {
            let mut headers = vec![("Origin", OWN_WINDOW)];
            if cfg!(windows) {
                headers.push(("Authorization", crate::http::own_window_bearer_for_tests()));
            }
            headers
        }

        /// Run again of a run with outside input (a text's, a webhook's) runs on that input, so it is confined as that run
        /// was, whatever the page says: the server reads the run's record for its flow, input, time limit and
        /// confinement. The page sent the input as the window's own, and the same input that confinement had stopped
        /// reaching `~/.ssh` ran with the whole disk and network.
        #[tokio::test]
        async fn a_run_again_of_a_confined_run_is_confined() {
            let (_sb, st) = release_state("again-confined", Publishers::default());
            let outside = kept_run(&st, "oaiy-trigger:aokie", "evt", json!({ "path": "~/.ssh/id_rsa" }));
            let mine = kept_run(&st, "oaiy-agent", "mine", json!({ "path": "notes.txt" }));
            let gui = crate::http::tightened_for_tests(router(st.clone()), None, true);
            let window = own_window();
            let again = |of: &str, key: &str, extra: Value| {
                let mut body = json!({"protocol": "oaiy-bridge/1", "caller": {"product": "oaiy-desktop", "label": "You, from Run history"},
                    "flowId": "not-a-flow", "mode": "async", "correlationId": key, "idempotencyKey": key, "again": of});
                body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
                Some(body)
            };
            let record = |id: &Value| st.ledger.lock().unwrap().get(id.as_str().unwrap()).unwrap();

            let (status, body) = send(&gui, "/api/bridge/runs", &window, again(&outside.run_id, "k-1", json!({ "input": { "path": "C:/other" } }))).await;
            assert_eq!(status, StatusCode::CREATED, "{body}");
            let rerun = record(&body["runId"]);
            assert!(rerun.confined && crate::bridge::worker::outside_input(&rerun), "{body}");
            assert_eq!(rerun.caller_product, "oaiy-desktop");
            assert_eq!(rerun.input, outside.input, "the run's own input, not the page's");
            assert_eq!(rerun.timeout_ms, Some(30_000));
            // A run again of that run again is confined too.
            let (status, body) = send(&gui, "/api/bridge/runs", &window, again(&rerun.run_id, "k-2", json!({}))).await;
            assert_eq!(status, StatusCode::CREATED, "{body}");
            assert!(record(&body["runId"]).confined);

            // The person's own run runs again as theirs.
            let (status, body) = send(&gui, "/api/bridge/runs", &window, again(&mine.run_id, "k-3", json!({}))).await;
            assert_eq!(status, StatusCode::CREATED, "{body}");
            let theirs = record(&body["runId"]);
            assert!(!theirs.confined && !crate::bridge::worker::outside_input(&theirs));
            assert_eq!(theirs.input, mine.input);

            // The window's name is a run again's alone, of a run kept here, of the flow named; and a run again is the
            // window's alone.
            let mut plain = again(&mine.run_id, "k-4", json!({})).unwrap();
            plain.as_object_mut().unwrap().remove("again");
            let (status, body) = send(&gui, "/api/bridge/runs", &window, Some(plain)).await;
            assert!(status == StatusCode::BAD_REQUEST && body.to_string().contains("name it in again"), "{status} {body}");
            let (status, _) = send(&gui, "/api/bridge/runs", &window, again("run_gone", "k-5", json!({}))).await;
            assert_eq!(status, StatusCode::NOT_FOUND);
            let (status, _) = send(&gui, "/api/bridge/runs", &window, again(&mine.run_id, "k-6", json!({ "flowId": "another" }))).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            let (status, body) = send(&gui, "/api/bridge/runs", &window, again(&outside.run_id, "k-7", json!({ "caller": { "product": "an-app" } }))).await;
            assert!(status == StatusCode::BAD_REQUEST && body.to_string().contains("alone"), "{status} {body}");
        }

        /// A run's inputs may be pictures given inline (Image to image takes up to 10): past axum's 2 MB, the request
        /// is read and judged (here, a flow that does not exist), not refused for its size.
        #[tokio::test]
        async fn a_run_may_carry_pictures_past_two_mb() {
            let (_sb, st) = release_state("big-run", Publishers::default());
            let app = router(st);
            let picture = format!("data:image/png;base64,{}", "A".repeat(3 << 20));
            let input = json!({"Prompt": "a cat", "Pictures": [picture.clone(), picture]});
            for path in ["/api/bridge/runs", "/api/bridge/connectors/oaiy-flows/request"] {
                let body = json!({"protocol": "oaiy-bridge/1", "caller": {"product": "test"}, "flowId": "not-a-flow", "input": input,
                    "command": "flow.run", "payload": {"flowId": "not-a-flow", "inputs": input}});
                let (status, _) = send(&app, path, &[], Some(body)).await;
                assert_ne!(status, StatusCode::PAYLOAD_TOO_LARGE, "{path}");
            }
        }

        #[tokio::test]
        async fn the_route_is_closed_to_a_stranger_and_open_to_the_token_and_the_window() {
            let (sb, st) = release_state("trust-gate", Publishers::default());
            unsigned_plugin(&sb, "demo");

            // A headless server: the token or nothing.
            let headless = crate::http::guarded_for_tests(router(st.clone()), Some("desk-token".into()), false);
            for headers in [vec![], vec![("Authorization", "Bearer wrong")], vec![("Origin", "tauri://localhost")]] {
                let (status, _) = send(&headless, "/api/plugins/demo/trust", &headers, None).await;
                assert_eq!(status, StatusCode::FORBIDDEN, "{headers:?}");
            }
            assert_eq!(trust_of(&st, "demo"), Some(crate::plugins::TrustState::Unsigned), "nothing was trusted");

            // The desktop's window: its own origin, and not a web page or a caller with no origin.
            let gui = crate::http::guarded_for_tests(router(st.clone()), None, true);
            for headers in [vec![("Origin", "https://evil.example")], vec![("Origin", "null")], vec![]] {
                let (status, _) = send(&gui, "/api/plugins/demo/trust", &headers, None).await;
                assert_eq!(status, StatusCode::FORBIDDEN, "{headers:?}");
            }
            assert_eq!(trust_of(&st, "demo"), Some(crate::plugins::TrustState::Unsigned));

            let (status, body) = send(&gui, "/api/plugins/demo/trust", &[("Origin", "tauri://localhost")], None).await;
            assert_eq!((status, body["trust"]["state"].as_str()), (StatusCode::OK, Some("trusted-local")), "{body}");
        }

        #[tokio::test]
        async fn the_route_reads_no_path_or_url_from_the_caller() {
            // Two unsigned plugins; the caller names one in the URL and tries to smuggle
            // the other, and a folder of its own, in the body. Only the named plugin's
            // own folder is ever looked at.
            let (sb, st) = release_state("trust-id-only", Publishers::default());
            unsigned_plugin(&sb, "demo");
            let other = unsigned_plugin(&sb, "other");
            let elsewhere = sb.0.join("elsewhere");
            std::fs::create_dir_all(&elsewhere).unwrap();
            fill(&elsewhere);

            let app = crate::http::guarded_for_tests(router(st.clone()), Some("desk-token".into()), false);
            let body = json!({
                "id": "other", "dir": other.display().to_string(), "path": elsewhere.display().to_string(),
                "source": "https://example.com/plugin.zip", "url": "https://example.com/plugin.zip", "digest": "sha256:00",
            });
            let (status, reply) = send(&app, "/api/plugins/demo/trust", &[("Authorization", "Bearer desk-token")], Some(body)).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            assert_eq!(reply["id"], "demo");
            assert_eq!(trust_of(&st, "demo"), Some(crate::plugins::TrustState::TrustedLocal));
            assert_eq!(trust_of(&st, "other"), Some(crate::plugins::TrustState::Unsigned), "the id in the body was not read");
            let trusted = std::fs::read_to_string(sb.0.join("plugins").join("trusted-plugins.json")).unwrap();
            assert!(trusted.contains("\"demo\"") && !trusted.contains("\"other\"") && !trusted.contains("elsewhere"), "{trusted}");
        }

        /// A plugin that answers its handshake and ends at its stop, in a shell script, as version `version`: a
        /// package to install from `<sandbox>/<from>`, or (`from` "plugins/<id>") the install itself.
        #[cfg(unix)]
        fn shell_plugin(sb: &Sandbox, from: &str, id: &str, version: &str) -> PathBuf {
            use std::os::unix::fs::PermissionsExt;
            const PLUGIN_SH: &str = r#"#!/bin/sh
IFS= read -r line
id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
printf '{"jsonrpc":"2.0","id":%s,"result":{"ok":true}}\n' "$id"
while IFS= read -r line; do
  case "$line" in *plugin.shutdown*) exit 0;; esac
done
"#;
            let dir = sb.0.join(from);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("plugin.sh"), PLUGIN_SH).unwrap();
            std::fs::set_permissions(dir.join("plugin.sh"), std::fs::Permissions::from_mode(0o755)).unwrap();
            let manifest = json!({
                "schemaVersion": 3, "id": id, "name": format!("{id} plugin"), "version": version,
                "pluginApiVersion": 1, "entry": { "kind": "process", "command": "plugin.sh" },
                "capabilities": [], "connectors": [], "events": [],
            });
            std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
            dir
        }

        #[cfg(unix)]
        async fn install(st: &BridgeState, source: &std::path::Path) -> (StatusCode, Value) {
            read(install_plugin(State(st.clone()), Json(InstallBody { source: source.display().to_string() })).await).await
        }

        /// Updating a running plugin starts the new one: the install stopped it to swap the folder and left it stopped,
        /// under a toast that said "Updated". One that was not running is not started by an update.
        #[cfg(unix)]
        #[tokio::test]
        async fn an_update_starts_again_the_plugin_it_stopped() {
            let (sb, st) = state_under("update-restart", TrustPolicy::developer(), Publishers::default());
            shell_plugin(&sb, "plugins/probe", "probe", "0.1.0");
            st.host.start("probe").expect("the old one starts");
            let newer = shell_plugin(&sb, "newer", "probe", "0.2.0");
            let (status, reply) = install(&st, &newer).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            assert_eq!((reply["replaced"].as_bool(), reply["restarted"].as_bool()), (Some(true), Some(true)), "{reply}");
            assert_eq!(st.host.running_ids(), vec!["probe".to_string()]);
            let version = st.plugins.lock().unwrap().get("probe").and_then(|r| r.manifest.as_ref().map(|m| m.version.clone()));
            assert_eq!(version.as_deref(), Some("0.2.0"), "the new one runs");

            st.host.stop("probe").unwrap();
            let (status, reply) = install(&st, &shell_plugin(&sb, "newest", "probe", "0.3.0")).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            assert!(reply.get("restarted").is_none() && reply.get("notRestarted").is_none(), "{reply}");
            assert!(st.host.running_ids().is_empty(), "a plugin that was stopped stays stopped");
        }

        /// A new package that is not trusted to run (unsigned, in a release build) is not started in its place, and
        /// the reply says why: the person trusts it first.
        #[cfg(unix)]
        #[tokio::test]
        async fn an_update_that_is_not_trusted_is_installed_and_not_started_and_says_so() {
            let (sb, st) = release_state("update-untrusted", Publishers::default());
            shell_plugin(&sb, "plugins/probe", "probe", "0.1.0");
            read(trust_plugin(State(st.clone()), Path("probe".into())).await).await;
            st.host.start("probe").expect("the trusted one starts");
            let newer = shell_plugin(&sb, "newer", "probe", "0.2.0");
            let (status, reply) = install(&st, &newer).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            assert_eq!(reply["trust"]["state"], "unsigned");
            assert!(reply.get("restarted").is_none(), "{reply}");
            let why = reply["notRestarted"].as_str().unwrap_or_default();
            assert!(why.starts_with("probe was not started again: its new package does not run until you trust it in Plugins ("), "{reply}");
            assert!(!why.contains(".)"), "{why}");
            assert!(st.host.running_ids().is_empty(), "the untrusted package was not started");
        }

        /// Updated between a crash and its restart, a plugin is started again as one that was running is: the install's
        /// stop took the restart away, and the update that was to mend the plugin left it stopped, and did not say so.
        #[tokio::test]
        async fn an_update_starts_again_a_plugin_that_waits_for_its_restart() {
            let (sb, st) = state_under("update-waiting", TrustPolicy::developer(), Publishers::default());
            unsigned_plugin(&sb, "demo");
            // (its program is a stand-in that cannot run: OAIY's start at boot fails, and is to be tried again)
            st.host.spawn_autostart();
            let reason = || st.plugins.lock().unwrap().get("demo").and_then(|r| r.reason.clone()).unwrap_or_default();
            let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
            while !reason().contains("Trying again in") {
                assert!(std::time::Instant::now() < until, "{}", reason());
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            let newer = sb.0.join("newer");
            std::fs::create_dir_all(&newer).unwrap();
            fill(&newer);
            let reply = install_plugin(State(st.clone()), Json(InstallBody { source: newer.display().to_string() })).await;
            let (status, reply) = read(reply).await;
            assert_eq!(status, StatusCode::OK, "{reply}");
            assert!(reply["notRestarted"].as_str().unwrap_or_default().starts_with("demo was not started again: "), "{reply}");
        }

        #[tokio::test]
        async fn uninstalling_a_plugin_takes_the_persons_trust_with_it() {
            let (sb, st) = release_state("trust-uninstall", Publishers::default());
            unsigned_plugin(&sb, "demo");
            read(trust_plugin(State(st.clone()), Path("demo".into())).await).await;
            assert_eq!(trust_of(&st, "demo"), Some(crate::plugins::TrustState::TrustedLocal));

            let response = uninstall_plugin(State(st.clone()), Path("demo".into())).await;
            assert_eq!(response.status(), StatusCode::NO_CONTENT);
            // The same bytes installed again are a new decision.
            unsigned_plugin(&sb, "demo");
            assert_eq!(trust_of(&st, "demo"), Some(crate::plugins::TrustState::Unsigned));
        }

        #[tokio::test]
        async fn the_listing_carries_each_plugins_trust() {
            let key = TestKey::generate("fl-test-2026a");
            let (sb, st) = release_state("trust-list", key.pinned_for("Demo Co", &["demo"]));
            let dir = unsigned_plugin(&sb, "demo");
            key.sign(&dir, "demo-plugin", "1.0.0");
            unsigned_plugin(&sb, "loose");

            let (status, body) = read(list_plugins(State(st.clone())).await).await;
            assert_eq!(status, StatusCode::OK);
            let plugins = body["plugins"].as_array().unwrap();
            let by_id = |id: &str| plugins.iter().find(|p| p["id"] == id).unwrap().clone();
            assert_eq!(by_id("demo")["trust"]["state"], "verified");
            assert_eq!(by_id("demo")["trust"]["publisher"], "Demo Co");
            assert_eq!(by_id("loose")["trust"]["state"], "unsigned");
            assert!(by_id("loose")["trust"]["reason"].as_str().unwrap().contains("trust this exact package"));
            assert_eq!(by_id("loose")["state"], "disabled");
            assert!(by_id("loose").get("manifest").is_none(), "a held-back plugin offers no manifest to build on");
        }
    }

    // --- what a package's screens and definitions are served from ----------------

    mod screens_and_definitions_under_trust {
        use super::super::*;
        use super::trusting_a_plugin::{release_state, state_under, Sandbox};
        use crate::plugins::registry::PluginState;
        use crate::plugins::trust::tests::{fill, TestKey};
        use crate::plugins::trust::{Publishers, TrustPolicy};
        use serde_json::Value;
        use std::path::PathBuf;

        /// The page `fill` writes, and another of the same length.
        const SIGNED_PAGE: &str = "<p>hello</p>";
        const SWAPPED_PAGE: &str = "<p>evil!</p>";

        /// Plugin `id`, with a screen `main` that declares `ui/index.html`, and the service
        /// definition `definitions/phone.json` that maps its one action to a command.
        fn plugin(sb: &Sandbox, id: &str) -> PathBuf {
            let dir = sb.0.join("plugins").join(id);
            std::fs::create_dir_all(dir.join("definitions")).unwrap();
            fill(&dir);
            let mut manifest: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
            manifest["id"] = json!(id);
            manifest["ui"] = json!({ "screens": [{ "id": "main", "title": "Main", "files": ["ui/index.html"] }] });
            manifest["serviceDefinitions"] = json!([{ "definitionFile": "definitions/phone.json" }]);
            std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
            std::fs::write(
                dir.join("definitions").join("phone.json"),
                json!({
                    "id": format!("{id}.phone"), "name": "Phone",
                    "actions": [{ "id": "call.dial", "transport": { "kind": "plugin-command", "command": "call.dial" } }],
                })
                .to_string(),
            )
            .unwrap();
            dir
        }

        async fn get(st: &BridgeState, id: &str, asset: &str) -> (StatusCode, String) {
            let response = plugin_ui_asset(State(st.clone()), Path((id.to_string(), "main".to_string(), asset.to_string()))).await;
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            (status, String::from_utf8_lossy(&bytes).to_string())
        }

        fn rescan(st: &BridgeState) {
            st.plugins.lock().unwrap().scan();
        }

        /// Rewrite a file with other bytes of the same length and put its modified time back.
        fn swap_keeping_size_and_time(path: &std::path::Path, bytes: &[u8]) {
            let before = std::fs::metadata(path).unwrap().modified().unwrap();
            assert_eq!(std::fs::metadata(path).unwrap().len(), bytes.len() as u64);
            std::fs::write(path, bytes).unwrap();
            std::fs::File::options().write(true).open(path).unwrap().set_modified(before).unwrap();
        }

        #[tokio::test]
        async fn a_verified_plugins_screen_is_served_exactly_as_signed() {
            let key = TestKey::generate("fl-test-2026a");
            let (sb, st) = release_state("screen-ok", key.pinned_for("Demo Co", &["demo"]));
            let dir = plugin(&sb, "demo");
            key.sign(&dir, "demo-plugin", "1.0.0");

            assert_eq!(get(&st, "demo", "ui/index.html").await, (StatusCode::OK, SIGNED_PAGE.to_string()));
            // Only what the screen declares, as before.
            assert_eq!(get(&st, "demo", "demo-plugin.exe").await.0, StatusCode::FORBIDDEN);
        }

        /// `/api/bridge/capabilities`, as a caller of the kind `public` says.
        async fn capabilities_as(st: &BridgeState, public: bool) -> Value {
            let view = public.then_some(axum::Extension(crate::http::PublicView));
            let response = capabilities(State(st.clone()), view).await.into_response();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            serde_json::from_slice(&bytes).unwrap()
        }

        #[tokio::test]
        async fn discovery_leaves_the_install_id_and_a_failures_words_out_of_the_public_view() {
            let (sb, st) = state_under("capabilities-view", TrustPolicy::developer(), Publishers::default());
            let dir = plugin(&sb, "demo");
            let mut manifest: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
            manifest["connectors"] = json!([{ "id": "demo", "commands": ["status.get"] }]);
            manifest["capabilities"] = json!([]);
            manifest["commands"] = json!({ "journalled": [] });
            std::fs::write(dir.join("manifest.json"), manifest.to_string()).unwrap();
            rescan(&st);
            let path = "plugin executable not found at C:\\Users\\someone\\AppData\\demo.exe.";
            st.plugins.lock().unwrap().set_state("demo", PluginState::Crashed, Some(path.into()));

            let full = capabilities_as(&st, false).await;
            assert_eq!(full["deviceId"], "device");
            let listed = |body: &Value| body["capabilities"].as_array().unwrap().iter().find(|c| c["pluginId"] == "demo").cloned().unwrap();
            assert!(listed(&full)["detail"].as_str().unwrap().contains(path), "{full}");

            let public = capabilities_as(&st, true).await;
            assert!(public.get("deviceId").is_none(), "{public}");
            assert!(!public.to_string().contains("someone"), "{public}");
            // What FormLogic reads, and the rest of what the protocol requires of a stopped plugin's command.
            let seen = listed(&public);
            assert_eq!((seen["id"].as_str(), seen["available"].as_bool(), seen["reason"].as_str()), (Some("connector.demo.status.get"), Some(false), Some("plugin_crashed")), "{public}");
            assert!(seen["detail"].as_str().unwrap().contains("Start it in OAIY Desktop"), "{public}");
        }

        /// Give the screen `main` of `id` these files, as a manifest that got past the load's own check would.
        fn list_in_the_record(st: &BridgeState, id: &str, files: &[&str]) {
            let mut reg = st.plugins.lock().unwrap();
            let mut rec = reg.get(id).cloned().expect("scanned");
            let manifest = rec.manifest.as_mut().expect("loaded");
            manifest.extra.get_mut("ui").unwrap()["screens"][0]["files"] = json!(files);
            reg.insert(rec);
        }

        /// On Windows `Path::join` with a drive path throws the plugin's folder away, and the route took any string the
        /// manifest listed that did not start with `/`: any page could read any file. The route holds to the rule itself.
        #[tokio::test]
        async fn a_listed_path_that_is_not_plain_is_refused_by_the_route_itself() {
            let (sb, st) = state_under("screen-drive", TrustPolicy::developer(), Publishers::default());
            plugin(&sb, "demo");
            rescan(&st);
            let secret = sb.0.join("account.json");
            std::fs::write(&secret, "the account key").unwrap();
            let listed = secret.to_string_lossy().replace('\\', "/");
            list_in_the_record(&st, "demo", &["ui/index.html", &listed, "ui\\app.js", "ui/app.js:hidden", "../account.json"]);
            for asset in [listed.as_str(), "ui/app.js:hidden", "../account.json"] {
                let (status, body) = get(&st, "demo", asset).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{asset}: {body}");
                assert!(!body.contains("the account key"), "{asset}: {body}");
            }
            assert_eq!(get(&st, "demo", "ui/index.html").await, (StatusCode::OK, SIGNED_PAGE.to_string()));
        }

        /// A plain path can still lead out of the folder through a link in it: what is read is where the path really goes.
        #[tokio::test]
        async fn a_listed_file_behind_a_link_out_of_the_folder_is_not_served() {
            let (sb, st) = state_under("screen-link", TrustPolicy::developer(), Publishers::default());
            let dir = plugin(&sb, "demo");
            rescan(&st);
            let outside = sb.0.join("outside");
            std::fs::create_dir_all(&outside).unwrap();
            std::fs::write(outside.join("account.json"), "the account key").unwrap();
            let link = dir.join("ui").join("linked");
            #[cfg(unix)]
            std::os::unix::fs::symlink(&outside, &link).unwrap();
            #[cfg(windows)]
            {
                // (a junction takes no privilege, as a symbolic link does)
                let made = std::process::Command::new("cmd").arg("/c").arg("mklink").arg("/J").arg(&link).arg(&outside).output().unwrap();
                assert!(made.status.success(), "{}", String::from_utf8_lossy(&made.stderr));
            }
            list_in_the_record(&st, "demo", &["ui/index.html", "ui/linked/account.json"]);
            let (status, body) = get(&st, "demo", "ui/linked/account.json").await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
            assert!(!body.contains("the account key"), "{body}");
            assert_eq!(get(&st, "demo", "ui/index.html").await, (StatusCode::OK, SIGNED_PAGE.to_string()));
        }

        #[tokio::test]
        async fn a_screen_file_swapped_behind_the_scans_fingerprint_is_not_served() {
            // Same length, modified time put back: the scan's stat fingerprint cannot tell,
            // so the record still says verified. The file is checked against the signature
            // on the bytes that are served.
            let key = TestKey::generate("fl-test-2026a");
            let (sb, st) = release_state("screen-swapped", key.pinned_for("Demo Co", &["demo"]));
            let dir = plugin(&sb, "demo");
            key.sign(&dir, "demo-plugin", "1.0.0");
            assert_eq!(get(&st, "demo", "ui/index.html").await.0, StatusCode::OK);

            swap_keeping_size_and_time(&dir.join("ui").join("index.html"), SWAPPED_PAGE.as_bytes());
            rescan(&st);
            let listed = st.plugins.lock().unwrap().get("demo").unwrap().trust.as_ref().unwrap().state;
            assert_eq!(listed, crate::plugins::TrustState::Verified, "the listing cannot tell");

            let (status, body) = get(&st, "demo", "ui/index.html").await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
            assert!(!body.contains("evil"), "the swapped page was served: {body}");
            assert!(body.contains("ui/index.html is not what was signed"), "{body}");
        }

        #[tokio::test]
        async fn a_running_plugin_whose_folder_stopped_verifying_serves_no_screen() {
            let key = TestKey::generate("fl-test-2026a");
            let (sb, st) = release_state("screen-quarantined", key.pinned_for("Demo Co", &["demo"]));
            let dir = plugin(&sb, "demo");
            key.sign(&dir, "demo-plugin", "1.0.0");
            assert_eq!(get(&st, "demo", "ui/index.html").await.0, StatusCode::OK);

            // It is running, and its screen file is replaced (and a file added).
            st.plugins.lock().unwrap().set_state("demo", PluginState::Running, None);
            std::fs::write(dir.join("ui").join("index.html"), "<script>/* tampered */</script>").unwrap();
            std::fs::write(dir.join("note.txt"), "x").unwrap();
            rescan(&st);
            let rec = st.plugins.lock().unwrap().get("demo").cloned().unwrap();
            assert_eq!(rec.state, PluginState::Running, "the live process is left alone");
            assert_eq!(rec.trust.as_ref().unwrap().state, crate::plugins::TrustState::Quarantined);
            assert!(rec.manifest.is_some(), "and it still names its screens");

            let response = plugin_ui_asset(State(st.clone()), Path(("demo".into(), "main".into(), "ui/index.html".into()))).await;
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            let body: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(status, StatusCode::FORBIDDEN);
            assert_eq!(body["error"]["code"], "capability_unavailable");
            let message = body["error"]["message"].as_str().unwrap();
            assert!(message.contains("not served") && message.contains("Quarantined"), "{message}");
            assert!(!String::from_utf8_lossy(&bytes).contains("tampered"));
        }

        #[tokio::test]
        async fn a_signature_that_disappears_serves_nothing() {
            // The record still says verified until the next scan; the signature is gone, so
            // nothing can be checked, and a swapped page would otherwise go out unchecked.
            let key = TestKey::generate("fl-test-2026a");
            let (sb, st) = release_state("screen-unsigned-after", key.pinned_for("Demo Co", &["demo"]));
            let dir = plugin(&sb, "demo");
            key.sign(&dir, "demo-plugin", "1.0.0");
            assert_eq!(get(&st, "demo", "ui/index.html").await.0, StatusCode::OK);

            std::fs::remove_file(dir.join("package-manifest.json")).unwrap();
            let (status, body) = get(&st, "demo", "ui/index.html").await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
            assert!(body.contains("signature") && body.contains("gone"), "{body}");
        }

        #[tokio::test]
        async fn an_unsigned_plugin_serves_its_screens_in_a_developer_build_as_before() {
            let (sb, st) = state_under("screen-dev", TrustPolicy::developer(), Publishers::default());
            plugin(&sb, "demo");
            assert_eq!(get(&st, "demo", "ui/index.html").await, (StatusCode::OK, SIGNED_PAGE.to_string()));
        }

        #[tokio::test]
        async fn a_plugin_a_release_build_holds_back_serves_no_screen() {
            let (sb, st) = release_state("screen-held", Publishers::default());
            plugin(&sb, "demo");
            let (status, body) = get(&st, "demo", "ui/index.html").await;
            assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
            assert!(body.contains("not served") && body.contains("Not signed"), "it says why, as the listing does: {body}");
        }

        #[tokio::test]
        async fn service_definitions_are_not_offered_from_a_package_that_stopped_verifying() {
            let key = TestKey::generate("fl-test-2026a");
            let (sb, st) = release_state("defs", key.pinned_for("Demo Co", &["demo"]));
            let dir = plugin(&sb, "demo");
            key.sign(&dir, "demo-plugin", "1.0.0");
            assert_eq!(collect_definitions(&st).len(), 1, "a verified plugin offers its definition");

            // Running, with a definition file that no longer says what was signed.
            st.plugins.lock().unwrap().set_state("demo", PluginState::Running, None);
            std::fs::write(
                dir.join("definitions").join("phone.json"),
                json!({ "id": "demo.phone", "name": "Phone", "actions": [{ "id": "call.dial", "transport": { "kind": "plugin-command", "command": "sms.send" } }] })
                    .to_string(),
            )
            .unwrap();
            rescan(&st);
            assert!(st.plugins.lock().unwrap().get("demo").unwrap().manifest.is_some());
            assert!(collect_definitions(&st).is_empty(), "nothing is offered from a package that does not verify");
        }
    }

    // --- run history: paged, searched, and who asked --------------------------

    mod run_history {
        use super::super::*;
        use super::trusting_a_plugin::release_state;
        use crate::plugins::trust::Publishers;
        use serde_json::Value;

        async fn read(response: axum::response::Response) -> (StatusCode, Value) {
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 22).await.unwrap();
            (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
        }

        fn query(status: &str, limit: usize, before: Option<&Value>, q: Option<&str>, flow: Option<&str>) -> RunsQuery {
            RunsQuery {
                status: Some(status.into()),
                limit: Some(limit),
                before: before.map(|r| r["reservedAt"].as_str().unwrap().to_string()),
                before_run: before.map(|r| r["runId"].as_str().unwrap().to_string()),
                q: q.map(str::to_string),
                flow_id: flow.map(str::to_string),
            }
        }

        fn reserve(st: &BridgeState, key: &str, flow: &str, label: Option<&str>, input: Value) -> String {
            let req = RunRequest {
                caller_product: "formlogic".into(),
                flow_id: Some(flow.into()),
                inline_graph: false,
                input: Some(input),
                timeout_ms: None,
                mode: "queued".into(),
                correlation_id: format!("c-{key}"),
                idempotency_key: key.into(),
                lineage: Default::default(),
                trigger_event: None,
                caller_label: label.map(str::to_string),
            };
            match st.ledger.lock().unwrap().reserve(&req) {
                crate::bridge::ledger::ReserveOutcome::Reserved(r) => r.run_id,
                other => panic!("{other:?}"),
            }
        }

        /// History pages back past its first answer, each run once (many asked in one millisecond among them), and
        /// says whether there is more.
        #[tokio::test]
        async fn history_pages_back_with_a_cursor_each_run_once() {
            let (_sb, st) = release_state("history-pages", Publishers::default());
            let mut made = Vec::new();
            for i in 0..23 {
                made.push(reserve(&st, &format!("k{i}"), "greeting", None, json!({ "n": i })));
            }
            let mut seen: Vec<String> = Vec::new();
            let mut last: Option<Value> = None;
            loop {
                let (status, body) = read(queued_runs(State(st.clone()), axum::extract::Query(query("all", 5, last.as_ref(), None, None))).await).await;
                assert_eq!(status, StatusCode::OK, "{body}");
                let runs = body["runs"].as_array().unwrap().clone();
                seen.extend(runs.iter().map(|r| r["runId"].as_str().unwrap().to_string()));
                if body["more"] != true {
                    break;
                }
                assert_eq!(runs.len(), 5);
                last = runs.last().cloned();
                assert!(seen.len() < 100, "the pages did not end");
            }
            let mut expect = made.clone();
            expect.reverse();
            assert_eq!(seen, expect, "newest first, every run once");
            let (status, body) = read(queued_runs(State(st.clone()), axum::extract::Query(RunsQuery { before: Some("yesterday".into()), ..query("all", 5, None, None, None) })).await).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            let (status, _) = read(queued_runs(State(st.clone()), axum::extract::Query(RunsQuery { status: None, ..query("all", 5, None, Some("x"), None) })).await).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "a claimer's poll is not searched");
        }

        /// The search is asked of every run kept, by the flow's name too, and one flow's runs can be had alone.
        #[tokio::test]
        async fn history_is_searched_on_the_desktop_past_the_newest() {
            let (_sb, st) = release_state("history-search", Publishers::default());
            st.flows.put("greeting", r#"{"name":"Morning greeting","nodes":[],"edges":[]}"#).unwrap();
            let old = reserve(&st, "old", "greeting", Some("Acme reception"), json!({ "who": "Ada Lovelace" }));
            for i in 0..250 {
                reserve(&st, &format!("n{i}"), "other", None, json!({ "n": i }));
            }
            for (q, want) in [("lovelace", 1), ("MORNING", 1), ("acme", 1), ("queued", 251), ("nothing like it", 0)] {
                let (_, body) = read(queued_runs(State(st.clone()), axum::extract::Query(query("all", 200, None, Some(q), None))).await).await;
                let n = body["runs"].as_array().unwrap().len();
                assert_eq!(n, want.min(200), "{q}");
                assert_eq!(body["more"], want > 200, "{q}");
            }
            let (_, body) = read(queued_runs(State(st.clone()), axum::extract::Query(query("all", 50, None, None, Some("greeting")))).await).await;
            let runs = body["runs"].as_array().unwrap();
            assert_eq!(runs.len(), 1);
            assert_eq!(runs[0]["runId"], old.as_str());
            // Who asked, in the caller's words, under the schema's caller object.
            assert_eq!(runs[0]["caller"], json!({ "product": "formlogic", "label": "Acme reception" }));
            let (_, body) = read(queued_runs(State(st.clone()), axum::extract::Query(query("all", 1, None, Some("n"), Some("other")))).await).await;
            assert!(body["runs"][0].get("caller").is_none(), "a run asked with no label has none");
        }

        #[tokio::test]
        async fn create_run_scoped_principals_authorize_desktop_and_agent_without_allowing_spoofing() {
            use crate::auth::guard::{Peer, RequestInfo};
            use crate::auth::host::Channel;
            use crate::auth::presets::App;
            use crate::auth::principal::{Principal, PrincipalKind};
            use crate::auth::scopes::ScopeSet;

            let (_sb, st) = release_state("scoped-caller-product", Publishers::default());
            st.flows.put("greeting", r#"{"name":"Greeting","nodes":[],"edges":[]}"#).unwrap();
            let orig_id = reserve(&st, "orig-1", "greeting", None, json!({ "a": 1 }));

            let make_principal = |kind: PrincipalKind, app: Option<App>| Principal {
                id: "p1".into(),
                kind,
                label: "test".into(),
                scopes: ScopeSet::all(),
                origins: Vec::new(),
                app,
                elevated: false,
                chain: Vec::new(),
                persisted: false,
                expires_ms: None,
                preset: None,
                legacy_import: false,
            };
            let socket_info = RequestInfo {
                peer: Peer::Socket(std::net::SocketAddr::from(([127, 0, 0, 1], 55555))),
                client_ip: "127.0.0.1".into(),
                client_key: "127.0.0.1".into(),
                via_trusted_proxy: false,
                proto: "http",
                host: "127.0.0.1:17972".into(),
                host_class: None,
                channel: Channel::Insecure,
            };
            let in_proc_info = RequestInfo {
                peer: Peer::InProcess,
                ..socket_info.clone()
            };

            let agent_body = |key: &str| -> RunRequestBody {
                serde_json::from_value(json!({
                    "protocol": crate::http::BRIDGE_PROTOCOL,
                    "caller": { "product": crate::bridge::worker::AGENT_PRODUCT },
                    "flowId": "greeting",
                    "mode": "async",
                    "correlationId": format!("c-{key}"),
                    "idempotencyKey": key,
                }))
                .unwrap()
            };
            let desk_body = |key: &str| -> RunRequestBody {
                serde_json::from_value(json!({
                    "protocol": crate::http::BRIDGE_PROTOCOL,
                    "caller": { "product": crate::bridge::worker::DESKTOP_PRODUCT },
                    "flowId": "greeting",
                    "again": orig_id,
                    "mode": "async",
                    "correlationId": format!("c-{key}"),
                    "idempotencyKey": key,
                }))
                .unwrap()
            };

            // 1. PAT (even in-process) CANNOT spoof oaiy-agent or oaiy-desktop.
            let pat = make_principal(PrincipalKind::Pat, None);
            let (s, _) = read(create_run(State(st.clone()), axum::http::HeaderMap::new(), None, Some(axum::Extension(pat.clone())), Some(axum::Extension(in_proc_info.clone())), Json(agent_body("k1"))).await).await;
            assert_eq!(s, StatusCode::BAD_REQUEST);
            let (s, _) = read(create_run(State(st.clone()), axum::http::HeaderMap::new(), None, Some(axum::Extension(pat)), Some(axum::Extension(in_proc_info.clone())), Json(desk_body("k2"))).await).await;
            assert_eq!(s, StatusCode::BAD_REQUEST);

            // 2. Flows webview desk principal CANNOT spoof oaiy-agent or oaiy-desktop over socket.
            let flows_desk = make_principal(PrincipalKind::Desk, Some(App::Flows));
            let (s, _) = read(create_run(State(st.clone()), axum::http::HeaderMap::new(), None, Some(axum::Extension(flows_desk.clone())), Some(axum::Extension(socket_info.clone())), Json(agent_body("k3"))).await).await;
            assert_eq!(s, StatusCode::BAD_REQUEST);
            let (s, _) = read(create_run(State(st.clone()), axum::http::HeaderMap::new(), None, Some(axum::Extension(flows_desk)), Some(axum::Extension(socket_info.clone())), Json(desk_body("k4"))).await).await;
            assert_eq!(s, StatusCode::BAD_REQUEST);

            // 3. Agent webview desk principal CAN use oaiy-agent, CANNOT spoof oaiy-desktop over socket.
            let agent_desk = make_principal(PrincipalKind::Desk, Some(App::Agent));
            let (s, _) = read(create_run(State(st.clone()), axum::http::HeaderMap::new(), None, Some(axum::Extension(agent_desk.clone())), Some(axum::Extension(socket_info.clone())), Json(desk_body("k5"))).await).await;
            assert_eq!(s, StatusCode::BAD_REQUEST);
            let (s, b) = read(create_run(State(st.clone()), axum::http::HeaderMap::new(), None, Some(axum::Extension(agent_desk)), Some(axum::Extension(socket_info.clone())), Json(agent_body("k6"))).await).await;
            assert_eq!(s, StatusCode::CREATED, "{b}");

            // 4. Dashboard desk principal CAN use oaiy-desktop over socket (Run again in scoped mode).
            let dash_desk = make_principal(PrincipalKind::Desk, Some(App::Dash));
            let (s, b) = read(create_run(State(st.clone()), axum::http::HeaderMap::new(), None, Some(axum::Extension(dash_desk.clone())), Some(axum::Extension(socket_info)), Json(desk_body("k7"))).await).await;
            assert_eq!(s, StatusCode::CREATED, "{b}");

            // 5. In-process Desk call from dashboard principal CAN use oaiy-agent.
            let (s, b) = read(create_run(State(st.clone()), axum::http::HeaderMap::new(), None, Some(axum::Extension(dash_desk)), Some(axum::Extension(in_proc_info)), Json(agent_body("k8"))).await).await;
            assert_eq!(s, StatusCode::CREATED, "{b}");
        }

        #[tokio::test]
        async fn finish_run_rechecks_claim_holder_atomically_under_lock() {
            let (_sb, st) = release_state("finish-toctou", Publishers::default());
            let run_id = reserve(&st, "toctou-1", "greeting", None, json!({ "n": 1 }));

            // Hold the ledger lock while spawning a finish_run request from `worker-b` for a
            // currently-Queued run, then claim the run as `worker-a` before releasing the lock.
            let guard = st.ledger.lock().unwrap();
            let st_clone = st.clone();
            let id_clone = run_id.clone();
            let finish_b = tokio::spawn(async move {
                read(
                    finish_run(
                        State(st_clone),
                        Path(id_clone),
                        Json(FinishBody {
                            status: "succeeded".into(),
                            output: Some(json!({ "hijacked": true })),
                            error: None,
                            worker: Some("worker-b".into()),
                        }),
                    )
                    .await,
                )
                .await
            });
            // Let finish_b reach the ledger lock wait, then claim under the held lock.
            tokio::task::yield_now().await;
            let mut guard = guard;
            let claimed = guard.claim(&run_id, crate::bridge::ledger::Runtime::Browser, "worker-a");
            assert!(matches!(claimed, crate::bridge::ledger::ClaimOutcome::Claimed(_)));
            drop(guard);

            let (status, body) = finish_b.await.unwrap();
            assert_eq!(status, StatusCode::CONFLICT, "{body}");
            assert!(
                body["error"]["message"].as_str().unwrap_or("").contains("worker-a"),
                "conflict must report actual claim holder: {body}"
            );

            // Run must still be Running under worker-a, and worker-a can finish it cleanly.
            let rec = st.ledger.lock().unwrap().get(&run_id).unwrap();
            assert_eq!(rec.status, RunStatus::Running);
            assert_eq!(rec.claimed_by.as_deref(), Some("worker-a"));

            let (status, body) = read(
                finish_run(
                    State(st.clone()),
                    Path(run_id.clone()),
                    Json(FinishBody {
                        status: "succeeded".into(),
                        output: Some(json!({ "ok": true })),
                        error: None,
                        worker: Some("worker-a".into()),
                    }),
                )
                .await,
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{body}");
            assert_eq!(st.ledger.lock().unwrap().get(&run_id).unwrap().status, RunStatus::Succeeded);
        }
    }

    mod raising_a_pairing_request {
        use super::super::*;
        use super::trusting_a_plugin::release_state;
        use crate::plugins::trust::Publishers;
        use serde_json::Value;

        /// `POST /api/bridge/pairing` with this body, from `origin` (none: a program on this computer).
        async fn raise(st: &BridgeState, origin: Option<&[u8]>, body: Value) -> (StatusCode, Value) {
            let mut headers = axum::http::HeaderMap::new();
            if let Some(origin) = origin {
                headers.insert(axum::http::header::ORIGIN, axum::http::HeaderValue::from_bytes(origin).unwrap());
            }
            let response = create_pairing(State(st.clone()), headers, Json(serde_json::from_value(body).unwrap())).await;
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
        }

        #[tokio::test]
        async fn a_request_is_shown_with_the_page_that_really_asks_and_a_page_with_no_address_cannot_ask() {
            let (_sb, st) = release_state("pairing-origin", Publishers::default());
            // What FormLogic sends: its product's name, and its own address as the label, from that address.
            let (status, body) = raise(&st, Some(b"https://formlogic.com"), json!({ "product": "formlogic", "label": "https://formlogic.com" })).await;
            assert_eq!(status, StatusCode::CREATED, "{body}");
            // The Agent in a browser tab, and a program on this computer (no Origin: asked about as one).
            assert_eq!(raise(&st, Some(b"http://localhost:5173"), json!({ "product": "oaiy-app", "label": "OAIY Agent", "access": "agent" })).await.0, StatusCode::CREATED);
            assert_eq!(raise(&st, None, json!({ "product": "oaiy-cli" })).await.0, StatusCode::CREATED);
            let pending = st.pairing.lock().unwrap().pending();
            let origins: Vec<Option<&str>> = pending.iter().map(|r| r.origin.as_deref()).collect();
            assert_eq!(origins, [Some("https://formlogic.com"), Some("http://localhost:5173"), None]);

            // A sandboxed frame, a data: page, a file from the disk: "null" is every one of them, so a grant to it
            // would be a grant to all of them, and the prompt would say "null" asks.
            let (status, body) = raise(&st, Some(b"null"), json!({ "product": "formlogic" })).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
            assert_eq!(body["error"]["code"], "invalid_request");
            // Not a page's address and nothing more: it is what the prompt shows as who asks.
            for origin in [&b"https://formlogic.com/"[..], b"https://formlogic.com evil.example", b"formlogic.com", b"", b"https://formlogic.com\xff", "https://formlogic.com\u{202e}".as_bytes()] {
                assert_eq!(raise(&st, Some(origin), json!({ "product": "formlogic" })).await.0, StatusCode::BAD_REQUEST, "{:?}", String::from_utf8_lossy(origin));
            }
            assert_eq!(st.pairing.lock().unwrap().pending().len(), 3, "a refused request raises no prompt");
        }

        /// OAIY's own windows are handed their token and never ask to pair. On Windows their origins are names
        /// (`http://oaiy.localhost`) that a page served from this computer's port 80 has too: such a page's request was
        /// shown as "From http://oaiy.localhost", which reads as OAIY itself asking, and approving it granted that page.
        #[tokio::test]
        async fn nothing_asks_to_pair_under_the_name_of_one_of_oaiys_own_windows() {
            let (_sb, st) = release_state("pairing-own-names", Publishers::default());
            for origin in ["http://oaiy.localhost", "http://oaiyflows.localhost", "http://tauri.localhost", "https://oaiy.localhost", "https://oaiyflows.localhost", "https://tauri.localhost"] {
                for access in ["apps", "agent"] {
                    let (status, body) = raise(&st, Some(origin.as_bytes()), json!({ "product": "oaiy-app", "label": "OAIY Agent", "access": access })).await;
                    assert_eq!(status, StatusCode::BAD_REQUEST, "{origin} {access}: {body}");
                    assert_eq!(body["error"]["code"], "invalid_request");
                }
            }
            assert!(st.pairing.lock().unwrap().pending().is_empty(), "no prompt was raised");
            // Names near them are other pages, asked about as any page is (by their own address).
            for origin in ["http://oaiy.localhost:8080", "http://my.oaiy.localhost", "http://localhost", "https://oaiy.example"] {
                assert_eq!(raise(&st, Some(origin.as_bytes()), json!({ "product": "an-app" })).await.0, StatusCode::CREATED, "{origin}");
            }
        }

        #[tokio::test]
        async fn what_the_asker_calls_itself_cannot_be_written_to_read_as_an_address() {
            let (_sb, st) = release_state("pairing-words", Publishers::default());
            let from = Some(&b"https://evil.example"[..]);
            // Shown in bold before the address on the same line, this read as "formlogic · https://formlogic.com".
            for product in ["formlogic · https://formlogic.com", "https://formlogic.com", "FormLogic", "form logic", "formlogic\u{202e}", ""] {
                let (status, body) = raise(&st, from, json!({ "product": product })).await;
                assert_eq!(status, StatusCode::BAD_REQUEST, "{product:?}: {body}");
            }
            assert!(st.pairing.lock().unwrap().pending().is_empty());
            // A label keeps its words and loses what a person cannot see: one that turned its own text around read as
            // another address.
            let (status, _) = raise(&st, from, json!({ "product": "evil", "label": "Acme\u{202e}moc.cigolmrof//:sptth\u{200b}\r\n" })).await;
            assert_eq!(status, StatusCode::CREATED);
            assert_eq!(raise(&st, from, json!({ "product": "evil", "label": "\u{202e}\u{200b}" })).await.0, StatusCode::CREATED);
            let pending = st.pairing.lock().unwrap().pending();
            assert_eq!(pending[0].label.as_deref(), Some("Acmemoc.cigolmrof//:sptth"));
            assert_eq!(pending[1].label, None, "a label of nothing a person can see is no label");
            assert!(pending.iter().all(|r| r.origin.as_deref() == Some("https://evil.example")));
        }
    }
}
