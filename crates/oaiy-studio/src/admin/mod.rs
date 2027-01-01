//! The control port: the UI page, its JSON API, a playground that reaches every
//! gateway target without a key, and the generated files.
//!
//! This port can change which programs the studio runs, so it answers only
//! requests addressed to it by name (a `Host` of this listener: DNS rebinding
//! cannot reach it) and, for anything but plain page loads, only from its own
//! origin (another web page open in the same browser cannot drive it).

use crate::api::gateway::{self, json_reply, Matched};
use crate::util::{error_json, str_or};
use crate::{config, models::registry, Studio};
use oaiy_engine::http::{respond, Refusal, Request};
use oaiy_engine::json::Json;
use std::io;
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;

const PAGE: &str = include_str!("ui.html");
/// The page's type, OAIY's (SIL OFL 1.1; the licences are beside them in `fonts/`).
const FONTS: [(&str, &[u8]); 2] = [
    ("/fonts/public-sans.woff2", include_bytes!("fonts/public-sans.woff2")),
    ("/fonts/jetbrains-mono.woff2", include_bytes!("fonts/jetbrains-mono.woff2")),
];

fn err(w: &mut TcpStream, status: u16, message: &str) -> io::Result<bool> {
    json_reply(w, status, &error_json(message, "invalid_request_error", "invalid_request"))
}

fn body(req: &Request) -> Result<Json, String> {
    Json::parse(&req.body).map_err(|e| format!("request body: {e}"))
}

fn plugin_management(studio: &Studio, local: bool) -> Result<(), &'static str> {
    crate::plugins::require_standalone(studio)?;
    if !local {
        return Err("Manage plugins from Studio on the computer running OAIY.");
    }
    Ok(())
}

/// Hosts this listener answers to: its own address, `localhost` and loopback
/// on its port, and the configured host.
pub fn allowed_host(host: &str, port: u16, configured: &str) -> bool {
    let (name, p) = match host.rsplit_once(':') {
        Some((n, p)) if !n.ends_with(']') || n.starts_with('[') => (n, p.parse::<u16>().ok()),
        _ => (host, Some(80)),
    };
    if p != Some(port) {
        return false;
    }
    // Listening on every interface: clients arrive by whatever LAN name or
    // address they use. The API key (required for non-loopback) guards it then.
    if configured == "0.0.0.0" || configured == "::" {
        return true;
    }
    let name = name.trim_start_matches('[').trim_end_matches(']');
    ["localhost", "127.0.0.1", "::1", configured].iter().any(|h| h.eq_ignore_ascii_case(name))
}

/// What the control port refuses on a request's head, before its body is read (`None`: served): a `Host` not of this
/// listener, another origin's page, and -- reached other than by this computer's own loopback, where it listens beyond
/// it -- a request without the gateway's key. `at_home`: whether the connection is this computer's own, over loopback.
///
/// This computer's own clients (the app window, a second launch looking for this one) connect over loopback and name
/// loopback as their `Host`, and are let through without the key, as on a local bind. Over loopback alone is not
/// enough: a page of a site whose name its DNS points at this computer (DNS rebinding) connects over loopback too,
/// names its own site, and is its own origin; listening on every interface, any `Host` passes the name check.
///
/// Where the host tells this computer's users apart (`HostPages::control_key`: on a server) `at_home` is false for a
/// program of another user, and that key, not the gateway's, opens the controls: what they say is run as this user.
/// There a loopback name is taken with any port, and always asked for the key with another port than this listener's: a
/// person reaches a server through SSH, and their own computer may have an OAIY on the same port.
pub fn gate(studio: &Studio, req: &Request, port: u16, at_home: bool) -> Option<Refusal> {
    let refuse = |status: u16, message: &str| Some(Refusal { status, body: error_json(message, "invalid_request_error", "invalid_request").to_json() });
    let cfg = studio.config();
    let ui_host = cfg.get("ui").map_or("127.0.0.1", |u| str_or(u, "host", "127.0.0.1")).to_string();
    let host = req.header("host");
    let named = host.is_some_and(|h| allowed_host(h, port, &ui_host));
    if !named && !(studio.control_key().is_some() && host.is_some_and(oaiy_engine::http::loopback_name)) {
        return refuse(403, "unexpected Host header");
    }
    if let Some(origin) = req.header("origin") {
        let own = host.map(|h| format!("http://{h}"));
        if own.as_deref() != Some(origin) {
            return refuse(403, "cross-origin requests are not accepted on the control port");
        }
    }
    // Reached from another machine (or by another name): the gateway key guards the controls too.
    // Never gate this on live `ui.host` alone, because switching `ui.host` back to loopback before
    // restart still leaves the socket bound on all interfaces.
    let local = at_home && named && host.is_some_and(oaiy_engine::http::loopback_name);
    let key = studio.control_key().map_or_else(|| cfg.get("gateway").map_or("", |g| str_or(g, "api_key", "")), |k| k).to_string();
    let route = req.route();
    let font = FONTS.iter().any(|(path, _)| *path == route);
    if !local && route != "/" && !font {
        if key.is_empty() {
            return refuse(403, "this control port is for this computer alone");
        }
        let given = req.query("key");
        let keyed = oaiy_engine::http::key_matches(req.header("authorization"), &key) || given.is_some_and(|g| oaiy_engine::http::same_secret(g.as_bytes(), key.as_bytes()));
        if !keyed {
            return refuse(401, if studio.control_key().is_some() { "these controls need a key: open Engines from OAIY's dashboard" } else { "this control port needs the gateway API key" });
        }
    }
    // Reject changes to executable plugins before reading an upload. Listing,
    // unloading and the separately authenticated GPU broker stay available.
    let manages_plugins = match (req.method.as_str(), route) {
        ("POST", "/api/plugins/install" | "/api/plugins/rescan") => true,
        ("POST", path) => path.starts_with("/api/plugins/") && path.ends_with("/restart"),
        ("DELETE", path) => path.starts_with("/api/plugins/"),
        _ => false,
    };
    if manages_plugins {
        if let Err(why) = plugin_management(studio, local) {
            return refuse(403, why);
        }
    }
    None
}

/// One request (its head passed [`gate`] first).
pub fn handle(studio: &Arc<Studio>, req: &Request, w: &mut TcpStream) -> io::Result<bool> {
    let cfg = studio.config();
    // (a client other than this computer's own, as [`gate`] tells them: one that did not connect
    // over loopback naming loopback, independent of live `ui.host` edits awaiting restart)
    let local = studio.at_home(w) && req.header("host").is_some_and(oaiy_engine::http::loopback_name);
    let remote = !local;
    let route = req.route().to_string();
    let font = FONTS.iter().find(|(path, _)| *path == route).map(|(_, bytes)| *bytes);
    let method = req.method.as_str();
    if method == "OPTIONS" {
        respond(w, 204, "text/plain", b"", true)?;
        return Ok(true);
    }
    if method == "GET" && (route == "/" || route == "/index.html") {
        respond(w, 200, "text/html; charset=utf-8", PAGE.as_bytes(), true)?;
        return Ok(true);
    }
    if let (true, Some(bytes)) = (method == "GET", font) {
        oaiy_engine::http::respond_with(w, 200, "font/woff2", &[("Cache-Control", "max-age=86400")], bytes, true)?;
        return Ok(true);
    }
    if let Some(rel) = route.strip_prefix("/files/") {
        return gateway::files(studio, req, w, rel);
    }
    if let Some(rest) = route.strip_prefix("/api/play/node/") {
        // A paired computer's model (OAIY Network), asked for by this computer's own window alone: what it makes is
        // shown on this screen, and the desktop that reaches the other computer is this one's.
        if remote {
            return err(w, 403, "another computer's models are used from this computer's own window alone");
        }
        let peers = crate::downloads::peer_models();
        return crate::api::peers::handle(studio, req, w, rest, peers.as_deref());
    }
    if let Some(rest) = route.strip_prefix("/api/play/") {
        // The playground: every target, no key, local references allowed.
        let (target, sub) = rest.split_once('/').map_or((rest, String::new()), |(t, s)| (t, format!("/{s}")));
        // Any active schemaVersion 5 plugin route under `/v1/<target>` is proxied directly as trusted!
        let plugin_path = format!("/v1/{target}{sub}");
        if let Some(pm) = studio.plugins.match_route(method, &plugin_path) {
            let qs = req.path.split_once('?').map_or(String::new(), |(_, q)| format!("?{q}"));
            let forwarded = Request::new(method, &format!("{plugin_path}{qs}"), req.headers().to_vec(), req.body.clone());
            return gateway::proxy_plugin_route(studio, &forwarded, w, pm, true);
        }
        let target = match target {
            "chat" | "completions" | "omni" | "models" | "images" | "edits" | "videos" | "speech" | "voices" | "music" | "sound" | "model3d" | "health" => target,
            _ => return err(w, 404, "unknown playground target"),
        };
        if matches!(target, "chat" | "completions") {
            let plugin_model = Json::parse(&req.body)
                .ok()
                .and_then(|b| b.get("model").and_then(Json::as_str).map(str::to_string))
                .is_some_and(|m| studio.plugins.find_inference_plugin("llm", &m).is_some());
            if !plugin_model {
                if let Some(why) = not_a_model_here(&cfg, &req.body) {
                    return err(w, 404, &why);
                }
            }
        }
        let m = Matched { target: target.into(), spec: "openai".into(), rest: sub };
        return gateway::handle(studio, req, w, m, true);
    }
    if method == "GET" && route == "/api/models/export" {
        let file = registry::export(&cfg, &studio.root);
        let body = config::pretty(&file, 0);
        oaiy_engine::http::respond_with(w, 200, "application/json", &[("Content-Disposition", "attachment; filename=\"oaiy-models.json\"")], body.as_bytes(), true)?;
        return Ok(true);
    }
    let result: Result<Json, (u16, String)> = match (method, route.as_str()) {
        ("GET", "/api/state") => Ok(studio.state()),
        ("GET", "/api/discovery") => {
            let base = studio.state().get("gateway_url").and_then(Json::as_str).unwrap_or("").to_string();
            Ok(crate::api::discovery::document(studio, &base, true))
        }
        // (the settings with their version, which a save of them sends back, and their secrets said to be set, not said)
        ("GET", "/api/config") => Ok(studio.config_for_page()),
        ("PUT" | "POST", "/api/config") => body(req).map_err(|e| (400, e)).and_then(|mut v| {
            // Remote settings edits cannot redirect the next automatic scan.
            if plugin_management(studio, local).is_err() {
                if let Json::Obj(fields) = &mut v {
                    fields.retain(|(key, _)| key != "plugins");
                    if let Some(plugins) = cfg.get("plugins") {
                        fields.push(("plugins".into(), plugins.clone()));
                    }
                }
            }
            studio.save_config_from(v)
        }).map(|_| studio.config_for_page()),
        ("POST", "/api/config/reset-routes") => studio
            .update_config(|next| {
                let defaults = config::default_json();
                if let (Some(g), Some(routes)) = (next.get("gateway").cloned(), defaults.get("gateway").and_then(|g| g.get("routes")).cloned()) {
                    let mut g = g;
                    crate::util::set(&mut g, "routes", routes);
                    crate::util::set(next, "gateway", g);
                }
                Ok(())
            })
            .map(|_| studio.config_for_page()),
        ("GET", "/api/jobs") => {
            let root = studio.output_root();
            Ok(Json::obj([("jobs", Json::Arr(studio.media.list().iter().map(|j| j.to_json(&root)).collect()))]))
        }
        ("GET", "/api/system") => Ok(Json::obj([("gpus", studio.system.gpus()), ("ram", studio.system.ram())])),
        ("GET", "/api/logs") => {
            let after = req.query("after").and_then(|a| a.parse().ok()).unwrap_or(0);
            let ring = match req.query("source").as_deref() {
                Some("llm") => &studio.llm.log,
                Some("egpu") => &studio.egpu.log,
                Some("media") => &studio.media.log,
                Some("plugins") => &studio.plugins.log,
                _ => &studio.log,
            };
            Ok(Json::obj([("lines", ring.since(after))]))
        }
        // The page's "Language model" card: this computer's engine's, and the card's where every model is the card's
        // ([`llm_start`]).
        ("POST", "/api/llm/start") => llm_start(studio, &cfg).map(|_| studio.llm.status()).map_err(|e| (400, e)),
        ("POST", "/api/llm/stop") => {
            llm_stop(studio, &cfg);
            Ok(studio.llm.status())
        }
        ("POST", "/api/llm/restart") => {
            // (one a media job stopped is not loaded beside it: it is brought back as it was, as by Start)
            if !studio.llm.paused_for_media() {
                llm_stop(studio, &cfg);
            }
            llm_start(studio, &cfg).map(|_| studio.llm.status()).map_err(|e| (400, e))
        }
        // tinygrad's server on a Mac's eGPU: what the Pythons here have, and its start (with the model named, else
        // the first set to it) and stop by hand. It starts by itself on the first request for a model of its own.
        ("GET", "/api/egpu/check") => Ok(studio.egpu.check(&cfg, &studio.root)),
        ("POST", "/api/egpu/start") => {
            let llm = cfg.get("llm").cloned().unwrap_or(Json::Null);
            let asked = body(req).ok().and_then(|b| b.get("model").and_then(Json::as_str).map(str::to_owned));
            egpu_start(studio, &cfg, asked).map(|_| studio.egpu.status(&llm)).map_err(|e| (400, e))
        }
        // (not under a picture, a video or a sound being made on the lent card, whose worker is on the socket that
        // server holds: it stops as the job gives the card back, and the answer says so)
        ("POST", "/api/egpu/stop") => {
            let stopped = studio.egpu.stop_unless_lent(crate::llm::egpu::Deferred::Unwanted);
            let mut status = studio.egpu.status(cfg.get("llm").unwrap_or(&Json::Null));
            if !stopped {
                crate::util::set(&mut status, "note", Json::str(EGPU_STOPS_AFTER_THE_JOB));
            }
            Ok(status)
        }
        // What is loaded on each GPU, what is using it, and what loaded and let it go (`crate::resources`); memory
        // freed by hand: the picture worker and the lent card (`pictures`), the language models unless pinned
        // (`language`), or both (`all`).
        ("GET", "/api/resources") => Ok(crate::resources::snapshot(studio)),
        ("POST", "/api/resources/release") => (|| -> Result<Json, (u16, String)> {
            let what = body(req).ok().map(|b| str_or(&b, "what", "pictures").to_string()).unwrap_or_else(|| "pictures".into());
            if !matches!(what.as_str(), "pictures" | "language" | "all") {
                return Err((400, "what must be pictures, language or all".into()));
            }
            if what != "language" {
                studio.media.release_now();
            }
            if what != "pictures" {
                if crate::media::pinned(&cfg) {
                    return Err((409, "the language model is pinned (llm.pinned): unpin it to let it go".into()));
                }
                crate::resources::event("release", "", "", "asked: the language models let go");
                studio.llm.stop_by_hand();
                // (the card's own server is the one a lent card's picture worker uses: not while lent)
                if !studio.egpu.is_lent() {
                    studio.egpu.stop();
                }
            }
            Ok(crate::resources::snapshot(studio))
        })(),
        // A model kept loaded (`crate::media::pins`): a picture model pinned in the picture worker on its GPU, or the
        // language model chosen in Engines (`llm.pinned`); unpinned, it is let go as any other again. Saved in the
        // settings, so a pin outlives a restart; refused where the pins there are cannot be kept beside it.
        ("POST", "/api/resources/pins") | ("POST", "/api/resources/unpin") => (|| -> Result<Json, (u16, String)> {
            let pin = route == "/api/resources/pins";
            let b = body(req).map_err(|e| (400, e))?;
            let model = str_or(&b, "model", "").trim().to_string();
            if model.is_empty() || model.len() > 200 || model.contains(['/', '\\']) || model.contains("..") {
                return Err((400, "model must be a model's name, as /v1/discovery lists it".into()));
            }
            // (each pin or unpin on the settings as they are now, under the save's lock: two at once, or a pin beside
            // another save, would each keep its own change and lose the other's)
            let kind = str_or(&b, "kind", "image").to_string();
            let changed = studio.update_config(|next| {
                if kind == "llm" {
                    let mut section = next.get("llm").cloned().unwrap_or(Json::Null);
                    let chosen = crate::llm::default_model(&section);
                    if chosen != model {
                        return Err((409, not_the_chosen_model(&model, &chosen, pin)));
                    }
                    crate::util::set(&mut section, "pinned", Json::Bool(pin));
                    crate::util::set(next, "llm", section);
                    return Ok(true);
                }
                if pin {
                    crate::media::pins::check(next, &model).map_err(|e| (409, e))?;
                } else if !crate::media::pins::pinned(next).contains(&model) {
                    return Ok(false);
                }
                *next = crate::media::pins::with(next, &model, pin);
                Ok(true)
            })?;
            if !changed.0 {
                return Ok(crate::resources::snapshot(studio));
            }
            // (a person's pin or unpin of a picture model: the pins are loaded by themselves again, after a GPU fault or
            // a worker that kept ending, and one pinned again that was held, or had failed, is loaded at the next look.
            // Pinned again, the settings do not change, and this is all it does)
            if kind != "llm" {
                studio.media.pins_asked(&model, pin);
            }
            if !pin {
                // (a loading it was waiting for is not wanted any more; the job id read, then the pins let go, before
                // the queue is locked to cancel it)
                let loading = match studio.media.pin_states().get(&model) {
                    Some(crate::media::pins::State::Warming(job, _)) => Some(job.clone()),
                    _ => None,
                };
                if let Some(job) = loading {
                    studio.media.cancel(&job);
                }
            }
            crate::resources::event(if pin { "pin" } else { "unpin" }, &model, "", if pin { "pinned: kept loaded" } else { "unpinned: let go as any other model again" });
            Ok(crate::resources::snapshot(studio))
        })(),
        ("GET", "/api/downloads") => Ok(studio.downloads.state(studio)),
        // (`hf_token`: one for this download alone, the desktop's from its Settings; never kept or said back)
        ("POST", "/api/downloads") => body(req).map_err(|e| (400, e)).and_then(|b| {
            let dir = Some(str_or(&b, "dir", "").trim()).filter(|d| !d.is_empty()).map(PathBuf::from);
            let token = Some(str_or(&b, "hf_token", "").trim().to_string()).filter(|t| !t.is_empty());
            studio.downloads.start(studio, str_or(&b, "id", ""), dir, token).map_err(|e| (400, e))
        }),
        // Where this computer keeps model files, by their SHA-256 (for another OAIY computer on the network that wants
        // one: its desktop serves the file, never its path).
        ("POST", "/api/library/find") => body(req).map_err(|e| (400, e)).map(|b| {
            let files: Vec<(String, u64)> = b
                .get("files")
                .and_then(Json::as_array)
                .unwrap_or(&[])
                .iter()
                .take(256)
                .filter_map(|f| {
                    let sha = str_or(f, "sha256", "").to_ascii_lowercase();
                    let size = f.get("size").and_then(Json::as_i64).filter(|s| *s > 0)? as u64;
                    (sha.len() == 64 && sha.bytes().all(|c| c.is_ascii_hexdigit())).then_some((sha, size))
                })
                .collect();
            studio.downloads.find_files(studio, &files, b.get("check").and_then(Json::as_bool).unwrap_or(false))
        }),
        // What getting a model takes: its files here already, on this computer elsewhere, or to download.
        // (`dir`: the folder it would go to, as the page has it, saved or not)
        ("POST", "/api/downloads/plan") => body(req).map_err(|e| (400, e)).and_then(|b| {
            let token = Some(str_or(&b, "hf_token", "").trim().to_string()).filter(|t| !t.is_empty());
            let dir = Some(str_or(&b, "dir", "").trim()).filter(|d| !d.is_empty()).map(PathBuf::from);
            studio.downloads.plan_of(studio, str_or(&b, "id", ""), token, dir).map_err(|e| (400, e))
        }),
        ("POST", "/api/downloads/pause") => body(req).map_err(|e| (400, e)).map(|b| studio.downloads.pause(studio, str_or(&b, "id", ""))),
        // (`dir`: where a model is partly downloaded that no listed download says, after a restart)
        ("POST", "/api/downloads/cancel") => body(req).map_err(|e| (400, e)).and_then(|b| {
            let dir = Some(str_or(&b, "dir", "").trim()).filter(|d| !d.is_empty()).map(PathBuf::from);
            studio.downloads.cancel(studio, str_or(&b, "id", ""), dir).map_err(|e| (409, e))
        }),
        ("POST", "/api/downloads/add") => body(req).map_err(|e| (400, e)).and_then(|b| {
            let dir = Some(str_or(&b, "dir", "").trim()).filter(|d| !d.is_empty()).map(PathBuf::from);
            studio.downloads.add_again(studio, str_or(&b, "id", ""), dir).map_err(|e| (400, e))
        }),
        // Where downloads go, and the Hugging Face token for gated models (never sent back).
        ("POST", "/api/downloads/settings") => body(req).map_err(|e| (400, e)).and_then(|b| {
            studio.update_config(|next| {
                let mut d = next.get("downloads").cloned().unwrap_or(Json::obj(Vec::<(&str, Json)>::new()));
                if let Some(dir) = b.get("dir").and_then(Json::as_str) {
                    // (in a host that says where models are saved, OAIY Desktop: chosen there, in one place)
                    if studio.downloads.dir_hosted() {
                        return Err((409, "where models are saved is set in OAIY's Settings → Storage (Models folder): change it there".into()));
                    }
                    crate::util::set(&mut d, "dir", Json::str(dir.trim()));
                }
                if let Some(t) = b.get("hf_token").and_then(Json::as_str) {
                    // (in a host that keeps the token, OAIY Desktop: set there, in one place, and never kept here)
                    if studio.downloads.token_hosted() {
                        return Err((409, "the Hugging Face token is kept in OAIY's Settings → Storage: set it there".into()));
                    }
                    // (written into curl's configuration as it downloads: letters, digits, _ . and - alone)
                    crate::models::downloads::check_token(t.trim()).map_err(|e| (400, e))?;
                    crate::util::set(&mut d, "hf_token", Json::str(t.trim()));
                }
                crate::util::set(next, "downloads", d);
                Ok(())
            })?;
            Ok(studio.downloads.state(studio))
        }),
        ("GET", "/api/plugins") => Ok(Json::obj([
            ("plugins", studio.plugins.status_json()),
            ("management_notice", plugin_management(studio, local).err().map_or(Json::Null, Json::str)),
        ])),
        ("POST", "/api/plugins/rescan") => {
            studio.plugins.sync_local(studio);
            Ok(Json::obj([("plugins", studio.plugins.status_json())]))
        }
        ("POST", "/api/plugins/install") => {
            let ct_raw = req.header("content-type").unwrap_or("");
            let ct = ct_raw.to_ascii_lowercase();
            let zip_bytes: Result<Vec<u8>, (u16, String)> = if ct.starts_with("multipart/form-data") {
                crate::api::multipart::parse(ct_raw, &req.body)
                    .map_err(|e| (400, e))
                    .and_then(|parts| {
                        parts
                            .into_iter()
                            .find(|p| p.filename.is_some() || p.name == "file" || p.name == "plugin")
                            .map(|p| p.data)
                            .ok_or_else(|| (400, "multipart upload must include a .zip plugin file".into()))
                    })
            } else if ct.starts_with("application/json") {
                body(req).map_err(|e| (400, e)).and_then(|b| {
                    let raw_path = str_or(&b, "path", "").trim().to_string();
                    if raw_path.is_empty() {
                        return Err((400, "path to a local .zip plugin file is required".into()));
                    }
                    let p = PathBuf::from(&raw_path);
                    if !p.is_file() {
                        return Err((400, format!("plugin ZIP not found at {}", p.display())));
                    }
                    std::fs::read(&p).map_err(|e| (400, format!("cannot read {}: {e}", p.display())))
                })
            } else if !req.body.is_empty() {
                Ok(req.body.clone())
            } else {
                Err((400, "upload a plugin .zip file (application/zip, multipart/form-data, or {\"path\": ...})".into()))
            };
            zip_bytes.and_then(|bytes| {
                studio
                    .plugins
                    .install_zip_bytes(studio, &bytes)
                    .map(|inst| {
                        Json::obj([
                            ("ok", Json::Bool(true)),
                            (
                                "installed",
                                Json::obj([
                                    ("id", Json::str(&inst.id)),
                                    ("name", Json::str(&inst.name)),
                                    ("version", Json::str(&inst.version)),
                                    ("replaced", Json::Bool(inst.replaced)),
                                ]),
                            ),
                            ("plugins", studio.plugins.status_json()),
                        ])
                    })
                    .map_err(|e| (400, e))
            })
        }
        ("DELETE", r) if r.strip_prefix("/api/plugins/").is_some_and(|id| !id.is_empty() && !id.contains('/')) => {
            let id = r.strip_prefix("/api/plugins/").unwrap_or_default();
            studio
                .plugins
                .uninstall_local(studio, id)
                .map(|()| Json::obj([("ok", Json::Bool(true)), ("plugins", studio.plugins.status_json())]))
                .map_err(|e| (400, e))
        }
        ("POST", r) if r.strip_prefix("/api/plugins/").and_then(|x| x.strip_suffix("/restart")).is_some_and(|id| !id.is_empty() && !id.contains('/')) => {
            let id = r.strip_prefix("/api/plugins/").and_then(|x| x.strip_suffix("/restart")).unwrap_or_default();
            studio.plugins.restart_local(studio, id)
                .map(|()| Json::obj([("plugins", studio.plugins.status_json())]))
                .map_err(|e| (400, e))
        }
        ("POST", r) if r.strip_prefix("/api/plugins/").and_then(|x| x.strip_suffix("/unload")).is_some_and(|id| !id.is_empty() && !id.contains('/')) => {
            let id = r.strip_prefix("/api/plugins/").and_then(|x| x.strip_suffix("/unload")).unwrap_or_default();
            studio.plugins.unload_plugin(id, "requested via control UI").map_err(|e| (400, e))
        }
        // A per-launch credential may only manage the declaring plugin's own GPU lease.
        ("POST", "/api/plugins/gpu/acquire" | "/api/plugins/gpu/release") => {
            let tok = req.header("x-oaiy-broker-token").unwrap_or("");
            body(req).map_err(|e| (400, e)).and_then(|b| {
                let pid = str_or(&b, "plugin_id", "").trim();
                if !studio.plugins.broker_authorized(pid, tok) {
                    return Err((401, "invalid plugin broker credential".into()));
                }
                if route.ends_with("/release") {
                    let released = studio.plugins.release_gpu_lease(pid);
                    return Ok(Json::obj([("ok", Json::Bool(true)), ("released", Json::Bool(released))]));
                }
                let device = str_or(&b, "device", "gpu0").trim();
                let vram_gb = b.get("vram_gb").and_then(Json::as_f64).unwrap_or(0.0);
                let policy = str_or(&b, "device_policy", "auto");
                // (at work until it has the lease: the language model stopped for it does not come back before)
                let _working = studio.plugins.work(pid);
                if policy == "pause_llm" && studio.llm.is_running() && !crate::media::pinned(&cfg) {
                    studio.llm.pause_for_plugin(pid);
                }
                if policy != "coexist" {
                    studio.media.let_go_local();
                }
                let lease = studio.plugins.acquire_gpu_lease(pid, device, vram_gb, policy == "pause_llm");
                Ok(Json::obj([
                    ("ok", Json::Bool(true)),
                    ("plugin_id", Json::str(&lease.plugin_id)),
                    ("device", Json::str(&lease.device)),
                    ("vram_gb", Json::Num(lease.vram_gb)),
                ]))
            })
        }
        ("GET", "/api/browse") => crate::system::browse(req.query("path").as_deref()).map_err(|e| (400, e)),
        ("POST", "/api/detect") => body(req).map_err(|e| (400, e)).and_then(|b| {
            let path = crate::models::detect::given_path(str_or(&b, "path", ""));
            crate::models::detect::detect(&path).map(|d| d.to_json()).map_err(|e| (400, e))
        }),
        ("POST", "/api/models/add") => body(req).map_err(|e| (400, e)).and_then(|b| {
            let path = crate::models::detect::given_path(str_or(&b, "path", ""));
            let target = match (b.get("target_section").and_then(Json::as_str), b.get("target_model").and_then(Json::as_str)) {
                (Some(s), Some(m)) => Some((s.to_string(), m.to_string())),
                _ => None,
            };
            let ((added, detected), _) = studio.update_config(|next| {
                registry::add(next, &path, b.get("name").and_then(Json::as_str), target.as_ref().map(|(s, m)| (s.as_str(), m.as_str()))).map_err(|e| (400, e))
            })?;
            studio.log.push(format!("added {} ({}) as {} model {}", path.display(), detected.summary, added.section, added.name));
            Ok(Json::obj([
                ("section", Json::str(added.section)),
                ("name", Json::str(&added.name)),
                ("enabled", Json::Bool(added.enabled)),
                ("missing", Json::Arr(added.missing.iter().map(Json::str).collect())),
                ("detected", detected.to_json()),
            ]))
        }),
        ("POST", "/api/models/import") => body(req).map_err(|e| (400, e)).and_then(|doc| {
            let replace = req.query("mode").as_deref() == Some("replace");
            let (report, _) = studio.update_config(|next| registry::import(next, &doc, replace, &studio.root).map_err(|e| (400, e)))?;
            studio.log.push(format!("imported models ({})", if replace { "replaced" } else { "merged" }));
            Ok(report)
        }),
        ("POST", "/api/models/remove") => body(req).map_err(|e| (400, e)).and_then(|b| {
            studio.update_config(|next| remove_model(next, str_or(&b, "section", ""), str_or(&b, "name", "")).map_err(|e| (400, e)))?;
            Ok(studio.config_for_page())
        }),
        ("POST", r) if r.strip_prefix("/api/jobs/").and_then(|x| x.strip_suffix("/cancel")).is_some_and(|id| !id.is_empty()) => {
            let id = r.strip_prefix("/api/jobs/").and_then(|x| x.strip_suffix("/cancel")).unwrap_or_default();
            Ok(Json::obj([("cancelled", Json::Bool(studio.media.cancel(id)))]))
        }
        ("DELETE", r) if r.strip_prefix("/api/jobs/").is_some_and(|id| !id.is_empty() && !id.contains('/')) => {
            let id = r.strip_prefix("/api/jobs/").unwrap_or_default();
            Ok(Json::obj([("removed", Json::Bool(studio.media.remove(id)))]))
        }
        ("POST", "/api/music/quantize") => body(req).map_err(|e| (400, e)).and_then(|b| {
            // Make a music model's smaller language model; when it is written,
            // the model uses it.
            let name = str_or(&b, "model", "").to_string();
            let quant = str_or(&b, "quant", "q4_k").to_string();
            let (request, out) = crate::media::music::quantize_request(&cfg, &studio.root, &name, &quant).map_err(|e| (400, e))?;
            let job = studio.media.submit(crate::media::Kind::Music, request, name.clone(), format!("smaller copy ({quant})"), 1, 0.0, 200, None);
            let s = Arc::clone(studio);
            let id = job.id.clone();
            let reply = Json::obj([("job", Json::str(&job.id)), ("output", Json::str(out.to_string_lossy()))]);
            std::thread::spawn(move || {
                let Some(done) = s.media.wait(&id, std::time::Duration::from_secs(4 * 3600)) else { return };
                if done.status != "completed" {
                    return;
                }
                let set_it = s.update_config(|next| {
                    crate::models::registry::obj_mut(next, &["media", "music", "models", &name])
                        .map(|m| crate::util::set(m, "language_model", crate::models::detect::path_json(&out)))
                        .ok_or((404, "it is no longer in the settings".to_string()))
                });
                match set_it {
                    Ok(_) => s.log.push(format!("music model {name} now uses {}", out.display())),
                    Err((_, e)) => s.log.push(format!("music model {name}: could not use {}: {e}", out.display())),
                }
            });
            Ok(reply)
        }),
        // The viewer's Open in OAIY's window, which opens no other windows: the output in this computer's own viewer.
        // An output's file alone, and for a client on this computer alone (it shows on this screen).
        ("POST", "/api/open-file") => {
            if remote {
                Err((403, "an output opens on this computer for its own window alone".into()))
            } else {
                body(req).map_err(|e| (400, e)).and_then(|b| {
                    let rel = b.get("url").and_then(Json::as_str).and_then(output_path).ok_or((400, "not an output's file".to_string()))?;
                    let path = crate::media::resolve_file(&studio.output_root(), &rel).ok_or((404, "no such output file".to_string()))?;
                    crate::open_path(&path.to_string_lossy());
                    Ok(Json::obj([("opened", Json::str(path.to_string_lossy()))]))
                })
            }
        }
        ("POST", "/api/open-outputs") => {
            if remote {
                Err((403, "the outputs folder opens on this computer for its own window alone".into()))
            } else {
                let dir = studio.output_root();
                let _ = std::fs::create_dir_all(&dir);
                crate::open_path(&dir.to_string_lossy());
                Ok(Json::obj([("opened", Json::str(dir.to_string_lossy()))]))
            }
        }
        _ => Err((404, format!("no route {method} {route}"))),
    };
    match result {
        Ok(v) => json_reply(w, 200, &v),
        Err((status, message)) => err(w, status, &message),
    }
}

/// What a Stop of the eGPU's server asked for while the card is lent to a media job is answered.
const EGPU_STOPS_AFTER_THE_JOB: &str = "The card is making a picture, a video or a sound: its server stops as soon as that job ends.";

/// Why a Playground chat that names `model` is not answered here: a language model this computer does not have, or
/// has switched off. The gateway answers such a request with its default model (for an app that names a model of its
/// own); the Playground names this computer's models and the paired computers', and a paired computer's model named
/// here was answered by this computer's own without a word.
fn not_a_model_here(cfg: &Json, body: &[u8]) -> Option<String> {
    let asked = Json::parse(body).ok()?.get("model")?.as_str()?.trim().to_string();
    if asked.is_empty() || crate::media::resolve_model(cfg, Some(&asked)).as_deref() == Some(asked.as_str()) {
        return None;
    }
    let listed = cfg.get("llm").and_then(|l| l.get("models")).and_then(Json::as_array).is_some_and(|m| m.iter().any(|m| str_or(m, "name", "") == asked));
    Some(if listed {
        format!("{asked} is switched off under Models: switch it on to chat with it here")
    } else {
        format!("{asked} is not a language model of this computer: pick one of its own, or a paired computer's from that computer's group in the menu")
    })
}

/// The part of an output's address after `/files/` (as the page has it: alone, or after this server's address), its
/// query or fragment left off.
fn output_path(url: &str) -> Option<String> {
    let path = url.split(['?', '#']).next()?;
    let path = path.strip_prefix("/files/").or_else(|| {
        let rest = path.strip_prefix("http://").or_else(|| path.strip_prefix("https://"))?;
        rest.split_once('/').and_then(|(_, p)| p.strip_prefix("files/"))
    })?;
    (!path.is_empty()).then(|| path.to_string())
}

fn remove_model(cfg: &mut Json, section: &str, name: &str) -> Result<(), String> {
    let clear_default = |sec: &mut Json| {
        if str_or(sec, "default_model", "") == name {
            crate::util::set(sec, "default_model", Json::str(""));
        }
        if str_or(sec, "default_edit_model", "") == name {
            crate::util::set(sec, "default_edit_model", Json::str(""));
        }
    };
    let Json::Obj(top) = cfg else { return Err("bad configuration".into()) };
    match section {
        "llm" => {
            let llm = &mut top.iter_mut().find(|(k, _)| k == "llm").ok_or("no llm")?.1;
            if let Json::Obj(fields) = llm {
                if let Some((_, Json::Arr(models))) = fields.iter_mut().find(|(k, _)| k == "models") {
                    let before = models.len();
                    models.retain(|m| str_or(m, "name", "") != name);
                    if models.len() == before {
                        return Err(format!("no llm model {name}"));
                    }
                }
            }
            clear_default(llm);
            // (and the eGPU's stand-in, where it was this model: the configuration is refused while it names one
            // that is not listed, so the model could not be removed at all)
            if let Json::Obj(fields) = llm {
                if let Some((_, egpu)) = fields.iter_mut().find(|(k, _)| k == "egpu") {
                    if str_or(egpu, "fallback_model", "") == name {
                        crate::util::set(egpu, "fallback_model", Json::str(""));
                    }
                }
            }
        }
        "image" | "video" | "speech" | "music" | "sound" | "model3d" => {
            let media = &mut top.iter_mut().find(|(k, _)| k == "media").ok_or("no media")?.1;
            let Json::Obj(media) = media else { return Err("bad media".into()) };
            let sec = &mut media.iter_mut().find(|(k, _)| k == section).ok_or("no section")?.1;
            if let Json::Obj(fields) = sec {
                if let Some((_, Json::Obj(models))) = fields.iter_mut().find(|(k, _)| k == "models") {
                    let before = models.len();
                    models.retain(|(k, _)| k != name);
                    if models.len() == before {
                        return Err(format!("no {section} model {name}"));
                    }
                }
            }
            clear_default(sec);
        }
        _ => return Err("section must be llm, image, video, speech, music, sound or model3d".into()),
    }
    Ok(())
}

/// The eGPU's server started by hand with `asked`, else the model it held (was loading, or failed to load), else the
/// first set to it. A server that has the model is left as it is, and one answering with another is not cut off:
/// `start` says so.
fn egpu_start(studio: &Arc<Studio>, cfg: &Json, asked: Option<String>) -> Result<(), String> {
    let llm = cfg.get("llm").cloned().unwrap_or(Json::Null);
    let again = studio.egpu.held().filter(|m| crate::llm::egpu::assigned(&llm, m));
    match asked.or(again).or_else(|| crate::llm::egpu::first(&llm, &studio.root)) {
        Some(name) => studio.egpu.start(cfg, &studio.root, &name),
        None => Err("no model is set to run on the eGPU (Models), or it is switched off (Settings)".into()),
    }
}

/// Whether "the language model" is the eGPU's to hold: it is switched on and the default model is set to it
/// ([`crate::llm::holds_a_model`] says this computer's engine then holds none).
fn all_on_the_egpu(cfg: &Json) -> bool {
    cfg.get("llm").is_some_and(|llm| !crate::llm::holds_a_model(llm) && !crate::llm::egpu::models(llm).is_empty())
}

/// The page's "Language model" card's Start. This computer's engine's, unless the default model is set to run on the
/// eGPU: then the card's server's, with the default. Not that model here as well: the card showed "Stopped" over a model loaded on the eGPU, and its Start
/// loaded the 27B a second time, on a 24 GB Mac's own GPU, beside the card's copy. (This computer's engine left
/// failed, from standing in for a card that did not answer, is cleared by it: nothing else but Stop did.)
///
/// Not beside a media job on its GPU either: it starts once the job is done ([`Studio::start_model_by_hand`]).
pub(crate) fn llm_start(studio: &Arc<Studio>, cfg: &Json) -> Result<(), String> {
    if !all_on_the_egpu(cfg) {
        if !studio.start_model_by_hand(cfg)? {
            studio.log.push("the language model starts once the media jobs on its GPU are done");
        }
        return Ok(());
    }
    let llm = cfg.get("llm").cloned().unwrap_or(Json::Null);
    if !crate::util::bool_or(&llm, "enabled", true) {
        return Err("the LLM is disabled in the configuration".into());
    }
    if studio.llm.state() == crate::llm::State::Failed {
        studio.llm.stop();
    }
    let default = Some(crate::llm::default_model(&llm)).filter(|m| crate::llm::egpu::assigned(&llm, m));
    egpu_start(studio, cfg, default)
}

/// What a pin or an unpin of a language model other than the one chosen in Engines (`chosen`, empty where none is) is
/// answered: only that one is pinned (`llm.pinned`). An unpin was told to choose the model first and then pin it, the
/// opposite of what it asked.
fn not_the_chosen_model(model: &str, chosen: &str, pin: bool) -> String {
    if pin {
        format!("{model} is not the language model chosen in Engines: choose it first, then pin it")
    } else if chosen.is_empty() {
        format!("{model} is not pinned: only the language model chosen in Engines can be, and none is chosen")
    } else {
        format!("{model} is not pinned: only the language model chosen in Engines can be, which is {chosen}")
    }
}

/// The card's Stop: this computer's engine stopped, and where the default model is set to run on the eGPU, the card's
/// server too, which is where the model then is: a Stop that left it loaded there stopped nothing. Not while
/// the card is lent to a picture or a video in the making, whose worker is on the socket that server holds: the
/// model is not on the card then, and comes back when the job has it no more.
///
/// This computer's stays stopped where a media job or a plugin had paused it: nothing brings it back but a request.
pub(crate) fn llm_stop(studio: &Arc<Studio>, cfg: &Json) {
    studio.llm.stop_by_hand();
    let lent = cfg.get("llm").is_some_and(|llm| studio.egpu.status(llm).get("lent") == Some(&Json::Bool(true)));
    if all_on_the_egpu(cfg) && !lent {
        studio.egpu.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The viewer's Open names an output by its address, which the page has alone or after the server's.
    #[test]
    fn an_output_is_named_by_its_address() {
        assert_eq!(output_path("/files/images/a%20b.png").as_deref(), Some("images/a%20b.png"));
        assert_eq!(output_path("http://127.0.0.1:7860/files/images/a.png?v=2#x").as_deref(), Some("images/a.png"));
        assert_eq!(output_path("/v1/files/images/a.png"), None);
        assert_eq!(output_path("/files/"), None);
        assert_eq!(output_path("file:///etc/passwd"), None);
    }

    #[test]
    fn the_page_has_oaiy_s_type() {
        for (path, bytes) in FONTS {
            assert!(PAGE.contains(path), "{path} is not used by the page");
            assert_eq!(&bytes[..4], b"wOF2", "{path}");
        }
    }

    /// The page's sections and its menu are one list, in one order: every
    /// section is in the menu under a name (the menu shows names at every
    /// width, never pictures alone), and every entry opens a section that is there.
    #[test]
    fn every_section_of_the_page_is_in_its_menu_by_name() {
        let start = PAGE.find(r#"<nav class="sections""#).expect("the page has its menu");
        let menu = &PAGE[start..start + PAGE[start..].find("</nav>").expect("the menu ends")];
        let quoted = |text: &str| text[..text.find('"').expect("a closing quote")].to_string();
        let in_menu: Vec<String> = menu.match_indices(r#"data-view=""#).map(|(at, mark)| quoted(&menu[at + mark.len()..])).collect();
        let pages: Vec<String> = PAGE
            .match_indices(r#"<section class="view"#)
            .map(|(at, _)| {
                let rest = &PAGE[at..];
                let id = r#"id="v-"#;
                quoted(&rest[rest.find(id).expect("a section has its id") + id.len()..])
            })
            .collect();
        assert!(pages.len() >= 9, "{pages:?}");
        assert_eq!(in_menu, pages, "the menu's entries and the page's sections");
        assert_eq!(menu.matches(r#"<span class="label">"#).count(), in_menu.len() + 1, "each entry has its name, and More has");
        // The four a narrow window keeps in the bar, and the rest under More: none is in neither.
        assert_eq!(menu.matches(" data-more>").count(), in_menu.len() - 4, "the entries More holds");
    }

    /// The Endpoints page's routes name every service a route can serve: one it lacked showed as Chat, its first
    /// choice, in that route's row (the speech, music, sound, 3D and picture tool routes did).
    #[test]
    fn the_route_table_offers_every_service() {
        let start = PAGE.find("const targets = [").expect("the page lists the services");
        let list = &PAGE[start..start + PAGE[start..].find("]];").expect("the list ends")];
        for target in crate::config::TARGETS {
            assert!(list.contains(&format!(r#"["{target}", ""#)), "{target} is not offered on the Endpoints page");
        }
    }

    /// The control port's head checks: listening on every interface, a request over loopback that names another site
    /// (DNS rebinding: its page is its own origin) needs the key as one from another machine does; this computer's own
    /// clients, over loopback and naming it, do not.
    #[test]
    fn a_rebinding_page_over_loopback_needs_the_key_where_the_controls_listen_beyond_it() {
        let root = std::env::temp_dir().join(format!("oaiy-studio-admin-gate-{}", std::process::id()));
        let mut cfg = config::default_json();
        let mut ui = cfg.get("ui").unwrap().clone();
        crate::util::set(&mut ui, "host", Json::str("0.0.0.0"));
        crate::util::set(&mut cfg, "ui", ui);
        let mut g = cfg.get("gateway").unwrap().clone();
        crate::util::set(&mut g, "api_key", Json::str("sk-ui"));
        crate::util::set(&mut cfg, "gateway", g);
        let studio = Studio::for_test(&root, cfg);
        let req = |path: &str, h: &[(&str, &str)]| Request::new("POST", path, h.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), Vec::new());
        let status = |r: &Request, loopback: bool| gate(&studio, r, 7860, loopback).map(|r| r.status);
        let rebinding = req("/api/config", &[("Host", "evil.example:7860"), ("Origin", "http://evil.example:7860")]);
        assert_eq!(status(&rebinding, true), Some(401));
        assert_eq!(status(&req("/api/config", &[("Host", "127.0.0.1:7860")]), true), None, "this computer's own");
        assert_eq!(status(&req("/api/config", &[("Host", "192.168.1.20:7860")]), false), Some(401), "another machine");
        assert_eq!(status(&req("/api/config", &[("Host", "192.168.1.20:7860"), ("Authorization", "Bearer sk-ui")]), false), None);
        assert_eq!(status(&req("/", &[("Host", "evil.example:7860")]), true), None, "the page itself");
        assert_eq!(status(&req("/api/config", &[("Host", "127.0.0.1:7860"), ("Origin", "https://evil.example")]), true), Some(403));
        // on loopback alone: other names are refused outright
        let local = Studio::for_test(&root, config::default_json());
        assert_eq!(gate(&local, &req("/api/config", &[("Host", "evil.example:7860")]), 7860, true).map(|r| r.status), Some(403));
        assert_eq!(gate(&local, &req("/api/config", &[("Host", "localhost:7860")]), 7860, true).map(|r| r.status), None);
    }

    /// Reached remotely (or by a non-loopback name) when no gateway API key is configured — for instance after
    /// reverting `ui.host` to loopback and clearing the key before a restart — the control port fails closed with 403.
    #[test]
    fn non_local_request_without_gateway_key_is_refused_403() {
        let root = std::env::temp_dir().join(format!("oaiy-studio-admin-nokey-{}", std::process::id()));
        let req = |path: &str, h: &[(&str, &str)]| Request::new("POST", path, h.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), Vec::new());
        // Case 1: `ui.host` reverted to loopback and `gateway.api_key` cleared, while a remote peer still connects to
        // the previously-bound wildcard socket with `Host: 127.0.0.1:7860`.
        let reverted = Studio::for_test(&root, config::default_json());
        let refused = gate(&reverted, &req("/api/config", &[("Host", "127.0.0.1:7860")]), 7860, false).expect("must refuse remote peer without key");
        assert_eq!(refused.status, 403);
        assert!(refused.body.contains("this control port is for this computer alone"), "{}", refused.body);
        // Case 2: `ui.host` is `0.0.0.0` with empty `gateway.api_key`: both remote peers and loopback DNS rebinding fail closed.
        let mut cfg = config::default_json();
        let mut ui = cfg.get("ui").unwrap().clone();
        crate::util::set(&mut ui, "host", Json::str("0.0.0.0"));
        crate::util::set(&mut cfg, "ui", ui);
        let open_no_key = Studio::for_test(&root, cfg);
        assert_eq!(gate(&open_no_key, &req("/api/config", &[("Host", "192.168.1.20:7860")]), 7860, false).map(|r| r.status), Some(403));
        assert_eq!(gate(&open_no_key, &req("/api/config", &[("Host", "evil.example:7860"), ("Origin", "http://evil.example:7860")]), 7860, true).map(|r| r.status), Some(403));
        // Local loopback client naming loopback still passes with no key.
        assert_eq!(gate(&reverted, &req("/api/config", &[("Host", "127.0.0.1:7860")]), 7860, true).map(|r| r.status), None);
    }

    #[test]
    fn only_this_listener_s_names_are_answered() {
        assert!(allowed_host("127.0.0.1:7860", 7860, "127.0.0.1"));
        assert!(allowed_host("localhost:7860", 7860, "127.0.0.1"));
        assert!(allowed_host("[::1]:7860", 7860, "127.0.0.1"));
        assert!(allowed_host("studio.lan:7860", 7860, "studio.lan"));
        assert!(!allowed_host("evil.example:7860", 7860, "127.0.0.1"));
        assert!(!allowed_host("127.0.0.1:8080", 7860, "127.0.0.1"));
        assert!(!allowed_host("localhost", 7860, "127.0.0.1"));
        assert!(allowed_host("192.168.1.20:7860", 7860, "0.0.0.0"));
        assert!(!allowed_host("192.168.1.20:9999", 7860, "0.0.0.0"));
    }

    /// On a server the controls open to OAIY's own user, and to another user of the computer (a browser over SSH is one)
    /// with the key its host gives, which is not the gateway's: what the controls name is run as this user.
    #[test]
    fn another_user_of_a_server_needs_the_hosts_key() {
        let root = std::env::temp_dir().join(format!("oaiy-studio-other-user-{}", std::process::id()));
        let cfg = Json::parse(br#"{"gateway":{"api_key":"gateway-key"}}"#).unwrap();
        let server = Studio::for_test(&root, cfg.clone()).hosted_by(crate::HostPages {
            key: "host-key".into(), serves: Arc::new(|_| false), control_key: Some("control-key".into()),
        });
        let status = |studio: &Studio, method: &str, path: &str, key: Option<&str>, at_home: bool| {
            let mut headers = vec![("Host".to_string(), "127.0.0.1:7860".to_string())];
            headers.extend(key.map(|k| ("Authorization".to_string(), format!("Bearer {k}"))));
            gate(studio, &Request::new(method, path, headers, Vec::new()), 7860, at_home).map(|r| r.status)
        };
        for (method, path) in [("POST", "/api/config"), ("POST", "/api/llm/start"), ("GET", "/api/state")] {
            assert_eq!(status(&server, method, path, None, true), None, "{path}: OAIY's own");
            for key in [None, Some("gateway-key"), Some("host-key"), Some("")] {
                assert_eq!(status(&server, method, path, key, false), Some(401), "{path} {key:?}");
            }
            assert_eq!(status(&server, method, path, Some("control-key"), false), None, "{path}");
        }
        assert_eq!(status(&server, "GET", "/", None, false), None, "the page itself, which then asks for the key");
        assert_eq!(gate(&server, &Request::new("GET", "/api/state?key=control-key", vec![("Host".into(), "127.0.0.1:7860".into())], Vec::new()), 7860, false).map(|r| r.status), None);
        // Through SSH at another port: the key, whoever's connection it is, and no site's own name or page.
        let through = |studio: &Studio, host: &str, origin: Option<&str>, key: Option<&str>, at_home: bool| {
            let mut headers = vec![("Host".to_string(), host.to_string())];
            headers.extend(origin.map(|o| ("Origin".to_string(), o.to_string())));
            headers.extend(key.map(|k| ("Authorization".to_string(), format!("Bearer {k}"))));
            gate(studio, &Request::new("POST", "/api/config", headers, Vec::new()), 7860, at_home).map(|r| r.status)
        };
        for host in ["127.0.0.1:17860", "localhost:17860"] {
            let own = format!("http://{host}");
            assert_eq!(through(&server, host, Some(&own), Some("control-key"), false), None, "{host}");
            assert_eq!(through(&server, host, Some(&own), None, false), Some(401), "{host}");
            assert_eq!(through(&server, host, Some(&own), None, true), Some(401), "{host}");
            assert_eq!(through(&server, host, Some("http://127.0.0.1:3000"), Some("control-key"), false), Some(403), "another page");
        }
        assert_eq!(through(&server, "evil.example:17860", None, Some("control-key"), true), Some(403), "another name");
        assert_eq!(through(&Studio::for_test(&root, cfg.clone()), "127.0.0.1:17860", None, Some("gateway-key"), true), Some(403), "not on a desktop");
        let empty = Studio::for_test(&root, cfg).hosted_by(crate::HostPages { key: String::new(), serves: Arc::new(|_| false), control_key: Some(String::new()) });
        assert_eq!(status(&empty, "GET", "/api/state", Some(""), false), Some(403), "no key could be made: nobody else");
    }

    #[test]
    fn executable_plugins_are_managed_only_by_a_local_standalone_studio() {
        let root = std::env::temp_dir().join(format!("oaiy-plugin-gate-{}", std::process::id()));
        let cfg = Json::parse(br#"{"ui":{"host":"0.0.0.0"},"gateway":{"api_key":"test-key"}}"#).unwrap();
        let standalone = Studio::for_test(&root, cfg.clone());
        let hosted = Studio::for_test(&root, cfg).hosted_by(crate::HostPages {
            key: String::new(), serves: Arc::new(|_| false), control_key: None,
        });
        let status = |studio: &Studio, method: &str, path: &str, local: bool| {
            let host = if local { "localhost:7860" } else { "192.168.1.20:7860" };
            let headers = vec![("Host".into(), host.into()), ("Authorization".into(), "Bearer test-key".into())];
            gate(studio, &Request::new(method, path, headers, Vec::new()), 7860, local).map(|r| r.status)
        };
        for (method, path) in [
            ("POST", "/api/plugins/install"), ("POST", "/api/plugins/rescan"),
            ("POST", "/api/plugins/demo/restart"), ("DELETE", "/api/plugins/demo"),
        ] {
            assert_eq!(status(&standalone, method, path, true), None, "{path}");
            assert_eq!(status(&standalone, method, path, false), Some(403), "{path}");
            assert_eq!(status(&hosted, method, path, true), Some(403), "{path}");
        }
        for (method, path) in [
            ("GET", "/api/plugins"), ("POST", "/api/plugins/demo/unload"),
            ("POST", "/api/plugins/gpu/acquire"), ("POST", "/api/plugins/gpu/release"),
        ] {
            assert_eq!(status(&hosted, method, path, true), None, "{path}");
            assert_eq!(status(&standalone, method, path, false), None, "{path}");
        }
    }

    /// A Playground chat naming a model this computer does not have (a paired computer's, by its name) is refused and
    /// says why, rather than answered by this computer's default; one naming none, or one of its own, goes ahead.
    #[test]
    fn a_playground_chat_for_a_model_not_here_says_so() {
        let mut cfg = config::default_json();
        let mut llm = cfg.get("llm").unwrap().clone();
        crate::util::set(&mut llm, "models", Json::parse(br#"[{"name":"small","path":"small.gguf"},{"name":"off","path":"off.gguf","enabled":false}]"#).unwrap());
        crate::util::set(&mut cfg, "llm", llm);
        assert_eq!(not_a_model_here(&cfg, br#"{"model":"small","messages":[]}"#), None);
        assert_eq!(not_a_model_here(&cfg, br#"{"messages":[]}"#), None);
        assert_eq!(not_a_model_here(&cfg, b"not json"), None, "left to the gateway, which says what is wrong with it");
        assert!(not_a_model_here(&cfg, br#"{"model":"qwen3.8-27b"}"#).unwrap().contains("not a language model of this computer"));
        assert!(not_a_model_here(&cfg, br#"{"model":"off"}"#).unwrap().contains("switched off"));
    }

    /// The route to a paired computer's models answers this computer's own window alone: listening on every interface,
    /// a request that reached the control port by another name is refused before anything is sent.
    #[test]
    fn a_paired_computer_s_models_are_for_this_computer_s_window_alone() {
        let root = std::env::temp_dir().join(format!("oaiy-studio-admin-node-{}", std::process::id()));
        let mut cfg = config::default_json();
        let mut ui = cfg.get("ui").unwrap().clone();
        crate::util::set(&mut ui, "host", Json::str("0.0.0.0"));
        crate::util::set(&mut cfg, "ui", ui);
        let studio = Arc::new(Studio::for_test(&root, cfg));
        let answer = |host: &str| {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let client = std::thread::spawn(move || {
                let mut c = TcpStream::connect(addr).unwrap();
                let mut all = String::new();
                let _ = std::io::Read::read_to_string(&mut c, &mut all);
                all
            });
            let (mut w, _) = listener.accept().unwrap();
            let req = Request::new("POST", "/api/play/node/abc123/chat", vec![("Host".into(), host.into())], b"{}".to_vec());
            let _ = handle(&studio, &req, &mut w);
            drop(w);
            client.join().unwrap()
        };
        let other = answer("192.168.1.20:7860");
        assert!(other.starts_with("HTTP/1.1 403") && other.contains("this computer's own window alone"), "{other}");
        // (this computer's own, with no desktop to reach the others through: told so, not refused as another's)
        let own = answer("127.0.0.1:7860");
        assert!(!own.starts_with("HTTP/1.1 403"), "{own}");
    }

    #[test]
    fn a_pin_and_an_unpin_of_another_language_model_are_told_apart() {
        assert!(not_the_chosen_model("big", "small", true).contains("choose it first, then pin it"));
        let unpin = not_the_chosen_model("big", "small", false);
        assert_eq!(unpin, "big is not pinned: only the language model chosen in Engines can be, which is small");
        // (none chosen: the sentence ends, not on "which is ")
        assert_eq!(not_the_chosen_model("big", "", false), "big is not pinned: only the language model chosen in Engines can be, and none is chosen");
    }

    #[test]
    fn removing_a_model_clears_it_as_the_default() {
        let mut cfg = config::default_json();
        let mut llm = cfg.get("llm").unwrap().clone();
        crate::util::set(&mut llm, "models", Json::parse(br#"[{"name":"a","path":"a.gguf"}]"#).unwrap());
        crate::util::set(&mut llm, "default_model", Json::str("a"));
        crate::util::set(&mut cfg, "llm", llm);
        remove_model(&mut cfg, "llm", "a").unwrap();
        assert_eq!(cfg.get("llm").unwrap().get("default_model").and_then(Json::as_str), Some(""));
        assert!(remove_model(&mut cfg, "llm", "a").is_err());
        config::validate(&cfg).unwrap();
        // The model that stands in for the eGPU's goes as that too: the configuration is refused while it names
        // a model that is not listed, so it could not be removed at all.
        let mut llm = cfg.get("llm").unwrap().clone();
        crate::util::set(&mut llm, "models", Json::parse(br#"[{"name":"big","path":"big.gguf","egpu":true},{"name":"small","path":"small.gguf"}]"#).unwrap());
        crate::util::set(&mut llm, "egpu", Json::parse(br#"{"enabled":true,"fallback_model":"small"}"#).unwrap());
        crate::util::set(&mut cfg, "llm", llm);
        config::validate(&cfg).unwrap();
        remove_model(&mut cfg, "llm", "small").unwrap();
        assert_eq!(cfg.get("llm").unwrap().get("egpu").unwrap().get("fallback_model").and_then(Json::as_str), Some(""));
        config::validate(&cfg).unwrap();
        remove_model(&mut cfg, "llm", "big").unwrap();
        // Sound effect and 3D models are removed the same way.
        for section in ["sound", "model3d"] {
            let media = crate::models::registry::obj_mut(&mut cfg, &["media", section]).unwrap();
            crate::util::set(media, "models", Json::parse(br#"{"m":{"path":"m"}}"#).unwrap());
            crate::util::set(media, "default_model", Json::str("m"));
            remove_model(&mut cfg, section, "m").unwrap();
            assert_eq!(cfg.get("media").unwrap().get(section).unwrap().get("default_model").and_then(Json::as_str), Some(""));
        }
        // Removing the image edit default clears default_edit_model so config remains valid.
        let img = crate::models::registry::obj_mut(&mut cfg, &["media", "image"]).unwrap();
        crate::util::set(img, "models", Json::parse(br#"{"t2i":{"architecture":"sdxl","checkpoint":"a.safetensors","tokenizer":"t.json"},"ed":{"architecture":"qwen-image","base":"q","transformer":"q.gguf"}}"#).unwrap());
        crate::util::set(img, "default_model", Json::str("t2i"));
        crate::util::set(img, "default_edit_model", Json::str("ed"));
        config::validate(&cfg).unwrap();
        remove_model(&mut cfg, "image", "ed").unwrap();
        assert_eq!(cfg.get("media").unwrap().get("image").unwrap().get("default_edit_model").and_then(Json::as_str), Some(""));
        assert_eq!(cfg.get("media").unwrap().get("image").unwrap().get("default_model").and_then(Json::as_str), Some("t2i"));
        config::validate(&cfg).unwrap();
    }

    #[test]
    fn ui_hardens_media_urls_key_forwarding_and_blank_links() {
        for (i, line) in PAGE.lines().enumerate() {
            if line.contains("target=\"_blank\"") {
                assert!(
                    line.contains("rel=\"noopener noreferrer\""),
                    "ui.html:{} target=_blank link missing rel=\"noopener noreferrer\": {line}",
                    i + 1
                );
            }
        }
        assert!(PAGE.contains("trustedMediaOrigin"), "ui.html must restrict key/media origins");
        assert!(PAGE.contains("[\\x00-\\x1f\\x7f]"), "ui.html must reject ASCII control chars in media/file URLs");
        assert!(PAGE.contains("\"/api/play/node/\" + encodeURIComponent(node) + \"/\""), "ui.html must scope peer image URLs to the peer node route");
        assert!(!PAGE.contains("`/api/jobs/${j.id}`"), "ui.html must encode and validate job IDs on delete");
        assert!(PAGE.contains("`/api/jobs/${encodeURIComponent(safeJobId(j.id))}`"), "ui.html must use safeJobId for viewer delete");
        assert!(!PAGE.contains("data-job=\"${j.id}\""), "ui.html must escape job IDs in gallery data attributes");
    }

    /// The Plugins page says what became of an install, not that every one runs, and follows the plugins while it is open.
    #[test]
    fn ui_plugins_page_says_what_an_install_came_to_and_follows_the_plugins() {
        assert!(!PAGE.contains("live now"), "an installed plugin may not have started");
        assert!(PAGE.contains("const [msg, problem] = installOutcome(data?.installed, data?.plugins);"), "the install's own answer says which plugins run");
        assert!(PAGE.contains(r##"if ($("#v-plugins").classList.contains("on") && pluginRules !== null"##), "the page's poll draws the plugins too");
    }

    #[test]
    fn ui_wave5_accessibility_and_polish_contracts() {
        assert!(PAGE.contains(".msg.assistant .body code"), "inline code inside assistant bubbles must have distinct contrast");
        assert!(PAGE.contains(".strip .t-gpu { background: var(--go); color: var(--on-accent); }"), "GPU strip segment must use accessible on-accent text");
        assert!(!PAGE.contains(".dl-cnt { opacity:"), "category counts must not drop contrast via opacity");
        assert!(PAGE.contains(r#"id="toasts" aria-live="polite""#), "toasts region must use polite aria-live");
        for id in ["gallery-search", "viewer-prev", "viewer-next", "log-search", "log-level", "log-copy", "log-clear", "log-jump"] {
            assert!(PAGE.contains(&format!(r#"id="{id}""#)), "ui.html missing expected control #{id}");
        }
    }
}
