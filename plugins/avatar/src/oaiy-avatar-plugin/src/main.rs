//! Standalone OAIY schemaVersion 5 plugin binary for **Live Video Avatars** (`avatar`).
//!
//! Completely self-contained (zero `oaiy-studio` core dependency; std-only + `#![forbid(unsafe_code)]`):
//! - Owns all avatar model discovery (`OAIY_MODELS_DIR` + plugin config),
//! - Owns all Zero-GPU `OAIYAVP1–4` pack storage, baking, loading, and 5-frame mini-GIF lip-sync,
//! - Spawns its co-packaged `oaiy-avatar-worker` binary for Vidu-S3 & LongCat WebGPU inference,
//! - Streams TTS & LLM turns through OAIY's standard gateway (`OAIY_GATEWAY_URL`) and coordinates
//!   VRAM through OAIY's GPU broker (`OAIY_PLUGIN_BROKER_URL`).

#![forbid(unsafe_code)]

mod api;
mod detect;
mod engine;
#[cfg(test)]
mod lifecycle_tests;
mod pack;
mod util;

use detect::PluginEnv;
use engine::AvatarManager;
use oaiy_engine::http::{key_matches, respond, serve};
use oaiy_engine::json::Json;
use std::io::{self, BufRead, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use util::{parse_http_host_port, LogRing};

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn json_str_field(v: &Json, key: &str) -> Option<String> {
    v.get(key)
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn build_manager(init_params: &Json) -> Arc<AvatarManager> {
    let plugin_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(PathBuf::from))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
    let data_dir = env_nonempty("OAIY_PLUGIN_DATA_DIR")
        .or_else(|| json_str_field(init_params, "dataDir"))
        .map(PathBuf::from)
        .unwrap_or_else(|| plugin_dir.join("data"));
    let config_root = env_nonempty("OAIY_CONFIG_ROOT")
        .or_else(|| json_str_field(init_params, "configRoot"))
        .map(PathBuf::from)
        .unwrap_or_else(|| data_dir.clone());
    let config_path = env_nonempty("OAIY_CONFIG_PATH").map(PathBuf::from);
    let models_dir = env_nonempty("OAIY_MODELS_DIR")
        .or_else(|| json_str_field(init_params, "modelsDir"))
        .map(PathBuf::from);
    let engines_dir = env_nonempty("OAIY_ENGINES_DIR")
        .or_else(|| json_str_field(init_params, "enginesDir"))
        .map(PathBuf::from);
    let gateway = env_nonempty("OAIY_GATEWAY_URL")
        .or_else(|| json_str_field(init_params, "gatewayUrl"))
        .and_then(|u| parse_http_host_port(&u))
        .map(|(hp, _)| (hp, env_nonempty("OAIY_GATEWAY_KEY").unwrap_or_default()));
    let gpu_broker = match (
        env_nonempty("OAIY_PLUGIN_BROKER_URL").and_then(|u| parse_http_host_port(&u)),
        env_nonempty("OAIY_PLUGIN_BROKER_TOKEN"),
    ) {
        (Some((hp, prefix)), Some(tok)) => Some((hp, prefix, tok)),
        _ => None,
    };

    let env = PluginEnv {
        plugin_dir,
        data_dir,
        config_root,
        config_path,
        models_dir,
        engines_dir,
        gateway,
        gpu_broker,
    };
    Arc::new(AvatarManager::new(env, Arc::new(LogRing::new(512))))
}

fn advertised_models(mgr: &AvatarManager) -> Vec<Json> {
    let (models, default_id) = detect::discover_models(&mgr.env);
    models
        .iter()
        .map(|m| m.to_api_model(m.id == default_id, false))
        .collect()
}

fn spawn_http_server(
    mgr: Arc<AvatarManager>,
    http_token: String,
    stop: Arc<AtomicBool>,
) -> io::Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?.to_string();
    std::thread::Builder::new()
        .name("avatar-plugin-http".into())
        .spawn(move || {
            for stream in listener.incoming().flatten() {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
                let mgr = Arc::clone(&mgr);
                let token = http_token.clone();
                let _ = std::thread::Builder::new()
                    .name("avatar-plugin-conn".into())
                    .spawn(move || {
                        serve(stream, |req, w| {
                            if !token.is_empty() && !key_matches(req.header("authorization"), &token) {
                                respond(
                                    w,
                                    401,
                                    "application/json",
                                    br#"{"error":{"message":"invalid plugin token","type":"authentication_error"}}"#,
                                    true,
                                )?;
                                return Ok(true);
                            }
                            api::handle_request(&mgr, req, w)
                        });
                    });
            }
        })?;
    Ok(addr)
}

fn write_rpc(stdout: &mut io::StdoutLock<'_>, msg: &Json) {
    let _ = writeln!(stdout, "{}", msg.to_json());
    let _ = stdout.flush();
}

fn rpc_ok(id: Json, result: Json) -> Json {
    Json::obj([
        ("jsonrpc", Json::str("2.0")),
        ("id", id),
        ("result", result),
    ])
}

fn rpc_err(id: Json, code: i64, message: &str) -> Json {
    Json::obj([
        ("jsonrpc", Json::str("2.0")),
        ("id", id),
        (
            "error",
            Json::obj([("code", Json::Int(code)), ("message", Json::str(message))]),
        ),
    ])
}

fn handle_connector(mgr: &Arc<AvatarManager>, params: &Json) -> Result<Json, String> {
    let command = params
        .get("command")
        .and_then(Json::as_str)
        .unwrap_or("")
        .trim();
    match command {
        "avatar.status" => Ok(Json::obj([("ok", Json::Bool(true)), ("data", mgr.status())])),
        "avatar.packs" => Ok(Json::obj([
            ("ok", Json::Bool(true)),
            ("data", mgr.list_packs("http://127.0.0.1:8080")),
        ])),
        "avatar.unload" => {
            mgr.unload_gpu_worker(api::UNLOAD_WAIT)?;
            Ok(Json::obj([
                ("ok", Json::Bool(true)),
                ("data", Json::obj([("unloaded", Json::Bool(true))])),
            ]))
        }
        other => Err(format!("unknown connector command {other:?}")),
    }
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    let stop = Arc::new(AtomicBool::new(false));
    let mut mgr: Option<Arc<AvatarManager>> = None;
    let mut bound_addr: Option<String> = None;

    for line in stdin.lock().lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(msg) = Json::parse(trimmed.as_bytes()) else {
            continue;
        };
        let method = msg.get("method").and_then(Json::as_str).unwrap_or("");
        let id = msg.get("id").cloned();
        let params = msg.get("params").cloned().unwrap_or(Json::Null);

        match method {
            "plugin.init" => {
                let token = env_nonempty("OAIY_PLUGIN_HTTP_TOKEN")
                    .or_else(|| json_str_field(&params, "httpToken"))
                    .unwrap_or_default();
                let m = build_manager(&params);
                m.watch_idle_worker(std::time::Duration::from_secs(5));
                let res = spawn_http_server(Arc::clone(&m), token, Arc::clone(&stop))
                    .map_err(|e| format!("failed to bind plugin HTTP server: {e}"))
                    .map(|addr| {
                        let models = advertised_models(&m);
                        bound_addr = Some(addr.clone());
                        mgr = Some(m);
                        Json::obj([
                            ("protocolVersion", Json::Int(1)),
                            ("httpEndpoint", Json::obj([("addr", Json::str(&addr))])),
                            ("models", Json::Arr(models)),
                        ])
                    });
                if let Some(id) = id {
                    match res {
                        Ok(r) => write_rpc(&mut out, &rpc_ok(id, r)),
                        Err(e) => write_rpc(&mut out, &rpc_err(id, -32000, &e)),
                    }
                }
            }
            "plugin.health" => {
                if let Some(id) = id {
                    let status = mgr.as_ref().map(|m| m.status()).unwrap_or(Json::Null);
                    write_rpc(
                        &mut out,
                        &rpc_ok(
                            id,
                            Json::obj([
                                ("status", Json::str("ok")),
                                (
                                    "httpAddr",
                                    bound_addr.as_deref().map(Json::str).unwrap_or(Json::Null),
                                ),
                                ("avatar", status),
                            ]),
                        ),
                    );
                }
            }
            "connector.request" => {
                if let Some(id) = id {
                    match mgr.as_ref() {
                        Some(m) => match handle_connector(m, &params) {
                            Ok(r) => write_rpc(&mut out, &rpc_ok(id, r)),
                            Err(e) => write_rpc(&mut out, &rpc_err(id, -32602, &e)),
                        },
                        None => write_rpc(&mut out, &rpc_err(id, -32001, "plugin not initialized")),
                    }
                }
            }
            "plugin.shutdown" => {
                break;
            }
            _ => {
                if let Some(id) = id {
                    write_rpc(
                        &mut out,
                        &rpc_err(id, -32601, &format!("method not found: {method}")),
                    );
                }
            }
        }
    }

    stop.store(true, Ordering::SeqCst);
    if let Some(addr) = bound_addr.as_deref() {
        let _ = std::net::TcpStream::connect(addr);
    }
    if let Some(m) = mgr {
        m.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oaiy_engine::http::fetch;
    use std::time::Duration;

    #[test]
    fn standalone_plugin_discovers_models_enforces_token_and_serves_avatars_without_studio() {
        let dir = std::env::temp_dir().join(format!("oaiy-avatar-plugin-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let models_dir = dir.join("models");
        let lc_dir = models_dir.join("LongCat-Video-Avatar-Q4_K_M");
        std::fs::create_dir_all(&lc_dir).unwrap();
        // Fake minimal LongCat Q4_K_M files so standalone discovery detects the model cleanly.
        std::fs::write(lc_dir.join("LongCat-Avatar-15_comfy-Q4_K_M.gguf"), b"GGUF").unwrap();
        std::fs::write(lc_dir.join("whisper_large_v3_encoder_fp16.safetensors"), b"{}").unwrap();
        std::fs::write(lc_dir.join("wan_2.1_vae.safetensors"), b"{}").unwrap();
        std::fs::write(lc_dir.join("umt5-xxl-encoder-Q4_K_M.gguf"), b"GGUF").unwrap();
        std::fs::write(lc_dir.join("tokenizer.json"), b"{}").unwrap();

        let env = PluginEnv {
            plugin_dir: dir.clone(),
            data_dir: dir.join("data"),
            config_root: dir.clone(),
            config_path: None,
            models_dir: Some(models_dir),
            engines_dir: None,
            gateway: None,
            gpu_broker: None,
        };
        let mgr = Arc::new(AvatarManager::new(env, Arc::new(LogRing::new(64))));
        let stop = Arc::new(AtomicBool::new(false));
        let token = "oaiy_plg_avatar_standalone_tok".to_string();
        let addr = spawn_http_server(Arc::clone(&mgr), token.clone(), Arc::clone(&stop)).unwrap();

        // Missing token is rejected with 401.
        let unauth = fetch(&addr, "GET", "/health", &[], b"", Duration::from_secs(5)).unwrap();
        assert_eq!(unauth.status, 401);

        let auth = format!("Bearer {token}");
        let hdrs = [("Authorization", auth.as_str())];

        // Health returns ok.
        let health = fetch(&addr, "GET", "/health", &hdrs, b"", Duration::from_secs(5)).unwrap();
        assert_eq!(health.status, 200);
        let hbody = String::from_utf8(health.body(65536).unwrap()).unwrap();
        assert!(hbody.contains("\"plugin\":\"avatar\""), "{hbody}");

        // /v1/models dynamically detects LongCat model from OAIY_MODELS_DIR with zero core config!
        let models = fetch(&addr, "GET", "/v1/models", &hdrs, b"", Duration::from_secs(5)).unwrap();
        assert_eq!(models.status, 200);
        let mbody = String::from_utf8(models.body(65536).unwrap()).unwrap();
        assert!(
            mbody.contains("\"type\":\"avatar\"")
                && mbody.contains("longcat-video-avatar-q4_k_m")
                && mbody.contains("\"generator\":\"longcat\"")
                && mbody.contains("\"owned_by\":\"plugin:avatar\"")
                && mbody.contains("\"files_present\":true"),
            "{mbody}"
        );

        // Invalid family/model combinations must fail before acquiring a lease, starting
        // a GPU worker, or returning a job id. No video weights are needed to test this.
        let mismatch = br#"{"generator":"vidu","model":"longcat-video-avatar-q4_k_m","portrait":"data:image/png;base64,AQ=="}"#;
        for path in ["/v1/avatars/sessions", "/v1/avatars/packs", "/v1/avatars/packs?async=1", "/v1/avatars/generations"] {
            let res = fetch(&addr, "POST", path, &hdrs, mismatch, Duration::from_secs(5)).unwrap();
            assert_eq!(res.status, 400, "{path}");
            let reason = String::from_utf8(res.body(65536).unwrap()).unwrap();
            assert!(reason.contains("requires generator"), "{path}: {reason}");
        }
        let models = fetch(&addr, "GET", "/v1/avatars/models", &hdrs, b"", Duration::from_secs(5)).unwrap();
        assert_eq!(models.status, 200);

        // /v1/avatars/packs returns empty pack list cleanly.
        let packs = fetch(&addr, "GET", "/v1/avatars/packs", &hdrs, b"", Duration::from_secs(5)).unwrap();
        assert_eq!(packs.status, 200);

        // /internal/unload returns ok.
        let unload = fetch(&addr, "POST", "/internal/unload", &hdrs, b"{}", Duration::from_secs(5)).unwrap();
        assert_eq!(unload.status, 200);

        stop.store(true, Ordering::SeqCst);
        let _ = std::net::TcpStream::connect(&addr);
        mgr.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn offline_text_builds_a_timed_wav_for_each_generator_without_video_weights() {
        let root = std::env::temp_dir().join(util::random_id("oaiy-avatar-text-"));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("config.json"), br#"{
            "models":{"left":{"generator":"vidu"},"right":{"generator":"longcat"}}
        }"#).unwrap();
        let env = PluginEnv {
            plugin_dir: root.clone(),
            data_dir: root.clone(),
            config_root: root.clone(),
            config_path: None,
            models_dir: None,
            engines_dir: None,
            gateway: None,
            gpu_broker: None,
        };
        let clip = |generator: &str, mode: &str, seconds: Json| {
            let request = Json::obj([
                ("portrait", Json::str("data:image/png;base64,AA==")),
                ("generator", Json::str(generator)),
                ("text", Json::str("A quick hello.")),
                ("voice_gender", Json::str("male")),
                ("speed", Json::Num(1.2)),
                ("voice_mode", Json::str(mode)),
                ("seconds", seconds),
            ]);
            engine::avatar_clip_request(&env, &root, &request, false)
        };
        for generator in ["vidu", "longcat"] {
            for seconds in [None, Some(2.0)] {
                let (_, payload, _, _, duration) = clip(generator, "dsp", seconds.map_or(Json::Null, Json::Num)).unwrap();
                let encoded = util::str_or(&payload, "audio", "").strip_prefix("data:audio/wav;base64,").unwrap();
                let wav = util::base64_decode(encoded).unwrap();
                assert_eq!(&wav[..4], b"RIFF");
                assert_eq!(&wav[8..12], b"WAVE");
                assert!(wav[44..].iter().any(|&sample| sample != 0));
                assert_eq!(duration, (wav.len() - 44) as f64 / 48_000.0);
                assert_eq!(payload.get("duration").and_then(Json::as_f64), Some(duration));
                if let Some(seconds) = seconds {
                    assert_eq!(duration, seconds);
                } else {
                    assert!(duration > 0.0 && duration < 5.0);
                }
            }
        }
        assert!(clip("longcat", "neural", Json::Null).unwrap_err().contains("missing"));
        assert!(clip("vidu", "unknown", Json::Null).unwrap_err().contains("voice_mode"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn both_generators_share_the_resolver_and_preserve_legacy_config_and_packs() {
        let root = std::env::temp_dir().join(util::random_id("oaiy-avatar-config-"));
        let old = root.join("vidu-s3-avatar");
        std::fs::create_dir_all(old.join("packs")).unwrap();
        std::fs::create_dir_all(old.join("weights")).unwrap();
        std::fs::write(old.join("config.json"), br#"{
            "default_model":"studio",
            "models":{
                "studio":{"family":"vidu-s3","base":"weights"},
                "compact":{"generator":"longcat","base":"weights"}
            }
        }"#).unwrap();
        let env = PluginEnv {
            plugin_dir: root.clone(),
            data_dir: root.join("avatar"),
            config_root: root.clone(),
            config_path: None,
            models_dir: None,
            engines_dir: None,
            gateway: None,
            gpu_broker: None,
        };
        assert_eq!(env.packs_dir(), old.join("packs"));
        let choose = |raw: &str| detect::resolve_avatar_model(&env, &Json::parse(raw.as_bytes()).unwrap());
        let default = choose(r#"{"generator":"auto"}"#).unwrap();
        assert_eq!(default.name, "studio");
        let longcat = choose(r#"{"generator":"longcat","low_vram":true}"#).unwrap();
        assert_eq!(longcat.name, "compact");
        assert!(util::bool_or(&longcat.load_payload, "low_vram", false));
        assert_eq!(util::str_or(&longcat.load_payload, "family", ""), "longcat-avatar-1.6");
        assert_ne!(default.load_key, longcat.load_key);
        assert!(choose(r#"{"generator":"bad"}"#).is_err());
        assert!(choose(r#"{"generator":"longcat","references":["img"]}"#).is_err());
        assert!(choose(r#"{"generator":"longcat","use_refiner":true}"#).is_err());
        assert_eq!(choose(r#"{"model":"longcat-avatar-1.6"}"#).unwrap().name, "compact");
        for (generator, family, model) in [("vidu","vidu-s3","studio"), ("longcat","longcat-avatar-1.6","compact")] {
            let req = Json::obj([
                ("portrait", Json::str("data:image/png;base64,AA==")),
                ("generator", Json::str(generator)),
                ("audio", Json::str("data:audio/wav;base64,AA==")),
                ("text", Json::str("Explicit audio takes precedence.")),
            ]);
            let (_, payload, name, _, _) = engine::avatar_clip_request(&env, &root, &req, false).unwrap();
            assert_eq!(name, model);
            assert_eq!(util::str_or(&payload, "family", ""), family);
            assert_eq!(util::str_or(&payload, "audio", ""), "data:audio/wav;base64,AA==");
        }
        std::fs::create_dir_all(env.data_dir.join("packs")).unwrap();
        std::fs::write(env.data_dir.join("config.json"), b"{}").unwrap();
        assert_eq!(env.packs_dir(), env.data_dir.join("packs"));
        assert!(choose("{}").is_err());
        std::fs::remove_dir_all(root).unwrap();
    }
}
