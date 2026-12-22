//! Bridge between OAIY Desktop's verified schemaVersion 5 plugin host and
//! embedded `oaiy-studio` (mirrors [`crate::egpu`]).
//!
//! Whenever a verified schemaVersion 5 plugin declaring `api` or `inference`
//! starts, restarts, or stops in OAIY Desktop, this watcher builds the current
//! list of [`oaiy_studio::ExternalPlugin`] registrations (manifest routes,
//! inference metadata, validated loopback `httpEndpoint.addr`, per-launch
//! bearer token, and confined `modelCatalog` path) and pushes it to
//! [`crate::engines::provide_plugins`].

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use crate::plugins::manifest::PluginManifest;
use crate::plugins::trust::TrustState;
use crate::plugins::{PluginHost, PluginRegistryHandle, PluginState};

const SYNC_INTERVAL: Duration = Duration::from_secs(2);

/// Follow running schemaVersion 5 plugins and keep embedded `oaiy-studio` in sync.
pub fn start(host: Arc<PluginHost>, plugins: PluginRegistryHandle) {
    tokio::spawn(async move {
        let mut last_snapshot: Vec<oaiy_studio::ExternalPlugin> = Vec::new();
        let mut modules_rx = crate::modules::subscribe();
        loop {
            let next = collect(&host, &plugins);
            if next != last_snapshot {
                log::info!(
                    "plugin_engines: syncing {} schemaVersion 5 plugin(s) to engines",
                    next.len()
                );
                crate::engines::provide_plugins(next.clone());
                last_snapshot = next;
            }
            tokio::select! {
                changed = modules_rx.changed() => {
                    if changed.is_err() {
                        return;
                    }
                    let _ = modules_rx.borrow_and_update();
                }
                _ = tokio::time::sleep(SYNC_INTERVAL) => {}
            }
        }
    });
}

fn collect(host: &PluginHost, plugins: &PluginRegistryHandle) -> Vec<oaiy_studio::ExternalPlugin> {
    let running = host.running_http_plugins();
    if running.is_empty() {
        return Vec::new();
    }
    let Ok(reg) = plugins.lock() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (id, addr, http_token, init_models) in running {
        let Some(rec) = reg.get(&id) else { continue };
        if rec.user_disabled || !matches!(rec.state, PluginState::Running | PluginState::Unhealthy) {
            continue;
        }
        // Only hand plugins that passed trust verification (or dev-mode explicit trust) to Studio.
        let trusted = rec.trust.as_ref().is_some_and(|t| {
            matches!(
                t.state,
                TrustState::Verified | TrustState::TrustedLocal | TrustState::UnsignedDev
            )
        });
        if !trusted {
            continue;
        }
        let Some(manifest) = rec.manifest.as_ref() else { continue };
        match to_external(manifest, &rec.dir, &addr, &http_token, &init_models) {
            Ok(ext) => out.push(ext),
            Err(why) => log::warn!("plugin {id} could not register with the engines: {why}"),
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    out
}

/// Convert a verified Desktop [`PluginManifest`] + live loopback endpoint into
/// [`oaiy_studio::ExternalPlugin`], confining any `modelCatalog` path to `dir`.
pub fn to_external(
    manifest: &PluginManifest,
    dir: &Path,
    addr: &str,
    http_token: &str,
    init_models: &[Value],
) -> Result<oaiy_studio::ExternalPlugin, String> {
    let addr = oaiy_studio::plugins::validate_loopback_addr(addr)?;
    // Reuse Studio's route and endpoint parsing, using the verified manifest the
    // process started with. The on-disk manifest may have changed since launch.
    let bytes = serde_json::to_vec(manifest).map_err(|e| e.to_string())?;
    let parsed = oaiy_studio::plugins::parse_manifest_bytes(&bytes, dir)?;
    let mut inference = parsed.inference;
    let mut initial_models = Vec::new();
    if let Some(inf) = &mut inference {
        if let Some(path) = inf.model_catalog.take().filter(|path| path.is_file()) {
            let root = std::fs::canonicalize(dir).map_err(|e| e.to_string())?;
            let catalog = std::fs::canonicalize(path).map_err(|e| e.to_string())?;
            if !catalog.starts_with(&root) {
                return Err(format!("modelCatalog {} escapes plugin directory {}", catalog.display(), root.display()));
            }
            inf.model_catalog = Some(catalog);
        }
        // A plugin may announce several model kinds, but only ones it declared.
        let raw = serde_json::to_vec(init_models).map_err(|e| e.to_string())?;
        if let Some(kind) = inf.kinds.first() {
            initial_models = oaiy_studio::plugins::parse_models_json_bytes(&manifest.id, kind, &raw);
            initial_models.retain(|model| inf.kinds.contains(&model.kind));
        }
    }

    Ok(oaiy_studio::ExternalPlugin {
        id: manifest.id.clone(),
        name: manifest.name.clone(),
        version: manifest.version.clone(),
        dir: dir.to_path_buf(),
        addr,
        http_token: http_token.to_string(),
        capabilities: manifest.resolved_capabilities().into_iter().collect(),
        routes: parsed.routes,
        inference,
        initial_models,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Exercise the executable shipped with the example, from Desktop's launch
    /// permit through Studio's real gateway, without a built-in model or a GPU.
    #[test]
    #[ignore = "requires Python 3 on PATH"]
    fn template_llm_process_serves_inference_through_the_desktop_bridge() {
        use crate::plugins::{trust::Publishers, PluginRegistry, TriggerStore, TrustPolicy, TrustService};
        use std::sync::Mutex;

        let root = std::env::temp_dir().join(format!("oaiy-desktop-template-{}", std::process::id()));
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/plugins/template-llm");
        let plugins = root.join("plugins");
        let dir = plugins.join("template-llm");
        std::fs::create_dir_all(&dir).unwrap();
        for file in ["manifest.json", "plugin.py", "catalog.json", "run.cmd", "run.sh"] {
            std::fs::copy(source.join(file), dir.join(file)).unwrap();
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(dir.join("run.sh"), std::fs::Permissions::from_mode(0o700)).unwrap();
            let path = dir.join("manifest.json");
            let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            manifest["entry"]["command"] = json!("run.sh");
            std::fs::write(path, manifest.to_string()).unwrap();
        }
        let trust = TrustService::new(TrustPolicy::developer(), Publishers::default(), root.join("trusted.json"));
        let registry = Arc::new(Mutex::new(PluginRegistry::with_trust(plugins, trust)));
        let host = PluginHost::assemble(
            registry.clone(), crate::bridge::ledger::new_handle(),
            Arc::new(Mutex::new(TriggerStore::load(root.join("triggers.json")))),
            crate::bridge::deadletters::new_handle(), "test".into(), true,
        );
        let args = oaiy_studio::Args {
            config: crate::engines::config_path(&root),
            open: Some("none".into()), ui_port: Some(0), port: Some(0), start_llm: false,
        };
        std::fs::create_dir_all(args.config.parent().unwrap()).unwrap();
        host.start("template-llm").unwrap();
        let running = oaiy_studio::launch(&args, true).unwrap();
        running.studio.provide_plugins(collect(&host, &registry));
        let client = reqwest::blocking::Client::builder().no_proxy().timeout(Duration::from_secs(10)).build().unwrap();
        let get = |path: &str| client.get(format!("{}{path}", running.gateway_url)).send().unwrap();
        assert_eq!(get("/ext/template-llm/ping").status(), 200);
        assert!(get("/v1/models").text().unwrap().contains("template-echo-llm"));
        let response = client.post(format!("{}/v1/chat/completions", running.gateway_url))
            .json(&json!({"model":"plugin:template-llm/template-echo-llm","messages":[{"role":"user","content":"bridge test"}]}))
            .send().unwrap();
        assert_eq!(response.status(), 200);
        assert!(response.text().unwrap().contains("bridge test"));
        host.stop_all();
        running.studio.provide_plugins(collect(&host, &registry));
        assert_eq!(get("/ext/template-llm/ping").status(), 404);
        running.studio.shutdown();
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn converts_verified_v5_manifest_to_studio_external_plugin() {
        let dir = std::env::temp_dir().join(format!("oaiy-plugin-bridge-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("plugin.exe"), b"stub").unwrap();
        std::fs::write(dir.join("catalog.json"), br#"{"models":[]}"#).unwrap();
        let manifest_json = json!({
            "schemaVersion": 5,
            "id": "echo-llm",
            "name": "Echo LLM Plugin",
            "version": "1.0.0",
            "pluginApiVersion": 1,
            "entry": { "kind": "process", "command": "plugin.exe", "args": [] },
            "capabilities": ["oaiy.api.route", "oaiy.inference.llm"],
            "api": {
                "transport": "loopback_http",
                "routes": [{
                    "prefix": "/ext/echo-llm",
                    "methods": ["GET", "POST"],
                    "streaming": false,
                    "auth": "gateway"
                }]
            },
            "inference": {
                "kinds": ["llm"],
                "modelCatalog": "catalog.json",
                "gpu": { "needsLease": false, "canUnload": true, "devicePolicy": "coexist" }
            }
        });
        std::fs::write(dir.join("manifest.json"), serde_json::to_string(&manifest_json).unwrap()).unwrap();
        let manifest = PluginManifest::load(&dir).unwrap();
        let models = vec![json!({ "id": "echo-mini", "type": "llm", "loaded": true })];
        let ext = to_external(&manifest, &dir, "127.0.0.1:54321", "tok-secret", &models).unwrap();
        assert_eq!(ext.id, "echo-llm");
        assert_eq!(ext.addr, "127.0.0.1:54321");
        assert_eq!(ext.routes.len(), 1);
        assert_eq!(ext.routes[0].prefix, "/ext/echo-llm");
        assert_eq!(ext.initial_models.len(), 1);
        assert_eq!(ext.initial_models[0].id, "echo-mini");
        assert!(ext.inference.as_ref().unwrap().model_catalog.as_ref().unwrap().ends_with("catalog.json"));

        // Non-loopback endpoint is refused (SSRF check).
        assert!(to_external(&manifest, &dir, "169.254.169.254:80", "tok", &[]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn avatar_manifest_routes_frames_and_only_registers_avatar_models() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../plugins/avatar");
        let manifest = PluginManifest::load(&dir).unwrap();
        assert_eq!(manifest.id, "avatar");
        let models = [
            json!({"id":"sample-vidu","type":"avatar","generator":"vidu"}),
            json!({"id":"sample-longcat","generator":"longcat"}),
            json!({"id":"unrelated","type":"llm"}),
        ];
        let ext = to_external(&manifest, &dir, "127.0.0.1:54321", "launch-token", &models).unwrap();
        assert_eq!(ext.initial_models.len(), 2);
        assert!(ext.initial_models.iter().all(|m| m.kind == "avatar" && m.owned_by == "plugin:avatar"));
        let manager = oaiy_studio::plugins::PluginManager::new();
        manager.provide_external(vec![ext]);
        assert_eq!(manager.match_route("GET", "/v1/avatars/ui/tts/tts.wasm").unwrap().route.auth, "open");
        assert_eq!(manager.match_route("GET", "/v1/avatars/packs/demo/bundle").unwrap().route.auth, "gateway");
        assert_eq!(manager.match_route("POST", "/v1/avatars/generations").unwrap().plugin_id, "avatar");
        assert!(manager.catalog_entries().iter().any(|m| m.get("plugin").and_then(|v| v.as_str()) == Some("avatar")));
        manager.provide_external(vec![]);
        assert!(manager.match_route("POST", "/v1/avatars/generations").is_none());
        assert!(manager.catalog_entries().is_empty());
    }

    #[test]
    fn template_llm_and_any_shipped_v5_manifests_load_cleanly_in_desktop() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
        // Validate the template LLM plugin + every shipped schemaVersion 5 plugin under `plugins/` dynamically.
        let mut dirs = vec![repo_root.join("examples/plugins/template-llm")];
        if let Ok(rd) = std::fs::read_dir(repo_root.join("plugins")) {
            for e in rd.flatten() {
                if e.path().join("manifest.json").is_file() {
                    dirs.push(e.path());
                }
            }
        }
        for dir in dirs {
            let manifest = PluginManifest::load(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            assert_eq!(manifest.schema_version, 5);
            assert!(manifest.uses_loopback_http());
            assert!(manifest.warnings.is_empty(), "{} warnings: {:?}", dir.display(), manifest.warnings);
            assert!(manifest.unknown_capabilities().is_empty(), "{} unknown caps: {:?}", dir.display(), manifest.unknown_capabilities());
            let ext = to_external(&manifest, &dir, "127.0.0.1:54321", "tok", &[]).unwrap();
            assert!(!ext.routes.is_empty() || ext.inference.is_some());
        }
    }
}
