//! Voice has a stable service ID, port, leases and autostart preference.
//! Change only which template supplies its installer, models and process.
//! A custom service with a different program is left alone.
use super::{process_alive, Registry, ServiceRuntime, ServiceStatus, ServiceTemplate};
use crate::voice::lightweight::{hears_in, Hears};
use serde::{Deserialize, Serialize};

const ID: &str = crate::voice::engines::STT_SERVICE;
const PREFERENCE: &str = "voices/backend.json";
const LIGHTWEIGHT: &str = include_str!("../../../resources/templates/oaiy-voice-cpu.json");
const WEBGPU_FLAG: &str = "--webgpu";
/// The files TinyASR is made of (`voice-assets.mjs`).
const TINYASR: [&str; 3] = ["tinyasr-relaxed.wasm", "en-ru-uk.tzf.gz", "silero_vad.onnx.gz"];
const UPDATING: &str = "Wait for the speech engine's update to finish.";

/// An update of the lightweight engines is under way, and `id` is their service.
pub(super) fn updating(id: &str) -> Result<(), String> {
    if id == ID && crate::voice::speech_engines::changing() { Err(UPDATING.into()) } else { Ok(()) }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum VoiceBackend {
    Standard,
    Cpu,
    Webgpu,
}

impl VoiceBackend {
    pub(crate) fn is_lightweight(self) -> bool {
        matches!(self, Self::Cpu | Self::Webgpu)
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Standard => "Standard",
            Self::Cpu => "Lightweight CPU",
            Self::Webgpu => "Lightweight WebGPU",
        }
    }

    pub(super) fn install_args(self, script: String) -> Vec<String> {
        let mut args = vec![script, "--install".into()];
        if self == Self::Webgpu {
            args.push(WEBGPU_FLAG.into());
        }
        args
    }
}

#[derive(Clone)]
pub(super) struct VoiceOverride {
    backend: VoiceBackend,
    original: ServiceTemplate,
    pub(super) cpu_marker: Option<String>,
    pub(super) devices: Option<VoiceDevices>,
}

/// What the two models actually use, independent of the selected preference.
/// Only the known device names can pass through from the local service.
#[derive(Clone, Copy, Debug, Serialize, Eq, PartialEq)]
pub(super) struct VoiceDevices {
    stt: &'static str,
    tts: &'static str,
    /// Who hears ("tinyasr", which has no WebGPU build, or "stt"), where the service says.
    #[serde(skip_serializing_if = "Option::is_none")]
    hears: Option<&'static str>,
}

impl VoiceDevices {
    pub(super) fn from_headers(headers: &reqwest::header::HeaderMap) -> Option<Self> {
        let device = |key: &'static str| match headers.get(key)?.as_bytes() {
            b"cpu" => Some("cpu"),
            b"webgpu" => Some("webgpu"),
            _ => None,
        };
        Some(Self {
            stt: device("x-oaiy-voice-stt")?,
            tts: device("x-oaiy-voice-tts")?,
            hears: match headers.get("x-oaiy-voice-hears").map(|v| v.as_bytes()) {
                Some(b"tinyasr") => Some("tinyasr"),
                Some(b"stt") => Some("stt"),
                _ => None,
            },
        })
    }
}

impl ServiceRuntime {
    pub(super) fn original_template(&self) -> &ServiceTemplate {
        self.voice_override
            .as_ref()
            .map_or(&self.template, |v| &v.original)
    }

    pub(super) fn lightweight_backend(&self) -> Option<VoiceBackend> {
        self.voice_override.as_ref().map(|v| v.backend)
    }

    pub(super) fn voice_backend(&self) -> Option<VoiceBackend> {
        if self.template.id != ID {
            return None;
        }
        if let Some(backend) = self.lightweight_backend() {
            Some(backend)
        } else if self.template.run.command == "oaiy-voice" {
            Some(VoiceBackend::Standard)
        } else {
            None
        }
    }

    fn with_backend(&self, choice: VoiceBackend) -> Result<Self, String> {
        let original = self.original_template();
        let mut next = match choice {
            VoiceBackend::Standard => Self::new(original.clone()),
            VoiceBackend::Cpu | VoiceBackend::Webgpu => {
                let mut template: ServiceTemplate =
                    serde_json::from_str(LIGHTWEIGHT).map_err(|e| e.to_string())?;
                template.default_port = original.default_port;
                let mut cpu_marker = None;
                if choice == VoiceBackend::Webgpu {
                    // The models are shared. A CPU-only installation hasn't installed
                    // the WebGPU runtime, so it must still offer Install for WebGPU.
                    cpu_marker = template
                        .installed_marker
                        .replace("${modelsDir}/oaiy-voice-cpu/.installed-webgpu-v1".into());
                    template.run.args.push(WEBGPU_FLAG.into());
                    template.description = "English speech for calls with little graphics memory (Low VRAM): TinyASR or STT.computer hears callers, and one of 13 voices you can adjust speaks. What runs on WebGPU switches to the CPU if that is unavailable.".into();
                }
                let mut service = Self::new(template);
                service.voice_override = Some(Box::new(VoiceOverride {
                    backend: choice,
                    original: original.clone(),
                    cpu_marker,
                    devices: None,
                }));
                service
            }
        };
        next.port = self.port;
        Ok(next)
    }
}

impl Registry {
    /// What a phone screen may show. Never send the service snapshot itself
    /// to a plugin. It can include paths, crash details and process IDs.
    pub(crate) fn call_voice_info(&self) -> Option<serde_json::Value> {
        let svc = self.services.get(ID)?;
        let backend = svc.voice_backend()?;
        Some(serde_json::json!({
            "remote": false,
            "preset": backend.is_lightweight(),
            "voiceChoice": backend.is_lightweight(),
            "voiceEffects": backend.is_lightweight(),
            "backend": backend,
            "installed": self.run_installed(&svc.template, svc.port),
            "status": svc.status,
            "devices": svc.voice_override.as_ref().and_then(|v| v.devices),
        }))
    }

    pub fn is_lightweight_voice(&self, id: &str) -> bool {
        self.services
            .get(id)
            .and_then(ServiceRuntime::lightweight_backend)
            .is_some()
    }

    pub(super) fn restore_voice_backend(&mut self) {
        let Some(svc) = self.services.get_mut(ID) else {
            return;
        };
        if svc.voice_backend() != Some(VoiceBackend::Standard) {
            return;
        }
        if let Ok(bytes) = std::fs::read(self.data_dir.join(PREFERENCE)) {
            match serde_json::from_slice::<VoiceBackend>(&bytes) {
                Ok(VoiceBackend::Standard) => {}
                Ok(choice) => match svc.with_backend(choice) {
                    Ok(next) => *svc = next,
                    Err(e) => log::warn!("Could not load {} voice: {e}", choice.label()),
                },
                Err(e) => log::warn!("Invalid voice backend preference: {e}"),
            }
        }
    }

    pub fn set_voice_backend(&mut self, choice: VoiceBackend) -> Result<(), String> {
        let svc = self.services.get_mut(ID).ok_or("OAIY Voice is missing")?;
        let current = svc
            .voice_backend()
            .ok_or("This voice service uses a custom program.")?;
        if current == choice {
            return Ok(());
        }
        updating(ID)?;
        if self.uninstalling.contains(ID) || svc.status == ServiceStatus::Installing {
            return Err("Wait for the voice install or removal to finish.".into());
        }
        if matches!(svc.status, ServiceStatus::Starting | ServiceStatus::Running)
            || process_alive(svc)
        {
            return Err("Stop OAIY Voice before switching engines.".into());
        }
        let next = svc.with_backend(choice)?;
        let bytes = serde_json::to_vec(&choice).map_err(|e| e.to_string())?;
        crate::secret_file::write(&self.data_dir.join(PREFERENCE), bytes)
            .map_err(|e| format!("Could not save the voice engine: {e}"))?;
        *svc = next;
        Ok(())
    }

    /// Who hears callers in lightweight speech: the one chosen, where its files are here.
    pub fn hears(&self) -> Hears {
        let here = |file: &&str| self.models_dir.join("oaiy-voice-cpu").join(file).is_file();
        if TINYASR.iter().all(here) { hears_in(&self.data_dir.join("voices")) } else { Hears::Stt }
    }

    /// What `start` adds to the lightweight service's own arguments.
    pub(super) fn hears_args(&self) -> &'static [&'static str] {
        // (TinyASR needs no asking for, and the service says in its log where it is not there)
        if hears_in(&self.data_dir.join("voices")) == Hears::Stt { &["--hears", "stt"] } else { &[] }
    }

    /// The lightweight service's program, to be asked of its engines rather than started: Node, its arguments, and the
    /// folder to run in. Not while its files are being installed or taken away.
    pub fn speech_program(&self) -> Result<(String, Vec<String>, std::path::PathBuf), String> {
        let svc = self.services.get(ID).ok_or("OAIY Voice is missing")?;
        if svc.lightweight_backend().is_none() {
            return Err("Choose a lightweight engine for OAIY Voice first.".into());
        }
        if self.uninstalling.contains(ID) || svc.status == ServiceStatus::Installing {
            return Err("Wait for the voice install or removal to finish.".into());
        }
        if !self.run_installed(&svc.template, svc.port) {
            return Err("Install OAIY Voice in Services first.".into());
        }
        let script = self.data_dir.join("scripts/voice-cpu.mjs").display().to_string();
        let models = self.models_dir.join("oaiy-voice-cpu").display().to_string();
        Ok((self.voice_node()?, vec![script, "--models".into(), models], self.data_dir.clone()))
    }

    /// Have the lightweight service start again with engines that changed, where it runs.
    pub fn restart_speech(&mut self) -> Result<(), String> {
        let runs = |s: &ServiceRuntime| s.lightweight_backend().is_some() && matches!(s.status, ServiceStatus::Starting | ServiceStatus::Running);
        if !self.services.get(ID).is_some_and(runs) {
            return Ok(());
        }
        self.stop(ID)?;
        self.start(ID)
    }

    pub(super) fn voice_node(&self) -> Result<String, String> {
        crate::services::node_runtime::new_handle(self.data_dir.clone())
            .resolve()
            .map(|path| path.display().to_string())
            .ok_or_else(|| {
                "Lightweight speech needs Node 22 or later. Install it from Overview, then try again.".into()
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    // Opt-in so CI doesn't download models. The Node smoke test populates this
    // folder with verified release assets, which the installer rechecks here.
    #[tokio::test]
    async fn desktop_installs_starts_and_speaks_through_the_cpu_service() {
        exercise_service(VoiceBackend::Cpu, "OAIY_CPU_TEST_MODELS", "cpu").await;
    }

    // Use only on a WebGPU machine. A silent fallback must fail this test.
    #[tokio::test]
    async fn desktop_installs_starts_and_speaks_through_the_webgpu_service() {
        exercise_service(VoiceBackend::Webgpu, "OAIY_WEBGPU_TEST_MODELS", "webgpu").await;
    }

    async fn exercise_service(backend: VoiceBackend, variable: &str, expected: &str) {
        let Some(source) = std::env::var_os(variable) else {
            return;
        };
        let data = std::env::temp_dir().join(format!("oaiy-voice-test-{}", uuid::Uuid::new_v4()));
        let models = data.join("models");
        let dest = models.join("oaiy-voice-cpu");
        fs::create_dir_all(&dest).unwrap();
        for file in ["stt-small.wasm", "tts.wasm", "neural-speech.ttsn"] {
            fs::copy(std::path::Path::new(&source).join(file), dest.join(file)).unwrap();
        }
        // (TinyASR's too, where they are there: an older folder has them fetched)
        for file in TINYASR.map(|f| std::path::Path::new(&source).join(f)).iter().filter(|f| f.is_file()) {
            fs::copy(file, dest.join(file.file_name().unwrap())).unwrap();
        }
        if backend == VoiceBackend::Webgpu {
            // (it hears on the CPU: stt.computer is asked for, to have both engines on the GPU)
            fs::create_dir_all(data.join("voices")).unwrap();
            fs::write(data.join("voices/lightweight.json"), r#"{"hears":"stt"}"#).unwrap();
            for entry in fs::read_dir(&source).unwrap().flatten() {
                if !entry.file_name().to_string_lossy().starts_with("webgpu-")
                    || !entry.file_type().unwrap().is_dir()
                {
                    continue;
                }
                let runtime = dest.join(entry.file_name());
                fs::create_dir(&runtime).unwrap();
                for file in fs::read_dir(entry.path()).unwrap().flatten() {
                    if file.file_type().unwrap().is_file() {
                        fs::copy(file.path(), runtime.join(file.file_name())).unwrap();
                    }
                }
            }
        }
        let mut reg = Registry::init(data.clone(), models, Vec::new()).unwrap();
        reg.set_voice_backend(backend).unwrap();
        reg.services.get_mut(ID).unwrap().port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        reg.install_streaming(ID).unwrap();
        let start = std::time::Instant::now();
        while !reg.installing_ids().is_empty() && start.elapsed().as_secs() < 30 {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            reg.reap_exited();
        }
        assert!(
            reg.snapshot().services[0].installed,
            "{:?}",
            reg.logs(ID, Some(15))
        );
        assert!(!reg.snapshot().services[0].autostart);
        assert!(dest.join(".installed-v1").exists());
        assert_eq!(
            dest.join(".installed-webgpu-v1").exists(),
            backend == VoiceBackend::Webgpu
        );
        let registry = std::sync::Arc::new(std::sync::Mutex::new(reg));
        let engines = crate::voice::engines::Engines::new(registry.clone()).for_call();
        let line = "And Henry might return to England at any moment.";
        let check = tokio::time::timeout(std::time::Duration::from_secs(30), async {
            engines.warm().await.unwrap();
            assert_eq!(
                engines.prepare(line, Some("receptionist")).await.unwrap()["prepared"],
                true
            );
            let (tx, mut rx) = tokio::sync::mpsc::channel(32);
            engines.speak(line, None, &tx).await.unwrap();
            drop(tx);
            let mut samples = Vec::new();
            while let Some(chunk) = rx.recv().await {
                samples.extend(chunk);
            }
            assert!(samples.len() > 24000);
            let heard = engines.transcribe(&samples).await.unwrap();
            assert!(
                heard.to_lowercase().contains("return to england"),
                "{heard}"
            );
            let target = registry.lock().unwrap().health_targets().pop().unwrap();
            let result = target
                .check(&reqwest::Client::builder().no_proxy().build().unwrap())
                .await;
            let mut reg = registry.lock().unwrap();
            reg.apply_health_results(&[result]);
            let devices = reg.snapshot().services[0].voice_devices;
            assert_eq!(
                devices.map(|v| (v.stt, v.tts)),
                Some((expected, expected)),
                "{:?}",
                reg.logs(ID, Some(20))
            );
        })
        .await;
        registry.lock().unwrap().stop_all();
        let start = std::time::Instant::now();
        while !registry.lock().unwrap().still_exiting().is_empty() && start.elapsed().as_secs() < 10
        {
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        // On Windows, taskkill returns when the parent is gone. A GPU
        // child can still have the Dawn DLL mapped while its driver exits.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            match fs::remove_dir_all(&data) {
                Ok(()) => break,
                Err(e) if cfg!(windows)
                    && e.kind() == std::io::ErrorKind::PermissionDenied
                    && std::time::Instant::now() < deadline =>
                {
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                }
                Err(e) => panic!("could not clean up voice test files: {e}"),
            }
        }
        check.unwrap();
    }

    #[tokio::test]
    async fn webgpu_reports_each_device_and_discards_stale_health_results() {
        let data = std::env::temp_dir().join(format!("oaiy-voice-health-{}", uuid::Uuid::new_v4()));
        let mut registry = Registry::init(data.clone(), data.join("models"), Vec::new()).unwrap();
        registry.set_voice_backend(VoiceBackend::Webgpu).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let svc = registry.services.get_mut(ID).unwrap();
        svc.port = listener.local_addr().unwrap().port();
        svc.set_status(ServiceStatus::Running, None);
        let router = axum::Router::new().route(
            "/v1/models",
            axum::routing::get(|| async {
                (
                    [("x-oaiy-voice-stt", "webgpu"), ("x-oaiy-voice-tts", "cpu"), ("x-oaiy-voice-hears", "stt")],
                    "{}",
                )
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let target = registry.health_targets().pop().unwrap();
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let result = target.check(&client).await;
        server.abort();
        registry.apply_health_results(std::slice::from_ref(&result));
        let snapshot = serde_json::to_value(registry.snapshot()).unwrap();
        assert_eq!(snapshot["services"][0]["voiceBackend"], "webgpu");
        let info = registry.call_voice_info().unwrap();
        assert_eq!(info["devices"], snapshot["services"][0]["voiceDevices"]);
        assert_eq!(info["status"], "running");
        assert_eq!(info["preset"], true);
        assert_eq!(info["remote"], false);
        assert!(info.get("pid").is_none() && info.get("port").is_none());
        assert_eq!(
            snapshot["services"][0]["voiceDevices"],
            serde_json::json!({"stt":"webgpu","tts":"cpu","hears":"stt"})
        );
        assert!(registry.public_snapshot().services[0]
            .voice_devices
            .is_none());
        registry.stop(ID).unwrap();
        registry.apply_health_results(&[result]);
        assert!(registry.snapshot().services[0].voice_devices.is_none());
        fs::remove_dir_all(data).unwrap();
    }

    #[test]
    fn who_hears_is_the_one_chosen_where_it_is_there_and_an_update_keeps_the_files_to_itself() {
        let data = std::env::temp_dir().join(format!("oaiy-voice-hears-{}", uuid::Uuid::new_v4()));
        let folder = data.join("models/oaiy-voice-cpu");
        let mut reg = Registry::init(data.clone(), data.join("models"), Vec::new()).unwrap();
        assert!(reg.speech_program().unwrap_err().contains("Choose a lightweight engine"));
        reg.set_voice_backend(VoiceBackend::Cpu).unwrap();
        assert!(reg.speech_program().unwrap_err().contains("Install OAIY Voice"));
        assert!(reg.restart_speech().is_ok(), "nothing runs, so nothing is started");
        assert_eq!(reg.services[ID].status, ServiceStatus::Stopped);
        // An install from before TinyASR has none of it: stt.computer hears.
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join(".installed-v1"), b"ok").unwrap();
        assert_eq!((reg.hears(), reg.hears_args().len()), (Hears::Stt, 0));
        for file in TINYASR {
            fs::write(folder.join(file), b"x").unwrap();
        }
        assert_eq!((reg.hears(), reg.hears_args().len()), (Hears::TinyAsr, 0));
        fs::create_dir_all(data.join("voices")).unwrap();
        fs::write(data.join("voices/lightweight.json"), r#"{"chosen":"Kit","hears":"stt"}"#).unwrap();
        assert_eq!((reg.hears(), reg.hears_args()), (Hears::Stt, &["--hears", "stt"][..]));
        // While an engine is updated nothing else has its files, and the voice cannot be switched under it.
        {
            let _one = crate::voice::speech_engines::CHANGING.try_lock().unwrap();
            assert_eq!(reg.install_streaming(ID).unwrap_err(), UPDATING);
            assert_eq!(reg.begin_uninstall(ID).unwrap_err(), UPDATING);
            assert_eq!(reg.set_voice_backend(VoiceBackend::Standard).unwrap_err(), UPDATING);
            assert!(updating("another-service").is_ok());
        }
        // ...and not while they are being taken away.
        reg.begin_uninstall(ID).unwrap();
        assert!(reg.speech_program().unwrap_err().contains("install or removal"));
        reg.finish_uninstall(ID, 0);
        fs::remove_dir_all(data).unwrap();
    }

    #[test]
    fn webgpu_uses_the_shared_models_and_an_independent_install_marker() {
        let data = std::env::temp_dir().join(format!("oaiy-voice-webgpu-{}", uuid::Uuid::new_v4()));
        let models = data.join("models");
        let open = || Registry::init(data.clone(), models.clone(), Vec::new()).unwrap();
        let mut reg = open();
        reg.set_voice_backend(VoiceBackend::Webgpu).unwrap();
        assert_eq!(
            fs::read_to_string(data.join(PREFERENCE)).unwrap(),
            r#""webgpu""#
        );
        let mut reg = open();
        assert!(reg.is_lightweight_voice(ID));
        assert_eq!(
            reg.snapshot().services[0].voice_backend,
            Some(VoiceBackend::Webgpu)
        );
        assert_eq!(reg.export_package(ID).unwrap().run.command, "oaiy-voice");
        let cpu = models.join("oaiy-voice-cpu/.installed-v1");
        let gpu = models.join("oaiy-voice-cpu/.installed-webgpu-v1");
        fs::create_dir_all(cpu.parent().unwrap()).unwrap();
        fs::write(&cpu, b"ok").unwrap();
        reg.backfill_install_markers();
        assert!(!gpu.exists());
        assert_eq!(reg.call_voice_info().unwrap()["installed"], false);
        assert!(reg
            .start(ID)
            .unwrap_err()
            .contains("Install Lightweight WebGPU"));
        assert!(reg.services[ID]
            .template
            .run
            .args
            .iter()
            .any(|a| a == "--webgpu"));
        assert_eq!(
            VoiceBackend::Webgpu.install_args("voice-cpu.mjs".into()),
            ["voice-cpu.mjs", "--install", "--webgpu"]
        );
        // Exercise the real marker writer without downloading anything.
        // Neither installation may be marked ready after a failed install.
        fs::remove_file(&cpu).unwrap();
        for (exit, installed) in [("1", false), ("0", true)] {
            let svc = reg.services.get_mut(ID).unwrap();
            svc.installer = Some(super::super::tests::runner_for(
                &["exit", exit],
                &format!("exit {exit}"),
            ));
            svc.set_status(ServiceStatus::Installing, None);
            let start = std::time::Instant::now();
            while !reg.installing_ids().is_empty() {
                assert!(start.elapsed().as_secs() < 10);
                reg.reap_exited();
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
            assert_eq!(cpu.exists(), installed);
            assert_eq!(gpu.exists(), installed);
        }
        assert!(reg.snapshot().services[0].installed);
        reg.set_voice_backend(VoiceBackend::Cpu).unwrap();
        assert!(reg.snapshot().services[0].installed);
        assert_eq!(reg.call_voice_info().unwrap()["installed"], true);
        assert_eq!(reg.call_voice_info().unwrap()["backend"], "cpu");
        assert!(!reg.services[ID]
            .template
            .run
            .args
            .iter()
            .any(|a| a == "--webgpu"));
        assert_eq!(
            VoiceBackend::Cpu.install_args("voice-cpu.mjs".into()),
            ["voice-cpu.mjs", "--install"]
        );
        reg.set_voice_backend(VoiceBackend::Webgpu).unwrap();
        reg.uninstall(ID).unwrap();
        assert!(!cpu.exists() && !gpu.exists());
        reg.set_voice_backend(VoiceBackend::Standard).unwrap();
        assert!(!reg.is_lightweight_voice(ID));
        assert_eq!(reg.call_voice_info().unwrap()["preset"], false);
        fs::remove_dir_all(data).unwrap();
    }

    #[test]
    fn switching_keeps_the_original_template_port_and_model_installation() {
        let data =
            std::env::temp_dir().join(format!("oaiy-voice-backend-{}", uuid::Uuid::new_v4()));
        let models = data.join("models");
        let open = || Registry::init(data.clone(), models.clone(), Vec::new()).unwrap();
        let mut registry = open();
        let gpu = models.join("oaiy-voice/.oaiy-installed");
        fs::create_dir_all(gpu.parent().unwrap()).unwrap();
        fs::write(&gpu, b"ok").unwrap();
        assert!(registry.snapshot().services[0].installed);
        let original = fs::read(data.join("templates/oaiy-voice.json")).unwrap();
        registry.services.get_mut(ID).unwrap().port = 18125;
        registry.set_voice_backend(VoiceBackend::Cpu).unwrap();
        assert_eq!(registry.service_port(ID), Some(18125));
        assert_eq!(
            registry.export_package(ID).unwrap().run.command,
            "oaiy-voice"
        );
        assert_eq!(
            registry.snapshot().services[0].voice_backend,
            Some(VoiceBackend::Cpu)
        );
        registry.backfill_install_markers();
        assert!(!registry.snapshot().services[0].installed);
        assert!(registry
            .start(ID)
            .unwrap_err()
            .contains("Install Lightweight CPU"));
        assert!(registry
            .install_script(ID)
            .unwrap()
            .ends_with("voice-cpu.mjs"));
        assert!(super::super::reserved_script_names().contains("voice-cpu.mjs"));
        assert_eq!(
            fs::read(data.join("templates/oaiy-voice.json")).unwrap(),
            original
        );
        let mut restored = open();
        assert!(restored.is_lightweight_voice(ID));
        for status in [
            ServiceStatus::Running,
            ServiceStatus::Starting,
            ServiceStatus::Installing,
        ] {
            restored.services.get_mut(ID).unwrap().status = status;
            assert!(restored.set_voice_backend(VoiceBackend::Standard).is_err());
        }
        restored.services.get_mut(ID).unwrap().status = ServiceStatus::Stopped;
        let cpu = models.join("oaiy-voice-cpu/.installed-v1");
        fs::create_dir_all(cpu.parent().unwrap()).unwrap();
        fs::write(&cpu, b"ok").unwrap();
        assert!(restored.snapshot().services[0].installed);
        restored.uninstall(ID).unwrap();
        assert!(!cpu.exists());
        assert!(gpu.exists());
        restored.set_voice_backend(VoiceBackend::Standard).unwrap();
        let standard = open();
        assert_eq!(
            standard.snapshot().services[0].voice_backend,
            Some(VoiceBackend::Standard)
        );
        assert!(standard.snapshot().services[0].installed);
        fs::remove_dir_all(data).unwrap();
    }
}
