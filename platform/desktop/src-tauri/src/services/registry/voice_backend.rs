//! Voice has a stable service ID, port, leases and autostart preference.
//! Change only which template supplies its installer, models and process.
//! A custom service with a different program is left alone.
use super::{process_alive, Registry, ServiceRuntime, ServiceStatus, ServiceTemplate};
use serde::{Deserialize, Serialize};

const ID: &str = crate::voice::engines::STT_SERVICE;
const PREFERENCE: &str = "voices/backend.json";
const CPU: &str = include_str!("../../../resources/templates/oaiy-voice-cpu.json");

#[derive(Clone, Copy, Debug, Serialize, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum VoiceBackend {
    Standard,
    Cpu,
}

impl ServiceRuntime {
    pub(super) fn voice_backend(&self) -> Option<VoiceBackend> {
        if self.template.id != ID {
            return None;
        }
        if self.standard_voice.is_some() {
            Some(VoiceBackend::Cpu)
        } else if self.template.run.command == "oaiy-voice" {
            Some(VoiceBackend::Standard)
        } else {
            None
        }
    }

    fn with_backend(&self, choice: VoiceBackend) -> Result<Self, String> {
        let original = self.standard_voice.as_deref().unwrap_or(&self.template);
        let mut next = match choice {
            VoiceBackend::Standard => Self::new(original.clone()),
            VoiceBackend::Cpu => {
                let mut template: ServiceTemplate =
                    serde_json::from_str(CPU).map_err(|e| e.to_string())?;
                template.default_port = original.default_port;
                let mut service = Self::new(template);
                service.standard_voice = Some(Box::new(original.clone()));
                service
            }
        };
        next.port = self.port;
        Ok(next)
    }
}

impl Registry {
    pub fn is_cpu_voice(&self, id: &str) -> bool {
        self.services
            .get(id)
            .and_then(ServiceRuntime::voice_backend)
            == Some(VoiceBackend::Cpu)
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
                Ok(VoiceBackend::Cpu) => match svc.with_backend(VoiceBackend::Cpu) {
                    Ok(cpu) => *svc = cpu,
                    Err(e) => log::warn!("Could not load Lightweight CPU voice: {e}"),
                },
                Ok(VoiceBackend::Standard) => {}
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

    pub(super) fn voice_node(&self) -> Result<String, String> {
        crate::services::node_runtime::new_handle(self.data_dir.clone())
            .resolve()
            .map(|path| path.display().to_string())
            .ok_or_else(|| {
                "Lightweight CPU needs Node. Install it from Overview, then try again.".into()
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
        let Some(source) = std::env::var_os("OAIY_CPU_TEST_MODELS") else {
            return;
        };
        let data = std::env::temp_dir().join(format!("oaiy-cpu-test-{}", uuid::Uuid::new_v4()));
        let models = data.join("models");
        let dest = models.join("oaiy-voice-cpu");
        fs::create_dir_all(&dest).unwrap();
        for file in ["stt-small.wasm", "tts.wasm", "neural-speech.ttsn"] {
            fs::copy(std::path::Path::new(&source).join(file), dest.join(file)).unwrap();
        }
        let mut reg = Registry::init(data.clone(), models, Vec::new()).unwrap();
        reg.set_voice_backend(VoiceBackend::Cpu).unwrap();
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
        })
        .await;
        registry.lock().unwrap().stop_all();
        fs::remove_dir_all(data).unwrap();
        check.unwrap();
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
        assert!(restored.is_cpu_voice(ID));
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
