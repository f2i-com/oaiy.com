//! Fermion publishes different Neutrino-2 files for CUDA and Metal. Select the
//! pair for this host once, before a download is planned or a model is added.
use super::{downloads, library, registry};
use crate::util::{set, str_or};
use oaiy_engine::json::Json;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

pub(crate) const ID: &str = "neutrino-2";
const SERVER: &str = "neutrino-2-server.weights";
const MAC: &str = "neutrino-2-mac.weights";
pub(super) const METAL: bool = cfg!(all(target_os = "macos", target_arch = "aarch64"));
const CUDA: bool = cfg!(all(any(windows, target_os = "linux"), target_arch = "x86_64"));

/// The draft accelerates decoding of this model, but is never a model by itself.
pub(crate) fn is_model(path: &Path) -> bool {
    matches!(path.file_name().and_then(|s| s.to_str()), Some(SERVER | MAC))
}

/// The base model in a folder, or in its `weights` folder: a Neutrino-2 set up outside Engines keeps the runtime in the
/// first and the files in the second, and it is the first a person knows by name.
pub(super) fn in_folder(dir: &Path) -> Option<PathBuf> {
    let names = if METAL { [MAC, SERVER] } else { [SERVER, MAC] };
    [dir.to_path_buf(), dir.join("weights")].iter().flat_map(|dir| names.map(|name| dir.join(name))).find(|file| file.is_file())
}

/// A quick check for the picker and launch. The download and Fermion runtime
/// separately verify full content hashes before using the files.
pub(crate) fn validate(path: &Path) -> Result<(), String> {
    let (name, bytes, magic) = if METAL { (MAC, 4_841_920_896, b"FV51MAC1") } else { (SERVER, 4_795_427_584, b"FERMV510") };
    if !is_model(path) {
        return Err(format!("Choose {name} for Neutrino-2. A draft head cannot run on its own."));
    }
    if path.file_name().is_none_or(|s| s != name) {
        return Err(format!("This version of Neutrino-2 is for a different computer. Download {name} instead."));
    }
    let meta = path.metadata().map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() || meta.len() != bytes {
        return Err(format!("{name} should be {bytes} bytes. Check the download in Engines."));
    }
    let mut header = [0u8; 8];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut header)).map_err(|e| format!("{name}: {e}"))?;
    if &header != magic {
        return Err(format!("{name} does not contain the expected Fermion weights. Download it again in Engines."));
    }
    Ok(())
}

/// The built-in catalog has a single id so saved choices round-trip across
/// platforms. Do not expose the other platform's files to planning or resume.
pub(super) fn select_files(catalog: &mut Json, metal: bool) {
    let Some(Json::Arr(models)) = registry::obj_mut(catalog, &["models"]) else { return };
    let Some(entry) = models.iter_mut().find(|m| str_or(m, "id", "") == ID) else { return };
    let Json::Obj(fields) = entry else { return };
    let Some(index) = fields.iter().position(|(k, _)| k == "metal") else { return };
    let variant = fields.remove(index).1;
    if metal {
        for (k, v) in variant.members() {
            set(entry, k, v.clone());
        }
    }
}

/// Use the driver's actual compute capability, not card names (a GTX 1080 Ti
/// has enough memory but lacks the CUDA instructions this engine requires).
fn supported_card(row: &str) -> bool {
    let Some((cc, mb)) = row.split_once(',') else { return false };
    cc.trim().parse::<f32>().is_ok_and(|v| v >= 7.5) && mb.trim().parse::<u64>().is_ok_and(|v| v >= 7_500)
}

/// Check once, not on every poll of the catalog. Memory available for a run
/// depends on what else is loaded and is checked at run time, not here.
pub(super) fn unsupported() -> Option<&'static str> {
    static RESULT: OnceLock<Option<&str>> = OnceLock::new();
    *RESULT.get_or_init(|| {
        let query = |program, args: &[&str]| {
            let mut cmd = downloads::command(program);
            cmd.args(args).stderr(std::process::Stdio::null());
            crate::system::output_within(cmd, Duration::from_secs(4)).and_then(|b| String::from_utf8(b).ok()).unwrap_or_default()
        };
        if METAL {
            // Fermion 0.3.30 ships Metal 3.2 kernels for macOS 15 and
            // automatically selects its Metal 4 library on macOS 26+.
            let version = query("/usr/bin/sw_vers", &["-productVersion"]);
            let major = version.trim().split('.').next().and_then(|v| v.parse::<u32>().ok());
            return (!major.is_some_and(|v| v >= 15)).then_some("Neutrino-2 needs macOS 15 or newer on Apple silicon.");
        }
        if CUDA {
            let cards = query("nvidia-smi", &["--query-gpu=compute_cap,memory.total", "--format=csv,noheader,nounits"]);
            return (!cards.lines().any(supported_card))
                .then_some("Neutrino-2 needs an NVIDIA Turing or newer GPU with at least 8 GB. Check the NVIDIA driver and restart OAIY.");
        }
        Some("Neutrino-2 needs x64 Windows or Linux with an NVIDIA GPU, or a Mac with Apple silicon and macOS 15 or newer.")
    })
}

/// Include the exact named files from Fermion and Hugging Face caches. The
/// downloader checks each candidate against its pinned SHA before reuse.
pub(super) fn cached_files(name: &std::ffi::OsStr, url: &str, sha: &str) -> Vec<PathBuf> {
    let env_dir = |key| std::env::var(key).ok().map(|v| PathBuf::from(library::expand_home(v.trim()))).filter(|p| p.is_absolute());
    let mut dirs = vec![PathBuf::from(library::expand_home("~/.fermion/models"))];
    dirs.extend(env_dir("FERMION_HOME").map(|p| p.join("models")));
    dirs.extend(env_dir("FERMION_MODEL_DIR"));
    if let Some(dir) = std::env::var_os("LOCALAPPDATA") {
        dirs.push(PathBuf::from(dir).join("OAIY-Models/Neutrino-2/weights"));
    }
    let mut files: Vec<_> = dirs.iter().map(|dir| dir.join(name)).collect();
    // Hub snapshots may store the file directly (Windows), or point at a
    // shared blob that can also have been fetched from a different revision.
    if let Some((repo, path)) = url.strip_prefix("https://huggingface.co/").and_then(|u| u.split_once("/resolve/")) {
        let hub = env_dir("HF_HUB_CACHE")
            .or_else(|| env_dir("HF_HOME").map(|p| p.join("hub")))
            .unwrap_or_else(|| PathBuf::from(library::expand_home("~/.cache/huggingface/hub")));
        let cache = hub.join(format!("models--{}", repo.replace('/', "--")));
        files.push(cache.join("blobs").join(sha));
        files.push(cache.join("snapshots").join(path));
    }
    files.retain(|p| p.is_absolute());
    files
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::detect::detect;

    #[test]
    fn nvidia_support_checks_capability_and_memory_on_the_same_card() {
        assert!(supported_card("7.5, 8192"));
        assert!(supported_card("12.0, 32607"));
        assert!(!"6.1, 11264\n8.6, 4096\nN/A, N/A".lines().any(supported_card));
    }

    #[test]
    fn import_rejects_drafts_wrong_platform_and_incomplete_weights() {
        let dir = std::env::temp_dir().join(crate::util::random_id("oaiy-fermion"));
        std::fs::create_dir(&dir).unwrap();
        let (native, other) = if METAL { (MAC, SERVER) } else { (SERVER, MAC) };
        let draft = dir.join("neutrino-2-draft-server.weights");
        std::fs::write(&draft, b"draft").unwrap();
        assert!(in_folder(&dir).is_none());
        assert!(!is_model(&draft));
        assert!(!is_model(&dir.join("unrelated.weights")));
        assert!(detect(&draft).unwrap_err().contains(native));
        std::fs::write(dir.join(other), b"wrong platform").unwrap();
        assert!(detect(&dir).unwrap_err().contains("different computer"));
        std::fs::write(dir.join(native), b"truncated").unwrap();
        assert_eq!(in_folder(&dir), Some(dir.join(native)));
        assert!(detect(&dir).unwrap_err().contains("bytes"));
        // The folder an install of its own keeps them in, by the name of the folder above it.
        let install = dir.join("install");
        std::fs::create_dir_all(install.join("weights")).unwrap();
        assert!(in_folder(&install).is_none());
        std::fs::write(install.join("weights").join(native), b"truncated").unwrap();
        assert_eq!(in_folder(&install), Some(install.join("weights").join(native)));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
