//! Neutrino-2 runs in a private Fermion process. Its first load may install the
//! runtime. Keep that work in the supervised child, never under Studio's locks.
//! Nothing in the downloaded model folder is an interpreter or Python code.

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const BOOT: &str = include_str!("fermion_serve.py");
const VERSION: &str = "0.3.30";
const PYTHON: &str = if cfg!(windows) { "Scripts/python.exe" } else { "bin/python3" };

fn data_root() -> Result<PathBuf, String> {
    let folder = if cfg!(windows) {
        env::var_os("LOCALAPPDATA").map(PathBuf::from)
    } else {
        env::var_os("HOME").map(|h| PathBuf::from(h).join(if cfg!(target_os = "macos") {
            "Library/Caches"
        } else {
            ".cache"
        }))
    };
    folder.filter(|p| p.is_absolute())
        .map(|p| p.join("OAIY-Models/Neutrino-2"))
        .ok_or_else(|| "Neutrino-2 needs a local user cache folder.".to_string())
}

fn desktop_python() -> Option<PathBuf> {
    let root = env::var_os("OAIY_DATA_DIR").map(PathBuf::from).or_else(|| {
        let data = if cfg!(windows) {
            env::var_os("APPDATA").map(PathBuf::from)
        } else if cfg!(target_os = "macos") {
            env::var_os("HOME").map(|h| PathBuf::from(h).join("Library/Application Support"))
        } else {
            env::var_os("XDG_DATA_HOME").map(PathBuf::from)
                .or_else(|| env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
        };
        data.map(|d| d.join("com.oaiy.app"))
    })?;
    Some(root.join("python").join(if cfg!(windows) { "python.exe" } else { PYTHON }))
}

// Resolve program names ourselves. In particular, don't ask Windows to find
// python.exe in the current directory (which can be a model folder).
fn outside_models(path: &Path, folder: &Path) -> bool {
    path.is_absolute() && !path.starts_with(folder)
        && path.canonicalize().is_ok_and(|p| !p.starts_with(folder))
}

fn host_path(folder: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(home) = env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }) {
        paths.push(PathBuf::from(home).join(".local/bin"));
    }
    if cfg!(target_os = "macos") {
        paths.extend(["/opt/homebrew/bin", "/usr/local/bin"].map(PathBuf::from));
    }
    if let Some((_, raw)) = oaiy_host_env::vars().into_iter().find(|(k, _)| k.eq_ignore_ascii_case("PATH")) {
        paths.extend(env::split_paths(&raw));
    }
    paths.retain(|p| outside_models(p, folder) && p.is_dir() && !p.ends_with("WindowsApps"));
    paths
}

/// Select a prepared environment, or an interpreter for installing in our
/// own venv. An explicit interpreter is always used as-is, even if incomplete.
fn interpreter(home: &Path, folder: &Path, paths: &[PathBuf]) -> Result<(PathBuf, &'static str), String> {
    let trusted = |p: &Path| p.is_file() && outside_models(p, folder)
        && (!cfg!(windows) || p.extension().is_some_and(|s| s.eq_ignore_ascii_case("exe")));
    if let Some(py) = env::var_os("OAIY_FERMION_PYTHON").map(PathBuf::from) {
        return trusted(&py).then_some((py, "serve"))
            .ok_or_else(|| "OAIY_FERMION_PYTHON must name an installed Python outside the model folder, by absolute path.".to_string());
    }
    let managed = home.join(format!("runtime-{VERSION}"));
    let py = managed.join(PYTHON);
    if managed.join(".ready").is_file() && trusted(&py) {
        return Ok((py, "serve"));
    }
    // An existing user-managed Neutrino-2 installation is read-only to us.
    let local = home.join("runtime").join(PYTHON);
    if trusted(&local) {
        return Ok((local, "serve"));
    }
    if let Some(py) = desktop_python().filter(|py| trusted(py)) {
        return Ok((py, "install"));
    }
    let find = |name: &str| paths.iter().map(|d| d.join(name)).find(|p| trusted(p));
    if let Some(uv) = find(if cfg!(windows) { "uv.exe" } else { "uv" }) {
        return Ok((uv, "uv"));
    }
    find(if cfg!(windows) { "python.exe" } else { "python3" })
        .map(|py| (py, "install"))
        .ok_or_else(|| "Install Python in OAIY's Services, or install uv or Python 3.11 with venv, then start Neutrino-2 again.".into())
}

/// Launch the embedded helper in isolated Python mode. The selected model is
/// data only. The API credential travels via the environment and is removed
/// before invoking any package installer.
pub(crate) fn command(weights: &Path, port: u16, key: &str, context: u32, gpu: Option<u32>, incognito: bool) -> Result<Command, String> {
    let ctx = if context == 0 { 32_768 } else { context };
    if !(2048..=131_072).contains(&ctx) {
        return Err("Neutrino-2 needs a context of 2,048 to 131,072 tokens.".into());
    }
    if port == 0 || key.is_empty() {
        return Err("Neutrino-2 needs a private port and access key.".into());
    }
    let weights = std::path::absolute(weights).map_err(|e| format!("Neutrino-2 weights: {e}"))?;
    if !weights.is_file() {
        return Err("Neutrino-2 weights are missing. Download the model in Engines.".into());
    }
    let folder = weights.parent().ok_or("Neutrino-2 needs a model file")?
        .canonicalize().map_err(|e| format!("Neutrino-2 folder: {e}"))?;
    let home = data_root()?;
    let mut dirs = std::fs::DirBuilder::new();
    dirs.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        dirs.mode(0o700);
    }
    dirs.create(&home).map_err(|e| format!("Neutrino-2 runtime folder: {e}"))?;
    if !outside_models(&home, &folder) {
        return Err("Keep the Neutrino-2 weights in a separate folder from the runtime.".into());
    }
    let paths = host_path(&folder);
    let (program, mode) = interpreter(&home, &folder, &paths)?;
    // The installer needs the host's system folders, CUDA driver and certificates,
    // not the desktop's API keys, Python search path or custom package indexes.
    let mut cmd = Command::new(&program);
    cmd.env_clear().envs(oaiy_host_env::vars().into_iter().filter(|(name, _)| {
        matches!(name.to_ascii_uppercase().as_str(),
            "HOME" | "USERNAME" | "USER" | "LOGNAME" | "USERPROFILE" | "APPDATA" | "LOCALAPPDATA" | "SYSTEMROOT" | "WINDIR"
            | "PROCESSOR_ARCHITECTURE" | "PROCESSOR_ARCHITEW6432" | "NUMBER_OF_PROCESSORS"
            | "SYSTEMDRIVE" | "PROGRAMFILES" | "PROGRAMFILES(X86)" | "PROGRAMDATA"
            | "COMSPEC" | "PATHEXT" | "TEMP" | "TMP" | "TMPDIR" | "LANG" | "LC_ALL"
            | "CUDA_VISIBLE_DEVICES" | "CUDA_DEVICE_ORDER" | "LD_LIBRARY_PATH" | "CUDA_PATH"
            | "SSL_CERT_FILE" | "SSL_CERT_DIR" | "HTTPS_PROXY" | "NO_PROXY")
    }));
    cmd.current_dir(&home).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
    cmd.env("PATH", env::join_paths(&paths).map_err(|e| e.to_string())?);
    if mode == "uv" {
        cmd.env("OAIY_FERMION_UV", &program);
        cmd.args(["run", "--no-project", "--no-config", "--no-env-file", "--python", "3.11", "--", "python"]);
    }
    cmd.args(["-I", "-u", "-X", "utf8", "-c", BOOT, mode, VERSION]).arg(weights)
        .arg(port.to_string()).arg(ctx.to_string()).arg(if incognito { "1" } else { "0" })
        .env("OAIY_LLM_API_KEY", key);
    if let Some(index) = gpu.filter(|_| !cfg!(target_os = "macos")) {
        cmd.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID").env("CUDA_VISIBLE_DEVICES", index.to_string());
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    Ok(cmd)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_config_never_starts_the_installer() {
        for ctx in [1, 2047, 131_073] {
            assert!(command(Path::new("x"), 1234, "k", ctx, None, false).unwrap_err().contains("context"));
        }
        assert!(command(Path::new("x"), 0, "k", 0, None, false).unwrap_err().contains("port"));
        assert!(command(Path::new("x"), 1234, "", 0, None, false).unwrap_err().contains("key"));
    }

    #[test]
    fn only_absolute_programs_outside_the_model_folder_are_eligible() {
        let program = env::current_exe().unwrap().canonicalize().unwrap();
        let here = program.parent().unwrap();
        assert!(!outside_models(&program, here));
        assert!(!outside_models(Path::new("python"), here));
        assert!(outside_models(&program, &here.join("model")));
    }
}
