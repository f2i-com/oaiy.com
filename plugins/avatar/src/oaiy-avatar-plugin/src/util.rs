//! Self-contained std-only helpers for `oaiy-avatar-plugin` (zero dependency on `oaiy-studio`).

use oaiy_engine::json::Json;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub fn str_or<'a>(j: &'a Json, key: &str, default: &'a str) -> &'a str {
    j.get(key).and_then(Json::as_str).unwrap_or(default)
}

pub fn bool_or(j: &Json, key: &str, default: bool) -> bool {
    j.get(key).and_then(Json::as_bool).unwrap_or(default)
}

pub fn int_or(j: &Json, key: &str, default: i64) -> i64 {
    j.get(key).and_then(Json::as_i64).unwrap_or(default)
}

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub fn random_id(prefix: &str) -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let mut x = (t as u64)
        ^ ((t >> 64) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (std::process::id() as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ seq.wrapping_mul(0x94d0_49bb_1331_11eb);
    const ALPH: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let mut out = String::with_capacity(prefix.len() + 20);
    out.push_str(prefix);
    for _ in 0..20 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        out.push(ALPH[(z as usize) % ALPH.len()] as char);
    }
    out
}

pub fn error_json(message: &str, kind: &str, code: &str) -> Json {
    Json::obj([(
        "error",
        Json::obj([
            ("message", Json::str(message)),
            ("type", Json::str(kind)),
            ("code", Json::str(code)),
        ]),
    )])
}

pub fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 63) as usize] as char);
        out.push(TABLE[((triple >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

pub fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = [0u8; 4];
    let mut n = 0usize;
    let mut pad = 0usize;
    for &b in s.as_bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad += 1;
            buf[n] = 0;
            n += 1;
        } else {
            if pad > 0 {
                return Err("invalid base64 padding".into());
            }
            let v = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' | b'-' => 62,
                b'/' | b'_' => 63,
                _ => return Err("invalid base64 character".into()),
            };
            buf[n] = v;
            n += 1;
        }
        if n == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pad < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pad < 1 {
                out.push((buf[2] << 6) | buf[3]);
            }
            n = 0;
            pad = 0;
        }
    }
    if n != 0 {
        if n == 1 {
            return Err("truncated base64 input".into());
        }
        out.push((buf[0] << 2) | (buf[1] >> 4));
        if n >= 3 {
            out.push((buf[1] << 4) | (buf[2] >> 2));
        }
    }
    Ok(out)
}

/// Resolve a path relative to `root`, leaving absolute paths unchanged.
pub fn resolve_path(root: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw.trim());
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        root.join(p)
    }
}

/// Locate a helper executable (such as `ffmpeg` or `oaiy-avatar-worker`) checking explicit search
/// folders (plugin dir, engines dir, config root) with optional `.exe` suffix on Windows before
/// falling back to `PATH`.
pub fn find_program(search_dirs: &[PathBuf], raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return PathBuf::new();
    }
    let p = Path::new(trimmed);
    if p.is_absolute() {
        if p.is_file() {
            return p.to_path_buf();
        }
        #[cfg(windows)]
        {
            let with_exe = p.with_extension("exe");
            if with_exe.is_file() {
                return with_exe;
            }
        }
        return p.to_path_buf();
    }
    for dir in search_dirs {
        let cand = dir.join(trimmed);
        if cand.is_file() {
            return cand;
        }
        #[cfg(windows)]
        {
            let with_exe = dir.join(format!("{trimmed}.exe"));
            if with_exe.is_file() {
                return with_exe;
            }
        }
    }
    PathBuf::from(trimmed)
}

/// Parse an `http://host:port[/prefix]` URL into `(host:port, prefix_without_trailing_slash)`.
pub fn parse_http_host_port(url: &str) -> Option<(String, String)> {
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .unwrap_or(trimmed);
    let (host_port, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].trim_end_matches('/')),
        None => (rest, ""),
    };
    let hp = host_port.trim();
    if hp.is_empty() {
        return None;
    }
    let normalized_hp = if hp.contains(':') {
        hp.to_string()
    } else {
        format!("{hp}:80")
    };
    Some((normalized_hp, path.to_string()))
}

pub struct LogRing {
    lines: Mutex<VecDeque<String>>,
    cap: usize,
}

impl LogRing {
    pub fn new(cap: usize) -> Self {
        Self {
            lines: Mutex::new(VecDeque::with_capacity(cap)),
            cap: cap.max(16),
        }
    }

    pub fn push(&self, msg: impl Into<String>) {
        let line = msg.into();
        eprintln!("{line}");
        let mut g = self.lines.lock().unwrap_or_else(|p| p.into_inner());
        if g.len() >= self.cap {
            g.pop_front();
        }
        g.push_back(line);
    }
}
