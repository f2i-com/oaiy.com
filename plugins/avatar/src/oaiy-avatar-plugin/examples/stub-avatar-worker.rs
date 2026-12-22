//! Stands in for `oaiy-avatar-worker` in the plugin's tests: the same pipes and commands, no model and no GPU.
//! `cargo test` builds it. A test copies it into its own folder, and files in that folder steer it:
//! `hold` keeps a bake or a clip running while it exists, `hold-start` a session's start and `hold-prompt` a change of
//! its prompt, `fail-load` refuses to load, `die` exits in a bake.
//! What it was asked goes into `calls.txt`, one `<process id> <command>` a line.

use oaiy_engine::json::Json;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

fn note(dir: &Path, what: &str) {
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("calls.txt")).unwrap();
    f.write_all(format!("{} {what}\n", std::process::id()).as_bytes()).unwrap();
}

/// Waits while `flag` exists, and shows it is alive by growing `beat`.
fn hold(dir: &Path, flag: &str) {
    while dir.join(flag).exists() {
        let mut beat = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("beat")).unwrap();
        beat.write_all(b".").unwrap();
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// The smallest pack the plugin loads (`OAIYAVP1`).
fn pack() -> Vec<u8> {
    let mut bin = b"OAIYAVP1".to_vec();
    for v in [448u32, 256, 24, 2, 12, 6, 12] {
        bin.extend_from_slice(&v.to_le_bytes());
    }
    for i in 0..(2 * 12 + 5 * 12) {
        bin.extend_from_slice(&5u32.to_le_bytes());
        bin.extend_from_slice(&[0xFF, 0xD8, i, 0xFF, 0xD9]);
    }
    bin
}

fn say(reply: &Json) {
    let mut out = std::io::stdout().lock();
    writeln!(out, "{}", reply.to_json()).unwrap();
    out.flush().unwrap();
}

fn main() {
    let dir: PathBuf = std::env::current_exe().unwrap().parent().unwrap().into();
    let once = std::env::args().any(|a| a == "--stdin");
    if !once && !std::env::args().any(|a| a == "--serve-avatar") {
        std::process::exit(2);
    }
    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        let Ok(cmd) = Json::parse(line.as_bytes()) else { continue };
        if once {
            note(&dir, "clip");
            hold(&dir, "hold");
            say(&Json::obj([("event", Json::str("done")), ("result", Json::obj([("path", Json::str("clip.mp4"))]))]));
            return;
        }
        let op = cmd.get("op").and_then(Json::as_str).unwrap_or("");
        note(&dir, op);
        let mut reply = vec![("ok", Json::Bool(true)), ("vram_mb", Json::Int(1000))];
        match op {
            "load" if dir.join("fail-load").exists() => {
                reply = vec![("ok", Json::Bool(false)), ("error", Json::str("not enough GPU memory"))];
            }
            "bake_pack" => {
                let out = PathBuf::from(cmd.get("out_dir").and_then(Json::as_str).unwrap());
                std::fs::create_dir_all(&out).unwrap();
                std::fs::write(out.join("frames.bin"), b"half a pack").unwrap();
                note(&dir, "baking");
                if dir.join("die").exists() {
                    std::process::exit(1);
                }
                hold(&dir, "hold");
                std::fs::write(out.join("frames.bin"), pack()).unwrap();
            }
            "start_session" => hold(&dir, "hold-start"),
            "set_prompt" => hold(&dir, "hold-prompt"),
            _ => {}
        }
        say(&Json::obj(reply));
        if op == "shutdown" {
            return;
        }
    }
}
