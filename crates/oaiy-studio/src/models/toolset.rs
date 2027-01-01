//! The tools a language model was trained with, for the Agent to offer it in place of its own: a model's `tools` setting,
//! or a file that came with its weights. What is in a list is the Agent's to read (`app/src/agent/toolsets.ts`, and
//! docs/TOOL-SETS.md for who writes one): a list only names OAIY's tools by other names, and carries nothing to run.

use crate::util::str_or;
use oaiy_engine::json::Json;
use std::path::{Path, PathBuf};

/// The list's name beside a model's weights.
pub const FILE: &str = "oaiy-tools.json";
/// The most a list may be: it travels in every discovery document.
const MOST_BYTES: u64 = 64 << 10;

/// What model `m` says of its tools, for the discovery document: nothing set and no file beside it is null (the Agent
/// then goes by the model's name); `"oaiy"`, OAIY's own; another word, a set the Agent has; else the list itself, or
/// `{"error": ...}` where its file cannot be read.
pub fn of(root: &Path, m: &Json) -> Json {
    let chosen = str_or(m, "tools", "").trim();
    let file = if chosen.is_empty() {
        match beside(&crate::config::resolve(root, str_or(m, "path", ""))) {
            Some(file) => file,
            None => return Json::Null,
        }
    } else if chosen.to_ascii_lowercase().ends_with(".json") {
        crate::config::resolve(root, chosen)
    } else {
        return Json::str(chosen);
    };
    read(&file).unwrap_or_else(|e| Json::obj([("error", Json::Str(format!("{}: {e}", file.display())))]))
}

/// The list beside the weights at `model` (their file, or the folder of them).
fn beside(model: &Path) -> Option<PathBuf> {
    let folder = if model.is_dir() { model } else { model.parent()? };
    Some(folder.join(FILE)).filter(|f| f.is_file())
}

fn read(file: &Path) -> Result<Json, String> {
    let size = std::fs::metadata(file).map_err(|e| e.to_string())?.len();
    if size > MOST_BYTES {
        return Err(format!("{} KB, and a tool list is at most {} KB", size >> 10, MOST_BYTES >> 10));
    }
    let list = Json::parse(&std::fs::read(file).map_err(|e| e.to_string())?).map_err(|e| format!("not JSON: {e:?}"))?;
    match list.get("tools").and_then(Json::as_array) {
        Some(tools) if !tools.is_empty() => Ok(list),
        _ => Err("no list of tools (\"tools\": [...])".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_models_tools_are_its_setting_or_the_list_beside_its_weights() {
        let dir = std::env::temp_dir().join(format!("oaiy-toolset-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("kite.gguf"), b"").unwrap();
        let model = |tools: &str| Json::obj([("path", Json::str("kite.gguf")), ("tools", Json::str(tools))]);
        assert_eq!(of(&dir, &model("")), Json::Null);
        assert_eq!(of(&dir, &model("oaiy")), Json::str("oaiy"));
        assert_eq!(of(&dir, &model(" ajax ")), Json::str("ajax"));
        // A list that came with the weights, unless the owner chose another.
        std::fs::write(dir.join(FILE), br#"{"name": "Kite", "tools": [{"name": "look", "runs": "web_search"}]}"#).unwrap();
        assert_eq!(of(&dir, &model("")).get("name").and_then(Json::as_str), Some("Kite"));
        assert_eq!(of(&dir, &model("oaiy")), Json::str("oaiy"));
        std::fs::write(dir.join("mine.json"), br#"{"tools": []}"#).unwrap();
        let error = |tools: &str| of(&dir, &model(tools)).get("error").and_then(Json::as_str).unwrap_or("").to_string();
        assert!(error("mine.json").contains("no list of tools"), "{}", error("mine.json"));
        assert!(error("gone.json").contains("gone.json"));
        std::fs::write(dir.join("mine.json"), vec![b' '; (MOST_BYTES + 1) as usize]).unwrap();
        assert!(error("mine.json").contains("at most 64 KB"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
