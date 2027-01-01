//! OpenBMB MiniCPM5-MoE chat format (`openbmb/MiniCPM5-15B-A2.5B`'s `chat_template.jinja`):
//! ChatML after `<s>`, tool definitions in the system message within `<tools></tools>`,
//! replies opening with `<think>\n` (or `<think>\n\n</think>\n\n` with thinking disabled),
//! and tool calls formatted as:
//! `<function name="fn"><param name="k">val</param></function>`
//! with `<![CDATA[...]]>` wrapping parameter values containing `<`, `&`, or `\n`.
//! Tool responses are grouped inside `<|im_start|>user\n<tool_response>\n...\n</tool_response><|im_end|>\n`.
//!
//! The model runs on [`crate::llm::Qwen35Model`] (full attention with separate `attn_gate` +
//! leading dense layer + sigmoid-bias-scaled MoE + ungated shared expert), served through
//! [`crate::engines::qwen::QwenEngine`] with [`crate::engines::qwen::Calls::MiniCpm5`].

use std::collections::BTreeSet;

use oaiy_engine::json::Json;

use crate::dsv41::chat::{Encoded, Mode, Options, DSML};
use crate::engines::qwen::{schema_untyped, schema_value_kinds};

pub const CALL_START: &str = "<function";
pub const CALL_END: &str = "</function>";

const TOOL_GUIDELINES: &str = "\n</tools>\n\nTool usage guidelines:\n\
- You may call zero or more functions. If no function calls are needed, just answer normally and do not include any <function ... </function>.\n\
- When calling a function, return an XML object within <function ... </function> using:\n\
<function name=\"function-name\"><param name=\"param-name\">param-value</param></function>\n\
- param-value may be multi-line. If it contains <, & or newline characters, wrap it in a CDATA block: <param name=\"param-name\"><![CDATA[...multi-line value...]]></param>";

fn role(m: &Json) -> &str {
    m.get("role").and_then(Json::as_str).unwrap_or("user")
}

fn text(value: Option<&Json>) -> Result<String, String> {
    match value {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(s)) => Ok(s.clone()),
        Some(Json::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                match (p, p.get("type").and_then(Json::as_str)) {
                    (Json::Str(s), _) => out.push_str(s),
                    (_, Some("text" | "input_text")) => {
                        out.push_str(p.get("text").and_then(Json::as_str).unwrap_or(""));
                    }
                    (_, Some("image_url" | "image" | "input_image")) => {
                        return Err("MiniCPM5-MoE reads text only".into());
                    }
                    _ => out.push_str(&p.to_json()),
                }
            }
            Ok(out)
        }
        Some(other) => Ok(other.to_json()),
    }
}

fn identifier(s: &str) -> Result<(), String> {
    if s.is_empty() || !s.chars().all(|c| c.is_ascii_alphanumeric() || "_-.:".contains(c)) {
        Err("invalid tool/parameter name".into())
    } else {
        Ok(())
    }
}

fn format_tool_definitions(tools: &[Json]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>",
    );
    for tool in tools {
        out.push('\n');
        match tool {
            Json::Str(s) => out.push_str(s),
            other => out.push_str(&other.to_json()),
        }
    }
    out.push_str(TOOL_GUIDELINES);
    out
}

/// Render an assistant message's tool calls in MiniCPM5's `<function name="..."><param ...>` XML format.
fn render_calls(calls: &[Json], has_content: bool) -> Result<String, String> {
    let mut out = String::new();
    for (i, call) in calls.iter().enumerate() {
        if (i == 0 && has_content) || i > 0 {
            out.push('\n');
        }
        let f = call.get("function").unwrap_or(call);
        let name = f.get("name").and_then(Json::as_str).ok_or("tool call without name")?;
        identifier(name)?;
        let args = match f.get("arguments") {
            Some(Json::Str(s)) if matches!(s.trim(), "" | "{}" | "null") => Vec::new(),
            Some(Json::Str(s)) => match Json::parse(s.as_bytes()).map_err(|e| e.to_string())? {
                Json::Obj(a) => a,
                _ => return Err("tool arguments must be an object".into()),
            },
            Some(Json::Obj(a)) => a.clone(),
            None | Some(Json::Null) => Vec::new(),
            Some(_) => return Err("tool arguments must be an object".into()),
        };
        out.push_str(&format!("<function name=\"{name}\">"));
        for (k, v) in args {
            identifier(&k)?;
            let val_str = match &v {
                Json::Str(s) => s.clone(),
                other => other.to_json(),
            };
            out.push_str(&format!("<param name=\"{k}\">"));
            if val_str.contains('<') || val_str.contains('&') || val_str.contains('\n') {
                // Split embedded `]]>` so CDATA cannot terminate early.
                let safe = val_str.replace("]]>", "]]]]><![CDATA[>");
                out.push_str(&format!("<![CDATA[{safe}]]>"));
            } else {
                out.push_str(&val_str);
            }
            out.push_str("</param>");
        }
        out.push_str("</function>");
    }
    Ok(out)
}

/// Format chat messages into MiniCPM5's prompt string (matching `chat_template.jinja`).
pub fn chat_prompt(msgs: &[Json], opts: &Options) -> Result<Encoded, String> {
    let mut prompt = String::from("<s>");
    let (mut system, mut tools, mut rest) = (String::new(), &[][..], msgs);
    let mut had_system = false;
    if let Some(first) = msgs.first().filter(|m| role(m) == "system") {
        had_system = true;
        system = text(first.get("content_blocks").or_else(|| first.get("content")))?;
        tools = first.get("tools").and_then(Json::as_array).unwrap_or(&[]);
        rest = &msgs[1..];
    }
    if !tools.is_empty() {
        let defs = format_tool_definitions(tools);
        prompt.push_str("<|im_start|>system\n");
        if had_system {
            if system.contains("<tool_def_sep>") {
                prompt.push_str(&system.replace("<tool_def_sep>", &defs));
            } else if !system.is_empty() {
                prompt.push_str(&system);
                prompt.push_str("\n\n");
                prompt.push_str(&defs);
            } else {
                prompt.push_str(&defs);
            }
        } else {
            prompt.push_str(&defs);
        }
        prompt.push_str("<|im_end|>\n");
    } else if had_system {
        prompt.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
    }

    let close_marked = format!("<{}/think>", tokenizer::literal::MARK);
    let open_marked = format!("<{}think>", tokenizer::literal::MARK);

    for (i, m) in rest.iter().enumerate() {
        let r = role(m);
        if !matches!(r, "system" | "user" | "assistant" | "tool") {
            return Err("unsupported MiniCPM5 message role".into());
        }
        if r == "tool" {
            let content = text(m.get("content_blocks").or_else(|| m.get("content")))?;
            if i == 0 || role(&rest[i - 1]) != "tool" {
                prompt.push_str("<|im_start|>user");
            }
            prompt.push_str(&format!("\n<tool_response>\n{content}\n</tool_response>"));
            if i + 1 == rest.len() || role(&rest[i + 1]) != "tool" {
                prompt.push_str("<|im_end|>\n");
            }
            continue;
        }
        let mut content = text(m.get("content_blocks").or_else(|| m.get("content")))?;
        if r == "assistant" {
            let explicit_reasoning = ["reasoning_content", "reasoning", "thinking"]
                .iter()
                .find_map(|k| m.get(k).and_then(Json::as_str).filter(|s| !s.is_empty()));
            let reasoning = if let Some(rc) = explicit_reasoning {
                rc.to_owned()
            } else if let Some((before, after)) = content
                .split_once("</think>")
                .or_else(|| content.split_once(&close_marked))
            {
                let before_trimmed = before.trim_end_matches('\n');
                let r_part = before_trimmed
                    .rsplit_once("<think>")
                    .or_else(|| before_trimmed.rsplit_once(&open_marked))
                    .map_or(before_trimmed, |(_, t)| t)
                    .trim_start_matches('\n')
                    .to_owned();
                content = after.trim_start_matches('\n').to_owned();
                r_part
            } else {
                String::new()
            };

            if !reasoning.is_empty() {
                prompt.push_str(&format!(
                    "<|im_start|>assistant\n<think>\n{}\n</think>\n\n{}",
                    reasoning.trim_matches('\n'),
                    content.trim_start_matches('\n')
                ));
            } else if !content.contains("<think>")
                && !content.contains("</think>")
                && !content.contains(&open_marked)
                && !content.contains(&close_marked)
            {
                prompt.push_str(&format!(
                    "<|im_start|>assistant\n<think>\n\n</think>\n\n{}",
                    content.trim_start_matches('\n')
                ));
            } else {
                prompt.push_str(&format!("<|im_start|>assistant\n{content}"));
            }
            if let Some(calls) = m
                .get("tool_calls")
                .and_then(Json::as_array)
                .filter(|c| !c.is_empty())
            {
                prompt.push_str(&render_calls(calls, !content.is_empty())?);
            }
            prompt.push_str("<|im_end|>\n");
        } else {
            prompt.push_str(&format!("<|im_start|>{r}\n{content}<|im_end|>\n"));
        }
    }

    prompt.push_str("<|im_start|>assistant\n");
    if opts.mode == Mode::Thinking {
        prompt.push_str("<think>\n");
    } else {
        prompt.push_str("<think>\n\n</think>\n\n");
    }
    Ok(Encoded {
        prompt,
        images: Vec::new(),
    })
}

/// Parse an XML attribute `name="value"` or `name='value'` at the start of `s`, returning `(value, rest_after_gt)`.
fn parse_name_tag<'a>(s: &'a str, tag: &str) -> Result<(&'a str, &'a str), String> {
    let rest = s
        .strip_prefix(tag)
        .ok_or_else(|| format!("expected `{tag}` tag in MiniCPM5 tool call"))?;
    let rest = rest.trim_start();
    let rest = rest
        .strip_prefix("name")
        .ok_or_else(|| format!("missing `name` attribute in MiniCPM5 `{tag}` tag"))?
        .trim_start();
    let rest = rest
        .strip_prefix('=')
        .ok_or_else(|| format!("missing `=` after `name` in MiniCPM5 `{tag}` tag"))?
        .trim_start();
    let (quote, after_open) = match rest.as_bytes().first().copied() {
        Some(q @ (b'"' | b'\'')) => (q as char, &rest[1..]),
        _ => return Err(format!("expected quoted `name` attribute in MiniCPM5 `{tag}` tag")),
    };
    let (name, after_quote) = after_open
        .split_once(quote)
        .ok_or_else(|| format!("unterminated `name` attribute in MiniCPM5 `{tag}` tag"))?;
    let after_gt = after_quote
        .trim_start()
        .strip_prefix('>')
        .ok_or_else(|| format!("expected `>` closing MiniCPM5 `{tag}` tag"))?;
    Ok((name, after_gt))
}

/// Find the byte offset of `needle` outside any `<![CDATA[...]]>` spans in `s`.
fn find_outside_cdata(s: &str, needle: &str) -> Result<Option<usize>, String> {
    const CDATA_OPEN: &str = "<![CDATA[";
    const CDATA_CLOSE: &str = "]]>";
    let mut i = 0usize;
    while i < s.len() {
        let tail = &s[i..];
        let cdata_rel = tail.find(CDATA_OPEN);
        let needle_rel = tail.find(needle);
        match (cdata_rel, needle_rel) {
            (Some(c), Some(n)) if c < n => {
                let after = &tail[c + CDATA_OPEN.len()..];
                let end = after
                    .find(CDATA_CLOSE)
                    .ok_or("unterminated CDATA block in MiniCPM5 tool call")?;
                i += c + CDATA_OPEN.len() + end + CDATA_CLOSE.len();
            }
            (Some(c), None) => {
                let after = &tail[c + CDATA_OPEN.len()..];
                let end = after
                    .find(CDATA_CLOSE)
                    .ok_or("unterminated CDATA block in MiniCPM5 tool call")?;
                i += c + CDATA_OPEN.len() + end + CDATA_CLOSE.len();
            }
            (_, Some(n)) => return Ok(Some(i + n)),
            (None, None) => return Ok(None),
        }
    }
    Ok(None)
}

/// Decode a `<param>` body: concatenate CDATA sections when wrapped in `<![CDATA[...]]>`,
/// otherwise decode basic XML character entities if present.
fn decode_param_body(body: &str) -> Result<String, String> {
    const CDATA_OPEN: &str = "<![CDATA[";
    const CDATA_CLOSE: &str = "]]>";
    if body.contains(CDATA_OPEN) {
        let mut out = String::with_capacity(body.len());
        let mut rest = body;
        while !rest.is_empty() {
            if let Some(after) = rest.strip_prefix(CDATA_OPEN) {
                let (inner, tail) = after
                    .split_once(CDATA_CLOSE)
                    .ok_or("unterminated CDATA block in MiniCPM5 parameter")?;
                out.push_str(inner);
                rest = tail;
            } else if let Some(idx) = rest.find(CDATA_OPEN) {
                let plain = &rest[..idx];
                if !plain.trim().is_empty() {
                    out.push_str(&unescape_xml_entities(plain));
                }
                rest = &rest[idx..];
            } else {
                if !rest.trim().is_empty() {
                    out.push_str(&unescape_xml_entities(rest));
                }
                break;
            }
        }
        return Ok(out);
    }
    Ok(unescape_xml_entities(body))
}

fn unescape_xml_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Parse one `<function name="..."><param ...>...</param></function>` starting at `s`.
/// Returns `((fn_name, Vec<(param_name, decoded_value)>), remaining_tail)`.
fn parse_one_function<'a>(s: &'a str) -> Result<((String, Vec<(String, String)>), &'a str), String> {
    let (name, after_open) = parse_name_tag(s, CALL_START)?;
    identifier(name)?;
    let close_at = find_outside_cdata(after_open, CALL_END)?
        .ok_or("incomplete MiniCPM5 tool call (missing </function>)")?;
    let mut inner = after_open[..close_at].trim();
    let rest = &after_open[close_at + CALL_END.len()..];
    let mut params = Vec::new();
    while !inner.is_empty() {
        let (key, after_param_open) = parse_name_tag(inner, "<param")?;
        identifier(key)?;
        let param_end = find_outside_cdata(after_param_open, "</param>")?
            .ok_or("incomplete MiniCPM5 parameter (missing </param>)")?;
        let raw_body = &after_param_open[..param_end];
        let value = decode_param_body(raw_body)?;
        params.push((key.to_owned(), value));
        inner = after_param_open[param_end + "</param>".len()..].trim();
    }
    Ok(((name.to_owned(), params), rest))
}

/// The function `name` as `tools` declares it.
fn declared<'t>(name: &str, tools: &'t [Json]) -> Result<&'t Json, String> {
    tools
        .iter()
        .filter_map(|t| t.get("function"))
        .find(|f| f.get("name").and_then(Json::as_str) == Some(name))
        .ok_or_else(|| format!("unknown tool {name}: MiniCPM5 called an undeclared function"))
}

/// A parameter's written `value` as its declaration `prop` types it: whether it is a string, and its text (JSON where it
/// is not).
fn by_schema(prop: Option<&Json>, key: &str, value: String) -> Result<(bool, String), String> {
    let (accepts_string, accepts_null, accepts_bool) = schema_value_kinds(prop);
    let trimmed = value.trim();
    Ok(if accepts_null && trimmed == "null" {
        (false, "null".to_owned())
    } else if accepts_string {
        (true, value)
    } else if accepts_bool && (trimmed == "True" || trimmed == "False") {
        (false, if trimmed == "True" { "true" } else { "false" }.to_owned())
    } else if prop.is_none() || schema_untyped(prop) {
        match Json::parse(trimmed.as_bytes()) {
            Ok(parsed) => (false, parsed.to_json()),
            Err(_) => (true, value),
        }
    } else {
        (false, Json::parse(trimmed.as_bytes()).map_err(|e| format!("invalid JSON parameter {key}: {e}"))?.to_json())
    })
}

/// One call as the model writes it, `<function name="..."><param name="...">...</param></function>` and nothing else: its
/// function and its arguments, typed as `tools` declares them. For a model whose calls come in a slot of their own
/// ([`crate::omni`]) rather than in a reply's text.
pub(crate) fn one_call(wire: &str, tools: &[Json]) -> Result<(String, Json), String> {
    let ((name, params), rest) = parse_one_function(wire.trim())?;
    if !rest.trim().is_empty() {
        return Err("text after the tool call's </function>".into());
    }
    let props = declared(&name, tools)?.get("parameters").and_then(|p| p.get("properties"));
    let mut args: Vec<(String, Json)> = Vec::with_capacity(params.len());
    for (key, value) in params {
        if args.iter().any(|(k, _)| *k == key) {
            return Err(format!("duplicate parameter `{key}` in `{name}`"));
        }
        let (is_string, raw) = by_schema(props.and_then(|p| p.get(&key)), &key, value)?;
        args.push((key, if is_string { Json::Str(raw) } else { Json::parse(raw.as_bytes()).map_err(|e| e.to_string())? }));
    }
    Ok((name, Json::Obj(args)))
}

/// Find the next `<function` call opener in `tail` (followed by whitespace or end-of-string so truncated
/// `<function` is caught, while literal prose `<function>` without attributes is left alone).
fn find_function_open(tail: &str) -> Option<usize> {
    let mut from = 0usize;
    while let Some(rel) = tail[from..].find(CALL_START) {
        let at = from + rel;
        let after = &tail[at + CALL_START.len()..];
        if after.is_empty() || after.as_bytes()[0].is_ascii_whitespace() {
            return Some(at);
        }
        from = at + CALL_START.len();
    }
    None
}

/// Convert a complete reply's MiniCPM5 `<function name="...">` calls to the server's DSML markup.
pub fn normalize(text: &str, tools: &[Json]) -> Result<String, String> {
    let has_implicit_thought = match (text.find("</think>"), text.find("<think>")) {
        (Some(close), Some(open)) => close < open,
        (Some(_), None) => true,
        _ => false,
    };
    normalize_in(text, tools, has_implicit_thought)
}

/// [`normalize`], starting inside a `<think>` block when `started_in_thought` is true so
/// tool tags mentioned inside reasoning are left verbatim.
pub(crate) fn normalize_in(text: &str, tools: &[Json], started_in_thought: bool) -> Result<String, String> {
    const THINK_OPEN: &str = "<think>";
    const THINK_CLOSE: &str = "</think>";
    if text.contains(DSML) {
        return Err("unexpected DSML in MiniCPM5 output".into());
    }
    if tools.is_empty() {
        return Ok(text.to_owned());
    }
    let mut prose = String::new();
    let mut calls = Vec::new();
    let mut i = 0usize;
    let mut in_thought = started_in_thought;
    let mut thought_closed = false;
    while i < text.len() {
        let tail = &text[i..];
        if in_thought {
            match tail.find(THINK_CLOSE) {
                Some(rel) => {
                    let end = i + rel + THINK_CLOSE.len();
                    prose.push_str(&text[i..end]);
                    i = end;
                    in_thought = false;
                    thought_closed = true;
                }
                None => {
                    prose.push_str(tail);
                    i = text.len();
                }
            }
        } else {
            let think_rel = if thought_closed { None } else { tail.find(THINK_OPEN) };
            let start_rel = find_function_open(tail);
            let end_rel = tail.find(CALL_END);
            let next_call = match (start_rel, end_rel) {
                (Some(s), Some(e)) => Some(s.min(e)),
                (Some(s), None) => Some(s),
                (None, Some(e)) => Some(e),
                (None, None) => None,
            };
            match (think_rel, next_call) {
                (Some(t), Some(c)) if t < c => {
                    let end = i + t + THINK_OPEN.len();
                    prose.push_str(&text[i..end]);
                    i = end;
                    in_thought = true;
                }
                (Some(t), None) => {
                    let end = i + t + THINK_OPEN.len();
                    prose.push_str(&text[i..end]);
                    i = end;
                    in_thought = true;
                }
                (_, Some(_)) => {
                    if end_rel.is_some_and(|e| start_rel.is_none_or(|s| e < s)) {
                        return Err("a MiniCPM5 tool call's </function> with no <function>".into());
                    }
                    let s = start_rel.expect("CALL_START present");
                    let gap = &tail[..s];
                    if calls.is_empty() || !gap.trim().is_empty() {
                        prose.push_str(gap);
                    }
                    let (call, rest) = parse_one_function(&tail[s..])?;
                    calls.push(call);
                    i = text.len() - rest.len();
                }
                (None, None) => {
                    if calls.is_empty() || !tail.trim().is_empty() {
                        prose.push_str(tail);
                    }
                    i = text.len();
                }
            }
        }
    }
    if calls.is_empty() {
        return Ok(text.to_owned());
    }
    let mut out = format!("{prose}<{DSML} calls>");
    for (name, args) in calls {
        identifier(&name)?;
        if name.contains(DSML) {
            return Err("unexpected DSML in MiniCPM5 output".into());
        }
        let schema = declared(&name, tools)?;
        out.push_str(&format!("<{DSML} invoke name=\"{name}\">"));
        let mut seen = BTreeSet::new();
        for (key, value) in args {
            identifier(&key)?;
            if !seen.insert(key.clone()) {
                return Err(format!("duplicate MiniCPM5 parameter `{key}` in `{name}`"));
            }
            let prop = schema
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|p| p.get(&key));
            let (is_string, raw) = by_schema(prop, &key, value)?;
            if key.contains(DSML) || raw.contains(DSML) {
                return Err("unexpected DSML in MiniCPM5 output".into());
            }
            out.push_str(&format!(
                "<{DSML} parameter name=\"{key}\" string=\"{is_string}\">{raw}</{DSML} parameter>"
            ));
        }
        out.push_str(&format!("</{DSML} invoke>"));
    }
    out.push_str(&format!("</{DSML} calls>"));
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests;
