//! Native Qwen dense hybrid inference, image embeddings and XML tool protocol.

// Host checkpoints of the hybrid attention/recurrent cache.
pub(crate) mod cache;
mod live;
// Conversations Qwen3.8-Flash-Next sets aside in host RAM.
pub(crate) mod park;
// The vision tower an EXL3 checkpoint comes with (OrcaSAQ's, Flash-Next's), on the model's backend.
#[cfg(feature = "webgpu")]
pub(crate) mod vision;
#[cfg(test)]
mod real;

use std::sync::{mpsc::Receiver, atomic::Ordering};
use crate::dsv41::chat::{Encoded, Mode, Options, DSML};
use ggml_rs::Tensor;
use std::sync::Arc;
use crate::engines::qwen::cache::{Snapshot, RecurrentSnapshot, WholeBuilder};
use crate::engines::qwen::park::{Held, Parking};
use crate::llm::{Model, MmProj, MmProjConfig, KvCache};
use oaiy_engine::json::Json;
use crate::engines::job::{Event, Finish, ImagePrep, Job, JobImage, sample};

const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";
// Amortize EXL3 weight reconstruction across more image/prompt rows. Bounded
// to keep activations small alongside the configured long-context KV cache.
pub(crate) const PREFILL_CHUNK: usize = 512;

/// A dense Llama's prompt chunk (its rows a chained run): at 512 a 33B's matmuls on the tensor cores took their
/// weights apart in parts summed after, 30.7 s of a 22,492-token prompt's 51.8 (Nanbeige4.3 over two RTX 5090s); at
/// 1,024 the prompt took 21.0 s, at 2,048 20.3 and at 4,096 20.9.
const LLAMA_CHUNK: usize = 2048;

/// How a picture stands in a Qwen prompt: Qwen3.5's own `<|vision_start|><|image_pad|><|vision_end|>` beside its
/// text, or MiniCPM-V 4.7's bare `<|image_pad|>`, a message's parts each on a line of its own and the whole trimmed (its
/// template's `join('\n')` and `trim`). Qwen3-VL's stand as Qwen3.5's, in a template with no thought: an instruct
/// model's turns open and close without the `<think>` block Qwen3.5's carry. `None`: a dense model of another family
/// whose own template is ChatML with `<think>` blocks and Qwen's XML calls ([`writes_qwen_calls`]), which reads no
/// pictures; its prompt as that template writes it (the system's text, then its tools with Qwen3's preamble and an
/// example call; a call after the reply's text a blank line on).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pictures { Qwen, Qwen4, MiniCpmV, Qwen3Vl, None }

/// Whether a GGUF's chat template is ChatML that writes Qwen's XML calls (`<tool_call>` around `<function=…>` and
/// `<parameter=…>`) and opens its replies' `<think>` blocks: a model the Qwen engine can serve whatever its layers'
/// family (as Nanbeige's dense Llama does), its calls read as Qwen3.5's are.
pub fn writes_qwen_calls(template: &str) -> bool {
    ["<|im_start|>", "<tool_call>", "<function=", "<parameter=", "<think>"].iter().all(|t| template.contains(t))
}

/// The system message a [`Pictures::None`] template writes where a conversation has none (its literal
/// `'<|im_start|>system\n…<|im_end|>\n'`, Nanbeige4.3's saying who the model is): a model trained with it there
/// thinks before it answers. Without it Nanbeige's wrote its answer where its thought goes and never closed the thought,
/// so a client showed the whole reply as thinking and no answer.
pub fn default_system(template: &str) -> Option<String> {
    const OPEN: &str = "<|im_start|>system";
    let mut from = 0;
    while let Some(at) = template[from..].find(OPEN) {
        let start = from + at;
        from = start + OPEN.len();
        // a quoted literal that begins there, read as Jinja reads one (\n, \', \\)
        let Some(quote) = template[..start].chars().next_back().filter(|q| matches!(q, '\'' | '"')) else { continue };
        let (mut text, mut chars, mut closed) = (String::new(), template[start..].chars(), false);
        while let Some(c) = chars.next() {
            match c {
                '\\' => match chars.next() {
                    Some('n') => text.push('\n'),
                    Some(c) => text.push(c),
                    None => break,
                },
                c if c == quote => {
                    closed = true;
                    break;
                }
                c => text.push(c),
            }
        }
        // (a literal the message's own text is added to, `'<|im_start|>system\n' + …`, says nothing of its own)
        let body = text.strip_prefix("<|im_start|>system\n").and_then(|t| t.strip_suffix("<|im_end|>\n"));
        if let Some(body) = body.filter(|b| closed && !b.is_empty()) {
            return Some(body.to_owned());
        }
    }
    None
}

fn content(value: Option<&Json>, images: &mut Vec<Json>, style: Pictures) -> Result<String, String> {
    match value {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(s)) => {
            if s.contains("<|image_pad|>") { return Err("send images as image_url blocks, not literal placeholders".into()); }
            Ok(s.clone())
        }
        Some(Json::Arr(parts)) => {
            let mut out = Vec::new();
            for p in parts {
                match p.get("type").and_then(Json::as_str) {
                    Some("text" | "input_text") => out.push(content(p.get("text"), images, style)?),
                    Some("image_url" | "input_image" | "image") => {
                        let rec = if let Some(url) = p.get("image_url") {
                            Json::obj([("url", url.get("url").unwrap_or(url).clone())])
                        } else { p.clone() };
                        if style == Pictures::None {
                            return Err("this model reads text only, and a message holds an image".into());
                        }
                        images.push(rec);
                        out.push(match style { Pictures::Qwen | Pictures::Qwen4 | Pictures::Qwen3Vl | Pictures::None => IMAGE, Pictures::MiniCpmV => "<|image_pad|>" }.to_owned());
                    }
                    _ => return Err("unsupported Qwen content block".into()),
                }
            }
            Ok(match style { Pictures::Qwen | Pictures::Qwen4 | Pictures::Qwen3Vl | Pictures::None => out.concat(), Pictures::MiniCpmV => out.join("\n").trim().to_owned() })
        }
        _ => Err("message content must be text or blocks".into()),
    }
}

pub fn chat_prompt(msgs: &[Json], opts: &Options) -> Result<Encoded, String> {
    chat_prompt_as(msgs, opts, Pictures::Qwen)
}

/// The highest effort (1-100) whose thinking the system message asks to keep brief: "low" (50) and under.
pub(crate) const BRIEF_EFFORT: u32 = 50;
/// What it asks, after the tools.
pub(crate) const BRIEF_THINKING: &str = "Keep your thinking brief and focused.\n\n";

/// [`chat_prompt_as`] for [`Pictures::None`]: `system` (its template's own, [`default_system`]) first where the
/// conversation has no system message, as its template writes it. (One with tools has one: the API gives it one.)
pub fn chatml_prompt(msgs: &[Json], opts: &Options, system: Option<&str>) -> Result<Encoded, String> {
    let has_system = msgs.first().and_then(|m| m.get("role")).and_then(Json::as_str) == Some("system");
    match system.filter(|_| !has_system) {
        Some(text) => {
            let mut with = Vec::with_capacity(msgs.len() + 1);
            with.push(Json::obj([("role", Json::str("system")), ("content", Json::str(text))]));
            with.extend_from_slice(msgs);
            chat_prompt_as(&with, opts, Pictures::None)
        }
        None => chat_prompt_as(msgs, opts, Pictures::None),
    }
}

/// [`chat_prompt`], its pictures standing as `style` has them.
pub fn chat_prompt_as(msgs: &[Json], opts: &Options, style: Pictures) -> Result<Encoded, String> {
    if style == Pictures::Qwen4 {
        return chat_prompt_qwen4(msgs, opts);
    }
    let mut prompt = String::new();
    let mut images = Vec::new();
    for (i,m) in msgs.iter().enumerate() {
        let role = m.get("role").and_then(Json::as_str).unwrap_or("user");
        if !matches!(role, "system" | "user" | "assistant" | "tool") { return Err("unsupported Qwen message role".into()); }
        let before = images.len();
        let text = content(m.get("content_blocks").or_else(|| m.get("content")), &mut images, style)?;
        if role == "system" && images.len() != before { return Err("Qwen system messages cannot contain images".into()); }
        if role == "tool" {
            if i == 0 || msgs[i-1].get("role").and_then(Json::as_str) != Some("tool") { prompt.push_str("<|im_start|>user"); }
            prompt.push_str(&format!("\n<tool_response>\n{text}\n</tool_response>"));
            if i+1 == msgs.len() || msgs[i+1].get("role").and_then(Json::as_str) != Some("tool") { prompt.push_str("<|im_end|>\n"); }
            continue;
        }
        prompt.push_str(&format!("<|im_start|>{role}\n"));
        if style == Pictures::None {
            chatml_turn(&mut prompt, m, role, &text)?;
            continue;
        }
        // (Qwen3-VL's own template: the system's text, then its tools as JSON, each call asked for as JSON in the call's
        // tags, the form it was trained on; a past call shown the same way)
        if style == Pictures::Qwen3Vl {
            prompt.push_str(&text);
            if role == "system" {
                if let Some(tools) = m.get("tools").and_then(Json::as_array).filter(|t| !t.is_empty()) {
                    if !text.is_empty() { prompt.push_str("\n\n"); }
                    prompt.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
                    for t in tools { prompt.push('\n'); prompt.push_str(&t.to_json()); }
                    prompt.push_str("\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
                }
            }
            if let Some(calls) = m.get("tool_calls").and_then(Json::as_array) {
                for (n, call) in calls.iter().enumerate() {
                    let f = call.get("function").unwrap_or(call);
                    let name = f.get("name").and_then(Json::as_str).ok_or("tool call without name")?;
                    identifier(name)?;
                    let args = match f.get("arguments") {
                        Some(Json::Str(s)) => s.clone(),
                        Some(v) => v.to_json(),
                        None => "{}".into(),
                    };
                    if n > 0 || !text.is_empty() { prompt.push('\n'); }
                    prompt.push_str(&format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>"));
                }
            }
            prompt.push_str("<|im_end|>\n");
            continue;
        }
        if role == "system" {
            if let Some(tools) = m.get("tools").and_then(Json::as_array).filter(|t| !t.is_empty()) {
                prompt.push_str("# Tools\n\nYou have access to the following functions:\n\n<tools>\n");
                for t in tools { prompt.push_str(&t.to_json()); prompt.push('\n'); }
                prompt.push_str("</tools>\n\nCall functions with <tool_call>\n<function=FUNCTION_NAME>\n<parameter=PARAMETER_NAME>\nvalue\n</parameter>\n</function>\n</tool_call>. Supply every required parameter. Objects, arrays, numbers and booleans must be valid JSON; strings are literal text. No suffix after a function call.\n\n");
            }
            // (a low effort, "low" itself 50: at 33 and under, as it was, no word reached it)
            if opts.mode == Mode::Thinking && opts.effort <= BRIEF_EFFORT { prompt.push_str(BRIEF_THINKING); }
        }
        if role == "assistant" && style != Pictures::Qwen3Vl { prompt.push_str("<think>\n\n</think>\n\n"); }
        prompt.push_str(&text);
        if let Some(calls) = m.get("tool_calls").and_then(Json::as_array) {
            for call in calls {
                let f = call.get("function").unwrap_or(call);
                let name = f.get("name").and_then(Json::as_str).ok_or("tool call without name")?;
                identifier(name)?;
                let args = match f.get("arguments") {
                    Some(Json::Str(s)) => Json::parse(s.as_bytes()).map_err(|e| e.to_string())?,
                    Some(v) => v.clone(), None => Json::Obj(vec![]),
                };
                let Json::Obj(args) = args else { return Err("tool arguments must be an object".into()); };
                prompt.push_str(&format!("<tool_call>\n<function={name}>\n"));
                for (k,v) in args {
                    identifier(&k)?;
                    let value = v.as_str().map(str::to_owned).unwrap_or_else(|| v.to_json());
                    prompt.push_str(&format!("<parameter={k}>\n{value}\n</parameter>\n"));
                }
                prompt.push_str("</function>\n</tool_call>");
            }
        }
        prompt.push_str("<|im_end|>\n");
    }
    if style == Pictures::Qwen3Vl {
        prompt.push_str("<|im_start|>assistant\n");
        return Ok(Encoded { prompt, images });
    }
    prompt.push_str("<|im_start|>assistant\n<think>\n");
    if opts.mode != Mode::Thinking { prompt.push_str("\n</think>\n\n"); }
    Ok(Encoded { prompt, images })
}

/// Official Qwen4 chat encoding (`encoding_qwen4.py` / `tokenizer.chat_template`):
/// - Leading system control message `Reasoning effort is set to {off|low|high|xhigh}.` plus `# Tools` block when tools are present.
/// - Subsequent user-supplied `system`/`developer` messages rendered as `<|im_start|>system\n{text}<|im_end|>\n`.
/// - `tool` messages rendered as `<|im_start|>tool\n{text}\n<|im_end|>\n`.
/// - `assistant` turns rendered as `<|im_start|>assistant\n<think>{reasoning}</think>{content}{tool_calls}<|im_end|>\n`.
/// - Generation prompt opens `<|im_start|>assistant\n<think>` (or `<think></think>` when effort is `off`).
fn chat_prompt_qwen4(msgs: &[Json], opts: &Options) -> Result<Encoded, String> {
    let effort = if opts.mode != Mode::Thinking {
        "off"
    } else if opts.effort <= BRIEF_EFFORT {
        "low"
    } else if opts.effort <= 75 {
        "high"
    } else {
        "xhigh"
    };
    let mut prompt = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    let tools: Vec<&Json> = msgs
        .iter()
        .filter(|m| matches!(m.get("role").and_then(Json::as_str), Some("system" | "developer")))
        .filter_map(|m| m.get("tools").and_then(Json::as_array))
        .flatten()
        .collect();
    if !tools.is_empty() {
        prompt.push_str("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in &tools {
            if t.get("type").and_then(Json::as_str) == Some("function") && t.get("function").is_some() {
                prompt.push_str(&t.to_python_json());
            } else if let Some(f) = t.get("function") {
                prompt.push_str(&Json::obj([("type", Json::str("function")), ("function", f.clone())]).to_python_json());
            } else {
                prompt.push_str(&Json::obj([("type", Json::str("function")), ("function", (*t).clone())]).to_python_json());
            }
            prompt.push('\n');
        }
        prompt.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    }
    prompt.push_str("<|im_end|>\n");

    let last_user = msgs
        .iter()
        .rposition(|m| m.get("role").and_then(Json::as_str) == Some("user"));
    let mut images = Vec::new();
    for (i, m) in msgs.iter().enumerate() {
        let raw_role = m.get("role").and_then(Json::as_str).unwrap_or("user");
        let role = if raw_role == "developer" { "system" } else { raw_role };
        if !matches!(role, "system" | "user" | "assistant" | "tool") {
            return Err("unsupported Qwen message role".into());
        }
        let before = images.len();
        let text = content(m.get("content_blocks").or_else(|| m.get("content")), &mut images, Pictures::Qwen4)?;
        if role == "system" && images.len() != before {
            return Err("Qwen system messages cannot contain images".into());
        }
        match role {
            "system" => {
                let mut sys = text;
                if let Some(rf) = m.get("response_format") {
                    let instr = match rf.get("type").and_then(Json::as_str) {
                        Some("json_object") => Some("Respond with a valid JSON object.".to_owned()),
                        Some("json_schema") => Some(match rf.get("json_schema") {
                            Some(js) => format!("Respond with valid JSON matching this schema:\n{}", js.to_python_json()),
                            None => "Respond with valid JSON matching the requested schema.".to_owned(),
                        }),
                        _ => None,
                    };
                    if let Some(instr) = instr {
                        if !sys.is_empty() {
                            sys.push_str("\n\n");
                        }
                        sys.push_str(&instr);
                    }
                }
                // Skip the synthetic empty system message inserted solely to carry `tools`.
                if sys.is_empty() && (m.get("tools").is_some() || m.get("response_format").is_some()) {
                    continue;
                }
                prompt.push_str(&format!("<|im_start|>system\n{sys}<|im_end|>\n"));
            }
            "user" => {
                prompt.push_str(&format!("<|im_start|>user\n{text}<|im_end|>\n"));
            }
            "tool" => {
                prompt.push_str(&format!("<|im_start|>tool\n{text}\n<|im_end|>\n"));
            }
            "assistant" => {
                let keep_reasoning = !opts.drop_thinking || last_user.is_none_or(|lu| i >= lu);
                let reasoning = if keep_reasoning {
                    match m.get("reasoning_content").or_else(|| m.get("reasoning")) {
                        Some(Json::Str(s)) => s.trim().to_owned(),
                        Some(v @ Json::Arr(_)) => {
                            let mut r_imgs = Vec::new();
                            let r_text = content(Some(v), &mut r_imgs, Pictures::Qwen4)?;
                            if !r_imgs.is_empty() {
                                return Err("Qwen assistant reasoning_content cannot contain images".into());
                            }
                            r_text.trim().to_owned()
                        }
                        _ => String::new(),
                    }
                } else {
                    String::new()
                };
                prompt.push_str("<|im_start|>assistant\n<think>");
                prompt.push_str(&reasoning);
                prompt.push_str("</think>");
                prompt.push_str(text.trim());
                if let Some(calls) = m.get("tool_calls").and_then(Json::as_array) {
                    for call in calls {
                        let f = call.get("function").unwrap_or(call);
                        let name = f.get("name").and_then(Json::as_str).ok_or("tool call without name")?;
                        identifier(name)?;
                        let args = match f.get("arguments") {
                            Some(Json::Str(s)) if s.trim().is_empty() => Json::Obj(vec![]),
                            Some(Json::Str(s)) => Json::parse(s.as_bytes()).map_err(|e| e.to_string())?,
                            Some(Json::Null) | None => Json::Obj(vec![]),
                            Some(v) => v.clone(),
                        };
                        let Json::Obj(args) = args else { return Err("tool arguments must be an object".into()); };
                        prompt.push_str(&format!("<tool_call>\n<function={name}>\n"));
                        for (k, v) in args {
                            identifier(&k)?;
                            let value = v.as_str().map(str::to_owned).unwrap_or_else(|| v.to_python_json());
                            prompt.push_str(&format!("<parameter={k}>\n{value}\n</parameter>\n"));
                        }
                        prompt.push_str("</function>\n</tool_call>");
                    }
                }
                prompt.push_str("<|im_end|>\n");
            }
            _ => unreachable!(),
        }
    }
    prompt.push_str("<|im_start|>assistant\n<think>");
    if opts.mode != Mode::Thinking {
        prompt.push_str("</think>");
    }
    Ok(Encoded { prompt, images })
}

/// A turn of [`Pictures::None`]'s template after its `<|im_start|>{role}\n`: the system's text and then its tools
/// (Qwen3's preamble, each tool's JSON on a line, the XML call's form shown by an example), an assistant's empty thought
/// then its text and its calls (the first a blank line after any text, each next on a line of its own), a user's text;
/// then `<|im_end|>`.
fn chatml_turn(prompt: &mut String, m: &Json, role: &str, text: &str) -> Result<(), String> {
    if role == "system" {
        prompt.push_str(text);
        if let Some(tools) = m.get("tools").and_then(Json::as_array).filter(|t| !t.is_empty()) {
            if !text.is_empty() {
                prompt.push_str("\n\n");
            }
            prompt.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>");
            // (each as Python's json.dumps writes it, as the template's `tojson` did for what the model learned from)
            for t in tools {
                prompt.push('\n');
                prompt.push_str(&t.to_python_json());
            }
            prompt.push_str("\n</tools>\n\nFor each function call, output the function name and arguments within the following XML format:\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>");
        }
        prompt.push_str("<|im_end|>\n");
        return Ok(());
    }
    if role != "assistant" {
        prompt.push_str(text);
        prompt.push_str("<|im_end|>\n");
        return Ok(());
    }
    let text = text.trim();
    prompt.push_str("<think>\n\n</think>\n\n");
    prompt.push_str(text);
    for (n, call) in m.get("tool_calls").and_then(Json::as_array).unwrap_or(&[]).iter().enumerate() {
        let f = call.get("function").unwrap_or(call);
        let name = f.get("name").and_then(Json::as_str).ok_or("tool call without name")?;
        identifier(name)?;
        let args = match f.get("arguments") {
            Some(Json::Str(s)) => Json::parse(s.as_bytes()).map_err(|e| e.to_string())?,
            Some(v) => v.clone(),
            None => Json::Obj(vec![]),
        };
        let Json::Obj(args) = args else { return Err("tool arguments must be an object".into()) };
        prompt.push_str(match (n, text.is_empty()) {
            (0, true) => "",
            (0, false) => "\n\n",
            _ => "\n",
        });
        prompt.push_str(&format!("<tool_call>\n<function={name}>\n"));
        for (k, v) in args {
            identifier(&k)?;
            let value = v.as_str().map(str::to_owned).unwrap_or_else(|| v.to_python_json());
            prompt.push_str(&format!("<parameter={k}>\n{value}\n</parameter>\n"));
        }
        prompt.push_str("</function>\n</tool_call>");
    }
    prompt.push_str("<|im_end|>\n");
    Ok(())
}

fn identifier(s: &str) -> Result<(), String> {
    if s.is_empty() || !s.chars().all(|c| c.is_ascii_alphanumeric() || "_-.:".contains(c)) { Err("invalid tool/parameter name".into()) } else { Ok(()) }
}

/// Qwen sometimes opens a call with the parameter tag where the function tag
/// belongs: `<parameter=update_plan>` then the parameters. When the name is a
/// declared function, read it as `<function=update_plan>`, and set right the
/// closing tag that leaves (one `</parameter>` too many, or no `</function>`).
/// Anything else stays as written, to be refused.
fn repair_function_tag(block: &str, tools: &[Json]) -> Option<String> {
    let block = block.trim();
    if block.starts_with("<function=") {
        return None;
    }
    // `<parameter=NAME>` in place of the function tag leaves one `</parameter>`
    // too many; `function=NAME>` behind a stray special token (`<|im_start|>`)
    // or with no `<` at all leaves the rest as it should be.
    let (name, body, parameter_tag) = match block.strip_prefix("<parameter=") {
        Some(rest) => {
            let (name, body) = rest.split_once('>')?;
            (name, body, true)
        }
        None => {
            let (name, body) = without_special_token(block).strip_prefix("function=")?.split_once('>')?;
            (name, body, false)
        }
    };
    tools.iter().filter_map(|t| t.get("function")).find(|f| f.get("name").and_then(Json::as_str) == Some(name))?;
    let mut body = body.trim_end();
    if let Some(inner) = body.strip_suffix("</function>") {
        body = inner.trim_end();
    }
    let (opens, closes) = (body.matches("<parameter=").count(), body.matches("</parameter>").count());
    let body = if parameter_tag && closes == opens + 1 {
        body[..body.rfind("</parameter>")?].trim_end()
    } else if closes == opens {
        body
    } else {
        return None;
    };
    Some(format!("<function={name}>{body}\n</function>"))
}

/// Text after a leading chat-template token such as `<|im_start|>`, or the text as it is.
fn without_special_token(s: &str) -> &str {
    s.strip_prefix("<|")
        .and_then(|rest| rest.split_once("|>"))
        .filter(|(token, _)| !token.is_empty() && token.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'))
        .map_or(s, |(_, rest)| rest.trim_start())
}

/// Find the byte offset of the first `<tool_call>` outside `<think>...</think>` blocks.
/// Returns `Err` if an incomplete `<tool_call` tag appears outside thinking.
fn find_call_outside_thinking(text: &str, mut in_thought: bool) -> Result<Option<usize>, String> {
    const THINK_OPEN: &str = "<think>";
    const THINK_CLOSE: &str = "</think>";
    let mut thought_closed = false;
    let mut i = 0usize;
    while i < text.len() {
        let tail = &text[i..];
        if in_thought {
            let Some(rel) = tail.find(THINK_CLOSE) else {
                return Ok(None);
            };
            i += rel + THINK_CLOSE.len();
            in_thought = false;
            thought_closed = true;
        } else {
            let think_rel = if thought_closed { None } else { tail.find(THINK_OPEN) };
            let call_rel = tail.find("<tool_call");
            match (think_rel, call_rel) {
                (Some(t), Some(c)) if t < c => {
                    i += t + THINK_OPEN.len();
                    in_thought = true;
                }
                (Some(t), None) => {
                    i += t + THINK_OPEN.len();
                    in_thought = true;
                }
                (_, Some(c)) => {
                    let pos = i + c;
                    if text[pos..].starts_with("<tool_call>") {
                        return Ok(Some(pos));
                    }
                    return Err("incomplete Qwen tool call".into());
                }
                (None, None) => return Ok(None),
            }
        }
    }
    Ok(None)
}

/// Returns `true` when `s` begins with a syntactically valid `<parameter=ident>` tag.
fn starts_with_param_tag(s: &str) -> bool {
    s.strip_prefix("<parameter=")
        .and_then(|rest| rest.split_once('>'))
        .is_some_and(|(key, _)| identifier(key).is_ok())
}

/// Split at the closing `</parameter>` that ends the current parameter value, skipping literal
/// `</parameter>` tags embedded inside code/text arguments unless no structural terminator exists.
fn split_parameter_end(s: &str) -> Option<(&str, &str)> {
    const CLOSE: &str = "</parameter>";
    let mut from = 0;
    while let Some(rel) = s[from..].find(CLOSE) {
        let at = from + rel;
        let tail = &s[at + CLOSE.len()..];
        let after = tail.trim_start();
        if after.is_empty() || starts_with_param_tag(after) || after.starts_with("</function>") {
            return Some((&s[..at], tail));
        }
        from = at + CLOSE.len();
    }
    s.split_once(CLOSE)
}

/// Split at the closing `</tool_call>` that terminates a Qwen JSON or XML call block, skipping
/// literal `</tool_call>` strings embedded inside arguments while preserving suffix-error checks.
fn split_tool_call_end(s: &str) -> Option<(&str, &str)> {
    const CLOSE: &str = "</tool_call>";
    let json_form = s.trim_start().starts_with('{');
    let mut from = 0;
    while let Some(rel) = s[from..].find(CLOSE) {
        let at = from + rel;
        let block = &s[..at];
        let tail = &s[at + CLOSE.len()..];
        let trimmed_block = block.trim_end();
        let valid_end = if json_form {
            trimmed_block.ends_with('}')
        } else {
            trimmed_block.ends_with("</function>") || trimmed_block.ends_with("</parameter>")
        };
        let after = tail.trim_start();
        if valid_end && (after.is_empty() || after.starts_with("<tool_call>")) {
            return Some((block, tail));
        }
        from = at + CLOSE.len();
    }
    s.split_once(CLOSE)
}

/// Returns `true` for an explicitly declared JSON Schema property with no type/union/value constraint (`{}`).
pub(crate) fn schema_untyped(prop: Option<&Json>) -> bool {
    let Some(Json::Obj(_)) = prop else { return false };
    let prop = prop.unwrap();
    !["type", "anyOf", "oneOf", "allOf", "enum", "const", "properties", "items"]
        .iter()
        .any(|k| prop.get(k).is_some())
}

/// Returns `(accepts_string, accepts_null, accepts_bool)` for a JSON Schema property, supporting
/// single `type`, nullable type arrays (`["boolean", "null"]`), `enum`/`const`, and `anyOf`/`oneOf`
/// unions (bounded recursion depth).
pub(crate) fn schema_value_kinds(prop: Option<&Json>) -> (bool, bool, bool) {
    fn inner(prop: Option<&Json>, depth: usize) -> (bool, bool, bool) {
        if depth >= 16 {
            return (false, false, false);
        }
        let Some(prop) = prop else { return (false, false, false) };
        let mut s = false;
        let mut n = false;
        let mut bo = false;
        if let Some(typ) = prop.get("type") {
            match typ {
                Json::Str(t) => {
                    if t == "string" { s = true; }
                    if t == "null" { n = true; }
                    if t == "boolean" { bo = true; }
                }
                Json::Arr(a) => {
                    for t in a {
                        if t.as_str() == Some("string") { s = true; }
                        if t.as_str() == Some("null") { n = true; }
                        if t.as_str() == Some("boolean") { bo = true; }
                    }
                }
                _ => {}
            }
        }
        if let Some(values) = prop.get("enum").and_then(Json::as_array) {
            for v in values {
                match v {
                    Json::Str(_) => s = true,
                    Json::Null => n = true,
                    Json::Bool(_) => bo = true,
                    _ => {}
                }
            }
        }
        match prop.get("const") {
            Some(Json::Str(_)) => s = true,
            Some(Json::Null) => n = true,
            Some(Json::Bool(_)) => bo = true,
            _ => {}
        }
        for key in ["anyOf", "oneOf"] {
            if let Some(branches) = prop.get(key).and_then(Json::as_array) {
                for b in branches {
                    let (bs, bn, bb) = inner(Some(b), depth + 1);
                    s |= bs;
                    n |= bn;
                    bo |= bb;
                }
            }
        }
        if let Some(branches) = prop.get("allOf").and_then(Json::as_array) {
            let mut saw_typed = false;
            let mut all_s = true;
            let mut all_n = true;
            let mut all_b = true;
            for b in branches {
                if !schema_untyped(Some(b)) {
                    let (bs, bn, bb) = inner(Some(b), depth + 1);
                    saw_typed = true;
                    all_s &= bs;
                    all_n &= bn;
                    all_b &= bb;
                }
            }
            if saw_typed {
                s |= all_s;
                n |= all_n;
                bo |= all_b;
            }
        }
        (s, n, bo)
    }
    inner(prop, 0)
}

#[cfg(test)]
fn schema_string_null(prop: Option<&Json>) -> (bool, bool) {
    let (s, n, _) = schema_value_kinds(prop);
    (s, n)
}

/// Convert a complete, schema-typed native call to the server's existing
/// strict tool parser. Partial/malformed calls never become executable calls.
pub fn normalize(text: &str, tools: &[Json]) -> Result<String, String> {
    let has_implicit_thought = match (text.find("</think>"), text.find("<think>")) {
        (Some(close), Some(open)) => close < open,
        (Some(_), None) => true,
        _ => false,
    };
    normalize_in(text, tools, has_implicit_thought)
}

fn normalize_in(text: &str, tools: &[Json], started_in_thought: bool) -> Result<String, String> {
    if text.contains(DSML) { return Err("unexpected DSML in Qwen output".into()); }
    // Text-protocol callers (no declared OpenAI `tools`) may instruct the model to emit
    // `<tool_call ...>` blocks in plain text; never hijack or reject them as native Qwen calls.
    if tools.is_empty() {
        return Ok(text.to_owned());
    }
    let Some(at) = find_call_outside_thinking(text, started_in_thought)? else {
        return Ok(text.to_owned());
    };
    let prefix = &text[..at];
    let mut rest = &text[at + "<tool_call>".len()..];
    let mut out = format!("{prefix}<{DSML} calls>");
    loop {
        let (block, tail) = split_tool_call_end(rest).ok_or("incomplete Qwen tool call")?;
        // (Qwen3's and Qwen3-VL's own form: `{"name": ..., "arguments": {...}}` in the call's tags)
        if block.trim().starts_with('{') {
            out.push_str(&json_call(block, tools)?);
            if tail.trim().is_empty() { break; }
            rest = tail.trim().strip_prefix("<tool_call>").ok_or("unexpected suffix after tool call")?;
            continue;
        }
        let repaired = repair_function_tag(block, tools);
        let block = repaired.as_deref().unwrap_or(block);
        let f = block.trim().strip_prefix("<function=").ok_or("missing function tag")?;
        let (name, params) = f.split_once('>').ok_or("incomplete function tag")?;
        identifier(name)?;
        let schema = tools.iter().filter_map(|t| t.get("function")).find(|f| f.get("name").and_then(Json::as_str) == Some(name)).ok_or_else(|| format!("unknown tool {name}: Qwen called an undeclared function"))?;
        let mut params = params.trim().strip_suffix("</function>").ok_or("missing closing function tag")?.trim();
        out.push_str(&format!("<{DSML} invoke name=\"{name}\">"));
        let mut seen = std::collections::BTreeSet::new();
        while !params.is_empty() {
            let p = params.strip_prefix("<parameter=").ok_or("unexpected content in function call")?;
            let (key, value) = p.split_once('>').ok_or("incomplete parameter tag")?;
            identifier(key)?;
            if !seen.insert(key) { return Err(format!("duplicate Qwen parameter `{key}` in `{name}`")); }
            let (value, tail) = split_parameter_end(value).ok_or("incomplete parameter value")?;
            // Remove only the template's framing newline, preserving string whitespace.
            let value = value.strip_prefix('\n').unwrap_or(value);
            let value = value.strip_suffix('\n').unwrap_or(value);
            let prop = schema.get("parameters").and_then(|p| p.get("properties")).and_then(|p| p.get(key));
            let (accepts_string, accepts_null, accepts_bool) = schema_value_kinds(prop);
            let trimmed = value.trim();
            let (is_string, raw) = if accepts_null && trimmed == "null" {
                (false, "null".to_owned())
            } else if accepts_string {
                (true, value.to_owned())
            } else if accepts_bool && (trimmed == "True" || trimmed == "False") {
                // Qwen3/Qwen4 XML tool calls frequently emit Python-capitalized booleans.
                (false, if trimmed == "True" { "true" } else { "false" }.to_owned())
            } else if prop.is_none() || schema_untyped(prop) {
                match Json::parse(trimmed.as_bytes()) {
                    Ok(parsed) => (false, parsed.to_json()),
                    Err(_) => (true, value.to_owned()),
                }
            } else {
                (false, Json::parse(trimmed.as_bytes()).map_err(|e| format!("invalid JSON parameter {key}: {e}"))?.to_json())
            };
            if name.contains(DSML) || key.contains(DSML) || raw.contains(DSML) {
                return Err("unexpected DSML in Qwen output".into());
            }
            out.push_str(&format!("<{DSML} parameter name=\"{key}\" string=\"{is_string}\">{raw}</{DSML} parameter>"));
            params = tail.trim();
        }
        out.push_str(&format!("</{DSML} invoke>"));
        if tail.trim().is_empty() { break; }
        rest = tail.trim().strip_prefix("<tool_call>").ok_or("unexpected suffix after tool call")?;
    }
    out.push_str(&format!("</{DSML} calls>"));
    Ok(out)
}

/// A call in Qwen3's JSON form (`{"name": ..., "arguments": {...}}`, the arguments an object or that object as a
/// string) in the server's markup, preserving JSON value types so nullable unions with `null` are not coerced.
fn json_call(block: &str, tools: &[Json]) -> Result<String, String> {
    let call = Json::parse(block.trim().as_bytes()).map_err(|e| format!("invalid JSON tool call: {e}"))?;
    let name = call.get("name").and_then(Json::as_str).ok_or("a JSON tool call without its name")?;
    identifier(name)?;
    let _schema = tools.iter().filter_map(|t| t.get("function")).find(|f| f.get("name").and_then(Json::as_str) == Some(name)).ok_or_else(|| format!("unknown tool {name}: Qwen called an undeclared function"))?;
    let args = match call.get("arguments").or_else(|| call.get("parameters")) {
        Some(Json::Str(s)) => Json::parse(s.as_bytes()).map_err(|e| format!("invalid JSON arguments: {e}"))?,
        Some(v) => v.clone(),
        None => Json::Obj(vec![]),
    };
    let Json::Obj(args) = args else { return Err("tool arguments must be an object".into()) };
    let mut out = format!("<{DSML} invoke name=\"{name}\">");
    for (key, value) in args {
        identifier(&key)?;
        let (is_string, raw) = match &value {
            Json::Str(s) => (true, s.clone()),
            _ => (false, value.to_json()),
        };
        if name.contains(DSML) || key.contains(DSML) || raw.contains(DSML) {
            return Err("unexpected DSML in Qwen output".into());
        }
        out.push_str(&format!("<{DSML} parameter name=\"{key}\" string=\"{is_string}\">{raw}</{DSML} parameter>"));
    }
    out.push_str(&format!("</{DSML} invoke>"));
    Ok(out)
}

/// How far into a prompt of `len` keys its state may be kept on (and taken from) the disk: all of it, but for a
/// prompt with pictures where the disk's namespace does not fingerprint the vision pipeline, the text before its first
/// picture alone.
fn text_until(job: &Job, image_disk_cache: bool, len: usize) -> usize {
    match job.images.iter().map(|i| i.start).min() {
        Some(first) if !image_disk_cache => first,
        _ => len,
    }
}

/// A rejected tool call as the model wrote it, for the error: its start, and all of it where only its tool was not among
/// those listed (`unlisted`), as the Agent runs it then under the name it has it by.
fn call_excerpt(raw: &str, unlisted: bool) -> String {
    let from = raw.find("<tool_call").unwrap_or(0);
    let call = &raw[from..];
    let mut end = call.len().min(if unlisted { 8000 } else { 300 });
    while !call.is_char_boundary(end) { end -= 1; }
    format!("{:?}{}", &call[..end], if end < call.len() { "…" } else { "" })
}

/// Stream prose and reasoning as tokens arrive. Native tool XML stays buffered
/// until the existing strict parser validates the complete call. A token may
/// end halfway through a UTF-8 character or the opening tool tag.
///
/// Tracks byte offsets into the append-only `decoded` buffer so every token step
/// is O(1) amortized instead of copying and re-scanning the entire reply on each token.
#[derive(Default)]
struct NativeStream {
    sent_len: usize,
    tool_sent_len: usize,
    tool_open_at: Option<usize>,
    call_start_at: Option<usize>,
    dsml_checked: usize,
    calls: Calls,
    started_in_thought: bool,
    in_thought: bool,
    thought_closed: bool,
    thought_scan: usize,
}

impl NativeStream {
    fn with_thinking(calls: Calls, in_thought: bool) -> Self {
        Self {
            calls,
            started_in_thought: in_thought,
            in_thought,
            ..Default::default()
        }
    }

    fn tool_preview(&mut self, decoded: &str) -> Result<Option<(String, bool)>, String> {
        let tag = self.calls.open().0;
        let at = match self.tool_open_at {
            Some(pos) => pos,
            None => {
                let Some(start) = self.call_start_at else { return Ok(None) };
                let Some(rel) = decoded[start..].find(tag) else { return Ok(None) };
                let pos = start + rel;
                self.tool_open_at = Some(pos);
                pos
            }
        };
        let draft = decoded[at..].trim_end_matches('\u{fffd}');
        if draft.len() < self.tool_sent_len {
            return Err("Qwen tool preview changed after streaming".into());
        }
        let delta = &draft[self.tool_sent_len..];
        if delta.is_empty() { return Ok(None); }
        let update = (delta.to_owned(), self.tool_sent_len == 0);
        self.tool_sent_len = draft.len();
        Ok(Some(update))
    }

    fn push(&mut self, decoded: &str, tools: &[Json], complete: bool) -> Result<String, String> {
        if complete {
            let text = self.calls.normalize_in(decoded, tools, self.started_in_thought)?;
            let sent = decoded.get(..self.sent_len).ok_or("Qwen decoded text changed after streaming")?;
            let delta = text.strip_prefix(sent).ok_or("Qwen decoded text changed after streaming")?.to_owned();
            self.sent_len = text.len();
            return Ok(delta);
        }
        let mut dsml_from = self.dsml_checked.saturating_sub(DSML.len());
        while dsml_from > 0 && !decoded.is_char_boundary(dsml_from) { dsml_from -= 1; }
        if decoded[dsml_from..].contains(DSML) {
            return Err("unexpected DSML in Qwen output".into());
        }
        self.dsml_checked = decoded.len();

        let clean = decoded.trim_end_matches('\u{fffd}');
        if tools.is_empty() {
            if clean.len() < self.sent_len {
                return Err("Qwen decoded text changed after streaming".into());
            }
            let delta = clean[self.sent_len..].to_owned();
            self.sent_len = clean.len();
            return Ok(delta);
        }
        let (tag, start) = self.calls.open();
        if self.call_start_at.is_none() {
            const THINK_OPEN: &str = "<think>";
            const THINK_CLOSE: &str = "</think>";
            while self.thought_scan < clean.len() {
                let tail = &clean[self.thought_scan..];
                if self.in_thought {
                    if let Some(rel) = tail.find(THINK_CLOSE) {
                        self.thought_scan += rel + THINK_CLOSE.len();
                        self.in_thought = false;
                        self.thought_closed = true;
                    } else {
                        let held = (1..THINK_CLOSE.len())
                            .rev()
                            .find(|&n| tail.ends_with(&THINK_CLOSE[..n]))
                            .unwrap_or(0);
                        self.thought_scan = clean.len() - held;
                        break;
                    }
                } else {
                    let think_rel = if self.thought_closed { None } else { tail.find(THINK_OPEN) };
                    let call_rel = tail.find(start);
                    match (think_rel, call_rel) {
                        (Some(t), Some(c)) if t < c => {
                            self.thought_scan += t + THINK_OPEN.len();
                            self.in_thought = true;
                        }
                        (Some(t), None) => {
                            self.thought_scan += t + THINK_OPEN.len();
                            self.in_thought = true;
                        }
                        (_, Some(c)) => {
                            let at = self.thought_scan + c;
                            self.call_start_at = Some(at);
                            self.thought_scan = at;
                            break;
                        }
                        (None, None) => {
                            let mut held = 0usize;
                            let markers: &[&str] = if self.thought_closed { &[tag] } else { &[THINK_OPEN, tag] };
                            for &marker in markers {
                                let h = (1..marker.len())
                                    .rev()
                                    .find(|&n| tail.ends_with(&marker[..n]))
                                    .unwrap_or(0);
                                held = held.max(h);
                            }
                            self.thought_scan = clean.len() - held;
                            break;
                        }
                    }
                }
            }
        }
        let end = self.call_start_at.unwrap_or(self.thought_scan).min(clean.len());
        let ready = &clean[..end];
        if ready.len() < self.sent_len {
            return Err("Qwen decoded text changed after streaming".into());
        }
        let delta = ready[self.sent_len..].to_owned();
        self.sent_len = ready.len();
        Ok(delta)
    }
}

pub fn prepare_images(records: &[Json], prompt: Vec<u32>, image_id: u32, cfg: &MmProjConfig, local: bool, max_seq: usize) -> Result<(Vec<u32>, Vec<JobImage>), String> {
    let count = prompt.iter().filter(|&&t| t == image_id).count();
    if count != records.len() { return Err("image placeholder count does not match image blocks".into()); }
    let side = cfg.image_size / cfg.patch_size / 2;
    // (worded as a prompt of text past the context is, which a client reads: the prompt with each marker its picture's tokens)
    let tokens = prompt.len().saturating_add(count.saturating_mul(side*side-1));
    if tokens >= max_seq { return Err(crate::api::past_context(tokens, max_seq)); }
    let vc = crate::llm::VisionConfig { image_size: cfg.image_size, patch_size: cfg.patch_size, mean: cfg.mean, std: cfg.std };
    let mut ids = Vec::new(); let mut images = Vec::new(); let mut records = records.iter();
    for id in prompt {
        if id != image_id { ids.push(id); continue; }
        let bytes = crate::dsv41::vision::image_bytes(records.next().unwrap(), local).map_err(|e| e.to_string())?;
        let pixels = crate::llm::vision::preprocess_image_letterboxed(&bytes, &vc).map_err(|e| e.to_string())?;
        let hash=crate::engines::disk::fnv(&bytes,0);
        images.push(JobImage { start: ids.len(), prep: ImagePrep::Qwen { pixels, side }, hash });
        ids.extend(std::iter::repeat_n(image_id, side*side));
    }
    Ok((ids, images))
}

/// A MiniCPM-V 4.7 model's pictures: its markers' token ids, the patches a side each token is (4, or 2 in 4x), the
/// most slices a picture is cut into, and its tower's mean and spread.
#[derive(Clone, Debug)]
pub struct MiniCpmV {
    pub markers: crate::llm::vision::mmproj::minicpmv::Markers,
    pub merge: usize,
    pub max_slices: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// A MiniCPM-V 4.7 prompt's pictures, as its processor lays them out: each `<|image_pad|>` becomes
/// `<image_id>N</image_id>` (`encode`'s tokens; N the picture's count in the prompt), then `<image>`, the overview's
/// tokens and `</image>`, then each row of slices, every slice's tokens between `<slice>` and `</slice>`, the rows apart
/// by a newline. Each tile is an image of the job, its tokens in a run of their own.
pub fn prepare_minicpmv(records: &[Json], prompt: Vec<u32>, image_id: u32, m: &MiniCpmV, encode: impl Fn(&str) -> Vec<u32>, local: bool, max_seq: usize) -> Result<(Vec<u32>, Vec<JobImage>), String> {
    use crate::llm::vision::mmproj::minicpmv;
    let count = prompt.iter().filter(|&&t| t == image_id).count();
    if count != records.len() { return Err("image placeholder count does not match image blocks".into()); }
    let (mut ids, mut images, mut records) = (Vec::new(), Vec::new(), records.iter());
    for (picture, id) in prompt.into_iter().scan(0usize, |n, id| { let at = *n; *n += (id == image_id) as usize; Some((at, id)) }) {
        if id != image_id { ids.push(id); continue; }
        let bytes = crate::dsv41::vision::image_bytes(records.next().unwrap(), local).map_err(|e| e.to_string())?;
        let t = minicpmv::tiles_from_bytes(&bytes, m.max_slices, m.mean, m.std).map_err(|e| e.to_string())?;
        let sizes = t.plan.target_sizes();
        let mut tiles = t.tiles.into_iter().zip(sizes).enumerate();
        let mut tile = |ids: &mut Vec<u32>, images: &mut Vec<JobImage>| {
            let (k, (pixels, size)) = tiles.next().expect("a tile for each place");
            let prep = ImagePrep::MiniCpmV { pixels, size, merge: m.merge };
            let n = prep.n_tokens();
            images.push(JobImage { start: ids.len(), prep, hash: crate::engines::disk::fnv(&bytes, k as u64 + 1) });
            ids.extend(std::iter::repeat_n(image_id, n));
        };
        ids.extend(encode(&format!("<image_id>{picture}</image_id>")));
        ids.push(m.markers.image_start);
        tile(&mut ids, &mut images);
        ids.push(m.markers.image_end);
        if let Some((rows, cols)) = t.plan.grid {
            for r in 0..rows {
                if r > 0 { ids.push(m.markers.newline); }
                for _ in 0..cols {
                    ids.push(m.markers.slice_start);
                    tile(&mut ids, &mut images);
                    ids.push(m.markers.slice_end);
                }
            }
        }
        // (as much of the prompt as is counted when a picture takes it past the context; worded as one of text past it is)
        if ids.len() >= max_seq { return Err(crate::api::past_context(format!("at least {}", ids.len()), max_seq)); }
    }
    Ok((ids, images))
}

/// What the engine runs: a Qwen3.5 hybrid (`llm`), or Qwen3.8-Flash-Next.
pub enum Hybrid {
    Qwen35(Model),
    #[cfg(feature = "webgpu")]
    Flash(Box<crate::engines::flashnext::FlashNext>),
    #[cfg(test)]
    Fake(Box<crate::engines::qwen::real::FakeModel>),
}

impl From<Model> for Hybrid {
    fn from(m: Model) -> Self { Self::Qwen35(m) }
}

impl Hybrid {
    /// The Qwen3.5 model: its checkpoints and disk states are Qwen3.5's shape.
    fn qwen35(&self) -> Option<&crate::llm::Qwen35Model> {
        match self { Self::Qwen35(Model::Qwen35(m)) => Some(m), _ => None }
    }
    /// Qwen3.8-Flash-Next's cache: which of its slots hold keys and values a token (`FlashNext::row_slots`), for a
    /// whole state of it on the disk. None for the other models (the Qwen3.5 hybrid's states are its own shape).
    fn row_slots(&self) -> Option<Vec<bool>> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => Some(f.row_slots()),
            _ => None,
        }
    }
    fn tokenizer(&self) -> Result<&tokenizer::Tokenizer, String> {
        match self {
            Self::Qwen35(Model::Qwen35(m)) => Ok(&m.tokenizer),
            Self::Qwen35(Model::Qwen3(m)) => Ok(&m.tokenizer),
            Self::Qwen35(Model::Llama(m)) => Ok(&m.tokenizer),
            Self::Qwen35(_) => Err("not a dense Qwen hybrid".into()),
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => Ok(&f.tokenizer),
            #[cfg(test)]
            Self::Fake(f) => Ok(&f.tok),
        }
    }
    fn width(&self) -> usize {
        match self {
            Self::Qwen35(m) => m.config().embedding_dim,
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => f.config.hidden,
            #[cfg(test)]
            Self::Fake(f) => f.width,
        }
    }
    /// Whether the engine may set conversations aside in RAM: Flash-Next, which keeps one
    /// conversation in memory and nothing on disk. The Qwen3.5 hybrid has its checkpoints and
    /// disk states and goes on as it did.
    fn parks(&self) -> bool {
        match self {
            Self::Qwen35(_) => false,
            #[cfg(feature = "webgpu")]
            Self::Flash(_) => true,
            #[cfg(test)]
            Self::Fake(f) => !f.aside,
        }
    }
    /// Whether a conversation another prompt displaces is kept whole in memory, its cache set aside as it is
    /// ([`Aside`]): a dense Llama's, whose cache's rows all are the host's (its GPU's copy made again from them).
    fn sets_aside(&self) -> bool {
        match self {
            Self::Qwen35(Model::Llama(_)) => true,
            #[cfg(test)]
            Self::Fake(f) => f.aside,
            _ => false,
        }
    }
    fn new_kv_cache(&self, max_seq: usize) -> KvCache {
        match self {
            Self::Qwen35(m) => m.new_kv_cache(max_seq),
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => f.new_kv_cache(max_seq),
            #[cfg(test)]
            Self::Fake(_) => crate::engines::qwen::real::new_kv(max_seq),
        }
    }
    /// Token embeddings on the host.
    fn embed(&self, tokens: &[u32]) -> Result<Tensor, String> {
        match self {
            Self::Qwen35(Model::Qwen35(m)) => Ok(m.embed_text(tokens).to_host()),
            Self::Qwen35(Model::Qwen3(m)) => Ok(m.embed_text(tokens)),
            // (a Llama reads its tokens' own rows itself: it takes no pictures, so the rows given are never read)
            Self::Qwen35(Model::Llama(m)) => Ok(Tensor::zeros(vec![tokens.len(), m.config.embedding_dim])),
            Self::Qwen35(_) => Err("not a dense Qwen hybrid".into()),
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => f.embed_text(tokens).map_err(|e| e.to_string()),
            #[cfg(test)]
            Self::Fake(f) => Ok(Tensor::zeros(vec![tokens.len(), f.width])),
        }
    }
    /// Whether the model drafts tokens a check takes (its multi-token-prediction layer, chained; a dense Llama's from
    /// what the conversation holds, [`lookup`]).
    fn drafts(&self) -> bool {
        match self {
            Self::Qwen35(Model::Qwen35(m)) => m.drafts(),
            Self::Qwen35(Model::Llama(m)) => m.checks(),
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => f.drafts(),
            _ => false,
        }
    }
    /// Whether its drafts are looked up in the conversation ([`lookup`]: a dense Llama's), not its own layer's.
    fn looks_up(&self) -> bool {
        matches!(self, Self::Qwen35(Model::Llama(m)) if m.checks())
    }
    /// The most drafts a check takes after its token: a dense Llama's looked-up ones [`lookup_most`] (the decode loop
    /// asks fewer while a copy is not going on), the others' [`drafts_most`].
    fn drafts_most(&self) -> usize {
        match self {
            Self::Qwen35(Model::Llama(_)) => lookup_most(),
            _ => drafts_most(),
        }
    }
    /// The tokens before a draft's `next` it may need (its layer catches up on the last run's rows): at most this many.
    fn draft_window(&self) -> usize {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Flash(_) => crate::engines::flashnext::CHECK_ROWS,
            // (a Llama's drafts are looked up in the whole conversation)
            Self::Qwen35(Model::Llama(_)) => LOOKUP_WINDOW,
            _ => crate::llm::SPEC_ROWS,
        }
    }
    /// Up to `k` drafts after the last of `recent` (the token sampled for position `kv.len`); None or none: a step.
    fn draft(&self, kv: &KvCache, recent: &[u32], k: usize) -> Option<Vec<u32>> {
        match self {
            Self::Qwen35(Model::Qwen35(m)) => m.draft(kv, recent, k),
            Self::Qwen35(Model::Llama(_)) => lookup(recent, k),
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => f.draft(kv, recent, k),
            _ => None,
        }
    }
    /// A check of `rows` (the token sampled, then its drafts): every row's logits, undoable ([`Self::rollback`]).
    fn check(&self, rows: &[u32], kv: &mut KvCache) -> Option<Vec<Tensor>> {
        match self {
            Self::Qwen35(Model::Qwen35(m)) => m.check(rows, kv),
            Self::Qwen35(Model::Llama(m)) => m.check(rows, kv),
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => f.check(rows, kv),
            _ => None,
        }
    }
    /// [`Self::check`] for a request that samples greedily, where the model picks each row's token on its GPU
    /// (Flash-Next chained): the tokens alone. None: nothing run, [`Self::check`] the caller's.
    fn check_picks(&self, rows: &[u32], kv: &mut KvCache) -> Option<Vec<u32>> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => f.check_picks(rows, kv),
            _ => {
                let _ = (rows, kv);
                None
            }
        }
    }
    /// A decode step's next token for a request that samples greedily, as [`Self::check_picks`]. None: nothing run,
    /// [`Self::forward`] the caller's.
    fn step_pick(&self, token: u32, kv: &mut KvCache) -> Option<u32> {
        match self {
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => {
                let embeds = f.embed_text(&[token]).ok()?;
                f.step_pick(token, &embeds, kv)
            }
            _ => {
                let _ = (token, kv);
                None
            }
        }
    }
    /// Undo the last check's `rows` past its first `keep`.
    fn rollback(&self, kv: &mut KvCache, rows: usize, keep: usize) {
        match self {
            Self::Qwen35(Model::Qwen35(m)) => m.rollback(kv, rows, keep),
            Self::Qwen35(Model::Llama(m)) => m.rollback(kv, rows, keep),
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => {
                let _ = rows;
                f.rollback(kv, keep)
            }
            _ => {}
        }
    }
    /// A prompt's text chunks (each embedded, on the host) after what `kv` holds, as many at once as the model runs
    /// so (Qwen3.8-Flash-Next: each chunk's first devices' layers as its last device runs the chunk before's): the
    /// last chunk's logits, `done(i)` once each chunk is in. Another model's, or one Flash-Next cannot chain, a chunk
    /// at a time.
    fn forward_chunks(&self, chunks: &[(&[u32], Tensor)], kv: &mut KvCache, done: &mut dyn FnMut(usize)) -> Result<Tensor, String> {
        #[cfg(feature = "webgpu")]
        if let Self::Flash(f) = self {
            let len = kv.len;
            let refs: Vec<(&[u32], &Tensor)> = chunks.iter().map(|(t, e)| (*t, e)).collect();
            if let Some(l) = f.forward_chunks(&refs, kv, done) {
                return Ok(l);
            }
            // (what ran before a chunk it could not chain stands: the rest a chunk at a time)
            let ran: usize = chunks.iter().scan(len, |at, (t, _)| { *at += t.len(); Some(*at) }).take_while(|&at| at <= kv.len).count();
            let mut last = None;
            for (i, (t, e)) in chunks.iter().enumerate().skip(ran) {
                last = Some(self.forward(t, e.clone(), kv, None)?);
                done(i);
            }
            return last.ok_or_else(|| "no chunk to run".to_string());
        }
        // (a dense Llama over two devices: each device's part of a chunk beside the other's of the next)
        if let Self::Qwen35(Model::Llama(m)) = self {
            let tokens: Vec<&[u32]> = chunks.iter().map(|(t, _)| *t).collect();
            return Ok(m.last_logits(&m.forward_chunks(&tokens, kv, done)));
        }
        // the Qwen3.5 hybrid's as one run (its chain records each chunk as the one before runs)
        if let (Self::Qwen35(Model::Qwen35(_)), true) = (self, chunks.len() > 1) {
            let (tokens, emb) = self.joined(chunks);
            let out = self.forward(&tokens, emb, kv, None)?;
            for i in 0..chunks.len() {
                done(i);
            }
            return Ok(out);
        }
        let mut last = None;
        for (i, (t, e)) in chunks.iter().enumerate() {
            last = Some(self.forward(t, e.clone(), kv, None)?);
            done(i);
        }
        last.ok_or_else(|| "no chunk to run".to_string())
    }
    /// The tokens a prompt's chunk has at most ([`PREFILL_CHUNK`]; Flash-Next's own where its devices take more).
    fn prompt_rows(&self) -> usize {
        #[cfg(feature = "webgpu")]
        if let Self::Flash(f) = self {
            return f.prompt_rows();
        }
        // (a dense Llama's: [`LLAMA_CHUNK`], OAIY_DENSE_CHUNK's where it says)
        if let Self::Qwen35(Model::Llama(_)) = self {
            return std::env::var("OAIY_DENSE_CHUNK").ok().and_then(|v| v.parse().ok()).filter(|n: &usize| (16..=8192).contains(n)).unwrap_or(LLAMA_CHUNK);
        }
        PREFILL_CHUNK
    }
    /// Whether the model is chained on GPUs, its kernels' pipelines made as each first runs
    /// ([`QwenEngine::warm_up`]): Flash-Next, a chained Qwen3.5 hybrid.
    /// What the model keeps on its GPU between requests let go ([`crate::llm::Qwen35Chain::let_go_of_spare`]); with
    /// `cache`, its attention cache's copy there too. Other models keep nothing of the kind.
    fn let_go_of_spare(&self, cache: bool) {
        if let Self::Qwen35(Model::Qwen35(m)) = self {
            m.chain.let_go_of_spare(m, cache);
        }
        // (a dense Llama's copies of the cache on its cards, made again from the host's rows: Nanbeige 4.3's, two cards'.
        // Nothing was let go of it, so a run its cards had no room for failed again as it was asked again)
        if let (Self::Qwen35(Model::Llama(m)), true) = (self, cache) {
            m.let_go_of_spare();
        }
    }

    fn warms(&self) -> bool {
        // (Flash-Next with experts read as records: two chunks of tokens of no meaning would read some 30 GB of
        // records and fill the card's free slots with experts no conversation routes to; its load ran a short
        // prompt and a step already, which made the steps' kernels)
        #[cfg(feature = "webgpu")]
        if let Self::Flash(f) = self {
            return f.rest_layers().0 == 0 && f.host_layers() == 0;
        }
        matches!(self, Self::Qwen35(Model::Qwen35(m)) if m.backend.chain().is_some())
    }
    /// Whether a prompt's chunks go to [`Self::forward_chunks`] together: Flash-Next over several GPUs
    /// (or on one GPU with headroom, enabling background PLE prefetch and in-run checkpoint taps),
    /// a chained Qwen3.5 hybrid, or a split Llama.
    fn pipelines(&self) -> bool {
        #[cfg(feature = "webgpu")]
        if let Self::Flash(f) = self {
            return f.devices_len() > 1 || f.can_pipeline_single();
        }
        matches!(self, Self::Qwen35(Model::Qwen35(m)) if m.backend.chain().is_some()) || matches!(self, Self::Qwen35(Model::Llama(m)) if m.split())
    }
    /// The most rows of a prompt that go to [`Self::forward_chunks`] together: eight chunks (a dense Llama over two
    /// devices, its devices' parts of them each beside the other's), else eight of [`PREFILL_CHUNK`].
    fn run_rows(&self) -> usize {
        match self {
            Self::Qwen35(Model::Llama(_)) => 8 * self.prompt_rows(),
            _ => 8 * PREFILL_CHUNK,
        }
    }
    /// Run `tokens` (embedded as `embeds`, on the host) after what `kv` holds: the last logits, on the host.
    /// `chunks`' tokens one after another and their embeddings side by side (copied on every core: 64 MB a run of
    /// 3,150 tokens, 10 ms on one).
    fn joined(&self, chunks: &[(&[u32], Tensor)]) -> (Vec<u32>, Tensor) {
        use rayon::prelude::*;
        let width = self.width();
        let rows: usize = chunks.iter().map(|(t, _)| t.len()).sum();
        let mut emb = vec![0f32; rows * width];
        let mut parts: Vec<&mut [f32]> = Vec::with_capacity(chunks.len());
        let mut rest = &mut emb[..];
        for (t, _) in chunks {
            let (part, after) = rest.split_at_mut(t.len() * width);
            parts.push(part);
            rest = after;
        }
        parts.into_par_iter().zip(chunks.par_iter()).for_each(|(part, (_, e))| part.copy_from_slice(e.data()));
        let mut tokens = Vec::with_capacity(rows);
        for (t, _) in chunks {
            tokens.extend_from_slice(t);
        }
        (tokens, Tensor::from_vec(emb, vec![rows, width]))
    }
    /// Whether a run of `rows` after what `kv` holds can keep its recurrent states from inside it once each of `taps`
    /// rows is in ([`Self::forward_chunks_tapped`]): a chained Qwen3.5 hybrid's, where its chain says so.
    fn can_tap(&self, rows: usize, kv: &KvCache, taps: &[usize]) -> bool {
        #[cfg(feature = "webgpu")]
        if let Self::Flash(f) = self {
            return f.can_tap(rows, kv, taps);
        }
        matches!(self, Self::Qwen35(Model::Qwen35(m)) if m.can_tap(rows, kv, taps))
    }
    /// [`Self::forward_chunks`] with the recurrent states as they are once each of `taps` rows of the chunks is in
    /// (what a checkpoint there holds, the run not stopping for it), where [`Self::can_tap`] said it can.
    /// [`Self::forward_chunks`] and [`Self::forward_chunks_tapped`] (no `taps`: the former) for a dense Qwen hybrid's
    /// rows at `at`, as [`Self::forward`] places them: the text after a picture the cache holds already, in one
    /// chained run as any text is. Another model's: Err (it runs such text a chunk at a time).
    fn forward_chunks_at(&self, chunks: &[(&[u32], Tensor)], kv: &mut KvCache, done: &mut dyn FnMut(usize), taps: &[usize], at: &[[u32; 3]]) -> Result<(Tensor, Vec<crate::llm::Tapped>), String> {
        let Self::Qwen35(Model::Qwen35(m)) = self else { return Err("not a dense Qwen hybrid".into()) };
        let (tokens, emb) = self.joined(chunks);
        let embeds = m.backend.to_device(emb);
        let (logits, kept) = m.forward_embeds_tapped_at(&embeds, tokens.len(), kv, taps, at).ok_or("the run at its positions could not be chained")?;
        for i in 0..chunks.len() {
            done(i);
        }
        Ok((logits.to_host(), kept))
    }

    fn forward_chunks_tapped(&self, chunks: &[(&[u32], Tensor)], kv: &mut KvCache, done: &mut dyn FnMut(usize), taps: &[usize]) -> Result<(Tensor, Vec<crate::llm::Tapped>), String> {
        #[cfg(feature = "webgpu")]
        if let Self::Flash(f) = self {
            let len = kv.len;
            let refs: Vec<(&[u32], &Tensor)> = chunks.iter().map(|(t, e)| (*t, e)).collect();
            let (logits, kept) = f.forward_chunks_tapped(&refs, kv, done, taps);
            if let Some(l) = logits {
                return Ok((l, kept));
            }
            // (as [`Self::forward_chunks`]: what ran before a chunk it could not chain stands, with the states it
            // kept; the rest a chunk at a time, their checkpoints not kept)
            let ran: usize = chunks.iter().scan(len, |at, (t, _)| { *at += t.len(); Some(*at) }).take_while(|&at| at <= kv.len).count();
            let mut last = None;
            for (i, (t, e)) in chunks.iter().enumerate().skip(ran) {
                last = Some(self.forward(t, e.clone(), kv, None)?);
                done(i);
            }
            return last.map(|l| (l, kept)).ok_or_else(|| "no chunk to run".to_string());
        }
        let Self::Qwen35(Model::Qwen35(m)) = self else { return Err("not a dense Qwen hybrid".into()) };
        let (tokens, emb) = self.joined(chunks);
        let embeds = m.backend.to_device(emb);
        let (logits, kept) = m.forward_embeds_tapped(&embeds, tokens.len(), kv, taps).ok_or("the run could not keep its states from inside")?;
        for i in 0..chunks.len() {
            done(i);
        }
        Ok((logits.to_host(), kept))
    }
    fn forward(&self, tokens: &[u32], embeds: Tensor, kv: &mut KvCache, positions: Option<&[[u32; 3]]>) -> Result<Tensor, String> {
        self.forward_deepstack(tokens, embeds, kv, positions, &[])
    }

    /// [`Self::forward`] with `deepstack[i]` (`[tokens, width]`, zero where no picture is) added to the states after
    /// layer `i`: Qwen3-VL's DeepStack, its pictures' rows read from its tower's mergers. Only Qwen3-VL has it.
    fn forward_deepstack(&self, tokens: &[u32], embeds: Tensor, kv: &mut KvCache, positions: Option<&[[u32; 3]]>, deepstack: &[Vec<f32>]) -> Result<Tensor, String> {
        if !deepstack.is_empty() && !matches!(self, Self::Qwen35(Model::Qwen3(_))) {
            return Err("DeepStack tokens for a model without DeepStack".into());
        }
        match self {
            Self::Qwen35(Model::Qwen35(m)) => {
                let embeds = m.backend.to_device(embeds);
                Ok(m.forward_embeds_positions(&embeds, tokens.len(), kv, positions).map_err(|e| e.to_string())?.to_host())
            }
            Self::Qwen35(Model::Qwen3(m)) => Ok(m.forward_embeds_positions(tokens, &embeds, kv, positions, deepstack).map_err(|e| e.to_string())?.to_host()),
            // (a Llama served for its template's calls, as Nanbeige's: its text at the rows that follow, chained on the
            // device as the dense engine runs it)
            Self::Qwen35(Model::Llama(m)) if positions.is_none() => {
                drop(embeds);
                Ok(m.last_logits(&m.forward(tokens, kv)))
            }
            Self::Qwen35(_) => Err("not a dense Qwen hybrid".into()),
            #[cfg(feature = "webgpu")]
            Self::Flash(f) => f.forward(tokens, &embeds, kv, positions).map_err(|e| e.to_string()),
            #[cfg(test)]
            Self::Fake(f) => f.forward(tokens, kv),
        }
    }
}

/// A conversation set aside whole ([`QwenEngine::aside_for`]): its cache, the tokens it holds, its checkpoints.
struct Aside {
    kv: KvCache,
    covered: Vec<u64>,
    checkpoints: Vec<(Vec<u64>, RecurrentSnapshot, bool)>,
}

pub struct QwenEngine {
    model: Hybrid,
    projector: Option<MmProj>,
    kv: KvCache,
    covered: Vec<u64>,
    /// Pictures' soft tokens by their hash, and their DeepStack tokens (Qwen3-VL's; none for the other towers).
    vision_cache: std::collections::VecDeque<(u64, Tensor, Vec<Tensor>)>,
    log: bool,
    checkpoints: Vec<(Vec<u64>, RecurrentSnapshot, bool)>,
    pub disk: Option<crate::engines::disk::DiskCache<Arc<Snapshot>>>,
    /// Only enable when the disk namespace fingerprints the vision pipeline.
    pub image_disk_cache: bool,
    /// The incognito session whose prompt state is held (in memory only), if any (`Some(None)`: an incognito request's
    /// that named none), and when it was last used: wiped past [`crate::engines::job::INCOGNITO_KEPT`] unused.
    private_session: Option<Option<String>>,
    private_at: std::time::Instant,
    /// Conversations set aside in host RAM (Flash-Next only; see `park`). Lives and dies
    /// with the engine, so a model reload (the only way its weights or LoRA change) starts it
    /// empty, and `kv` is never rebuilt for another context length.
    parking: Parking,
    /// A dense Llama's conversation another prompt displaced, kept whole ([`Hybrid::sets_aside`]): wiped with the
    /// engine's state ([`QwenEngine::forget_state`]), so an incognito session's goes with it.
    aside: Option<Aside>,
    /// A run that repeats without end is turned from, and stopped where it goes on all the same
    /// (`--repetition-guard`, on unless said): [`crate::guards::repetition::CycleGuard`].
    cycles: bool,
    /// The request has begun its reply (its prompt is read): a failure from here on is not run again.
    replying: bool,
    /// Prompts whose whole states go to the disk between requests ([`QwenEngine::save_some`]), the newest last.
    unsaved: Vec<Vec<u64>>,
    /// The state being made for the disk, a layer at a time: its prompt, whether it is a system prompt's, and when
    /// it began.
    building: Option<(Vec<u64>, bool, WholeBuilder, std::time::Instant)>,
    /// A MiniCPM-V 4.7 model's picture layout (its pictures' positions are its canvas's).
    minicpmv: Option<MiniCpmV>,
    /// Its model's calls: Qwen's XML, or LFM2's Python list.
    calls: Calls,
    /// Its model's ears and voice (MiniCPM-o's), for a live conversation.
    speech: Option<Box<dyn crate::omni::live::Speech>>,
}

/// How a model writes its tool calls: Qwen's `<tool_call>` XML, LFM2's Python list between
/// `<|tool_call_start|>` and `<|tool_call_end|>` (`crate::engines::lfm2`), or MiniCPM5's
/// `<function name="..."><param name="...">...</param></function>` XML (`crate::engines::minicpm5`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Calls {
    #[default]
    Qwen,
    Lfm2,
    MiniCpm5,
}

impl Calls {
    /// What opens a call (its first characters enough to hold back text at).
    fn open(self) -> (&'static str, &'static str) {
        match self {
            Calls::Qwen => ("<tool_call>", "<tool_call"),
            Calls::Lfm2 => (crate::engines::lfm2::CALL_START, "<|tool_call_start"),
            Calls::MiniCpm5 => (crate::engines::minicpm5::CALL_START, crate::engines::minicpm5::CALL_START),
        }
    }

    /// A complete reply's calls in the server's tool markup.
    fn normalize_in(self, text: &str, tools: &[Json], started_in_thought: bool) -> Result<String, String> {
        match self {
            Calls::Qwen => normalize_in(text, tools, started_in_thought),
            Calls::Lfm2 => crate::engines::lfm2::normalize_in(text, tools, started_in_thought),
            Calls::MiniCpm5 => crate::engines::minicpm5::normalize_in(text, tools, started_in_thought),
        }
    }
}

/// The times a reply is turned from a run without end before it is stopped: a model turned from one may write
/// another, and a reply that has written three is not going anywhere.
const TURNS: usize = 3;

impl QwenEngine {
    pub fn new(model: impl Into<Hybrid>, projector: Option<MmProj>, max_seq: usize, log: bool) -> Self {
        let model = model.into();
        let kv = model.new_kv_cache(max_seq);
        Self { model, projector, kv, covered: Vec::new(), vision_cache: Default::default(), log, checkpoints: Vec::new(), disk: None, image_disk_cache:false, private_session: None, private_at: std::time::Instant::now(), parking: Parking::new(0, log), aside: None, cycles: true, replying: false, unsaved: Vec::new(), building: None, minicpmv: None, calls: Calls::Qwen, speech: None }
    }
    /// A MiniCPM-V 4.7 model: its pictures laid out on their canvases ([`prepare_minicpmv`], [`positions`]).
    pub fn minicpmv(mut self, layout: Option<MiniCpmV>) -> Self {
        self.minicpmv = layout;
        self
    }
    /// Its model's tool calls' format (Qwen's unless this says otherwise).
    pub fn calls(mut self, calls: Calls) -> Self {
        self.calls = calls;
        self
    }
    /// Whether a run that repeats without end is turned from and stopped (it is, unless this says not).
    pub fn repetition_guard(mut self, on: bool) -> Self {
        self.cycles = on;
        self
    }
    /// Let the engine set conversations aside in host RAM, up to `bytes` (0: not at all), when
    /// its model can: only Qwen3.8-Flash-Next, which has no disk states of its own.
    pub fn park_up_to(mut self, bytes: usize) -> Self {
        if self.model.parks() { self.parking.set_budget(bytes); }
        self
    }
    pub fn run(mut self, jobs: Receiver<Job>) {
        self.warm_up();
        loop {
            // (between requests the states for the disk are made, a layer at a time, a request taken between layers:
            // made after a reply, one held the next request back while its rows were copied, 2 s of an agent's step
            // at 26,000 tokens)
            // (an incognito request's state unused for long enough: wiped, waiting no longer than that)
            if self.private_session.is_some() && self.private_at.elapsed() >= crate::engines::job::INCOGNITO_KEPT { self.forget_state(); }
            let mut job = if self.unsaved.is_empty() && self.building.is_none() {
                match self.private_session.as_ref().map(|_| crate::engines::job::INCOGNITO_KEPT.saturating_sub(self.private_at.elapsed())) {
                    Some(left) => match jobs.recv_timeout(left) { Ok(job) => job, Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue, Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break },
                    None => match jobs.recv() { Ok(job) => job, Err(_) => break },
                }
            } else {
                match jobs.try_recv() {
                    Ok(job) => job,
                    Err(std::sync::mpsc::TryRecvError::Empty) => { self.save_guarded(); continue; }
                    // (the engine let go: what it had to write, written first)
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => { while self.save_guarded() {} break; }
                }
            };
            if let Some(live) = job.live.take() {
                self.converse(live.into_inner().unwrap_or_else(|p| p.into_inner()));
                continue;
            }
            // The end of an incognito session: wipe what is held of it.
            if job.wipe {
                if self.private_session.as_ref().is_some_and(|s| *s == job.session) { self.forget_state(); }
                let _ = job.events.send(Event::Done { finish: Finish::Stop, completion_tokens: 0 });
                continue;
            }
            // A session's private state is reused by that session only: anything
            // else wipes it first.
            if self.private_session.as_ref().is_some_and(|s| !(job.forget && *s == job.session)) {
                self.forget_state();
            }
            self.replying = false;
            let mut result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.generate(&job)));
            let no_room = |r: &std::thread::Result<Result<(), String>>| r.as_ref().is_err_and(|p| ggml_rs::chain::no_room(p.as_ref()));
            // (the positions the run needed when it found no room: the prompt, or as far as its reply had gone)
            let needed = self.kv.len.max(job.prompt.len()) + 1;
            // A GPU that had no room while the prompt was read (no word of the reply sent): what the model keeps on it
            // between requests let go, its cache's copy too, and the request run once more from the start. Left as it
            // was, every request after failed the same way until the engine was started again.
            if no_room(&result) && !self.replying {
                if self.log { eprintln!("  Qwen: the GPU had no room for this request; what the model keeps there between requests let go, and the request run again"); }
                self.kv.reset(); self.covered.clear(); self.checkpoints.clear();
                self.model.let_go_of_spare(true);
                result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.generate(&job)));
            }
            // Still no room, or none partway through the reply: the conversation is longer than its cache's copy has room
            // for on the GPUs beside what else is on them now (another program's, the screen's). Said as a prompt past
            // the context is, the context what the copy held before it had to grow (it grows to a power of two), so that
            // OAIY's Agent takes that as its window, compacts its conversation and goes on. It was "native Qwen inference
            // failed", and the run ended there.
            let past = no_room(&result).then(|| crate::api::no_room_context(needed, crate::models::device_rows(needed) / 2));
            if let (Some(said), true) = (&past, self.log) { eprintln!("  Qwen: {said}"); }
            // (a picture's prompt keeps vectors of its own on the GPU: let go, for the text prompts that come after)
            if !job.images.is_empty() || result.is_err() {
                self.model.let_go_of_spare(result.is_err());
            }
            let error = match result { Ok(Ok(())) => None, Ok(Err(e)) => Some(e), Err(_) => Some(past.unwrap_or_else(|| "native Qwen inference failed".into())) };
            if let Some(e) = error {
                let keep_kv = (e.starts_with("tool_contract_error:") || e.starts_with("generation_repetition:"))
                    && self.kv.len == self.covered.len();
                if !keep_kv {
                    self.kv.reset();
                    self.covered.clear();
                    self.checkpoints.clear();
                }
                let _ = job.events.send(Event::Error(e));
            }
            if job.forget {
                // An incognito request keeps its state for the next incognito request of
                // its session (of none, where it named none), in memory only (nothing of
                // it goes to disk), wiped past INCOGNITO_KEPT unused.
                self.private_session = Some(job.session.clone());
                self.private_at = std::time::Instant::now();
            }
        }
    }

    /// The model run once before the first request, on tokens of no meaning, and what that left let go
    /// (OAIY_NO_WARMUP: not). A chained model's kernels are made as each first runs (a shader compiled, a pipeline
    /// built), so a server's first request paid for them: the 27B's first 15.6K-token prompt took 7.6 s where the
    /// next took 6.3, its first reply ran at 62.6 tokens a second where 67.5. llama.cpp's server runs its model once
    /// at load too.
    fn warm_up(&mut self) {
        if std::env::var_os("OAIY_NO_WARMUP").is_some() || !self.model.warms() {
            return;
        }
        let clock = std::time::Instant::now();
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.warm()));
        self.kv.reset();
        self.covered.clear();
        self.checkpoints.clear();
        if self.log {
            eprintln!("  Qwen warm-up: {:.2}s{}", clock.elapsed().as_secs_f64(), if matches!(ran, Ok(Ok(()))) { "" } else { " (not all of it ran)" });
        }
    }

    /// [`Self::warm_up`]'s run: two of a prompt's chunks as a prompt's go, a decode step (its token picked on the GPU
    /// and its logits read), and, a model that drafts, a round of drafts and a check of each size both ways, undone.
    fn warm(&mut self) -> Result<(), String> {
        let hybrid = &self.model;
        let rows = hybrid.prompt_rows();
        if self.kv.max_len < 2 * rows + 64 {
            return Ok(());
        }
        let token = |i: usize| 1000 + (i as u32 * 7919) % 20000;
        let prompt: Vec<u32> = (0..2 * rows).map(token).collect();
        let spans = [(0, rows), (rows, 2 * rows)];
        if hybrid.pipelines() {
            let chunks = spans.iter().map(|&(a, b)| Ok((&prompt[a..b], hybrid.embed(&prompt[a..b])?))).collect::<Result<Vec<(&[u32], Tensor)>, String>>()?;
            hybrid.forward_chunks(&chunks, &mut self.kv, &mut |_: usize| {})?;
        } else {
            for (a, b) in spans {
                let embeds = hybrid.embed(&prompt[a..b])?;
                hybrid.forward(&prompt[a..b], embeds, &mut self.kv, None)?;
            }
        }
        let next = token(2 * rows);
        let _ = hybrid.step_pick(next, &mut self.kv);
        let embeds = hybrid.embed(&[next])?;
        hybrid.forward(&[next], embeds, &mut self.kv, None)?;
        if hybrid.drafts() {
            let window = hybrid.draft_window().min(prompt.len());
            let recent: Vec<u32> = prompt[prompt.len() - window..].iter().copied().chain([next]).collect();
            let _ = hybrid.draft(&self.kv, &recent, drafts_most());
            for n in 2..=1 + drafts_most() {
                let checked: Vec<u32> = (0..n).map(|i| token(3 * rows + i)).collect();
                if hybrid.check_picks(&checked, &mut self.kv).is_some() {
                    hybrid.rollback(&mut self.kv, n, 1);
                }
                if hybrid.check(&checked, &mut self.kv).is_some() {
                    hybrid.rollback(&mut self.kv, n, 1);
                }
            }
        }
        Ok(())
    }

    /// Forget everything held of a private request or session. Whatever was set aside in RAM
    /// goes too: the engine holds nothing afterwards, as it never did (the states set aside are
    /// never a private session's, but an incognito request ends with an empty engine).
    fn forget_state(&mut self) {
        self.unsaved.clear();
        self.building = None;
        self.kv.reset();
        self.covered.clear();
        self.checkpoints.clear();
        self.vision_cache.clear();
        self.parking.clear();
        self.aside = None;
        self.private_session = None;
    }

    /// A dense Llama's conversation set aside or brought back for `keys` ([`Hybrid::sets_aside`]): the one set aside
    /// comes back where it saves [`park::MIN_TOKENS`] or more and [`park::MIN_GAIN`] more than the live one (which then
    /// is the one set aside); else the live one is set aside where `keys` share less than half of it and the host has
    /// room to keep it, its place taken by the one set aside before (its cache let go of, its buffers reused). Nothing
    /// is copied: the GPU's copy of the cache is made again from the host's at the next run (its owner is another
    /// cache). An agent's sub-agent, a title or a summary between two of its steps had its 27,000 tokens read again,
    /// 51 s on Nanbeige4.3's 33B; brought back, they are sent to the GPUs again in about a second.
    fn aside_for(&mut self, keys: &[u64]) -> &'static str {
        let reuse = |covered: &[u64], checkpoints: &[(Vec<u64>, RecurrentSnapshot, bool)]| park::reusable(covered, checkpoints.iter().map(|(k, _, _)| k.as_slice()), keys);
        let live = reuse(&self.covered, &self.checkpoints);
        if let Some(a) = self.aside.as_mut() {
            let back = reuse(&a.covered, &a.checkpoints);
            if back >= park::MIN_TOKENS && back >= live.saturating_add(park::MIN_GAIN) {
                std::mem::swap(&mut self.kv, &mut a.kv);
                std::mem::swap(&mut self.covered, &mut a.covered);
                std::mem::swap(&mut self.checkpoints, &mut a.checkpoints);
                if self.log { eprintln!("  Qwen aside: the conversation set aside goes on ({} tokens), the live one ({} tokens) set aside", self.covered.len(), a.covered.len()); }
                return "aside";
            }
        }
        let held = self.covered.len();
        if held < park::MIN_TOKENS || !park::worth_parking(held, live) || self.kv.len != held {
            return "";
        }
        // (room on the host for it besides what the next conversation grows to: its own bytes and 8 GB more free)
        let bytes: usize = self.kv.k.iter().chain(&self.kv.v).map(|t| 4 * t.numel()).sum();
        #[cfg(feature = "webgpu")]
        if ggml_rs_wgpu::host_memory().is_some_and(|(free, _)| free < bytes + (8 << 30)) {
            if self.log { eprintln!("  Qwen aside skipped: {held} tokens ({:.1} GB) and too little of the host's memory free", bytes as f64 / 1e9); }
            return "";
        }
        let fresh = match self.aside.take() {
            Some(a) => {
                let mut kv = a.kv;
                kv.reset();
                kv
            }
            None => self.model.new_kv_cache(self.kv.max_len),
        };
        let kv = std::mem::replace(&mut self.kv, fresh);
        self.aside = Some(Aside { kv, covered: std::mem::take(&mut self.covered), checkpoints: std::mem::take(&mut self.checkpoints) });
        if self.log { eprintln!("  Qwen aside: {held} tokens ({:.1} GB) set aside for this conversation", bytes as f64 / 1e9); }
        "set aside"
    }
    fn generate(&mut self, job: &Job) -> Result<(), String> {
        if job.prompt.is_empty() { return Err("empty Qwen prompt".into()); }
        let (positions, mut next_position) = positions(job, self.minicpmv.as_ref())?;
        let mut keys: Vec<_> = job.prompt.iter().map(|&t| t as u64).collect();
        for image in &job.images { for (offset,k) in keys[image.start..image.start+image.prep.n_tokens()].iter_mut().enumerate() { *k = image.hash.rotate_left(17) ^ (offset as u64) ^ (1<<63); } }
        // (checkpoints a cancelled or failed request left on their device: to the host before anything is set aside)
        let device = self.model.qwen35().map(|m| &m.backend);
        for (_, snap, _) in &mut self.checkpoints {
            snap.settle(&self.kv, device);
        }
        let cache_clock = std::time::Instant::now();
        // Flash-Next: a conversation set aside in RAM that this prompt continues comes back
        // first (the live one is set aside in its place), and the cache logic below goes on from
        // it as from any live state. A big live state that this prompt shares little with is set
        // aside too, now, while all its checkpoints are there: the logic below drops the ones the
        // prompt does not share. An incognito request neither takes from the RAM nor gives to it.
        if job.forget && self.private_session.is_none() {
            self.aside = None;
        }
        let same_private_session = job.forget
            && job.session.is_some()
            && self.private_session.as_ref() == Some(&job.session);
        let aside = if (!job.forget || same_private_session) && self.model.sets_aside() {
            self.aside_for(&keys)
        } else {
            ""
        };
        let swapped = !job.forget && self.parking.swap_in(Held { kv: &mut self.kv, covered: &mut self.covered, checkpoints: &mut self.checkpoints, private: self.private_session.is_some() }, &keys);
        if !job.forget {
            self.parking.park_displaced(Held { kv: &mut self.kv, covered: &mut self.covered, checkpoints: &mut self.checkpoints, private: self.private_session.is_some() }, &keys);
        }
        let hybrid = &self.model;
        // Checkpoints and disk states are the Qwen3.5 hybrid's (Flash-Next continues from memory only).
        let model = hybrid.qwen35();
        let tok_ref = hybrid.tokenizer()?;
        let stops = checkpoint_positions(&job.prompt, tok_ref.token_id("<|im_start|>"));
        // Qwen4 prepends a short `<|im_start|>system\nReasoning effort is set to ...` control turn
        // before any user-supplied system prompt; when a second leading system turn is present,
        // protect its end (`stops[1]`) as `base` so LRU eviction preserves the real system prompt.
        let sys_prefix = tok_ref.encode("<|im_start|>system\n", false).ok();
        let base_stop = match (stops.first().copied(), stops.get(1).copied(), sys_prefix.as_deref()) {
            (Some(s0), Some(s1), Some(pfx)) if !pfx.is_empty() && job.prompt.get(s0..).is_some_and(|rest| rest.starts_with(pfx)) => Some(s1),
            (first, _, _) => first,
        };
        let to_disk = disk_positions(&stops, keys.len());
        let common = self.covered.iter().zip(&keys).take_while(|(a,b)| a==b).count();
        // An attention suffix overwritten by a different branch cannot support
        // a recurrent-only checkpoint, even if a later request matches its keys.
        self.checkpoints.retain(|(saved,_,_)| saved.len() <= common && keys.starts_with(saved));
        let mut start = if common == self.covered.len() && common < keys.len() { common } else { 0 };
        let mut source = if start > 0 { "memory" } else { "none" };
        if let Some((saved, snap, _)) = self.checkpoints.iter().filter(|(saved, _, _)|
            saved.len() > start && saved.len() < keys.len() && keys.starts_with(saved)
        ).max_by_key(|(saved, _, _)| saved.len()) {
            match model {
                Some(model) => snap.restore(&mut self.kv, common, &model.attention_layers, model.ssm_cfg, model.backend.as_ref())?,
                None => snap.restore_slots(&mut self.kv, common)?,
            }
            self.covered = saved.clone(); start = saved.len(); source = "checkpoint";
            self.checkpoints.retain(|(saved,_,_)| saved.len() <= start);
        }
        // Persist images only when the caller identifies both the projector and
        // preprocessing version. The prompt keys also include the image bytes.
        // The text before a prompt's first picture is text like any other (a
        // picture-reviewing step's long instructions): its state comes from
        // the disk whatever follows it.
        let text_until = text_until(job, self.image_disk_cache, keys.len());
        if let Some(model) = model.filter(|_| text_until > 0) {
            if let Some((saved, snap)) = self.disk.as_mut().and_then(|d| d.load_best(&keys, text_until.min(keys.len()-1), start, self.log)) {
                match snap.restore(&mut self.kv, &model.attention_layers, model.ssm_cfg, model.backend.as_ref()) {
                    Ok(()) => {
                        // A disk restore replaces the attention buffers. Even
                        // matching token keys may have different rounding from
                        // another batching history, so old recurrent-only states
                        // must not be mixed with this attention snapshot.
                        self.checkpoints.clear();
                        self.checkpoints.push((saved.clone(), RecurrentSnapshot::from_snapshot(&snap), base_stop == Some(snap.pos)));
                        self.covered = saved; start = snap.pos; source = "disk";
                    }
                    Err(e) => { if self.log { eprintln!("Qwen checkpoint skipped: {e}"); } }
                }
            }
        }
        // Qwen3.8-Flash-Next's, a whole state of its cache's slots: text before the first image shares sequential
        // text positions and can restore from disk; post-image MRoPE positions are not keyed yet.
        let flash_until = self::text_until(job, false, keys.len());
        if let Some(rows) = hybrid.row_slots().filter(|_| model.is_none() && flash_until > 0) {
            if let Some((saved, snap)) = self.disk.as_mut().and_then(|d| d.load_best(&keys, flash_until.min(keys.len()-1), start, self.log)) {
                match snap.restore_whole(&mut self.kv, &rows) {
                    Ok(()) => {
                        // (as above: the attention's rows are the disk's now, so no older checkpoint goes with them)
                        self.checkpoints.clear();
                        self.checkpoints.push((saved.clone(), RecurrentSnapshot::from_snapshot(&snap), base_stop == Some(snap.pos)));
                        self.covered = saved; start = snap.pos; source = "disk";
                    }
                    Err(e) => { if self.log { eprintln!("Qwen checkpoint skipped: {e}"); } }
                }
            }
        }
        // What came back from RAM is not "memory" or a checkpoint of this process's own making.
        if swapped && start > 0 { source = "ram"; }
        if aside == "aside" && start > 0 { source = "aside"; }
        if start == 0 { self.kv.reset(); self.covered.clear(); self.checkpoints.clear(); }
        let _ = job.events.send(Event::CacheReuse { cached: start, source, common });
        if self.log { eprintln!("  Qwen cache: {start}/{} tokens from {source} (common {common}) in {:.3}s", keys.len(), cache_clock.elapsed().as_secs_f64()); }
        let total = keys.len()-start;
        // (the prompt's length, for the devices' copies of the attention cache: room for it made once)
        self.kv.expect = keys.len();
        let _ = job.events.send(Event::Progress { done: 0, total });
        #[cfg(feature = "webgpu")]
        let cold_at_start = ggml_rs_wgpu::quant::moe::cached_experts();
        #[cfg(feature = "webgpu")]
        let tiered_at_start = ggml_rs_wgpu::exl3::tiered_experts();
        #[cfg(feature = "webgpu")]
        let scratch_at_start = ggml_rs_wgpu::scratch_made();
        let clock = std::time::Instant::now();
        let mut soft = Vec::new();
        for image in &job.images {
            if image.start + image.prep.n_tokens() <= start { continue; }
            if job.cancel.load(Ordering::Relaxed) { return Ok(()); }
            let (t, ds) = if let Some((_, t, ds)) = (!job.forget)
                .then(|| self.vision_cache.iter().find(|(hash, _, _)| *hash == image.hash))
                .flatten()
            {
                (t.clone(), ds.clone())
            } else {
                let (ImagePrep::Qwen { pixels, .. } | ImagePrep::MiniCpmV { pixels, .. }) = &image.prep else { return Err("wrong image format for Qwen".into()); };
                let (t, ds) = self.projector.as_ref().ok_or("Qwen vision projector is not configured")?.forward_deepstack(pixels).map_err(|e| e.to_string())?;
                let (t, ds): (Tensor, Vec<Tensor>) = (t.to_host(), ds.into_iter().map(|d| d.to_host()).collect());
                if !job.forget {
                    self.vision_cache.push_back((image.hash, t.clone(), ds.clone()));
                    while self.vision_cache.len() > 8 { self.vision_cache.pop_front(); }
                }
                (t, ds)
            };
            soft.push((image.start,t,ds));
        }
        let mut logits = None;
        let mut pos = start;
        // (OAIY_PREFILL_LOG: each run's rows and time, its embedding's and its checkpoint's)
        let said = std::env::var_os("OAIY_PREFILL_LOG").is_some();
        while pos < keys.len() {
            if job.cancel.load(Ordering::Relaxed) { return Ok(()); }
            let (from, began) = (pos, std::time::Instant::now());
            // a text prompt's chunks up to the next checkpoint together, where the model runs them so (some at a time,
            // between cancellations' looks)
            // (text after pictures the cache holds already goes that way too, at its positions: a dense hybrid's; a
            // picture still to be read, or another model's text after one, goes a chunk at a time below)
            let placed = !job.images.is_empty();
            let cached = job.images.iter().all(|image| image.start + image.prep.n_tokens() <= pos);
            if hybrid.pipelines() && (!placed || (cached && hybrid.qwen35().is_some())) {
                // the checkpoints this run would reach that are not kept yet: kept from inside it where the model can
                // (its states copied as the run goes: a prompt's last two, before the assistant's header and before
                // its last token, were a run of 6 rows and a run of 1 of their own), else a run's end each as before
                // (the disk's whole states are made from them once the reply is out: `Snapshot::from_checkpoint`)
                let far = (pos + hybrid.run_rows()).min(keys.len());
                let due: Vec<usize> = stops.iter().copied().filter(|&s| s > pos && s <= far && !self.checkpoints.iter().any(|(saved, _, _)| saved == &keys[..s])).collect();
                let inside = !due.is_empty() && self.kv.len == pos && hybrid.can_tap(far - pos, &self.kv, &due.iter().map(|s| s - pos).collect::<Vec<_>>());
                let stop = if inside { far } else { stops.iter().copied().find(|&s| s > pos).unwrap_or(keys.len()).min(keys.len()).min(pos + hybrid.run_rows()) };
                let rows = hybrid.prompt_rows();
                let spans: Vec<(usize, usize)> = (pos..stop).step_by(rows).map(|a| (a, (a + rows).min(stop))).collect();
                // (a dense hybrid's chunks' embeddings on every core: its table's rows, 16 ms a run of 3,150 on one)
                let embeds = if hybrid.qwen35().is_some() {
                    use rayon::prelude::*;
                    spans.par_iter().map(|&(a, b)| hybrid.embed(&job.prompt[a..b])).collect::<Result<Vec<_>, _>>()?
                } else {
                    spans.iter().map(|&(a, b)| hybrid.embed(&job.prompt[a..b])).collect::<Result<Vec<_>, _>>()?
                };
                if said { eprintln!("  prefill: {} rows embedded in {:.1} ms", stop - pos, began.elapsed().as_secs_f64() * 1e3); }
                let chunks: Vec<(&[u32], Tensor)> = spans.iter().zip(embeds).map(|(&(a, b), e)| (&job.prompt[a..b], e)).collect();
                let events = &job.events;
                let mut done = |i: usize| { let _ = events.send(Event::Progress { done: spans[i].1 - start, total }); };
                let taps: Vec<usize> = if inside { due.iter().map(|s| s - pos).collect() } else { Vec::new() };
                if placed {
                    let (out, kept) = hybrid.forward_chunks_at(&chunks, &mut self.kv, &mut done, &taps, &positions[pos..stop])?;
                    logits = Some(out);
                    for tap in kept {
                        if self.log { eprintln!("  Qwen checkpoint: {} tokens; from inside the run (after a picture)", tap.at); }
                        let base = base_stop == Some(tap.at);
                        self.checkpoints.push((keys[..tap.at].to_vec(), RecurrentSnapshot::tapped(tap.at, tap.states, tap.convs), base));
                        trim_checkpoints(&mut self.checkpoints);
                    }
                } else if inside {
                    let (out, kept) = hybrid.forward_chunks_tapped(&chunks, &mut self.kv, &mut done, &taps)?;
                    logits = Some(out);
                    for tap in kept {
                        if self.log { eprintln!("  Qwen checkpoint: {} tokens; from inside the run", tap.at); }
                        let base = base_stop == Some(tap.at);
                        self.checkpoints.push((keys[..tap.at].to_vec(), RecurrentSnapshot::tapped(tap.at, tap.states, tap.convs), base));
                        trim_checkpoints(&mut self.checkpoints);
                    }
                } else {
                    logits = Some(hybrid.forward_chunks(&chunks, &mut self.kv, &mut done)?);
                }
                self.covered.extend_from_slice(&keys[pos..stop]);
                pos = stop;
            } else {
                // (the model's own chunk where it has one: Flash-Next's on one card, which runs no pipeline)
                let end = (pos + hybrid.prompt_rows()).min(keys.len()).min(stops.iter().copied().find(|&s| s > pos).unwrap_or(keys.len()));
                let mut embeds = hybrid.embed(&job.prompt[pos..end])?;
                let width = hybrid.width();
                // (Qwen3-VL's DeepStack: each merger's tokens at the pictures' rows of the chunk, zero elsewhere)
                let layers = soft.iter().filter(|(at, t, _)| *at < end && at + t.dim(0) > pos).map(|(_, _, ds)| ds.len()).max().unwrap_or(0);
                let mut deepstack = vec![vec![0f32; (end - pos) * width]; layers];
                for (at,t,ds) in &soft {
                    let from = pos.max(*at); let to = end.min(*at+t.dim(0));
                    if from < to {
                        embeds.data_mut()[(from-pos)*width..(to-pos)*width].copy_from_slice(&t.data()[(from-at)*width..(to-at)*width]);
                        for (rows, d) in deepstack.iter_mut().zip(ds) {
                            rows[(from-pos)*width..(to-pos)*width].copy_from_slice(&d.data()[(from-at)*width..(to-at)*width]);
                        }
                    }
                }
                let out = hybrid.forward_deepstack(&job.prompt[pos..end], embeds, &mut self.kv, (!job.images.is_empty()).then_some(&positions[pos..end]), &deepstack)?;
                logits = Some(out);
                self.covered.extend_from_slice(&keys[pos..end]);
                let _ = job.events.send(Event::Progress { done: end-start, total });
                pos = end;
            }
            if said { eprintln!("  prefill: rows {from}..{pos} in {:.1} ms", began.elapsed().as_secs_f64() * 1e3); }
            let began = std::time::Instant::now();
            if stops.contains(&pos) && !self.checkpoints.iter().any(|(saved, _, _)| saved == &keys[..pos]) {
                if self.log { eprintln!("  Qwen checkpoint: {pos} tokens; disk={}", self.disk.is_some()); }
                let base = base_stop == Some(pos);
                // (the disk's state of it is made once the reply is out, from this and the attention cache)
                let snap = RecurrentSnapshot::capture_later(&self.kv, model.map(|m| &m.backend));
                self.checkpoints.push((keys[..pos].to_vec(), snap, base));
                // Keep the system prefix plus recent conversation boundaries.
                // Host storage avoids competing with media for VRAM.
                trim_checkpoints(&mut self.checkpoints);
                if said { eprintln!("  prefill: the checkpoint at {pos} in {:.1} ms", began.elapsed().as_secs_f64() * 1e3); }
            }
        }
        let prefill_secs = clock.elapsed().as_secs_f64();
        let _ = job.events.send(Event::Prefilled { cached: start });
        let decode_clock = std::time::Instant::now();
        let tok = hybrid.tokenizer()?;
        let eos = tok.token_id("<|im_end|>").ok_or("Qwen tokenizer lacks im_end")?;
        let think_end = tok.token_id("</think>");
        // The reply's thought is open where the prompt's last `<think>` has no `</think>` after it.
        let think_start = tok.token_id("<think>");
        let opened = job.prompt.iter().rposition(|&t| Some(t) == think_start);
        let mut in_thought = opened.is_some_and(|at| !job.prompt[at..].iter().any(|&t| Some(t) == think_end));
        // A budget counts a thought the prompt opened. A reply that opens none (Qwen3-VL's template opens none, whatever
        // the mode) is no thought, and is never cut: the closing words and the tag would be written into its answer.
        let mut thinking = job.think_budget.is_some() && in_thought;
        // Whether the reply has had its thought (the prompt's, or one the model opened itself): a reply has one.
        let mut thought_seen = in_thought;
        let last_turn_start = job.prompt.iter().rposition(|&t| t == eos).map_or(0, |p| p + 1);
        let mut thought_closed = opened.is_some_and(|at| at >= last_turn_start) && !in_thought;
        let mut seen_output = false;
        // At the budget: the closing words (the job's `think_closing`) and then `</think>`, one a step, in place of what the
        // model would say; `closing` holds what is still to come of them.
        let mut closing: std::collections::VecDeque<u32> = Default::default();
        let mut closed = false;
        let mut generated = Vec::new(); let mut think_used = 0usize;
        let mut decoded = String::with_capacity(4096);
        let mut utf8_pending: Vec<u8> = Vec::with_capacity(8);
        let mut stream = NativeStream::with_thinking(self.calls, in_thought);
        if thought_closed {
            stream.thought_closed = true;
        }
        // The reply's prose (past its thought, outside its tool calls, where code rightly repeats): its recent tokens,
        // for its repeat, presence and frequency penalties (`crate::engines::job::penalize_reply`).
        let (mut in_call, mut prose) = (false, std::collections::VecDeque::<u32>::new());
        let open_tag = self.calls.open().0;
        let close = match self.calls {
            Calls::Qwen => "</tool_call>",
            Calls::Lfm2 => crate::engines::lfm2::CALL_END,
            Calls::MiniCpm5 => crate::engines::minicpm5::CALL_END,
        };
        let call_overlap = open_tag.len().max(close.len());
        let mut rng = job.sampling.seed ^ 0x9E3779B97F4A7C15;
        // (OAIY_CHAIN_PROFILE: the prompt's kernels said here, the reply's alone after)
        #[cfg(feature = "webgpu")]
        let profiled = self.log && std::env::var_os("OAIY_CHAIN_PROFILE").is_some();
        #[cfg(feature = "webgpu")]
        if profiled {
            let kernels = ggml_rs_wgpu::profile::take_kernels();
            eprintln!("  Qwen kernels: the prompt's {:.1} ms of the GPU's in {} dispatches (each timed in a pass of its own)", kernels.iter().map(|k| k.1).sum::<f64>(), kernels.iter().map(|k| k.2 as u64).sum::<u64>());
            for (name, ms, count) in kernels.iter().take(24) {
                eprintln!("    {name:<34} {ms:>9.2} ms {count:>7}");
            }
        }
        // (a card holding only some of a layer's experts: what it read from the host's memory and brought in, for
        // the request's line)
        #[cfg(feature = "webgpu")]
        let (cold_before, cold_prompt) = (cold_at_start, ggml_rs_wgpu::quant::moe::cached_experts());
        #[cfg(feature = "webgpu")]
        let (tiered_before, tiered_prompt) = (tiered_at_start, ggml_rs_wgpu::exl3::tiered_experts());
        #[cfg(feature = "webgpu")]
        let scratch_prompt = ggml_rs_wgpu::scratch_made();
        let mut logits = Row::Logits(logits.unwrap());
        // (a greedy request's rows: the token alone where the model picks it on its GPU, megabytes of logits a check
        // not read back)
        let greedy = job.sampling.temperature <= 0.0
            && job.images.is_empty()
            && !crate::engines::job::penalizes(&job.sampling)
            && !top_log();
        let mut finish = Finish::Length;
        // Where decoding's time goes, for the log: sampling, the text (decode and stream), the model.
        let (mut t_sample, mut t_text, mut t_model) = (0f64, 0f64, 0f64);
        // Drafting (a model with its multi-token-prediction layer, chained: a Qwen3.5 GGUF's, Flash-Next's; text only):
        // each token sampled is run with the drafts after it in one check, and while the sampler picks what was drafted
        // its logits are the check's (sampling the model's distribution and taking a draft only where it is the token
        // sampled is that distribution's sampling still); where it picks another, the check's rows from there are undone.
        let drafter = (job.images.is_empty() && hybrid.drafts()).then_some(hybrid);
        // (drafts looked up in the conversation, a dense Llama's: [`LOOKUP_DRAFTS`] a check, [`lookup_most`] after a
        // check all of whose drafts were taken (a copy going on), back to the first once one is not)
        let looks_up = hybrid.looks_up();
        let (mut lookup_k, mut last_check) = (LOOKUP_DRAFTS.min(lookup_most()), None::<(usize, usize)>);
        let mut pending: std::collections::VecDeque<(u32, Row)> = Default::default();
        let (mut check_rows, mut drafts_checked, mut drafts_taken) = (0usize, 0usize, 0usize);
        // (for the log: the checks made and their rows, the time making drafts, in checks, and undoing rows)
        let (mut checks, mut rows_checked, mut t_draft, mut t_check, mut t_undo) = (0usize, 0usize, 0f64, 0f64, 0f64);
        // (OAIY_DECODE_LOG: the model's time at every fiftieth token)
        let mut by_fifty: Vec<f64> = Vec::new();
        let (mut cycles, mut turned) = (crate::guards::repetition::CycleGuard::default(), 0usize);
        self.replying = true;
        let mut cancelled = false;
        while generated.len() < job.max_tokens && self.kv.len.saturating_sub(pending.len()) < self.kv.max_len {
            if job.cancel.load(Ordering::Relaxed) {
                cancelled = true;
                break;
            }
            let clock = std::time::Instant::now();
            let in_prose = !in_thought && !in_call && crate::engines::job::penalizes(&job.sampling);
            let mask_eos = thought_seen && !in_thought && !seen_output && !thinking;
            let mask_rethink = thought_closed && think_start.is_some();
            let mut next = match &logits {
                Row::Logits(l) if in_prose || mask_eos || mask_rethink => {
                    let mut adjusted = l.data().to_vec();
                    if in_prose {
                        crate::engines::job::penalize_reply(&mut adjusted, &prose, &job.sampling);
                    }
                    if mask_eos {
                        if let Some(x) = adjusted.get_mut(eos as usize) { *x = f32::NEG_INFINITY; }
                        if let Some(te) = tok.eos().and_then(|id| adjusted.get_mut(id as usize)) { *te = f32::NEG_INFINITY; }
                    }
                    if mask_rethink {
                        if let Some(ts) = think_start.and_then(|id| adjusted.get_mut(id as usize)) { *ts = f32::NEG_INFINITY; }
                    }
                    if adjusted.iter().any(|v| v.is_finite()) {
                        sample(&adjusted, &job.sampling, &mut rng)
                    } else {
                        logits.sample(&job.sampling, &mut rng)
                    }
                }
                _ => logits.sample(&job.sampling, &mut rng),
            };
            // A run that repeats without end (a list's same item again and again): the model picks another token
            // than the run's next, at the run's comma or line end where it has one (a list's place to close) and
            // anywhere once a whole turn has passed with none. Each time halves what the next run is let be. A reply
            // turned so `TURNS` times is stopped. A greedy request's rows near a run's limit are read back whole
            // (`CycleGuard::near`, below), so it is turned as another is; one whose row is still the model's pick
            // alone (no other token to take) is stopped. A long block written again whole (a file's second copy in
            // the call that writes it) is stopped at once: turned, the copy would stay in the file. So is any run in a
            // tool call: turned, the call closed with the run in what it wrote (a 33B with its thinking off wrote
            // `dirs.indexOf(` 513 times into a file, was turned, closed the call and saved the file so, then wrote the
            // file again into the same run). A short run that opens more than it closes (`f(f(f(`) is one after 32
            // turns (`CycleGuard::nested`), where its run's own limit is far longer. Stopped, the reply says what it
            // repeated (`repetition::stopped`), which OAIY's Agent tells the model.
            let opens = |turn: &[u32]| crate::guards::repetition::opens_more(&tok.decode(turn));
            let found = if self.cycles { cycles.over(next, turned).or_else(|| cycles.nested(next, opens)) } else { None };
            if let Some(cycle) = found {
                if in_call || cycle.whole() || cycle.past >= cycle.period || tok.decode(&[next]).contains([',', ';', '\n']) {
                    let other = if turned < TURNS && !cycle.whole() && !in_call { logits.sample_but(next, &job.sampling, &mut rng) } else { None };
                    let Some(other) = other else {
                        if let (Some(m), false) = (drafter, pending.is_empty()) { m.rollback(&mut self.kv, check_rows, check_rows - pending.len()); }
                        // (the run's first copy, as it began: `f(` and not `(f`, `{"key":"ArrowRight"},` and not
                        // `Right"},{"key":"Arrow`, a file from its start; the run's `span - 1` tokens before `next` are
                        // all in `generated`)
                        let first = (generated.len() + 1).saturating_sub(cycle.span);
                        let turn = tok.decode(&generated[first..(first + cycle.period).min(generated.len())]);
                        if self.log { eprintln!("  Qwen: the reply repeated the same {} tokens for {} tokens{}: stopped", cycle.period, cycle.span, if in_call { " in a tool call" } else { "" }); }
                        return Err(crate::guards::repetition::stopped(cycle, &turn, in_call));
                    };
                    turned += 1;
                    if self.log { eprintln!("  Qwen: the reply repeated the same {} tokens for {} tokens: turned from it ({turned} of {TURNS})", cycle.period, cycle.span); }
                    next = other;
                }
            }
            t_sample += clock.elapsed().as_secs_f64();
            // (a closing word the engine wrote: not counted as the model's thought, which the tag after them ends)
            let mut written = false;
            if thinking {
                if let Some(word) = closing.pop_front() {
                    next = word;
                    written = Some(word) != think_end;
                } else if !closed && job.think_budget.is_some_and(|n| think_used >= n) {
                    if let Some(end) = think_end {
                        closed = true;
                        closing.extend(job.think_closing.iter().copied());
                        closing.push_back(end);
                        next = closing.pop_front().expect("the tag at least");
                        written = next != end;
                    }
                }
            }
            let stop = next == eos || Some(next) == tok.eos();
            // the check ran this token already where it is the next draft; else its rows from here on are undone.
            // If `next` closes thinking and the prefetched greedy pick after it is an empty EOS or reopened `<think>`,
            // roll back so the single-token step reads full logits and can mask it cleanly.
            let draft_ok = !matches!(
                pending.front(),
                Some((d, Row::Pick(p)))
                    if *d == next
                        && ((Some(*p) == think_start && (thought_closed || (Some(next) == think_end && thought_seen)))
                            || ((Some(next) == think_end || (thought_seen && !in_thought && !seen_output))
                                && (*p == eos || Some(*p) == tok.eos())))
            );
            let ran = !stop && draft_ok && pending.front().is_some_and(|(d, _)| *d == next);
            if !ran && !pending.is_empty() {
                let m = drafter.expect("drafts are a drafter's");
                let clock = std::time::Instant::now();
                m.rollback(&mut self.kv, check_rows, check_rows - pending.len());
                t_undo += clock.elapsed().as_secs_f64();
                pending.clear();
            }
            if stop { finish = Finish::Stop; break; }
            generated.push(next);
            cycles.push(next);
            if in_prose {
                prose.push_back(next);
                while prose.len() > job.sampling.repeat_last_n {
                    prose.pop_front();
                }
            }
            let just_closed_think = Some(next) == think_end && in_thought;
            if Some(next) == think_end {
                in_thought = false;
                if thought_seen {
                    thought_closed = true;
                }
            }
            let clock = std::time::Instant::now();
            let prev_len = decoded.len();
            // If greedy GPU `Row::Pick` emits `<think>` after thinking was already closed,
            // suppress forwarding the literal tag so downstream `StreamParser` cannot flip back to Reasoning.
            if !(thought_closed && Some(next) == think_start) {
                tok.decode_token_incremental(next, &mut utf8_pending, &mut decoded);
            }
            if !in_thought && !just_closed_think && !seen_output && decoded.len() > prev_len {
                if decoded[prev_len..].chars().any(|c| !c.is_whitespace()) {
                    seen_output = true;
                }
            }
            let delta = stream.push(&decoded, &job.tools, false)?;
            if !delta.is_empty() { let _ = job.events.send(Event::Text(delta)); }
            if !in_thought && decoded.len() > prev_len {
                if matches!(self.calls, Calls::Qwen | Calls::MiniCpm5) && !job.tools.is_empty() {
                    in_call = stream.call_start_at.is_some();
                } else {
                    let mut scan = prev_len.saturating_sub(call_overlap);
                    while scan > 0 && !decoded.is_char_boundary(scan) { scan -= 1; }
                    let tail = &decoded[scan..];
                    match (tail.rfind(open_tag), tail.rfind(close)) {
                        (Some(o), Some(c)) => in_call = o > c,
                        (Some(_), None) => in_call = true,
                        (None, Some(_)) => in_call = false,
                        (None, None) => {}
                    }
                }
            }
            if let Some((text,start)) = stream.tool_preview(&decoded)? {
                let _ = job.events.send(Event::ToolPreview { text, start });
            }
            if thinking {
                think_used += usize::from(!written);
                if Some(next)==think_end {
                    thinking=false;
                    let _ = job.events.send(Event::Thinking { used: think_used, budget: job.think_budget, done: true });
                }
            } else if !thought_seen && Some(next) == think_start {
                // A thought the model opens itself, where the prompt opened none: budgeted from its next token, as one the
                // prompt opens is (where the request has a budget). A `<think>` after the reply's thought is only a word.
                thought_seen = true;
                in_thought = true;
                thinking = job.think_budget.is_some();
            }
            if thinking && generated.len() % 16 == 0 { let _ = job.events.send(Event::Thinking { used: think_used, budget: job.think_budget, done: false }); }
            t_text += clock.elapsed().as_secs_f64();
            let clock = std::time::Instant::now();
            if ran {
                let (_, after) = pending.pop_front().expect("the draft just matched");
                logits = after;
                drafts_taken += 1;
            } else {
                // (a greedy request's next rows read back whole where a run nears its limit, for the guard to have
                // another token to take than the run's: the model's pick alone has none)
                // (not in a tool call, where a run is stopped and never turned: no other token is wanted there)
                let need_post_think_logits = !draft_ok || (thought_seen && !in_thought && !seen_output && !thinking);
                let pick = greedy
                    && !need_post_think_logits
                    && (in_call || !(self.cycles && (cycles.near(turned, 16) || cycles.nested_near(16, opens))));
                // its drafts, then the token and them in one check; else the token alone
                if let Some((at, asked)) = last_check.take().filter(|_| looks_up) {
                    lookup_k = if drafts_taken - at == asked { lookup_most() } else { LOOKUP_DRAFTS.min(lookup_most()) };
                }
                let most = |m: &Hybrid| if looks_up { lookup_k } else { m.drafts_most() };
                let checked = drafter.filter(|m| self.kv.len + 1 + most(m) <= self.kv.max_len).and_then(|m| {
                    let recent: Vec<u32> = self.covered[self.covered.len().saturating_sub(m.draft_window())..].iter().map(|&k| k as u32).chain([next]).collect();
                    // none the layer is sure enough of: a step of the token alone
                    let began = std::time::Instant::now();
                    let drafts = m.draft(&self.kv, &recent, most(m)).filter(|d| !d.is_empty());
                    t_draft += began.elapsed().as_secs_f64();
                    let drafts = drafts?;
                    let rows: Vec<u32> = std::iter::once(next).chain(drafts.iter().copied()).collect();
                    let began = std::time::Instant::now();
                    let picked = if pick { m.check_picks(&rows, &mut self.kv) } else { None };
                    let checked: Option<Vec<Row>> = match picked {
                        Some(tokens) => Some(tokens.into_iter().map(Row::Pick).collect()),
                        None => m.check(&rows, &mut self.kv).map(|l| l.into_iter().map(Row::Logits).collect()),
                    };
                    t_check += began.elapsed().as_secs_f64();
                    Some((drafts, checked?))
                });
                match checked {
                    Some((drafts, mut rows)) => {
                        last_check = Some((drafts_taken, drafts.len()));
                        check_rows = rows.len();
                        checks += 1;
                        rows_checked += check_rows;
                        drafts_checked += drafts.len();
                        logits = rows.remove(0);
                        pending = drafts.into_iter().zip(rows).collect();
                    }
                    None => {
                        logits = match if pick { hybrid.step_pick(next, &mut self.kv) } else { None } {
                            Some(token) => Row::Pick(token),
                            None => {
                                let embeds = hybrid.embed(&[next])?;
                                Row::Logits(hybrid.forward(&[next], embeds, &mut self.kv, (!job.images.is_empty()).then_some(&[[next_position;3]]))?)
                            }
                        };
                    }
                }
            }
            t_model += clock.elapsed().as_secs_f64();
            if generated.len() % 50 == 0 {
                by_fifty.push(t_model);
            }
            next_position += 1;
            self.covered.push(next as u64);
        }
        // a check's rows no token reached
        if let (Some(m), false) = (drafter, pending.is_empty()) {
            m.rollback(&mut self.kv, check_rows, check_rows - pending.len());
        }
        #[cfg(feature = "webgpu")]
        if profiled {
            let kernels = ggml_rs_wgpu::profile::take_kernels();
            eprintln!("  Qwen kernels: the reply's {:.1} ms of the GPU's in {} dispatches (each timed in a pass of its own)", kernels.iter().map(|k| k.1).sum::<f64>(), kernels.iter().map(|k| k.2 as u64).sum::<u64>());
            for (name, ms, count) in kernels.iter().take(48) {
                eprintln!("    {name:<34} {ms:>9.2} ms {count:>7}");
            }
        }
        if self.log && std::env::var_os("OAIY_DECODE_LOG").is_some() {
            let each: Vec<String> = by_fifty.iter().scan(0f64, |before, &t| { let d = t - *before; *before = t; Some(format!("{d:.3}")) }).collect();
            eprintln!("  Qwen decode: the model's seconds by fifties of tokens: {}", each.join(" "));
        }
        tokenizer::Tokenizer::flush_incremental(&mut utf8_pending, &mut decoded);
        let raw = &decoded;
        // The client is told what the model wrote, so a rejected call can be read
        // and fixed; the server log never holds it. Skip final tool-contract check when
        // cancelled early (client closed or stop string hit), but still send Done & settle checkpoints.
        let text = if cancelled {
            String::new()
        } else {
            stream.push(raw, &job.tools, true)
                .map_err(|e| format!("tool_contract_error: {e}; no tool from this batch was executed. The model wrote: {}", call_excerpt(raw, e.starts_with("unknown tool"))))?
        };
        if self.log { eprintln!("  Qwen: {} prompt tokens ({} cached) in {:.2}s; {} generated in {:.2}s (sampling {t_sample:.2}s, text {t_text:.2}s, model {t_model:.2}s){}", job.prompt.len(),start,prefill_secs,generated.len(),decode_clock.elapsed().as_secs_f64(), if drafts_checked > 0 { format!("; {drafts_taken} of {drafts_checked} drafts taken ({checks} checks of {rows_checked} rows {t_check:.2}s, drafting {t_draft:.2}s, undoing {t_undo:.2}s)") } else { String::new() }); }
        #[cfg(feature = "webgpu")]
        if self.log {
            let now = ggml_rs_wgpu::quant::moe::cached_experts();
            if now.0 > cold_before.0 {
                eprintln!("  Qwen experts: the prompt read {} from the host's memory and brought {} to the card, the reply {} and {}", cold_prompt.0 - cold_before.0, cold_prompt.1 - cold_before.1, now.0 - cold_prompt.0, now.1 - cold_prompt.1);
            }
            // (experts read as records, a GPU holding some: how many of the routings it held, what it took in, what was read)
            let t = ggml_rs_wgpu::exl3::tiered_experts();
            if t[0] + t[1] > tiered_before[0] + tiered_before[1] {
                let part = |a: [u64; 10], b: [u64; 10]| {
                    let (held, not) = (b[0] - a[0], b[1] - a[1]);
                    let s = |i: usize| (b[i] - a[i]) as f64 / 1e6;
                    format!("{:.1}% of {} routings held on the GPU, {} taken in, {} records read ({:.2} GB; {} read ahead used, {} not); reading {:.2} s, running {:.2} s, taking in {:.2} s", 100.0 * held as f64 / (held + not).max(1) as f64, held + not, b[2] - a[2], b[3] - a[3], (b[4] - a[4]) as f64 / 1e9, b[8] - a[8], b[9] - a[9], s(5), s(6), s(7))
                };
                eprintln!("  Qwen experts: the prompt {}; the reply {}", part(tiered_before, tiered_prompt), part(tiered_prompt, t));
            }
            // (scratch its recordings found none of in the pool: new memory, which the system zeroes as it gives it)
            let made = ggml_rs_wgpu::scratch_made();
            if made > scratch_at_start {
                eprintln!("  Qwen scratch: {} MiB made new for the prompt, {} for the reply", (scratch_prompt - scratch_at_start) >> 20, (made - scratch_prompt) >> 20);
            }
        }
        if !text.is_empty() { let _ = job.events.send(Event::Text(text)); }
        let _ = job.events.send(Event::Done { finish, completion_tokens: generated.len() });
        // the reply is out: this prompt's checkpoints' states, copied on their devices as it ran, to the host now
        let device = self.model.qwen35().map(|m| &m.backend);
        for (_, snap, _) in &mut self.checkpoints {
            snap.settle(&self.kv, device);
        }
        // and the disk's whole states of them, once the engine is idle (disk states are the Qwen3.5 hybrid's and
        // Flash-Next's, of text; memory checkpoints any model's): `save_unsaved`
        // (of a prompt with pictures, without the vision pipeline's own namespace: what is before the first, text,
        // as `text_until` was above)
        let stored = self.model.qwen35().is_some() || (self.model.row_slots().is_some() && job.images.is_empty());
        if let Some(disk) = self.disk.as_ref().filter(|_| stored && !job.forget) {
            for &at in to_disk.iter().filter(|&&at| at <= text_until) {
                let saved = keys[..at].to_vec();
                if !disk.has(&saved) && !self.unsaved.contains(&saved) {
                    self.unsaved.push(saved);
                }
            }
            // (the newest few: the conversation's latest, and its system prompt's)
            let extra = self.unsaved.len().saturating_sub(4);
            self.unsaved.drain(..extra);
        }
        Ok(())
    }

    /// [`Self::save_some`] as a request's run is, its panic caught: a step of a disk state runs between requests, in
    /// the model's own thread, and a panic there ended that thread (nothing starts it again), and every request
    /// after failed. A step that panics gives up the states still to make, and says so.
    fn save_guarded(&mut self) -> bool {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.save_some())) {
            Ok(more) => more,
            Err(_) => {
                eprintln!("  Qwen: making a prompt's state for the disk failed; the states still to make are not made");
                self.building = None;
                self.unsaved.clear();
                false
            }
        }
    }

    /// A step of the disk's states ([`QwenEngine::unsaved`]): the next attention layer of the one being made, or
    /// the newest still to make begun (where it is still what the cache holds: its rows up to there unchanged, and
    /// its checkpoint kept). Whether there is more to do.
    fn save_some(&mut self) -> bool {
        let Some(disk) = self.disk.as_mut() else { self.unsaved.clear(); self.building = None; return false };
        if let Some((saved, base, builder, began)) = &mut self.building {
            // (a request between steps that went on from it leaves its rows as they were; one that went back does not)
            if !self.covered.starts_with(saved) || builder.pos() > self.kv.len {
                self.building = None;
            } else if let Some(whole) = builder.step(&self.kv) {
                if self.log { eprintln!("  Qwen: the prompt's state at {} tokens made for the disk between requests in {:.2}s", saved.len(), began.elapsed().as_secs_f64()); }
                disk.save(std::mem::take(saved), Arc::new(whole), *base);
                self.building = None;
            }
            return self.building.is_some() || !self.unsaved.is_empty();
        }
        while let Some(saved) = self.unsaved.pop() {
            let at = saved.len();
            if disk.has(&saved) || !self.covered.starts_with(&saved) || at > self.kv.len {
                continue;
            }
            let Some((_, snap, base)) = self.checkpoints.iter().find(|(kept, _, _)| *kept == saved) else { continue };
            // (Qwen3.8-Flash-Next's: its cache's slots, the keys and values of those that hold them up to there)
            let (rows, backend) = match (self.model.qwen35(), self.model.row_slots()) {
                (Some(model), _) => (model.attention_layers.clone(), Arc::clone(&model.backend)),
                (None, Some(rows)) => match self.kv.layer_backends.first().cloned() {
                    Some(backend) => (rows, backend),
                    None => continue,
                },
                (None, None) => continue,
            };
            let bytes = Snapshot::whole_bytes(at, &self.kv, &rows);
            if (!*base && disk.near(&saved, NEAR)) || too_large(disk, at, bytes, self.log) || !disk.worth(&saved, bytes, *base, &self.covered) {
                continue;
            }
            if let Some(builder) = Snapshot::builder(snap, &self.kv, &rows, backend) {
                self.building = Some((saved, *base, builder, std::time::Instant::now()));
                break;
            }
        }
        self.building.is_some() || !self.unsaved.is_empty()
    }
}

/// A conversation's state goes to the disk again once it is this many tokens past the one there: a restart reads
/// at most these again (some 4 s of the 27B's on the eGPU), where a state at every step of an agent's was 3.5 GB
/// written every few seconds at 27,000 tokens.
const NEAR: usize = 4096;

/// Tokens drafted a check, where a model drafts (its multi-token-prediction layer): Qwen3.8 27B's take 0.86, 0.73
/// and 0.65 in turn (each where the ones before it were).
/// What a row of the model gave the decode loop: its logits, or (a greedy request's, where the model picks on its
/// GPU) its largest logit's token alone.
enum Row {
    Logits(Tensor),
    Pick(u32),
}

impl Row {
    /// The token sampled from the row.
    fn sample(&self, s: &crate::engines::job::Sampling, rng: &mut u64) -> u32 {
        match self {
            Row::Logits(l) => {
                if top_log() {
                    let mut top: Vec<(usize, f32)> = l.data().iter().copied().enumerate().collect();
                    top.select_nth_unstable_by(5, |a, b| b.1.total_cmp(&a.1));
                    top.truncate(5);
                    top.sort_by(|a, b| b.1.total_cmp(&a.1));
                    eprintln!("  top: {}", top.iter().map(|(t, v)| format!("{t}:{v:.3}")).collect::<Vec<_>>().join(" "));
                }
                sample(l.data(), s, rng)
            }
            Row::Pick(token) => *token,
        }
    }

    /// A token sampled from the row with `banned` out of it; None where the row is the model's pick alone.
    fn sample_but(&self, banned: u32, s: &crate::engines::job::Sampling, rng: &mut u64) -> Option<u32> {
        match self {
            Row::Logits(l) => {
                let mut logits = l.data().to_vec();
                if let Some(x) = logits.get_mut(banned as usize) {
                    *x = f32::NEG_INFINITY;
                }
                Some(sample(&logits, s, rng))
            }
            Row::Pick(_) => None,
        }
    }
}

/// OAIY_TOP_LOG: each row's five largest logits and their tokens said as it is sampled (a greedy request's rows read
/// back for it, where the model would pick on its GPU): two runs of one prompt held against each other, by their
/// numbers and not by their text alone.
fn top_log() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OAIY_TOP_LOG").is_some())
}

const DRAFTS: usize = 3;

/// [`DRAFTS`], or OAIY_DRAFTS's (1 to 7: a check is 8 rows at most). More than three loses on Flash-Next, whose check
/// is some 1.9 steps (its 66 tokens after 3,780: 0.84 s with three, 42 of 51 drafts taken; 0.96 with four, 45 of 59;
/// 0.94 with five; 0.99 with six).
/// How far back a dense Llama's drafts are looked for ([`lookup`]): the whole conversation.
const LOOKUP_WINDOW: usize = usize::MAX;

/// The longest run of the conversation's last tokens [`lookup`] matches, and the shortest.
const LOOKUP_LONGEST: usize = 4;
const LOOKUP_SHORTEST: usize = 3;

/// Drafts of the tokens after `recent`'s last ones from what the conversation already holds (prompt lookup): where its
/// last [`LOOKUP_LONGEST`] tokens (then fewer, to [`LOOKUP_SHORTEST`]) came before, at the latest such place, the up to
/// `k` tokens that followed there. A reply that copies (a file written again with an edit, a call's arguments that
/// quote the prompt) is then checked several tokens a run, which costs a dense model's run of its weights little more
/// than one token's. None where they came nowhere before.
fn lookup(recent: &[u32], k: usize) -> Option<Vec<u32>> {
    for n in (LOOKUP_SHORTEST..=LOOKUP_LONGEST).rev() {
        if recent.len() <= n || k == 0 {
            continue;
        }
        let tail = &recent[recent.len() - n..];
        let found = (0..recent.len() - n).rev().find(|&at| &recent[at..at + n] == tail);
        if let Some(at) = found {
            let from = at + n;
            return Some(recent[from..(from + k).min(recent.len())].to_vec());
        }
    }
    None
}

/// The looked-up drafts a check takes ([`lookup`]) but while a copy is going on: three, so a check's four rows are one
/// workgroup's of the several rows' kernels (`ggml_rs_wgpu::quant::shaders::MULTI_ROWS`), which read each weight once
/// for them, and a check costs Nanbeige4.3's 33B little more than a step (25 ms where a step took 19, at a few thousand
/// positions); seven read the weights twice (33 ms), and a check whose first draft was not taken lost more than a step.
/// After a check all of whose drafts were taken, [`lookup_most`]: a copy goes on, and takes most of seven. At OAIY's
/// sampling (0.6, a repeat penalty of 1.1), Nanbeige4.3 over two RTX 5090s: its 7.7 KB file written again with a
/// rename, three a check 98.6 tokens a second and seven 100.3 (53.6 with none); the same after 22,500 tokens of
/// prompt 93.1 and 113.8 (38.2); prose 54.0 and 53.8 (53.9); a reply after the long prompt 39.4 and 38.3 (40.0).
const LOOKUP_DRAFTS: usize = 3;

/// The most looked-up drafts a check takes, while a copy is going on (OAIY_LOOKUP_DRAFTS, 1 to 15).
const LOOKUP_DRAFTS_MOST: usize = 7;

fn lookup_most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("OAIY_LOOKUP_DRAFTS").ok().and_then(|v| v.parse().ok()).filter(|n| (1..=15).contains(n)).unwrap_or(LOOKUP_DRAFTS_MOST))
}

fn drafts_most() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("OAIY_DRAFTS").ok().and_then(|v| v.parse().ok()).filter(|n| (1..=7).contains(n)).unwrap_or(DRAFTS))
}

/// Checkpoints kept in memory: the base and the last two requests' two (each request's before the assistant's header
/// and a token short of its prompt). Three kept only the last request's, and an agent's next prompt that renders the
/// reply before a tool's answer otherwise (a call's, twice in one call) went back to the base: 768 and 1,010 tokens
/// read again on the eGPU's 27B, 0.8 and 1.0 s, where they were 30 or so. Its recurrent states are some 150 MB each.
const KEPT_CHECKPOINTS: usize = 5;

/// Whether a prompt's state at `at` tokens, `bytes` of keys and values, is more than the disk's cache is allowed in all
/// (said, with `log`): it is then not copied out of the cache and written, where a long conversation's was after
/// every reply (the 27B's at 80,000 tokens 10 GB, on a computer with 24). The memory's checkpoints still serve the
/// conversation while the engine runs; a larger `--prompt-cache-gb` keeps such states too.
fn too_large<S: crate::engines::disk::PromptState>(disk: &crate::engines::disk::DiskCache<S>, at: usize, bytes: u64, log: bool) -> bool {
    let large = !disk.takes(bytes);
    if large && log {
        eprintln!("  Qwen: the prompt's state at {at} tokens ({:.1} GB) is more than the prompt cache's whole allowance: not kept on the disk", bytes as f64 / 1e9);
    }
    large
}

fn trim_checkpoints(checkpoints: &mut Vec<(Vec<u64>, RecurrentSnapshot, bool)>) {
    while checkpoints.len() > 1 && (checkpoints.len() > KEPT_CHECKPOINTS ||
        checkpoints.iter().map(|(_, s, _)| s.bytes()).sum::<usize>() > 1024 * 1024 * 1024) {
        let remove = (0..checkpoints.len()-1).min_by_key(|&i| (checkpoints[i].2, i)).unwrap();
        checkpoints.remove(remove);
    }
}

/// Of a prompt's checkpoints (`stops`), those its disk keeps: all but the one a token short of the whole prompt where
/// another comes a few tokens before it (the assistant's header: an identical retry from the disk runs those few tokens
/// more, and a disk state is a whole one, the attention cache's keys and values too).
fn disk_positions(stops: &[usize], len: usize) -> Vec<usize> {
    let last = len.saturating_sub(1);
    let near = stops.iter().any(|&s| s < last && last - s <= 16);
    stops.iter().copied().filter(|&s| !(s == last && near)).collect()
}

/// Save before the first user message, before the current assistant header
/// (thinking/tool rendering changes its suffix), and one token short of the
/// entire prompt so an identical retry still runs a token to recover logits.
fn checkpoint_positions(prompt: &[u32], im_start: Option<u32>) -> Vec<usize> {
    let boundaries: Vec<_> = prompt.iter().enumerate().filter_map(|(i, &t)|
        (i > 0 && Some(t) == im_start).then_some(i)).collect();
    let mut stops = vec![prompt.len().saturating_sub(1)];
    stops.extend(boundaries.first().copied());
    // Qwen4 prepends a short control turn (`Reasoning effort is set to ...`) before the user's
    // actual system prompt, so also cache after the second turn boundary when present.
    stops.extend(boundaries.get(1).copied());
    stops.extend(boundaries.last().copied());
    stops.retain(|&p| p > 0 && p < prompt.len());
    stops.sort_unstable(); stops.dedup(); stops
}

/// Each prompt token's M-RoPE position and the one the reply starts at: text one by one, a Qwen picture's tokens over
/// its grid from where it starts (the text after it past its side); a MiniCPM-V 4.7 prompt's laid out on its pictures'
/// canvases (`minicpmv::canvas_positions`, as transformers' `get_rope_index`).
fn positions(job: &Job, minicpmv: Option<&MiniCpmV>) -> Result<(Vec<[u32;3]>,u32),String> {
    if job.images.iter().any(|i| matches!(i.prep, ImagePrep::MiniCpmV { .. })) {
        let m = minicpmv.ok_or("MiniCPM-V pictures for a model without their layout")?;
        let (mut mask, mut sizes) = (vec![false; job.prompt.len()], Vec::new());
        for image in &job.images {
            let ImagePrep::MiniCpmV { size, merge, .. } = image.prep else { return Err("wrong image format".into()); };
            if merge != m.merge { return Err("a picture cut for another mode".into()); }
            let end = image.start + image.prep.n_tokens();
            if end > mask.len() { return Err("an image past its prompt".into()); }
            mask[image.start..end].iter_mut().for_each(|t| *t = true);
            sizes.push(size);
        }
        let (canvas, next) = crate::llm::vision::mmproj::minicpmv::canvas_positions(&job.prompt, &mask, &sizes, m.merge, m.markers);
        let canvas = canvas.into_iter().map(|p| [p[0] as u32, p[1] as u32, p[2] as u32]).collect();
        return Ok((canvas, next as u32));
    }
    let mut positions = Vec::with_capacity(job.prompt.len()); let mut at=0usize; let mut next=0u32;
    for image in &job.images {
        if image.start < at { return Err("overlapping image spans".into()); }
        while at < image.start { positions.push([next;3]); at+=1; next+=1; }
        let ImagePrep::Qwen { side, .. } = image.prep else { return Err("wrong image format".into()); };
        for y in 0..side { for x in 0..side { positions.push([next,next+y as u32,next+x as u32]); } }
        at += side*side; next += side as u32;
    }
    while at < job.prompt.len() { positions.push([next;3]); at+=1; next+=1; }
    Ok((positions,next))
}

#[cfg(test)]
mod tests;
