use std::sync::Arc;

use ggml_rs::{Backend, CpuBackend};
use oaiy_engine::json::Json;

use super::*;

fn thinking() -> Options {
    Options {
        mode: Mode::Thinking,
        effort: 75,
        drop_thinking: true,
    }
}

fn non_thinking() -> Options {
    Options {
        mode: Mode::Chat,
        effort: 75,
        drop_thinking: true,
    }
}

fn as_served(messages: &Json, tools: &Json) -> Vec<Json> {
    let mut msgs = messages.as_array().unwrap().to_vec();
    if let Some(t) = tools.as_array() {
        if !t.is_empty() {
            if msgs.first().and_then(|m| m.get("role")).and_then(Json::as_str) != Some("system") {
                msgs.insert(0, Json::obj([("role", Json::str("system")), ("content", Json::str(""))]));
            }
            if let Json::Obj(first) = &mut msgs[0] {
                first.push(("tools".into(), Json::Arr(t.to_vec())));
            }
        }
    }
    msgs
}

fn sample_tools() -> Vec<Json> {
    Json::parse(
        br#"[
          {
            "type": "function",
            "function": {
              "name": "get_weather",
              "description": "Get weather for a city",
              "parameters": {
                "type": "object",
                "properties": {
                  "city": {"type": "string"},
                  "days": {"type": "integer"},
                  "precise": {"type": "boolean"},
                  "note": {"type": ["string", "null"]}
                },
                "required": ["city"]
              }
            }
          },
          {
            "type": "function",
            "function": {
              "name": "write_file",
              "description": "Write content to a file",
              "parameters": {
                "type": "object",
                "properties": {
                  "path": {"type": "string"},
                  "content": {"type": "string"},
                  "meta": {"type": "object"}
                },
                "required": ["path", "content"]
              }
            }
          }
        ]"#,
    )
    .unwrap()
    .as_array()
    .unwrap()
    .to_vec()
}

fn dsml(calls: &[(&str, &[(&str, bool, &str)])]) -> String {
    let mut out = format!("<{DSML} calls>");
    for (name, args) in calls {
        out.push_str(&format!("<{DSML} invoke name=\"{name}\">"));
        for (k, s, raw) in *args {
            out.push_str(&format!(
                "<{DSML} parameter name=\"{k}\" string=\"{s}\">{raw}</{DSML} parameter>"
            ));
        }
        out.push_str(&format!("</{DSML} invoke>"));
    }
    out + &format!("</{DSML} calls>")
}

#[test]
fn minicpm5_chat_prompt_matches_jinja_template() {
    // Plain chat with thinking enabled vs disabled.
    let msgs = Json::parse(br#"[{"role":"user","content":"Hello"}]"#).unwrap();
    let p_think = chat_prompt(msgs.as_array().unwrap(), &thinking()).unwrap().prompt;
    assert_eq!(
        p_think,
        "<s><|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    let p_chat = chat_prompt(msgs.as_array().unwrap(), &non_thinking()).unwrap().prompt;
    assert_eq!(
        p_chat,
        "<s><|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );

    // System prompt with tools, assistant tool call (including CDATA for `<`, `&`, `\n`), and grouped tool responses.
    let tools = Json::Arr(sample_tools());
    let convo = Json::parse(
        br#"[
          {"role":"system","content":"You are helpful."},
          {"role":"user","content":"Check Paris and save HTML."},
          {
            "role":"assistant",
            "reasoning_content":"Need two tools.",
            "content":"",
            "tool_calls":[
              {"function":{"name":"get_weather","arguments":{"city":"Paris","days":3}}},
              {"function":{"name":"write_file","arguments":"{\"path\":\"a.html\",\"content\":\"<h1>A & B</h1>\\n<p>hi</p>\"}"}}
            ]
          },
          {"role":"tool","content":"{\"temp\":18}"},
          {"role":"tool","content":"ok"}
        ]"#,
    )
    .unwrap();
    let served = as_served(&convo, &tools);
    let p = chat_prompt(&served, &thinking()).unwrap().prompt;
    assert!(p.starts_with("<s><|im_start|>system\nYou are helpful.\n\n# Tools\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"));
    assert!(p.contains("Tool usage guidelines:\n- You may call zero or more functions."));
    assert!(p.contains("<|im_start|>assistant\n<think>\nNeed two tools.\n</think>\n\n<function name=\"get_weather\"><param name=\"city\">Paris</param><param name=\"days\">3</param></function>\n<function name=\"write_file\"><param name=\"path\">a.html</param><param name=\"content\"><![CDATA[<h1>A & B</h1>\n<p>hi</p>]]></param></function><|im_end|>\n"));
    assert!(p.ends_with("<|im_start|>user\n<tool_response>\n{\"temp\":18}\n</tool_response>\n<tool_response>\nok\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n"));

    // Custom `<tool_def_sep>` placement in system prompt.
    let sep_convo = Json::parse(
        br#"[
          {"role":"system","content":"Before\n<tool_def_sep>\nAfter"},
          {"role":"user","content":"Hi"}
        ]"#,
    )
    .unwrap();
    let p_sep = chat_prompt(&as_served(&sep_convo, &tools), &thinking()).unwrap().prompt;
    assert!(p_sep.starts_with("<s><|im_start|>system\nBefore\n# Tools\n"));
    assert!(p_sep.contains("]]></param>\nAfter<|im_end|>\n"));
}

#[test]
fn minicpm5_calls_normalize_plain_cdata_and_edge_cases() {
    let tools = sample_tools();
    let n = |s: &str| normalize(s, &tools).unwrap();

    // Plain answer and prose `<function>` without attributes pass through.
    assert_eq!(n("Just an answer."), "Just an answer.");
    assert_eq!(
        n("Use the <function> element in docs."),
        "Use the <function> element in docs."
    );

    // Single call with typed parameters, Python bool, and null.
    assert_eq!(
        n("Let me check.</think>\n\n<function name=\"get_weather\"><param name=\"city\">Paris</param><param name=\"days\">3</param><param name=\"precise\">True</param><param name=\"note\">null</param></function>"),
        format!(
            "Let me check.</think>\n\n{}",
            dsml(&[(
                "get_weather",
                &[
                    ("city", true, "Paris"),
                    ("days", false, "3"),
                    ("precise", false, "true"),
                    ("note", false, "null"),
                ]
            )])
        )
    );

    // CDATA with `<`, `&`, `\n`, embedded `</param>` and `</function>`, and split `]]]]><![CDATA[>`.
    let cdata_call = "<function name=\"write_file\"><param name=\"path\">demo.xml</param><param name=\"content\"><![CDATA[<param name=\"x\">a & b</param>\n</function>\nend ]]]]><![CDATA[> ok]]></param><param name=\"meta\">{\"lines\": 3}</param></function>";
    assert_eq!(
        n(cdata_call),
        dsml(&[(
            "write_file",
            &[
                ("path", true, "demo.xml"),
                ("content", true, "<param name=\"x\">a & b</param>\n</function>\nend ]]> ok"),
                ("meta", false, "{\"lines\":3}"),
            ]
        )])
    );

    // Multiple calls separated by newlines.
    let multi = "<function name=\"get_weather\"><param name=\"city\">Tokyo</param></function>\n<function name=\"get_weather\"><param name=\"city\">Oslo</param></function>";
    assert_eq!(
        n(multi),
        dsml(&[
            ("get_weather", &[("city", true, "Tokyo")]),
            ("get_weather", &[("city", true, "Oslo")]),
        ])
    );

    // Hypothetical call inside implicit `<think>` is left verbatim; real call after `</think>` is normalized.
    let in_thought = "Maybe call <function name=\"get_weather\"><param name=\"city\">Rome</param></function>.</think>\n\n<function name=\"get_weather\"><param name=\"city\">Berlin</param></function>";
    assert_eq!(
        n(in_thought),
        format!(
            "Maybe call <function name=\"get_weather\"><param name=\"city\">Rome</param></function>.</think>\n\n{}",
            dsml(&[("get_weather", &[("city", true, "Berlin")])])
        )
    );

    // Render -> normalize round trip including `]]>`.
    let calls = Json::parse(
        br#"[{"function":{"name":"write_file","arguments":{"path":"t.txt","content":"a < b & c\n]]>done"}}}]"#,
    )
    .unwrap();
    let rendered = render_calls(calls.as_array().unwrap(), false).unwrap();
    assert_eq!(
        n(&rendered),
        dsml(&[(
            "write_file",
            &[
                ("path", true, "t.txt"),
                ("content", true, "a < b & c\n]]>done"),
            ]
        )])
    );

    // Invalid calls must fail cleanly.
    for bad in [
        "<function name=\"get_weather\"><param name=\"city\">Paris</param>",
        "<function name=\"undeclared\"><param name=\"x\">1</param></function>",
        "<function name=\"get_weather\"><param name=\"city\">a</param><param name=\"city\">b</param></function>",
        "<function name=\"get_weather\"><param name=\"days\">not_an_int</param></function>",
        "stray </function>",
        "<function name=\"write_file\"><param name=\"path\">a</param><param name=\"content\"><![CDATA[unterminated</param></function>",
    ] {
        assert!(normalize(bad, &tools).is_err(), "expected error for {bad:?}");
    }
    assert!(normalize(&format!("hi <{DSML} calls>"), &tools).is_err());
    // When no tools are declared, `<function ...>` passes through unchanged.
    assert_eq!(normalize(multi, &[]).unwrap(), multi);
}

// -----------------------------------------------------------------------------
// Synthetic GGUF builder & end-to-end math tests for MiniCPM5-MoE & Nanbeige4.3-3B
// -----------------------------------------------------------------------------

pub(crate) enum GgufVal {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    StrArr(Vec<String>),
    I32Arr(Vec<i32>),
    F32Arr(Vec<f32>),
}

pub(crate) struct MiniGguf {
    kvs: Vec<(String, GgufVal)>,
    tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
}

pub(crate) fn quantize_q8_0(values: &[f32]) -> Vec<u8> {
    assert_eq!(values.len() % 32, 0);
    let mut out = Vec::with_capacity((values.len() / 32) * 34);
    for blk in values.chunks_exact(32) {
        let amax = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
        for &v in blk {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

impl MiniGguf {
    pub(crate) fn new() -> Self {
        Self {
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }
    pub(crate) fn u32(&mut self, k: &str, v: u32) {
        self.kvs.push((k.into(), GgufVal::U32(v)));
    }
    pub(crate) fn f32(&mut self, k: &str, v: f32) {
        self.kvs.push((k.into(), GgufVal::F32(v)));
    }
    fn bool(&mut self, k: &str, v: bool) {
        self.kvs.push((k.into(), GgufVal::Bool(v)));
    }
    pub(crate) fn str(&mut self, k: &str, v: &str) {
        self.kvs.push((k.into(), GgufVal::Str(v.into())));
    }
    pub(crate) fn str_arr(&mut self, k: &str, v: Vec<String>) {
        self.kvs.push((k.into(), GgufVal::StrArr(v)));
    }
    pub(crate) fn i32_arr(&mut self, k: &str, v: Vec<i32>) {
        self.kvs.push((k.into(), GgufVal::I32Arr(v)));
    }
    fn f32_arr(&mut self, k: &str, v: Vec<f32>) {
        self.kvs.push((k.into(), GgufVal::F32Arr(v)));
    }
    /// Add an F32 tensor with GGUF shape (innermost-first, matching `llama.cpp`).
    pub(crate) fn f32_tensor(&mut self, name: &str, gguf_shape: Vec<u64>, data: Vec<f32>) {
        let numel: u64 = gguf_shape.iter().product();
        assert_eq!(data.len() as u64, numel, "tensor {name} len mismatch");
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for x in data {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        self.tensors.push((name.into(), gguf_shape, 0, bytes));
    }
    /// Add a Q8_0 quantized tensor (ggml type 8, 34 bytes per 32 weights) with GGUF shape.
    pub(crate) fn q8_0_tensor(&mut self, name: &str, gguf_shape: Vec<u64>, data: Vec<f32>) {
        let numel: u64 = gguf_shape.iter().product();
        assert_eq!(data.len() as u64, numel, "tensor {name} len mismatch");
        assert_eq!(gguf_shape[0] % 32, 0, "tensor {name} row width must be a multiple of 32");
        self.tensors.push((name.into(), gguf_shape, 8, quantize_q8_0(&data)));
    }
    pub(crate) fn write_to(&self, path: &std::path::Path) {
        let mut buf = Vec::new();
        let w_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for (k, v) in &self.kvs {
            w_str(&mut buf, k);
            match v {
                GgufVal::U32(x) => {
                    buf.extend_from_slice(&4u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                GgufVal::F32(x) => {
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&x.to_le_bytes());
                }
                GgufVal::Bool(x) => {
                    buf.extend_from_slice(&7u32.to_le_bytes());
                    buf.push(u8::from(*x));
                }
                GgufVal::Str(s) => {
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    w_str(&mut buf, s);
                }
                GgufVal::StrArr(xs) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&8u32.to_le_bytes());
                    buf.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for s in xs {
                        w_str(&mut buf, s);
                    }
                }
                GgufVal::I32Arr(xs) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&5u32.to_le_bytes());
                    buf.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for x in xs {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
                GgufVal::F32Arr(xs) => {
                    buf.extend_from_slice(&9u32.to_le_bytes());
                    buf.extend_from_slice(&6u32.to_le_bytes());
                    buf.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                    for x in xs {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                }
            }
        }
        let mut offset = 0u64;
        for (name, shape, dtype, bytes) in &self.tensors {
            w_str(&mut buf, name);
            buf.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for &d in shape {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&dtype.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            let nbytes = bytes.len() as u64;
            offset += nbytes.div_ceil(32) * 32;
        }
        let align = 32usize;
        while buf.len() % align != 0 {
            buf.push(0);
        }
        for (_, _, _, bytes) in &self.tensors {
            buf.extend_from_slice(bytes);
            while buf.len() % align != 0 {
                buf.push(0);
            }
        }
        std::fs::write(path, &buf).unwrap();
    }
}

pub(crate) fn det_weights(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s as f64) / (u64::MAX as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        })
        .collect()
}

fn rmsnorm_ref(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    let rows = x.len() / d;
    let mut out = vec![0.0f32; x.len()];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let ss = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (d as f64);
        let inv = 1.0 / (ss + eps as f64).sqrt();
        for c in 0..d {
            out[r * d + c] = (row[c] as f64 * inv * w[c] as f64) as f32;
        }
    }
    out
}

fn matmul_ref(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let rows = x.len() / in_dim;
    let mut y = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        for o in 0..out_dim {
            let mut acc = 0.0f64;
            for k in 0..in_dim {
                acc += x[r * in_dim + k] as f64 * w[o * in_dim + k] as f64;
            }
            y[r * out_dim + o] = acc as f32;
        }
    }
    y
}

fn rope_ref(x: &mut [f32], rows: usize, heads: usize, hd: usize, pos0: usize, theta: f32, neox: bool) {
    for r in 0..rows {
        let pos = (pos0 + r) as f64;
        for h in 0..heads {
            let base = (r * heads + h) * hd;
            for j in 0..hd / 2 {
                let angle = pos * (theta as f64).powf(-2.0 * j as f64 / hd as f64);
                let (s, c) = angle.sin_cos();
                let (i0, i1) = if neox { (base + j, base + j + hd / 2) } else { (base + 2 * j, base + 2 * j + 1) };
                let (a, b) = (x[i0] as f64, x[i1] as f64);
                x[i0] = (a * c - b * s) as f32;
                x[i1] = (a * s + b * c) as f32;
            }
        }
    }
}

fn causal_attn_ref(q: &[f32], k: &[f32], v: &[f32], seq: usize, n_h: usize, n_kv: usize, hd: usize) -> Vec<f32> {
    let scale = 1.0 / (hd as f64).sqrt();
    let rep = n_h / n_kv;
    let mut out = vec![0.0f32; seq * n_h * hd];
    for t in 0..seq {
        for h in 0..n_h {
            let kvh = h / rep;
            let qv = &q[(t * n_h + h) * hd..][..hd];
            let mut scores = vec![0.0f64; t + 1];
            let mut max_s = f64::NEG_INFINITY;
            for s in 0..=t {
                let kv = &k[(s * n_kv + kvh) * hd..][..hd];
                let dot: f64 = qv.iter().zip(kv).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale;
                scores[s] = dot;
                if dot > max_s {
                    max_s = dot;
                }
            }
            let mut denom = 0.0;
            for sc in &mut scores {
                *sc = (*sc - max_s).exp();
                denom += *sc;
            }
            let dst = &mut out[(t * n_h + h) * hd..][..hd];
            for s in 0..=t {
                let p = scores[s] / denom;
                let vv = &v[(s * n_kv + kvh) * hd..][..hd];
                for d in 0..hd {
                    dst[d] += (p * vv[d] as f64) as f32;
                }
            }
        }
    }
    out
}

fn swiglu_ffn_ref(x: &[f32], wg: &[f32], wu: &[f32], wd: &[f32], ff: usize, d: usize) -> Vec<f32> {
    let g = matmul_ref(x, wg, ff, d);
    let u = matmul_ref(x, wu, ff, d);
    let act: Vec<f32> = g
        .iter()
        .zip(&u)
        .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
        .collect();
    matmul_ref(&act, wd, d, ff)
}

/// Synthetic end-to-end verification of `minicpm5_moe`:
///   - Layer 0: dense FFN (`leading_dense_block_count = 1`), separate `attn_gate` sigmoid gating, NeoX RoPE, no QK-norm.
///   - Layer 1: sigmoid top-k MoE with `exp_probs_b.bias`, `expert_weights_scale = 3.66`, `norm_eps = 1e-20`, + ungated shared expert (`1.0`).
/// Verifies exact agreement against the independent reference (prefill + incremental decode step).
#[cfg(feature = "webgpu")]
#[test]
fn minicpm5_moe_synthetic_forward_matches_reference() {
    let (vocab, d, n_h, n_kv, hd, ff_dense, ff_exp, n_exp, top_k) = (16usize, 32usize, 4usize, 2usize, 8usize, 64usize, 32usize, 6usize, 2usize);
    let (rms_eps, rope_theta, scale) = (1e-6f32, 5_000_000.0f32, 3.66f32);

    let mut g = MiniGguf::new();
    g.str("general.architecture", "minicpm5_moe");
    g.u32("minicpm5_moe.block_count", 2);
    g.u32("minicpm5_moe.leading_dense_block_count", 1);
    g.u32("minicpm5_moe.context_length", 64);
    g.u32("minicpm5_moe.embedding_length", d as u32);
    g.u32("minicpm5_moe.feed_forward_length", ff_dense as u32);
    g.u32("minicpm5_moe.expert_feed_forward_length", ff_exp as u32);
    g.u32("minicpm5_moe.attention.head_count", n_h as u32);
    g.u32("minicpm5_moe.attention.head_count_kv", n_kv as u32);
    g.u32("minicpm5_moe.attention.key_length", hd as u32);
    g.u32("minicpm5_moe.attention.value_length", hd as u32);
    g.u32("minicpm5_moe.rope.dimension_count", hd as u32);
    g.f32("minicpm5_moe.rope.freq_base", rope_theta);
    g.f32("minicpm5_moe.attention.layer_norm_rms_epsilon", rms_eps);
    g.u32("minicpm5_moe.expert_count", n_exp as u32);
    g.u32("minicpm5_moe.expert_used_count", top_k as u32);
    g.u32("minicpm5_moe.expert_shared_count", 1);
    g.bool("minicpm5_moe.expert_weights_norm", true);
    g.f32("minicpm5_moe.expert_weights_scale", scale);
    g.u32("minicpm5_moe.expert_gating_func", 2);
    g.str("tokenizer.ggml.model", "gpt2");
    g.str("tokenizer.ggml.pre", "minicpm5");
    g.str_arr("tokenizer.ggml.tokens", (0..vocab).map(|i| format!("t{i}")).collect());
    g.i32_arr("tokenizer.ggml.token_type", vec![1; vocab]);
    g.u32("tokenizer.ggml.bos_token_id", 0);
    g.u32("tokenizer.ggml.eos_token_id", 1);

    let tok_embd = det_weights(1, vocab * d, 0.25);
    let output_norm = det_weights(2, d, 0.2).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>();
    let output = det_weights(3, vocab * d, 0.2);
    g.f32_tensor("token_embd.weight", vec![d as u64, vocab as u64], tok_embd.clone());
    g.f32_tensor("output_norm.weight", vec![d as u64], output_norm.clone());
    g.f32_tensor("output.weight", vec![d as u64, vocab as u64], output.clone());

    struct AttnW {
        an: Vec<f32>,
        wq: Vec<f32>,
        wg: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        fn_: Vec<f32>,
    }
    let mut attns = Vec::new();
    for i in 0..2 {
        let base = 100 + i as u64 * 50;
        let aw = AttnW {
            an: det_weights(base, d, 0.1).into_iter().map(|v| 1.0 + v).collect(),
            wq: det_weights(base + 1, n_h * hd * d, 0.15),
            wg: det_weights(base + 2, n_h * hd * d, 0.15),
            wk: det_weights(base + 3, n_kv * hd * d, 0.15),
            wv: det_weights(base + 4, n_kv * hd * d, 0.15),
            wo: det_weights(base + 5, d * n_h * hd, 0.15),
            fn_: det_weights(base + 6, d, 0.1).into_iter().map(|v| 1.0 + v).collect(),
        };
        g.f32_tensor(&format!("blk.{i}.attn_norm.weight"), vec![d as u64], aw.an.clone());
        g.f32_tensor(&format!("blk.{i}.attn_q.weight"), vec![d as u64, (n_h * hd) as u64], aw.wq.clone());
        g.f32_tensor(&format!("blk.{i}.attn_gate.weight"), vec![d as u64, (n_h * hd) as u64], aw.wg.clone());
        g.f32_tensor(&format!("blk.{i}.attn_k.weight"), vec![d as u64, (n_kv * hd) as u64], aw.wk.clone());
        g.f32_tensor(&format!("blk.{i}.attn_v.weight"), vec![d as u64, (n_kv * hd) as u64], aw.wv.clone());
        g.f32_tensor(&format!("blk.{i}.attn_output.weight"), vec![(n_h * hd) as u64, d as u64], aw.wo.clone());
        g.f32_tensor(&format!("blk.{i}.ffn_norm.weight"), vec![d as u64], aw.fn_.clone());
        attns.push(aw);
    }

    // Layer 0 dense FFN.
    let l0_g = det_weights(300, ff_dense * d, 0.15);
    let l0_u = det_weights(301, ff_dense * d, 0.15);
    let l0_d = det_weights(302, d * ff_dense, 0.15);
    g.f32_tensor("blk.0.ffn_gate.weight", vec![d as u64, ff_dense as u64], l0_g.clone());
    g.f32_tensor("blk.0.ffn_up.weight", vec![d as u64, ff_dense as u64], l0_u.clone());
    g.f32_tensor("blk.0.ffn_down.weight", vec![ff_dense as u64, d as u64], l0_d.clone());

    // Layer 1 MoE + ungated shared expert.
    let router = det_weights(400, n_exp * d, 0.3);
    let exp_bias = det_weights(401, n_exp, 0.25);
    let exp_g = det_weights(402, n_exp * ff_exp * d, 0.15);
    let exp_u = det_weights(403, n_exp * ff_exp * d, 0.15);
    let exp_d = det_weights(404, n_exp * d * ff_exp, 0.15);
    let sh_g = det_weights(405, ff_exp * d, 0.15);
    let sh_u = det_weights(406, ff_exp * d, 0.15);
    let sh_d = det_weights(407, d * ff_exp, 0.15);
    g.f32_tensor("blk.1.ffn_gate_inp.weight", vec![d as u64, n_exp as u64], router.clone());
    g.f32_tensor("blk.1.exp_probs_b.bias", vec![n_exp as u64], exp_bias.clone());
    g.f32_tensor("blk.1.ffn_gate_exps.weight", vec![d as u64, ff_exp as u64, n_exp as u64], exp_g.clone());
    g.f32_tensor("blk.1.ffn_up_exps.weight", vec![d as u64, ff_exp as u64, n_exp as u64], exp_u.clone());
    g.f32_tensor("blk.1.ffn_down_exps.weight", vec![ff_exp as u64, d as u64, n_exp as u64], exp_d.clone());
    g.f32_tensor("blk.1.ffn_gate_shexp.weight", vec![d as u64, ff_exp as u64], sh_g.clone());
    g.f32_tensor("blk.1.ffn_up_shexp.weight", vec![d as u64, ff_exp as u64], sh_u.clone());
    g.f32_tensor("blk.1.ffn_down_shexp.weight", vec![ff_exp as u64, d as u64], sh_d.clone());

    let path = std::env::temp_dir().join(format!("oaiy-minicpm5-synth-{}.gguf", std::process::id()));
    g.write_to(&path);

    let file = gguf::GgufFile::open(&path).unwrap();
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let make = |_: usize, e: crate::llm::ExpertBlocks| -> crate::llm::Result<Box<dyn ggml_rs::exl3::Experts>> {
        let data = ggml_rs_wgpu::quant::moe::QuantExpertsData {
            hidden: e.hidden,
            ff: e.ff,
            experts: e.experts,
            gate: e.gate,
            up: e.up,
            down: e.down,
            shared: e.shared,
            routing: e.routing,
        };
        ggml_rs_wgpu::quant::moe::quant_experts_cpu(data).map_err(crate::llm::LlamaError::Config)
    };
    let model = crate::llm::Qwen35Model::from_gguf_with(&file, Arc::clone(&backend), Some(&make)).unwrap();
    assert_eq!(model.config.arch, crate::llm::Architecture::MiniCpm5Moe);
    assert_eq!(model.config.arch.rope_type(), ggml_rs::RopeType::NeoX);
    assert_eq!(model.blocks.len(), 2);

    // Run 3-token prompt + 1-token incremental decode through OAIY model.
    let tokens = [2u32, 7, 11, 5];
    let mut kv = crate::llm::KvCache::new(&*backend, 2, 16, n_kv, hd);
    let _ = model.forward(&tokens[..3], &mut kv).unwrap();
    let got_logits = model.forward(&tokens[3..], &mut kv).unwrap().to_host().data().to_vec();

    // Independent reference computation on all 4 tokens at once.
    let seq = tokens.len();
    let mut x = Vec::with_capacity(seq * d);
    for &t in &tokens {
        x.extend_from_slice(&tok_embd[t as usize * d..(t as usize + 1) * d]);
    }
    for (layer, aw) in attns.iter().enumerate() {
        let xn = rmsnorm_ref(&x, &aw.an, rms_eps);
        let mut q = matmul_ref(&xn, &aw.wq, n_h * hd, d);
        let gate = matmul_ref(&xn, &aw.wg, n_h * hd, d);
        let mut k = matmul_ref(&xn, &aw.wk, n_kv * hd, d);
        let v = matmul_ref(&xn, &aw.wv, n_kv * hd, d);
        rope_ref(&mut q, seq, n_h, hd, 0, rope_theta, true);
        rope_ref(&mut k, seq, n_kv, hd, 0, rope_theta, true);
        let mut attn_out = causal_attn_ref(&q, &k, &v, seq, n_h, n_kv, hd);
        for (a, &gv) in attn_out.iter_mut().zip(&gate) {
            *a *= 1.0 / (1.0 + (-gv).exp());
        }
        let proj = matmul_ref(&attn_out, &aw.wo, d, n_h * hd);
        for (xi, pi) in x.iter_mut().zip(&proj) {
            *xi += pi;
        }
        let xn2 = rmsnorm_ref(&x, &aw.fn_, rms_eps);
        let ffn_out = if layer == 0 {
            swiglu_ffn_ref(&xn2, &l0_g, &l0_u, &l0_d, ff_dense, d)
        } else {
            let r_logits = matmul_ref(&xn2, &router, n_exp, d);
            let mut out = swiglu_ffn_ref(&xn2, &sh_g, &sh_u, &sh_d, ff_exp, d); // shared weight = 1.0
            for r in 0..seq {
                let lr = &r_logits[r * n_exp..(r + 1) * n_exp];
                let scores: Vec<f32> = lr.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
                let mut order: Vec<usize> = (0..n_exp).collect();
                order.sort_by(|&a, &b| {
                    (scores[b] + exp_bias[b])
                        .partial_cmp(&(scores[a] + exp_bias[a]))
                        .unwrap()
                        .then(a.cmp(&b))
                });
                order.truncate(top_k);
                let denom: f32 = order.iter().map(|&e| scores[e]).sum::<f32>() + 1e-20;
                let xr = &xn2[r * d..(r + 1) * d];
                for &e in &order {
                    let w = scores[e] / denom * scale;
                    let eg = &exp_g[e * ff_exp * d..(e + 1) * ff_exp * d];
                    let eu = &exp_u[e * ff_exp * d..(e + 1) * ff_exp * d];
                    let ed = &exp_d[e * d * ff_exp..(e + 1) * d * ff_exp];
                    let ey = swiglu_ffn_ref(xr, eg, eu, ed, ff_exp, d);
                    for c in 0..d {
                        out[r * d + c] += w * ey[c];
                    }
                }
            }
            out
        };
        for (xi, fi) in x.iter_mut().zip(&ffn_out) {
            *xi += fi;
        }
    }
    let x_norm = rmsnorm_ref(&x[(seq - 1) * d..], &output_norm, rms_eps);
    let want_logits = matmul_ref(&x_norm, &output, vocab, d);

    let max_err = got_logits
        .iter()
        .zip(&want_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_err < 1e-4, "MiniCPM5-MoE forward max_err={max_err:.3e}, got={got_logits:?} want={want_logits:?}");

    drop(model);
    drop(file);
    let _ = std::fs::remove_file(&path);
}

/// Synthetic end-to-end verification of `nanbeige` (Nanbeige4.3-3B looped Llama):
///   - `block_count = 2` physical blocks, `num_loops = 2` -> `n_layers = 4` logical KV layers.
///   - Verifies both `skip_loop_final_norm = false` (applies `output_norm` between loop 0 and loop 1)
///     and `skip_loop_final_norm = true` against the independent reference (prefill + incremental decode).
#[test]
fn nanbeige_looped_llama_synthetic_forward_matches_reference() {
    let (vocab, d, n_h, n_kv, hd, ff) = (16usize, 32usize, 4usize, 2usize, 8usize, 64usize);
    let (rms_eps, rope_theta) = (1e-5f32, 120_000_000.0f32);

    for skip_loop_final_norm in [false, true] {
        let mut g = MiniGguf::new();
        g.str("general.architecture", "nanbeige");
        g.u32("nanbeige.block_count", 2);
        g.u32("nanbeige.num_loops", 2);
        g.bool("nanbeige.skip_loop_final_norm", skip_loop_final_norm);
        g.u32("nanbeige.context_length", 64);
        g.u32("nanbeige.embedding_length", d as u32);
        g.u32("nanbeige.feed_forward_length", ff as u32);
        g.u32("nanbeige.attention.head_count", n_h as u32);
        g.u32("nanbeige.attention.head_count_kv", n_kv as u32);
        g.u32("nanbeige.attention.key_length", hd as u32);
        g.u32("nanbeige.attention.value_length", hd as u32);
        g.u32("nanbeige.rope.dimension_count", hd as u32);
        g.f32("nanbeige.rope.freq_base", rope_theta);
        g.f32("nanbeige.attention.layer_norm_rms_epsilon", rms_eps);
        g.str("tokenizer.ggml.model", "llama");
        g.str_arr("tokenizer.ggml.tokens", (0..vocab).map(|i| format!("▁t{i}")).collect());
        g.f32_arr("tokenizer.ggml.scores", vec![0.0; vocab]);
        g.i32_arr("tokenizer.ggml.token_type", vec![1; vocab]);
        g.u32("tokenizer.ggml.bos_token_id", 0);
        g.u32("tokenizer.ggml.eos_token_id", 1);

        let tok_embd = det_weights(11, vocab * d, 0.25);
        let output_norm = det_weights(12, d, 0.2).into_iter().map(|v| 1.0 + v).collect::<Vec<_>>();
        let output = det_weights(13, vocab * d, 0.2);
        g.f32_tensor("token_embd.weight", vec![d as u64, vocab as u64], tok_embd.clone());
        g.f32_tensor("output_norm.weight", vec![d as u64], output_norm.clone());
        g.f32_tensor("output.weight", vec![d as u64, vocab as u64], output.clone());

        struct PhysBlk {
            an: Vec<f32>,
            wq: Vec<f32>,
            wk: Vec<f32>,
            wv: Vec<f32>,
            wo: Vec<f32>,
            fn_: Vec<f32>,
            fg: Vec<f32>,
            fu: Vec<f32>,
            fd: Vec<f32>,
        }
        let mut blks = Vec::new();
        for i in 0..2 {
            let base = 500 + i as u64 * 40;
            let b = PhysBlk {
                an: det_weights(base, d, 0.1).into_iter().map(|v| 1.0 + v).collect(),
                wq: det_weights(base + 1, n_h * hd * d, 0.15),
                wk: det_weights(base + 2, n_kv * hd * d, 0.15),
                wv: det_weights(base + 3, n_kv * hd * d, 0.15),
                wo: det_weights(base + 4, d * n_h * hd, 0.15),
                fn_: det_weights(base + 5, d, 0.1).into_iter().map(|v| 1.0 + v).collect(),
                fg: det_weights(base + 6, ff * d, 0.15),
                fu: det_weights(base + 7, ff * d, 0.15),
                fd: det_weights(base + 8, d * ff, 0.15),
            };
            g.f32_tensor(&format!("blk.{i}.attn_norm.weight"), vec![d as u64], b.an.clone());
            g.f32_tensor(&format!("blk.{i}.attn_q.weight"), vec![d as u64, (n_h * hd) as u64], b.wq.clone());
            g.f32_tensor(&format!("blk.{i}.attn_k.weight"), vec![d as u64, (n_kv * hd) as u64], b.wk.clone());
            g.f32_tensor(&format!("blk.{i}.attn_v.weight"), vec![d as u64, (n_kv * hd) as u64], b.wv.clone());
            g.f32_tensor(&format!("blk.{i}.attn_output.weight"), vec![(n_h * hd) as u64, d as u64], b.wo.clone());
            g.f32_tensor(&format!("blk.{i}.ffn_norm.weight"), vec![d as u64], b.fn_.clone());
            g.f32_tensor(&format!("blk.{i}.ffn_gate.weight"), vec![d as u64, ff as u64], b.fg.clone());
            g.f32_tensor(&format!("blk.{i}.ffn_up.weight"), vec![d as u64, ff as u64], b.fu.clone());
            g.f32_tensor(&format!("blk.{i}.ffn_down.weight"), vec![ff as u64, d as u64], b.fd.clone());
            blks.push(b);
        }

        let path = std::env::temp_dir().join(format!(
            "oaiy-nanbeige-synth-{}-{}.gguf",
            std::process::id(),
            u8::from(skip_loop_final_norm)
        ));
        g.write_to(&path);

        let file = gguf::GgufFile::open(&path).unwrap();
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let model = crate::llm::Model::load(&file, Arc::clone(&backend)).unwrap();
        let cfg = model.config();
        assert_eq!(cfg.arch, crate::llm::Architecture::Nanbeige);
        assert_eq!(cfg.arch.rope_type(), ggml_rs::RopeType::Normal);
        assert_eq!(cfg.n_physical_layers, 2);
        assert_eq!(cfg.num_loops, 2);
        assert_eq!(cfg.n_layers, 4);
        assert_eq!(cfg.skip_loop_final_norm, skip_loop_final_norm);

        let tokens = [3u32, 9, 14, 6];
        let mut kv = model.new_kv_cache(16);
        assert_eq!(kv.k.len(), 4, "4 distinct KV slots for 2 physical blocks x 2 loops");
        let _ = model.forward(&tokens[..3], &mut kv);
        let got_logits = model.forward(&tokens[3..], &mut kv).to_host().data().to_vec();

        // Independent reference across all 4 tokens and 4 logical layers.
        let seq = tokens.len();
        let mut x = Vec::with_capacity(seq * d);
        for &t in &tokens {
            x.extend_from_slice(&tok_embd[t as usize * d..(t as usize + 1) * d]);
        }
        for il in 0..4 {
            let b = &blks[il % 2];
            let xn = rmsnorm_ref(&x, &b.an, rms_eps);
            let mut q = matmul_ref(&xn, &b.wq, n_h * hd, d);
            let mut k = matmul_ref(&xn, &b.wk, n_kv * hd, d);
            let v = matmul_ref(&xn, &b.wv, n_kv * hd, d);
            rope_ref(&mut q, seq, n_h, hd, 0, rope_theta, false);
            rope_ref(&mut k, seq, n_kv, hd, 0, rope_theta, false);
            let attn_out = causal_attn_ref(&q, &k, &v, seq, n_h, n_kv, hd);
            let proj = matmul_ref(&attn_out, &b.wo, d, n_h * hd);
            for (xi, pi) in x.iter_mut().zip(&proj) {
                *xi += pi;
            }
            let xn2 = rmsnorm_ref(&x, &b.fn_, rms_eps);
            let ffn_out = swiglu_ffn_ref(&xn2, &b.fg, &b.fu, &b.fd, ff, d);
            for (xi, fi) in x.iter_mut().zip(&ffn_out) {
                *xi += fi;
            }
            if !skip_loop_final_norm && (il + 1) % 2 == 0 && il + 1 < 4 {
                x = rmsnorm_ref(&x, &output_norm, rms_eps);
            }
        }
        let x_norm = rmsnorm_ref(&x[(seq - 1) * d..], &output_norm, rms_eps);
        let want_logits = matmul_ref(&x_norm, &output, vocab, d);

        let max_err = got_logits
            .iter()
            .zip(&want_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "Nanbeige looped forward (skip_loop_final_norm={skip_loop_final_norm}) max_err={max_err:.3e}"
        );

        drop(model);
        drop(file);
        let _ = std::fs::remove_file(&path);
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let n = |v: &[f32]| v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    dot / (n(a) * n(b))
}

/// Verifies that both `minicpm5_moe` (via `Qwen35Chain` + GPU `QuantMoe` with `Routing::SigmoidShared`)
/// and looped `nanbeige` (via `ChainDecoder` with `num_loops = 2`, prefill + decode + speculative `check`)
/// execute GPU-chained on WebGPU and match their host paths closely.
#[cfg(feature = "webgpu")]
#[test]
fn minicpm5_and_nanbeige_webgpu_chained_match_host() {
    use std::sync::atomic::Ordering;
    let Ok(gpu) = ggml_rs_wgpu::WgpuBackend::new(Some(1 << 30)) else { return };
    let backend: Arc<dyn Backend> = Arc::new(gpu.clone());
    let (vocab, d, n_h, n_kv, hd, ff_dense, ff_exp, n_exp, top_k) = (32usize, 128usize, 4usize, 2usize, 32usize, 128usize, 64usize, 8usize, 2usize);

    // 1. MiniCPM5-MoE (Q8_0) chained on Qwen35Chain + GPU QuantMoe vs forward_embeds_host.
    {
        let mut g = MiniGguf::new();
        g.str("general.architecture", "minicpm5_moe");
        g.u32("minicpm5_moe.block_count", 2);
        g.u32("minicpm5_moe.leading_dense_block_count", 1);
        g.u32("minicpm5_moe.context_length", 128);
        g.u32("minicpm5_moe.embedding_length", d as u32);
        g.u32("minicpm5_moe.feed_forward_length", ff_dense as u32);
        g.u32("minicpm5_moe.expert_feed_forward_length", ff_exp as u32);
        g.u32("minicpm5_moe.attention.head_count", n_h as u32);
        g.u32("minicpm5_moe.attention.head_count_kv", n_kv as u32);
        g.u32("minicpm5_moe.attention.key_length", hd as u32);
        g.u32("minicpm5_moe.attention.value_length", hd as u32);
        g.u32("minicpm5_moe.rope.dimension_count", hd as u32);
        g.f32("minicpm5_moe.rope.freq_base", 5_000_000.0);
        g.f32("minicpm5_moe.attention.layer_norm_rms_epsilon", 1e-6);
        g.u32("minicpm5_moe.expert_count", n_exp as u32);
        g.u32("minicpm5_moe.expert_used_count", top_k as u32);
        g.u32("minicpm5_moe.expert_shared_count", 1);
        g.bool("minicpm5_moe.expert_weights_norm", true);
        g.f32("minicpm5_moe.expert_weights_scale", 3.66);
        g.u32("minicpm5_moe.expert_gating_func", 2);
        g.str("tokenizer.ggml.model", "gpt2");
        g.str("tokenizer.ggml.pre", "minicpm5");
        g.str_arr("tokenizer.ggml.tokens", (0..vocab).map(|i| format!("t{i}")).collect());
        g.i32_arr("tokenizer.ggml.token_type", vec![1; vocab]);
        g.u32("tokenizer.ggml.bos_token_id", 0);
        g.u32("tokenizer.ggml.eos_token_id", 1);

        g.q8_0_tensor("token_embd.weight", vec![d as u64, vocab as u64], det_weights(1001, vocab * d, 0.25));
        g.f32_tensor("output_norm.weight", vec![d as u64], det_weights(1002, d, 0.1).into_iter().map(|v| 1.0 + v).collect());
        g.q8_0_tensor("output.weight", vec![d as u64, vocab as u64], det_weights(1003, vocab * d, 0.2));
        for i in 0..2 {
            let b = 1100 + i as u64 * 40;
            g.f32_tensor(&format!("blk.{i}.attn_norm.weight"), vec![d as u64], det_weights(b, d, 0.1).into_iter().map(|v| 1.0 + v).collect());
            g.q8_0_tensor(&format!("blk.{i}.attn_q.weight"), vec![d as u64, (n_h * hd) as u64], det_weights(b + 1, n_h * hd * d, 0.12));
            g.q8_0_tensor(&format!("blk.{i}.attn_gate.weight"), vec![d as u64, (n_h * hd) as u64], det_weights(b + 2, n_h * hd * d, 0.12));
            g.q8_0_tensor(&format!("blk.{i}.attn_k.weight"), vec![d as u64, (n_kv * hd) as u64], det_weights(b + 3, n_kv * hd * d, 0.12));
            g.q8_0_tensor(&format!("blk.{i}.attn_v.weight"), vec![d as u64, (n_kv * hd) as u64], det_weights(b + 4, n_kv * hd * d, 0.12));
            g.q8_0_tensor(&format!("blk.{i}.attn_output.weight"), vec![(n_h * hd) as u64, d as u64], det_weights(b + 5, d * n_h * hd, 0.12));
            g.f32_tensor(&format!("blk.{i}.ffn_norm.weight"), vec![d as u64], det_weights(b + 6, d, 0.1).into_iter().map(|v| 1.0 + v).collect());
        }
        g.q8_0_tensor("blk.0.ffn_gate.weight", vec![d as u64, ff_dense as u64], det_weights(1300, ff_dense * d, 0.12));
        g.q8_0_tensor("blk.0.ffn_up.weight", vec![d as u64, ff_dense as u64], det_weights(1301, ff_dense * d, 0.12));
        g.q8_0_tensor("blk.0.ffn_down.weight", vec![ff_dense as u64, d as u64], det_weights(1302, d * ff_dense, 0.12));
        g.f32_tensor("blk.1.ffn_gate_inp.weight", vec![d as u64, n_exp as u64], det_weights(1400, n_exp * d, 0.25));
        g.f32_tensor("blk.1.exp_probs_b.bias", vec![n_exp as u64], det_weights(1401, n_exp, 0.2));
        g.q8_0_tensor("blk.1.ffn_gate_exps.weight", vec![d as u64, ff_exp as u64, n_exp as u64], det_weights(1402, n_exp * ff_exp * d, 0.12));
        g.q8_0_tensor("blk.1.ffn_up_exps.weight", vec![d as u64, ff_exp as u64, n_exp as u64], det_weights(1403, n_exp * ff_exp * d, 0.12));
        g.q8_0_tensor("blk.1.ffn_down_exps.weight", vec![ff_exp as u64, d as u64, n_exp as u64], det_weights(1404, n_exp * d * ff_exp, 0.12));
        g.q8_0_tensor("blk.1.ffn_gate_shexp.weight", vec![d as u64, ff_exp as u64], det_weights(1405, ff_exp * d, 0.12));
        g.q8_0_tensor("blk.1.ffn_up_shexp.weight", vec![d as u64, ff_exp as u64], det_weights(1406, ff_exp * d, 0.12));
        g.q8_0_tensor("blk.1.ffn_down_shexp.weight", vec![ff_exp as u64, d as u64], det_weights(1407, d * ff_exp, 0.12));

        let path = std::env::temp_dir().join(format!("oaiy-minicpm5-gpu-{}.gguf", std::process::id()));
        g.write_to(&path);
        let file = gguf::GgufFile::open(&path).unwrap();
        let make = |_: usize, e: crate::llm::ExpertBlocks| -> crate::llm::Result<Box<dyn ggml_rs::exl3::Experts>> {
            let data = ggml_rs_wgpu::quant::moe::QuantExpertsData {
                hidden: e.hidden,
                ff: e.ff,
                experts: e.experts,
                gate: e.gate,
                up: e.up,
                down: e.down,
                shared: e.shared,
                routing: e.routing,
            };
            gpu.quant_experts(data).map_err(crate::llm::LlamaError::Config)
        };
        let model = crate::llm::Qwen35Model::from_gguf_with(&file, Arc::clone(&backend), Some(&make)).unwrap();
        let prompt = [2u32, 5, 9, 13, 17];
        let step_tok = [21u32];

        let mut kv_chain = crate::llm::KvCache::new(&*backend, 2, 32, n_kv, hd);
        let c_pre = model.forward(&prompt, &mut kv_chain).unwrap().to_host();
        let c_step = model.forward(&step_tok, &mut kv_chain).unwrap().to_host();
        assert!(model.chain.runs.load(Ordering::Relaxed) >= 2, "MiniCPM5-MoE must run GPU-chained");

        let mut kv_host = crate::llm::KvCache::new(&*backend, 2, 32, n_kv, hd);
        let h_pre = model.forward_embeds_host(&model.embed_text(&prompt), prompt.len(), &mut kv_host, None).unwrap().to_host();
        let h_step = model.forward_embeds_host(&model.embed_text(&step_tok), 1, &mut kv_host, None).unwrap().to_host();

        let cos_pre = cosine(c_pre.data(), h_pre.data());
        let cos_step = cosine(c_step.data(), h_step.data());
        assert!(cos_pre > 0.999, "MiniCPM5 GPU-chained prefill cosine={cos_pre}");
        assert!(cos_step > 0.999, "MiniCPM5 GPU-chained decode cosine={cos_step}");

        drop(model);
        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    // 2. Looped Nanbeige (Q8_0, 2 physical blocks x 2 loops = 4 KV layers) chained on ChainDecoder vs forward_host.
    {
        let mut g = MiniGguf::new();
        g.str("general.architecture", "nanbeige");
        g.u32("nanbeige.block_count", 2);
        g.u32("nanbeige.num_loops", 2);
        g.bool("nanbeige.skip_loop_final_norm", false);
        g.u32("nanbeige.context_length", 128);
        g.u32("nanbeige.embedding_length", d as u32);
        g.u32("nanbeige.feed_forward_length", ff_dense as u32);
        g.u32("nanbeige.attention.head_count", n_h as u32);
        g.u32("nanbeige.attention.head_count_kv", n_kv as u32);
        g.u32("nanbeige.attention.key_length", hd as u32);
        g.u32("nanbeige.attention.value_length", hd as u32);
        g.u32("nanbeige.rope.dimension_count", hd as u32);
        g.f32("nanbeige.rope.freq_base", 120_000_000.0);
        g.f32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5);
        g.str("tokenizer.ggml.model", "llama");
        g.str_arr("tokenizer.ggml.tokens", (0..vocab).map(|i| format!("▁t{i}")).collect());
        g.f32_arr("tokenizer.ggml.scores", vec![0.0; vocab]);
        g.i32_arr("tokenizer.ggml.token_type", vec![1; vocab]);
        g.u32("tokenizer.ggml.bos_token_id", 0);
        g.u32("tokenizer.ggml.eos_token_id", 1);

        g.f32_tensor("token_embd.weight", vec![d as u64, vocab as u64], det_weights(2001, vocab * d, 0.25));
        g.f32_tensor("output_norm.weight", vec![d as u64], det_weights(2002, d, 0.1).into_iter().map(|v| 1.0 + v).collect());
        g.q8_0_tensor("output.weight", vec![d as u64, vocab as u64], det_weights(2003, vocab * d, 0.2));
        for i in 0..2 {
            let b = 2100 + i as u64 * 40;
            g.f32_tensor(&format!("blk.{i}.attn_norm.weight"), vec![d as u64], det_weights(b, d, 0.1).into_iter().map(|v| 1.0 + v).collect());
            g.q8_0_tensor(&format!("blk.{i}.attn_q.weight"), vec![d as u64, (n_h * hd) as u64], det_weights(b + 1, n_h * hd * d, 0.12));
            g.q8_0_tensor(&format!("blk.{i}.attn_k.weight"), vec![d as u64, (n_kv * hd) as u64], det_weights(b + 2, n_kv * hd * d, 0.12));
            g.q8_0_tensor(&format!("blk.{i}.attn_v.weight"), vec![d as u64, (n_kv * hd) as u64], det_weights(b + 3, n_kv * hd * d, 0.12));
            g.q8_0_tensor(&format!("blk.{i}.attn_output.weight"), vec![(n_h * hd) as u64, d as u64], det_weights(b + 4, d * n_h * hd, 0.12));
            g.f32_tensor(&format!("blk.{i}.ffn_norm.weight"), vec![d as u64], det_weights(b + 5, d, 0.1).into_iter().map(|v| 1.0 + v).collect());
            g.q8_0_tensor(&format!("blk.{i}.ffn_gate.weight"), vec![d as u64, ff_dense as u64], det_weights(b + 6, ff_dense * d, 0.12));
            g.q8_0_tensor(&format!("blk.{i}.ffn_up.weight"), vec![d as u64, ff_dense as u64], det_weights(b + 7, ff_dense * d, 0.12));
            g.q8_0_tensor(&format!("blk.{i}.ffn_down.weight"), vec![ff_dense as u64, d as u64], det_weights(b + 8, d * ff_dense, 0.12));
        }

        let path = std::env::temp_dir().join(format!("oaiy-nanbeige-gpu-{}.gguf", std::process::id()));
        g.write_to(&path);
        let file = gguf::GgufFile::open(&path).unwrap();
        let model = crate::llm::LlamaModel::from_gguf(&file, Arc::clone(&backend)).unwrap();
        let prompt = [3u32, 7, 11, 15];
        let step_tok = [19u32];

        let mut kv_chain = model.new_kv_cache(32);
        let c_pre = model.forward(&prompt, &mut kv_chain).to_host();
        let c_step = model.forward(&step_tok, &mut kv_chain).to_host();
        let checked = model.check(&[23u32, 27u32], &mut kv_chain).expect("looped Nanbeige check runs GPU-chained");
        assert_eq!(checked.len(), 2);

        let mut kv_host = model.new_kv_cache(32);
        let h_pre = model.forward_host(&prompt, &mut kv_host).to_host();
        let h_step = model.forward_host(&step_tok, &mut kv_host).to_host();
        let h_chk0 = model.forward_host(&[23u32], &mut kv_host).to_host();
        let h_chk1 = model.forward_host(&[27u32], &mut kv_host).to_host();

        assert!(cosine(c_pre.data(), h_pre.data()) > 0.999, "Nanbeige GPU-chained prefill mismatch");
        assert!(cosine(c_step.data(), h_step.data()) > 0.999, "Nanbeige GPU-chained decode mismatch");
        assert!(cosine(checked[0].data(), h_chk0.data()) > 0.999, "Nanbeige GPU-chained check[0] mismatch");
        assert!(cosine(checked[1].data(), h_chk1.data()) > 0.999, "Nanbeige GPU-chained check[1] mismatch");

        drop(model);
        drop(file);
        let _ = std::fs::remove_file(&path);
    }
}
