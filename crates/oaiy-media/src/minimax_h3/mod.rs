//! Native pure-Rust MiniMax-H3 (joint 24 fps video + 32 kHz stereo audio) and MiniMax-H3-Image
//! (6-step PDD text-to-image + up-to-16-reference editing) pipelines on WebGPU.
//!
//! Supports all GGUF quant sizes (`Q2_K`..`Q8_0`, `UD-*` mixed-precision, `IQ4_NL`, `IQ4_XS`,
//! `Q4_0`/`Q5_0`, `F16`/`BF16`/`F32`) as well as single-file and sharded safetensors checkpoints
//! (BF16/F16/F32/FP8/INT8/W4A8), both pruned curve-table (`adaln_t_table`) and unpruned
//! (`time_embedder`) models, low-rank blocks, two-time HyperFlow Flash checkpoints, official
//! `pdd_fused_heads.safetensors`, and optional P-H3-Image / ClipProj text connectors.

#[cfg(feature = "webgpu")]
pub mod webgpu;

use crate::common::residency::Budget;
use candle_core::Result;
use oaiy_engine::json::Json;
use std::path::{Path, PathBuf};

/// Official 6-step Progressive Distribution Distillation (PDD) sigma schedule for `MiniMax-H3-Image`.
pub const PDD_SIGMAS: [f32; 7] = [
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
];

/// Default video flow shift for `MiniMax-H3` joint audio-video generation.
pub const DEFAULT_VIDEO_SHIFT: f32 = 12.0;
/// Default audio flow shift for `MiniMax-H3` joint audio-video generation.
pub const DEFAULT_AUDIO_SHIFT: f32 = 3.0;
/// Fixed MiniMax-H3 frame rate (frames per second).
pub const VIDEO_FPS: usize = 24;
/// MiniMax-H3 audio VAE output sample rate (Hz, stereo).
pub const AUDIO_SAMPLE_RATE: usize = 32_000;
/// Audio latent frame rate (`32000 / 800 = 40 Hz`).
pub const AUDIO_LATENT_RATE: f64 = 40.0;
/// Spatial scale of both MiniMax-H3 VAEs (16x downsampling; DiT patches 2x2 => 32 px grid).
pub const SIZE_STEP: usize = 32;
/// Maximum reference images accepted by MiniMax-H3-Image editing.
pub const MAX_IMAGE_REFERENCES: usize = 16;
/// Maximum reference images accepted by MiniMax-H3 Ref2VA video generation.
pub const MAX_VIDEO_REFERENCES: usize = 16;
/// Per-latent-frame temporal RoPE scale (`5/3`).
pub const FRAME_RESCALE: f32 = 5.0 / 3.0;
/// Timestep floor assigned to clean visual conditioning tokens (`fl2va` keyframes / image refs).
pub const VISUAL_COND_TIMESTEP: f32 = 0.999;
/// Timestep floor assigned to clean / frozen audio conditioning tokens (`comfy/ldm/minimax/model.py`).
pub const AUDIO_COND_TIMESTEP: f32 = 1.0;

/// Exact 24-channel VAE latent normalization means (`minimax_h3_vae.hpp:657-663`).
pub const LATENTS_MEAN: [f32; 24] = [
    0.858090341091156,
    -0.960659146308899,
    1.066164016723633,
    -0.509032547473907,
    -0.272758185863495,
    -1.367541432380676,
    -0.255325496196747,
    -0.269075542688370,
    -0.537684082984924,
    -0.046409729868174,
    0.665737032890320,
    0.196901276707649,
    -0.546060800552368,
    -0.403534203767776,
    -0.236830249428749,
    0.259284526109695,
    -0.301339447498322,
    0.211341992020607,
    -1.120684862136841,
    0.358193337917328,
    -0.042251437902451,
    0.260482996702194,
    0.228640928864479,
    0.705603182315826,
];

/// Exact 24-channel VAE latent normalization standard deviations (`minimax_h3_vae.hpp:664-670`).
pub const LATENTS_STD: [f32; 24] = [
    1.222377419471741,
    1.276726365089417,
    1.683177471160889,
    1.754945516586304,
    1.563621640205383,
    2.194143533706665,
    0.965313792228699,
    1.056988596916199,
    0.841948926448822,
    0.772995293140411,
    1.895593762397766,
    0.946841835975647,
    0.799680948257446,
    0.449889004230499,
    0.719739973545075,
    0.693629324436188,
    2.961095094680786,
    2.769419908523560,
    3.049618482589722,
    2.108805418014527,
    3.276226282119751,
    3.162735700607300,
    2.281681299209595,
    2.612784385681153,
];

/// ImageNet pixel normalization mean / std used by MiniMax-H3 Image and Video VAEs.
pub const PIXEL_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const PIXEL_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Flow-matching SNR time shift (`shift * t / (1 + (shift - 1) * t)`).
pub fn time_snr_shift(shift: f32, t: f32) -> f32 {
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    shift * t / (1.0 + (shift - 1.0) * t)
}

/// Convert a sigma on `from_shift` to the corresponding sigma on `to_shift`.
pub fn time_shift_sigma(sigma: f32, from_shift: f32, to_shift: f32) -> f32 {
    let base = sigma / (from_shift + sigma * (1.0 - from_shift));
    to_shift * base / (1.0 + (to_shift - 1.0) * base)
}

/// Video / audio discrete flow sigmas (`n + 1` points from `1.0` down to `0.0`).
pub fn flow_sigmas(n: usize, shift: f32) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..n {
        let t = 1.0 - (i as f32) / (n as f32);
        out.push(time_snr_shift(shift, t));
    }
    out.push(0.0);
    out
}

/// Piecewise-linearly interpolated PDD sigma schedule for `MiniMax-H3-Image` (`n = 6` returns exact `PDD_SIGMAS`).
pub fn pdd_sigmas(n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    if n == 6 {
        return PDD_SIGMAS.to_vec();
    }
    let mut out = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let pos = ((i as f32) / (n as f32)).clamp(0.0, 1.0) * 6.0;
        let idx = (pos as usize).min(5);
        let frac = pos - (idx as f32);
        out.push(PDD_SIGMAS[idx] + frac * (PDD_SIGMAS[idx + 1] - PDD_SIGMAS[idx]));
    }
    out
}

/// Blend weights over the 6 PDD output heads for a step `sigma -> sigma_next` (`minimax_h3.hpp:735-754`).
/// Head 0 is the base prediction (weight 1.0); heads `1..6` are additive offsets.
pub fn pdd_head_weights(sigma: f32, sigma_next: f32) -> [f32; 6] {
    let nearest = |value: f32| -> usize {
        let mut best_i = 0usize;
        let mut best_d = (PDD_SIGMAS[0] - value).abs();
        for (i, &s) in PDD_SIGMAS.iter().enumerate().skip(1) {
            let d = (s - value).abs();
            if d < best_d {
                best_d = d;
                best_i = i;
            }
        }
        best_i
    };
    let start = nearest(sigma).min(PDD_SIGMAS.len() - 2);
    let stop = nearest(sigma_next).max(start + 1);
    let mut w = [0.0f32; 6];
    w[0] = 1.0;
    let denom = PDD_SIGMAS[start] - PDD_SIGMAS[stop];
    if denom.abs() > 1e-12 {
        for i in start.max(1)..stop {
            w[i] = (PDD_SIGMAS[i] - PDD_SIGMAS[i + 1]) / denom;
        }
    }
    w
}

/// Align a requested video frame count upward onto the `17k + 5` grid (minimum `5`).
pub fn align_video_frames(frames: usize) -> usize {
    if frames <= 5 {
        5
    } else {
        5 + (frames - 5).div_ceil(17) * 17
    }
}

/// Video latent frame count for an aligned frame count on the `17k + 5` grid (`5k + 2`).
pub fn video_latent_frames(frames: usize) -> usize {
    if frames <= 5 {
        2
    } else {
        ((frames - 5) / 17) * 5 + 2
    }
}

/// Clip length (on the `17k + 5` grid at `fps`) long enough to hold `seconds` of audio without
/// truncating the final words, clamped to `5..=379`.
pub fn frames_for_audio(seconds: f64, fps: usize) -> usize {
    if !seconds.is_finite() || seconds <= 0.0 || fps == 0 {
        return 5;
    }
    let raw = ((seconds * (fps as f64) - 1e-6).ceil().max(1.0) as usize).clamp(5, 379);
    align_video_frames(raw).min(379)
}

/// Detect the active speech interval `(start_secs, end_secs)` in stereo audio using 50 ms RMS hops.
pub fn detect_speech_span(left: &[f32], right: &[f32], sample_rate: usize) -> Option<(f64, f64)> {
    let n = left.len().min(right.len());
    if n == 0 || sample_rate == 0 {
        return None;
    }
    let hop = (sample_rate / 20).max(1);
    let mut first: Option<usize> = None;
    let mut last: Option<usize> = None;
    let mut idx = 0usize;
    let mut i = 0usize;
    while i < n {
        let end = (i + hop).min(n);
        let len = (end - i) as f64;
        let mut sum_sq = 0.0f64;
        for k in i..end {
            let m = 0.5 * (left[k] as f64 + right[k] as f64);
            sum_sq += m * m;
        }
        let rms = (sum_sq / len).sqrt();
        if rms > 0.015 {
            first.get_or_insert(idx);
            last = Some(idx);
        }
        i = end;
        idx += 1;
    }
    let (s, e) = (first?, last?);
    let start_s = (s * hop) as f64 / (sample_rate as f64);
    let end_s = (((e + 1) * hop).min(n)) as f64 / (sample_rate as f64);
    Some((start_s, end_s))
}

/// Prepend `offset_secs` of leading silence to stereo 32 kHz audio planes so speech starts after an initial beat.
pub fn pad_audio_silence(planes: &mut [Vec<f32>; 2], offset_secs: f64, sample_rate: usize) {
    if !offset_secs.is_finite() || offset_secs <= 0.0 || sample_rate == 0 {
        return;
    }
    let pad = (offset_secs.clamp(0.0, 15.0) * (sample_rate as f64)).round() as usize;
    if pad == 0 {
        return;
    }
    for ch in planes.iter_mut() {
        let mut out = vec![0.0f32; pad + ch.len()];
        out[pad..].copy_from_slice(ch);
        *ch = out;
    }
}

/// Inject MiniMax-H3 native `<d>...</d>` dialogue tokens anchored to `speech_start_secs` so long
/// lists of silent opening actions do not push lip movement past the actual audio track.
pub fn inject_dialogue_prompt(
    prompt: &str,
    words: &str,
    speech_start_secs: Option<f64>,
    language: Option<&str>,
) -> String {
    let trimmed_prompt = prompt.trim();
    let trimmed_words = words.trim();
    if trimmed_words.is_empty() || trimmed_prompt.contains("<d>") {
        return trimmed_prompt.to_owned();
    }
    let escaped = trimmed_words.replace('"', "'");
    let tag = match language.map(str::trim).filter(|l| !l.is_empty()) {
        Some(lang) => format!("<d>[{lang}] {escaped}</d>"),
        None => format!("<d>{escaped}</d>"),
    };
    let start = speech_start_secs.unwrap_or(0.0).max(0.0);
    let low = trimmed_prompt.to_ascii_lowercase();
    let no_sub_suffix = if low.contains("subtitle") || low.contains("caption") {
        ""
    } else {
        " Clean full-bleed frame with no subtitles, no captions, and no on-screen text."
    };
    if start < 0.8 {
        format!(
            "On-camera talking shot: in close-up from the very first moment, the single speaker faces clearly toward camera and articulates with visible moving lips and jaw in tight sync with their voice saying {tag}. {trimmed_prompt}{no_sub_suffix}"
        )
    } else {
        format!(
            "{trimmed_prompt} After a brief silent opening beat, starting at {start:.1} s the single speaker in close-up faces clearly toward camera and articulates with visible moving lips and jaw in tight sync with their voice saying {tag}.{no_sub_suffix}"
        )
    }
}

/// Audio latent length at 40 Hz (`round(frames * 40 / fps).max(1)`).
pub fn audio_latent_frames(frames: usize, fps: usize) -> usize {
    if frames == 0 || fps == 0 {
        return 1;
    }
    ((frames as f64) * AUDIO_LATENT_RATE / (fps as f64)).round().max(1.0) as usize
}

/// Sinusoidal timestep embedding (`max_period = 10000`, `flip_sin_to_cos = true`, `scale = 1.0`).
/// Returns `[timesteps.len(), dim]` flattened row-major (`cos` half then `sin` half).
pub fn timestep_embedding(timesteps: &[f32], dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; timesteps.len() * dim];
    let log_max = (10_000.0f64).ln();
    for (ri, &t) in timesteps.iter().enumerate() {
        let row = &mut out[ri * dim..(ri + 1) * dim];
        for i in 0..half {
            let freq = (-log_max * (i as f64) / (half as f64)).exp();
            let arg = (t as f64) * freq;
            row[i] = arg.cos() as f32;
            row[half + i] = arg.sin() as f32;
        }
    }
    out
}

/// Per-latent-frame RoPE temporal span (`(5/3) * [1, 4, 4, 4, 4][frame % 5]`).
pub fn video_span(frame: usize) -> f32 {
    const SPANS: [f32; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
    FRAME_RESCALE * SPANS[frame % 5]
}

/// Normalized, centered spatial patch coordinates scaled by 32 (`minimax_h3.hpp:1099-1109`).
pub fn spatial_axis(latent_dim: usize, sqrt_area: f32) -> Vec<f32> {
    let count = latent_dim / 2;
    let ratio = (latent_dim as f32) / sqrt_area;
    let step = ratio / (count as f32);
    let bias = (1.0 - ratio) * 0.5;
    (0..count).map(|i| ((i as f32) * step + bias) * 32.0).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceKind {
    Image,
    Video,
    Audio,
    VideoAudio,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReferenceBlock {
    pub kind: ReferenceKind,
    pub video_index: Option<usize>,
    pub audio_index: Option<usize>,
    /// Optional target-relative frame index (`None` means sequential cursor before target).
    pub frame_index: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenModulationSpan {
    pub start: usize,
    pub end: usize,
    pub modulation_row: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SequenceKind {
    Text,
    ConditionVideo,
    ConditionAudio,
    TargetAudio,
    TargetVideo,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceSegment {
    pub start: usize,
    pub end: usize,
    pub kind: SequenceKind,
    pub source_index: Option<usize>,
}

/// Packed single-stream token positions, AdaLN modulation spans, and distinct `(t, r)` timestep rows.
#[derive(Clone, Debug)]
pub struct PackedSequenceLayout {
    /// `[total_tokens, 3]` `(t, h, w)` RoPE coordinates.
    pub positions: Vec<f32>,
    pub segments: Vec<TokenModulationSpan>,
    pub sequence_segments: Vec<SequenceSegment>,
    pub video_segment: TokenModulationSpan,
    pub audio_segment: Option<TokenModulationSpan>,
    pub timesteps: Vec<f32>,
    pub endpoints: Vec<f32>,
    pub total_tokens: usize,
}

fn find_or_add_timestep(timesteps: &mut Vec<f32>, endpoints: &mut Vec<f32>, t: f32, r: f32) -> usize {
    for (i, (&tv, &rv)) in timesteps.iter().zip(endpoints.iter()).enumerate() {
        if tv == t && rv == r {
            return i;
        }
    }
    timesteps.push(t);
    endpoints.push(r);
    timesteps.len() - 1
}

/// Build the exact MiniMax-H3 single-stream layout (`minimax_h3.hpp:1122-1335`).
/// `condition_video_shapes`: `(t, h, w)` in latent units (each `h`, `w` even).
/// `condition_audio_lens`: latent frame lengths at 40 Hz.
#[allow(clippy::too_many_arguments)]
pub fn build_layout(
    text_len: usize,
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    audio_t: usize,
    condition_video_shapes: &[(usize, usize, usize)],
    condition_audio_lens: &[usize],
    keyframe_indices: &[usize],
    reference_blocks: &[ReferenceBlock],
    text_tags: &[u8],
    video_t: f32,
    audio_timestep: f32,
    video_r: f32,
    audio_r: f32,
) -> PackedSequenceLayout {
    let sqrt_area = ((latent_h * latent_w) as f32).sqrt();
    let h_axis = spatial_axis(latent_h, sqrt_area);
    let w_axis = spatial_axis(latent_w, sqrt_area);
    let frame_rows = h_axis.len() * w_axis.len();

    let mut positions = Vec::new();
    let mut segments = Vec::new();
    let mut sequence_segments = Vec::new();
    let mut timesteps = Vec::new();
    let mut endpoints = Vec::new();

    for i in 0..text_len {
        positions.extend_from_slice(&[i as f32, 0.0, 0.0]);
    }
    sequence_segments.push(SequenceSegment {
        start: 0,
        end: text_len,
        kind: SequenceKind::Text,
        source_index: None,
    });

    let condition_t = video_t.max(VISUAL_COND_TIMESTEP);
    let audio_condition_t = audio_timestep.max(1.0);
    let video_time_row = find_or_add_timestep(&mut timesteps, &mut endpoints, video_t, video_r);
    let audio_time_row = find_or_add_timestep(&mut timesteps, &mut endpoints, audio_timestep, audio_r);
    let condition_time_row = find_or_add_timestep(&mut timesteps, &mut endpoints, condition_t, condition_t);
    let audio_condition_time_row = find_or_add_timestep(&mut timesteps, &mut endpoints, audio_condition_t, audio_condition_t);

    if text_len > 0 {
        let tag_at = |i: usize| -> usize { text_tags.get(i).copied().unwrap_or(1) as usize };
        let mut run_start = 0usize;
        let mut cur_tag = tag_at(0);
        for i in 1..=text_len {
            let next_tag = if i < text_len { Some(tag_at(i)) } else { None };
            if next_tag != Some(cur_tag) {
                segments.push(TokenModulationSpan {
                    start: run_start,
                    end: i,
                    modulation_row: video_time_row * 3 + cur_tag,
                });
                run_start = i;
                if let Some(nt) = next_tag {
                    cur_tag = nt;
                }
            }
        }
    }
    let mut row = text_len;

    let cond_axes = |shape: (usize, usize, usize)| -> (Vec<f32>, Vec<f32>) {
        let (_, ch, cw) = shape;
        let area = ((ch * cw) as f32).sqrt();
        (spatial_axis(ch, area), spatial_axis(cw, area))
    };

    let append_audio_positions = |positions: &mut Vec<f32>, len: usize, cursor: f32, w_low: f32, w_high: f32| {
        for ch in 0..2 {
            let w = if ch == 0 { w_low } else { w_high };
            for t in 0..len {
                positions.extend_from_slice(&[cursor + (t as f32), 0.0, w]);
            }
        }
    };

    let reference_end = |block: &ReferenceBlock, start: f32| -> f32 {
        let mut end = if block.kind == ReferenceKind::Image { start + 1.0 } else { start };
        if block.kind != ReferenceKind::Image {
            if let Some(vi) = block.video_index {
                for t in 0..condition_video_shapes[vi].0 {
                    end += video_span(t);
                }
            }
        }
        if let Some(ai) = block.audio_index {
            end = end.max(start + (condition_audio_lens[ai] as f32));
        }
        end
    };

    let mut cursor = text_len as f32;
    if reference_blocks.is_empty() {
        for (index, &shape) in condition_video_shapes.iter().enumerate() {
            let (ha, wa) = cond_axes(shape);
            let count = shape.0 * ha.len() * wa.len();
            let kf_t = match keyframe_indices.get(index).copied() {
                Some(fi) => (text_len as f32) + FRAME_RESCALE * (fi as f32),
                None => text_len as f32,
            };
            let mut t_cur = kf_t;
            for t in 0..shape.0 {
                for &h in &ha {
                    for &w in &wa {
                        positions.extend_from_slice(&[t_cur, h, w]);
                    }
                }
                t_cur += video_span(t);
            }
            sequence_segments.push(SequenceSegment {
                start: row,
                end: row + count,
                kind: SequenceKind::ConditionVideo,
                source_index: Some(index),
            });
            segments.push(TokenModulationSpan {
                start: row,
                end: row + count,
                modulation_row: condition_time_row * 3,
            });
            row += count;
        }
    }

    let mut target_start = cursor;
    for block in reference_blocks {
        if block.frame_index.is_none() {
            target_start = reference_end(block, target_start);
        }
    }

    for block in reference_blocks {
        let start = match block.frame_index {
            None => cursor,
            Some(fi) => target_start + FRAME_RESCALE * (fi as f32),
        };
        if matches!(block.kind, ReferenceKind::Audio | ReferenceKind::VideoAudio) {
            if let Some(ai) = block.audio_index {
                let (w_low, w_high) = if let Some(vi) = block.video_index {
                    let (_, wa) = cond_axes(condition_video_shapes[vi]);
                    (*wa.first().unwrap_or(&0.0), *wa.last().unwrap_or(&0.0))
                } else {
                    (*w_axis.first().unwrap_or(&0.0), *w_axis.last().unwrap_or(&0.0))
                };
                let len = condition_audio_lens[ai];
                let count = len * 2;
                append_audio_positions(&mut positions, len, start, w_low, w_high);
                sequence_segments.push(SequenceSegment {
                    start: row,
                    end: row + count,
                    kind: SequenceKind::ConditionAudio,
                    source_index: Some(ai),
                });
                segments.push(TokenModulationSpan {
                    start: row,
                    end: row + count,
                    modulation_row: audio_condition_time_row * 3 + 2,
                });
                row += count;
            }
        }
        if block.kind != ReferenceKind::Audio {
            if let Some(vi) = block.video_index {
                let shape = condition_video_shapes[vi];
                let (ha, wa) = cond_axes(shape);
                let count = shape.0 * ha.len() * wa.len();
                let mut t_cur = start;
                for t in 0..shape.0 {
                    for &h in &ha {
                        for &w in &wa {
                            positions.extend_from_slice(&[t_cur, h, w]);
                        }
                    }
                    t_cur += video_span(t);
                }
                sequence_segments.push(SequenceSegment {
                    start: row,
                    end: row + count,
                    kind: SequenceKind::ConditionVideo,
                    source_index: Some(vi),
                });
                segments.push(TokenModulationSpan {
                    start: row,
                    end: row + count,
                    modulation_row: condition_time_row * 3,
                });
                row += count;
            }
        }
        if block.frame_index.is_none() {
            cursor = reference_end(block, cursor);
        }
    }

    let audio_segment = if audio_t > 0 {
        let audio_start = row;
        let w_low = *w_axis.first().unwrap_or(&0.0);
        let w_high = *w_axis.last().unwrap_or(&0.0);
        append_audio_positions(&mut positions, audio_t, cursor, w_low, w_high);
        let count = audio_t * 2;
        sequence_segments.push(SequenceSegment {
            start: audio_start,
            end: audio_start + count,
            kind: SequenceKind::TargetAudio,
            source_index: None,
        });
        segments.push(TokenModulationSpan {
            start: audio_start,
            end: audio_start + count,
            modulation_row: audio_time_row * 3 + 2,
        });
        row += count;
        Some(TokenModulationSpan {
            start: audio_start,
            end: audio_start + count,
            modulation_row: audio_time_row,
        })
    } else {
        None
    };

    let video_start = row;
    let mut v_cur = cursor;
    for t in 0..latent_t {
        for &h in &h_axis {
            for &w in &w_axis {
                positions.extend_from_slice(&[v_cur, h, w]);
            }
        }
        v_cur += video_span(t);
    }
    let video_rows = latent_t * frame_rows;
    let video_segment = TokenModulationSpan {
        start: video_start,
        end: video_start + video_rows,
        modulation_row: video_time_row,
    };
    sequence_segments.push(SequenceSegment {
        start: video_start,
        end: video_start + video_rows,
        kind: SequenceKind::TargetVideo,
        source_index: None,
    });
    segments.push(TokenModulationSpan {
        start: video_start,
        end: video_start + video_rows,
        modulation_row: video_time_row * 3,
    });
    row += video_rows;

    PackedSequenceLayout {
        positions,
        segments,
        sequence_segments,
        video_segment,
        audio_segment,
        timesteps,
        endpoints,
        total_tokens: row,
    }
}

/// Resolve an optional explicit path field, or fall back to a subpath under `base` if it exists.
fn opt_path(j: &Json, key: &str) -> std::result::Result<Option<PathBuf>, String> {
    match j.get(key) {
        None | Some(Json::Null) => Ok(None),
        Some(v) => {
            let s = v.as_str().ok_or_else(|| format!("{key} must be a string"))?.trim();
            if s.is_empty() {
                Ok(None)
            } else {
                Ok(Some(PathBuf::from(s)))
            }
        }
    }
}

fn find_tokenizer(explicit: Option<PathBuf>, base: Option<&Path>, text_encoder: &Path, transformer: &Path) -> Option<PathBuf> {
    if let Some(p) = explicit {
        return Some(p);
    }
    let mut dirs = Vec::new();
    if let Some(b) = base {
        dirs.push(b.to_path_buf());
    }
    if text_encoder.is_dir() {
        dirs.push(text_encoder.to_path_buf());
    }
    if let Some(p) = text_encoder.parent() {
        dirs.push(p.to_path_buf());
    }
    if transformer.is_dir() {
        dirs.push(transformer.to_path_buf());
    }
    if let Some(p) = transformer.parent() {
        dirs.push(p.to_path_buf());
    }
    for dir in dirs {
        for rel in [
            "tokenizer.json",
            "processor/tokenizer.json",
            "tokenizer/tokenizer.json",
            "FL2VA/processor/tokenizer.json",
            "Ref2VA/processor/tokenizer.json",
        ] {
            let cand = dir.join(rel);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    None
}

fn parse_prompts(j: &Json) -> std::result::Result<Vec<String>, String> {
    if let Some(arr) = j.get("prompts").and_then(Json::as_array) {
        if arr.is_empty() {
            return Err("prompts must be nonempty".into());
        }
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item.as_str().ok_or("each entry in prompts must be a string")?;
            if s.trim().is_empty() {
                return Err("prompts entries must be nonempty strings".into());
            }
            out.push(s.to_owned());
        }
        return Ok(out);
    }
    let s = j
        .get("prompt")
        .and_then(Json::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or("prompt must be a nonempty string")?;
    Ok(vec![s.to_owned()])
}

fn parse_images(j: &Json, key: &str, max: usize) -> std::result::Result<Vec<PathBuf>, String> {
    match j.get(key) {
        None | Some(Json::Null) => Ok(Vec::new()),
        Some(v) => {
            let arr = v.as_array().ok_or_else(|| format!("{key} must be an array of paths"))?;
            if arr.len() > max {
                return Err(format!("MiniMax-H3 takes at most {max} reference images (got {})", arr.len()));
            }
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                let s = item.as_str().filter(|s| !s.trim().is_empty()).ok_or_else(|| format!("{key} entries must be nonempty path strings"))?;
                out.push(PathBuf::from(s));
            }
            Ok(out)
        }
    }
}

fn parse_device(j: &Json) -> std::result::Result<usize, String> {
    match j.get("device") {
        None | Some(Json::Null) => Ok(0),
        Some(v) => {
            let n = v.as_i64().ok_or("device must be an integer")?;
            if !(0..=64).contains(&n) {
                return Err("device must be between 0 and 64".into());
            }
            Ok(n as usize)
        }
    }
}

fn parse_seed(j: &Json) -> std::result::Result<u64, String> {
    match j.get("seed") {
        None | Some(Json::Null) => Ok(42),
        Some(v) => {
            if let Some(i) = v.as_i64() {
                Ok(i as u64)
            } else if let Some(f) = v.as_f64().filter(|f| f.is_finite() && *f >= 0.0) {
                Ok(f as u64)
            } else {
                Err("seed must be an integer".into())
            }
        }
    }
}

fn parse_side(j: &Json, key: &str, default: usize) -> std::result::Result<usize, String> {
    match j.get(key) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => {
            let n = v.as_i64().ok_or_else(|| format!("{key} must be an integer"))?;
            if !(64..=4096).contains(&n) {
                return Err(format!("{key} must be between 64 and 4096"));
            }
            let u = n as usize;
            if u % SIZE_STEP != 0 {
                return Err(format!("{key} ({u}) must be a multiple of {SIZE_STEP} for MiniMax-H3"));
            }
            Ok(u)
        }
    }
}

/// A single safetensors LoRA adapter entry (`{"path": "...", "strength": 1.0}`).
#[derive(Clone, Debug, PartialEq)]
pub struct LoraSpec {
    pub path: PathBuf,
    pub strength: f32,
}

fn parse_loras(j: &Json) -> std::result::Result<Vec<LoraSpec>, String> {
    let mut out = Vec::new();
    let mut push_one = |item: &Json| -> std::result::Result<(), String> {
        let path_str = item
            .as_str()
            .or_else(|| item.get("path").and_then(Json::as_str))
            .filter(|s| !s.trim().is_empty())
            .ok_or("each MiniMax-H3 LoRA entry must have a nonempty `path`")?;
        let strength = match item.get("strength") {
            None | Some(Json::Null) => 1.0,
            Some(v) => v
                .as_f64()
                .filter(|c| c.is_finite() && (-4.0..=4.0).contains(c))
                .ok_or("LoRA strength must be a number between -4 and 4")? as f32,
        };
        out.push(LoraSpec {
            path: PathBuf::from(path_str),
            strength,
        });
        Ok(())
    };
    if let Some(single) = j.get("lora").filter(|v| !matches!(v, Json::Null)) {
        push_one(single)?;
    }
    if let Some(list) = j.get("loras").filter(|v| !matches!(v, Json::Null)) {
        let arr = list.as_array().ok_or("loras must be an array")?;
        if arr.len() > 16 {
            return Err("MiniMax-H3 supports at most 16 stacked LoRAs".into());
        }
        for item in arr {
            push_one(item)?;
        }
    }
    Ok(out)
}

/// Request for `architecture = "minimax-h3-image"`.
#[derive(Clone, Debug)]
pub struct ImageRequest {
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    pub vae: PathBuf,
    pub tokenizer: Option<PathBuf>,
    pub mmproj: Option<PathBuf>,
    pub connector: Option<PathBuf>,
    pub pdd_heads: Option<PathBuf>,
    pub loras: Vec<LoraSpec>,
    pub prompts: Vec<String>,
    pub images: Vec<PathBuf>,
    pub output: PathBuf,
    pub width: usize,
    pub height: usize,
    pub n: usize,
    pub steps: usize,
    pub cfg: f32,
    pub seed: u64,
    pub device: usize,
    pub budget: Budget,
    pub tile_size: usize,
    pub tile_overlap: f32,
}

impl ImageRequest {
    pub fn parse(j: &Json) -> std::result::Result<Self, String> {
        let base = opt_path(j, "base")?;
        let transformer = opt_path(j, "transformer")?
            .or_else(|| base.as_ref().map(|b| b.join("transformer")).filter(|p| p.exists()))
            .ok_or("MiniMax-H3-Image requires `transformer` (GGUF, safetensors, or diffusers folder) or `base`")?;
        let text_encoder = opt_path(j, "text_encoder")?
            .or_else(|| base.as_ref().map(|b| b.join("text_encoder")).filter(|p| p.exists()))
            .ok_or("MiniMax-H3-Image requires `text_encoder` (Qwen3-VL-32B GGUF/safetensors, or 4B/8B with `connector`)")?;
        let vae = opt_path(j, "vae")?
            .or_else(|| base.as_ref().map(|b| b.join("vae")).filter(|p| p.exists()))
            .ok_or("MiniMax-H3-Image requires `vae` (minimax_h3_image_vae_fp16.safetensors or vae/ folder; incompatible with video VAE)")?;
        let tokenizer = find_tokenizer(opt_path(j, "tokenizer")?, base.as_deref(), &text_encoder, &transformer);
        let mmproj = opt_path(j, "mmproj")?.or_else(|| opt_path(j, "vision_projector").ok().flatten());
        let connector = opt_path(j, "connector")?;
        let pdd_heads = opt_path(j, "pdd_heads")?.or_else(|| {
            let candidates = [
                base.as_ref().map(|b| b.join("pdd_fused_heads.safetensors")),
                transformer.parent().map(|p| p.join("pdd_fused_heads.safetensors")),
                Some(transformer.join("pdd_fused_heads.safetensors")),
            ];
            candidates.into_iter().flatten().find(|p| p.is_file())
        });
        let loras = parse_loras(j)?;
        let prompts = parse_prompts(j)?;
        let images = parse_images(j, "images", MAX_IMAGE_REFERENCES)?;
        let output = opt_path(j, "output_dir")?.ok_or("output_dir is required")?;
        let width = parse_side(j, "width", 1024)?;
        let height = parse_side(j, "height", 1024)?;
        if width.saturating_mul(height) > 2048 * 2048 {
            return Err("MiniMax-H3-Image output area must be at most 2048x2048 pixels".into());
        }
        let n = match j.get("n") {
            None | Some(Json::Null) => 1,
            Some(v) => {
                let x = v.as_i64().ok_or("n must be an integer")?;
                if !(1..=16).contains(&x) {
                    return Err("n must be between 1 and 16".into());
                }
                x as usize
            }
        };
        let steps = match j.get("steps") {
            None | Some(Json::Null) => 6,
            Some(v) => {
                let x = v.as_i64().ok_or("steps must be an integer")?;
                if !(1..=50).contains(&x) {
                    return Err("steps must be between 1 and 50".into());
                }
                x as usize
            }
        };
        let cfg = match j.get("cfg") {
            None | Some(Json::Null) => 1.0,
            Some(v) => {
                let x = v.as_f64().filter(|c| c.is_finite() && (0.0..=20.0).contains(c)).ok_or("cfg must be a number from 0 to 20")?;
                x as f32
            }
        };
        let seed = parse_seed(j)?;
        let device = parse_device(j)?;
        let budget = Budget::parse(j)?;
        let tile_size = match j.get("vae_tile_size") {
            None | Some(Json::Null) => 256,
            Some(v) => {
                let x = v.as_i64().filter(|&n| n >= 64 && n <= 2048 && n % 16 == 0).ok_or("vae_tile_size must be a multiple of 16 between 64 and 2048")?;
                x as usize
            }
        };
        let tile_overlap = match j.get("vae_tile_overlap") {
            None | Some(Json::Null) => 0.25,
            Some(v) => v.as_f64().filter(|c| c.is_finite() && (0.0..0.5).contains(c)).ok_or("vae_tile_overlap must be in [0, 0.5)")? as f32,
        };
        Ok(Self {
            transformer,
            text_encoder,
            vae,
            tokenizer,
            mmproj,
            connector,
            pdd_heads,
            loras,
            prompts,
            images,
            output,
            width,
            height,
            n,
            steps,
            cfg,
            seed,
            device,
            budget,
            tile_size,
            tile_overlap,
        })
    }
}

/// Request for `kind = "video", model = "minimax-h3"`.
#[derive(Clone, Debug)]
pub struct VideoRequest {
    pub model: String,
    pub transformer: PathBuf,
    pub text_encoder: PathBuf,
    pub vae: PathBuf,
    pub audio_vae: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub mmproj: Option<PathBuf>,
    pub connector: Option<PathBuf>,
    pub loras: Vec<LoraSpec>,
    pub prompt: String,
    pub image: Option<PathBuf>,
    pub end_image: Option<PathBuf>,
    pub references: Vec<PathBuf>,
    /// Optional input soundtrack / dialogue audio file encoded via the audio VAE for lip-sync conditioning.
    pub audio_file: Option<PathBuf>,
    /// Optional inline TTS request (`crate::tts::Request`) synthesized before video generation.
    pub speech: Option<Json>,
    /// Optional spoken transcript injected into the prompt when not already present.
    pub transcript: Option<String>,
    /// Conditioning mode for supplied audio: `"frozen"` (default, clean `t_a = 1.0`), `"inpaint"`, or `"guide"`.
    pub soundtrack_mode: String,
    /// Optional leading silence offset (seconds, `0..=15`) prepended to `audio_file`/`speech` so dialogue starts after a reaction beat.
    pub audio_offset_secs: f64,
    /// True when inline TTS (`speech`) was requested (exact duration unknown to caller until synthesized).
    pub inline_speech: bool,
    /// When true (audio/speech supplied without explicit `frames`/`seconds`), size the clip from audio duration.
    pub frames_from_audio: bool,
    pub output: PathBuf,
    pub ffmpeg: String,
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub fps: usize,
    pub steps: usize,
    pub cfg: f32,
    pub video_shift: f32,
    pub audio_shift: f32,
    pub seed: u64,
    pub device: usize,
    pub budget: Budget,
    pub tile_size: usize,
    pub tile_overlap: f32,
}

impl VideoRequest {
    pub fn parse(j: &Json) -> std::result::Result<Self, String> {
        let model = j.get("model").and_then(Json::as_str).unwrap_or("minimax-h3").to_string();
        let base = opt_path(j, "base")?;
        let transformer = opt_path(j, "transformer")?
            .or_else(|| base.as_ref().map(|b| b.join("transformer")).filter(|p| p.exists()))
            .ok_or("MiniMax-H3 video requires `transformer` (GGUF, safetensors, or diffusers folder) or `base`")?;
        let text_encoder = opt_path(j, "text_encoder")?
            .or_else(|| base.as_ref().map(|b| b.join("text_encoder")).filter(|p| p.exists()))
            .ok_or("MiniMax-H3 video requires `text_encoder` (Qwen3-VL-32B GGUF/safetensors)")?;
        let vae = opt_path(j, "vae")?
            .or_else(|| base.as_ref().map(|b| b.join("video_vae")).filter(|p| p.exists()))
            .or_else(|| base.as_ref().map(|b| b.join("vae")).filter(|p| p.exists()))
            .ok_or("MiniMax-H3 video requires `vae` (minimax_h3_video_vae_fp16.safetensors or video_vae/ folder)")?;
        let audio_disabled = j.get("audio").and_then(Json::as_bool) == Some(false);
        let audio_vae = if audio_disabled {
            None
        } else {
            opt_path(j, "audio_vae")?
                .or_else(|| base.as_ref().map(|b| b.join("audio_vae")).filter(|p| p.exists()))
        };
        let tokenizer = find_tokenizer(opt_path(j, "tokenizer")?, base.as_deref(), &text_encoder, &transformer);
        let mmproj = opt_path(j, "mmproj")?.or_else(|| opt_path(j, "vision_projector").ok().flatten());
        let connector = opt_path(j, "connector")?;
        let loras = parse_loras(j)?;
        let prompt = j
            .get("prompt")
            .and_then(Json::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("prompt must be a nonempty string")?
            .to_owned();
        let image = opt_path(j, "image")?;
        let end_image = opt_path(j, "end_image")?;
        let references = parse_images(j, "images", MAX_VIDEO_REFERENCES)?;
        if !references.is_empty() && (image.is_some() || end_image.is_some()) {
            return Err("MiniMax-H3 reference images and start/end keyframes cannot be combined".into());
        }
        let audio_file = opt_path(j, "audio_file")?;
        let speech = j.get("speech").filter(|v| !matches!(v, Json::Null)).cloned();
        if audio_file.is_some() && speech.is_some() {
            return Err("MiniMax-H3 takes audio_file or speech, not both".into());
        }
        let follows_audio = audio_file.is_some() || speech.is_some();
        if follows_audio {
            if audio_disabled {
                return Err("the soundtrack is the clip's audio; leave audio on".into());
            }
            if audio_vae.is_none() {
                return Err("MiniMax-H3 requires `audio_vae` to follow an audio_file or speech soundtrack".into());
            }
        }
        let transcript = j
            .get("transcript")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        let soundtrack_mode = match j.get("soundtrack_mode").and_then(Json::as_str).unwrap_or("frozen") {
            m @ ("frozen" | "inpaint" | "guide") => m.to_owned(),
            _ => return Err("soundtrack_mode must be frozen, inpaint, or guide".into()),
        };
        let audio_offset_secs = match j.get("audio_offset") {
            None | Some(Json::Null) => 0.0,
            Some(v) => v
                .as_f64()
                .filter(|c| c.is_finite() && (0.0..=15.0).contains(c))
                .ok_or("audio_offset must be a number between 0 and 15 seconds")?,
        };
        let inline_speech = speech.is_some();
        let output = opt_path(j, "output_dir")?.ok_or("output_dir is required")?;
        let ffmpeg = j
            .get("ffmpeg")
            .and_then(Json::as_str)
            .filter(|s| !s.trim().is_empty())
            .unwrap_or("ffmpeg")
            .to_owned();
        let width = parse_side(j, "width", 832)?;
        let height = parse_side(j, "height", 480)?;
        if width.saturating_mul(height) > 1920 * 1088 {
            return Err("MiniMax-H3 video frame area must be at most 1920x1088 pixels".into());
        }
        let fps = match j.get("fps") {
            None | Some(Json::Null) => VIDEO_FPS,
            Some(v) => {
                let x = v.as_i64().ok_or("fps must be an integer")?;
                if x != VIDEO_FPS as i64 {
                    return Err(format!("MiniMax-H3 runs at a fixed {VIDEO_FPS} fps (got {x})"));
                }
                VIDEO_FPS
            }
        };
        let explicit_length = j.get("frames").is_some_and(|v| !matches!(v, Json::Null))
            || j.get("seconds").and_then(Json::as_f64).is_some_and(|s| s.is_finite() && s > 0.0);
        let frames_from_audio = follows_audio && !explicit_length;
        let raw_frames = match j.get("frames") {
            None | Some(Json::Null) => match j.get("seconds").and_then(Json::as_f64) {
                Some(sec) if sec.is_finite() && sec > 0.0 => (sec * (fps as f64)).round() as usize,
                _ => 124, // ~5.17 s at 24 fps (17*7 + 5)
            },
            Some(v) => {
                let x = v.as_i64().ok_or("frames must be an integer")?;
                if !(1..=379).contains(&x) {
                    return Err("frames must be between 1 and 379".into());
                }
                x as usize
            }
        };
        let frames = align_video_frames(raw_frames).min(379);
        let steps = match j.get("steps") {
            None | Some(Json::Null) => 8,
            Some(v) => {
                let x = v.as_i64().ok_or("steps must be an integer")?;
                if !(1..=50).contains(&x) {
                    return Err("steps must be between 1 and 50".into());
                }
                x as usize
            }
        };
        let cfg = match j.get("cfg") {
            None | Some(Json::Null) => 1.0,
            Some(v) => v.as_f64().filter(|c| c.is_finite() && (0.0..=20.0).contains(c)).ok_or("cfg must be a number from 0 to 20")? as f32,
        };
        let video_shift = match j.get("video_shift").or_else(|| j.get("shift")) {
            None | Some(Json::Null) => DEFAULT_VIDEO_SHIFT,
            Some(v) => v.as_f64().filter(|c| c.is_finite() && (0.1..=50.0).contains(c)).ok_or("video_shift must be in [0.1, 50]")? as f32,
        };
        let audio_shift = match j.get("audio_shift") {
            None | Some(Json::Null) => DEFAULT_AUDIO_SHIFT,
            Some(v) => v.as_f64().filter(|c| c.is_finite() && (0.1..=50.0).contains(c)).ok_or("audio_shift must be in [0.1, 50]")? as f32,
        };
        let seed = parse_seed(j)?;
        let device = parse_device(j)?;
        let budget = Budget::parse(j)?;
        let tile_size = match j.get("vae_tile_size") {
            None | Some(Json::Null) => 256,
            Some(v) => {
                let x = v.as_i64().filter(|&n| n >= 64 && n <= 2048 && n % 16 == 0).ok_or("vae_tile_size must be a multiple of 16 between 64 and 2048")?;
                x as usize
            }
        };
        let tile_overlap = match j.get("vae_tile_overlap") {
            None | Some(Json::Null) => 0.25,
            Some(v) => v.as_f64().filter(|c| c.is_finite() && (0.0..0.5).contains(c)).ok_or("vae_tile_overlap must be in [0, 0.5)")? as f32,
        };
        Ok(Self {
            model,
            transformer,
            text_encoder,
            vae,
            audio_vae,
            tokenizer,
            mmproj,
            connector,
            loras,
            prompt,
            image,
            end_image,
            references,
            audio_file,
            speech,
            transcript,
            soundtrack_mode,
            audio_offset_secs,
            inline_speech,
            frames_from_audio,
            output,
            ffmpeg,
            width,
            height,
            frames,
            fps,
            steps,
            cfg,
            video_shift,
            audio_shift,
            seed,
            device,
            budget,
            tile_size,
            tile_overlap,
        })
    }
}

#[cfg(feature = "webgpu")]
pub use webgpu::pipeline::Kept;

#[cfg(feature = "webgpu")]
pub fn generate_image(r: &ImageRequest, report: impl FnMut(Json)) -> Result<Json> {
    let mut kept = Kept::default();
    webgpu::pipeline::generate_image_kept(r, &mut kept, report)
}

#[cfg(feature = "webgpu")]
pub fn generate_image_kept(r: &ImageRequest, kept: &mut Kept, report: impl FnMut(Json)) -> Result<Json> {
    webgpu::pipeline::generate_image_kept(r, kept, report)
}

#[cfg(not(feature = "webgpu"))]
pub fn generate_image(_r: &ImageRequest, _report: impl FnMut(Json)) -> Result<Json> {
    candle_core::bail!("MiniMax-H3-Image requires oaiy-media built with the webgpu feature")
}

#[cfg(feature = "webgpu")]
pub fn generate_video(r: &VideoRequest, report: impl FnMut(Json)) -> Result<Json> {
    webgpu::pipeline::generate_video(r, report)
}

#[cfg(not(feature = "webgpu"))]
pub fn generate_video(_r: &VideoRequest, _report: impl FnMut(Json)) -> Result<Json> {
    candle_core::bail!("MiniMax-H3 video requires oaiy-media built with the webgpu feature")
}

/// Deterministic Box-Muller standard normal noise seeded by SplitMix64 (matches pure-Rust reproducibility).
pub fn randn(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut next_u01 = || -> f64 {
        // Uniform in (0, 1] using top 53 bits.
        (((next_u64() >> 11) + 1) as f64) * (1.0 / ((1u64 << 53) as f64))
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = std::f64::consts::TAU * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

/// Patchify `[C, T, H, W]` into `[t_len * h_len * w_len, C * pt * ph * pw]` (`patch_last = true`,
/// matching `DiT::patchify_3d(..., true)` in `stable-diffusion.cpp`).
pub fn patchify_3d(x: &[f32], c: usize, t: usize, h: usize, w: usize, pt: usize, ph: usize, pw: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), c * t * h * w);
    debug_assert!(t % pt == 0 && h % ph == 0 && w % pw == 0);
    let (tl, hl, wl) = (t / pt, h / ph, w / pw);
    let patch_vol = pt * ph * pw;
    let row_dim = c * patch_vol;
    let mut out = vec![0.0f32; tl * hl * wl * row_dim];
    for ti in 0..tl {
        for hi in 0..hl {
            for wi in 0..wl {
                let tok = (ti * hl + hi) * wl + wi;
                let dst = &mut out[tok * row_dim..(tok + 1) * row_dim];
                for ci in 0..c {
                    let c_base = ci * patch_vol;
                    for dt in 0..pt {
                        let ft = ti * pt + dt;
                        for dh in 0..ph {
                            let fh = hi * ph + dh;
                            let src_row = ((ci * t + ft) * h + fh) * w + wi * pw;
                            let dst_row = c_base + (dt * ph + dh) * pw;
                            dst[dst_row..dst_row + pw].copy_from_slice(&x[src_row..src_row + pw]);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Unpatchify `[t_len * h_len * w_len, C * pt * ph * pw]` back into `[C, t_len * pt, h_len * ph, w_len * pw]`
/// (`patch_last = true`, matching `DiT::unpatchify_3d(..., true)`).
pub fn unpatchify_3d(x: &[f32], c: usize, tl: usize, hl: usize, wl: usize, pt: usize, ph: usize, pw: usize) -> Vec<f32> {
    let patch_vol = pt * ph * pw;
    let row_dim = c * patch_vol;
    debug_assert_eq!(x.len(), tl * hl * wl * row_dim);
    let (t, h, w) = (tl * pt, hl * ph, wl * pw);
    let mut out = vec![0.0f32; c * t * h * w];
    for ti in 0..tl {
        for hi in 0..hl {
            for wi in 0..wl {
                let tok = (ti * hl + hi) * wl + wi;
                let src = &x[tok * row_dim..(tok + 1) * row_dim];
                for ci in 0..c {
                    let c_base = ci * patch_vol;
                    for dt in 0..pt {
                        let ft = ti * pt + dt;
                        for dh in 0..ph {
                            let fh = hi * ph + dh;
                            let dst_row = ((ci * t + ft) * h + fh) * w + wi * pw;
                            let src_row = c_base + (dt * ph + dh) * pw;
                            out[dst_row..dst_row + pw].copy_from_slice(&src[src_row..src_row + pw]);
                        }
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdd_schedule_and_head_weights_match_reference() {
        assert_eq!(pdd_sigmas(6), PDD_SIGMAS.to_vec());
        let s3 = pdd_sigmas(3);
        assert_eq!(s3.len(), 4);
        assert!((s3[0] - 1.0).abs() < 1e-6);
        assert!((s3[1] - PDD_SIGMAS[2]).abs() < 1e-6);
        assert!((s3[2] - PDD_SIGMAS[4]).abs() < 1e-6);
        assert!((s3[3] - 0.0).abs() < 1e-6);

        // Step 0 (1.0 -> 0.9675): base head 0 only.
        let w0 = pdd_head_weights(PDD_SIGMAS[0], PDD_SIGMAS[1]);
        assert_eq!(w0, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        // Step 3 (0.75 -> 0.5327): base head 0 + offset head 3 with weight 1.0.
        let w3 = pdd_head_weights(PDD_SIGMAS[3], PDD_SIGMAS[4]);
        assert!((w3[0] - 1.0).abs() < 1e-6);
        assert!((w3[3] - 1.0).abs() < 1e-6);
        assert_eq!(w3[1], 0.0);
        // Merged 2-interval step (0.8875 -> 0.5327): weights[2] + weights[3] == 1.0.
        let wm = pdd_head_weights(PDD_SIGMAS[2], PDD_SIGMAS[4]);
        assert!((wm[2] + wm[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn video_grid_and_dual_shift_match_reference() {
        assert_eq!(align_video_frames(1), 5);
        assert_eq!(align_video_frames(5), 5);
        assert_eq!(align_video_frames(6), 22);
        assert_eq!(align_video_frames(22), 22);
        assert_eq!(align_video_frames(120), 124);
        assert_eq!(video_latent_frames(5), 2);
        assert_eq!(video_latent_frames(22), 7);
        assert_eq!(video_latent_frames(124), 37);
        assert_eq!(audio_latent_frames(24, 24), 40);
        assert_eq!(audio_latent_frames(124, 24), 207);

        let sv = flow_sigmas(8, DEFAULT_VIDEO_SHIFT);
        let sa = flow_sigmas(8, DEFAULT_AUDIO_SHIFT);
        assert_eq!(sv.len(), 9);
        assert_eq!(sv[0], 1.0);
        assert_eq!(sv[8], 0.0);
        for i in 1..8 {
            let mapped = time_shift_sigma(sv[i], DEFAULT_VIDEO_SHIFT, DEFAULT_AUDIO_SHIFT);
            assert!((mapped - sa[i]).abs() < 1e-5, "step {i}: {mapped} vs {}", sa[i]);
        }
    }

    #[test]
    fn patchify_unpatchify_3d_round_trips() {
        let (c, t, h, w) = (24, 2, 6, 8);
        let src: Vec<f32> = (0..c * t * h * w).map(|i| (i as f32) * 0.125 - 3.0).collect();
        let patched = patchify_3d(&src, c, t, h, w, 1, 2, 2);
        assert_eq!(patched.len(), 2 * 3 * 4 * 96);
        let back = unpatchify_3d(&patched, c, 2, 3, 4, 1, 2, 2);
        assert_eq!(src, back);
    }

    #[test]
    fn build_layout_t2i_and_fl2va_positions_match_reference() {
        // T2I 1024x1024 -> latent 64x64 -> 32x32 patches = 1024 video tokens.
        let lay = build_layout(10, 1, 64, 64, 0, &[], &[], &[], &[], &[], 0.25, 0.25, 0.25, 0.25);
        assert_eq!(lay.total_tokens, 10 + 1024);
        assert_eq!(lay.segments.len(), 2);
        assert_eq!(lay.segments[0], TokenModulationSpan { start: 0, end: 10, modulation_row: 1 });
        assert_eq!(lay.segments[1], TokenModulationSpan { start: 10, end: 1034, modulation_row: 0 });
        assert!(lay.audio_segment.is_none());
        assert!((lay.positions[10 * 3] - 10.0).abs() < 1e-6);

        // FL2VA with start & end keyframe + stereo audio.
        let tags = vec![1, 0, 0, 0, 1];
        let vlay = build_layout(
            5,
            7,
            32,
            48,
            37,
            &[(1, 32, 48), (1, 32, 48)],
            &[],
            &[0, 21],
            &[],
            &tags,
            0.1,
            0.3,
            0.1,
            0.3,
        );
        let kf_tokens = 16 * 24;
        assert_eq!(vlay.total_tokens, 5 + 2 * kf_tokens + 2 * 37 + 7 * kf_tokens);
        // Text tags split into [0..1](1), [1..4](0), [4..5](1).
        assert_eq!(vlay.segments[0].modulation_row, 1);
        assert_eq!(vlay.segments[1].modulation_row, 0);
        assert_eq!(vlay.segments[2].modulation_row, 1);
        assert!(vlay.audio_segment.is_some());
    }

    #[test]
    fn request_parsers_validate_step_32_and_conflicts() {
        let bad = Json::parse(br#"{"transformer":"a.gguf","text_encoder":"b.gguf","vae":"c.safetensors","prompt":"hi","output_dir":"out","width":1000}"#).unwrap();
        assert!(ImageRequest::parse(&bad).is_err());

        let ok = Json::parse(br#"{"transformer":"a.gguf","text_encoder":"b.gguf","vae":"c.safetensors","prompt":"hi","output_dir":"out"}"#).unwrap();
        let req = ImageRequest::parse(&ok).unwrap();
        assert_eq!((req.width, req.height, req.steps), (1024, 1024, 6));

        let conflict = Json::parse(br#"{"transformer":"a.gguf","text_encoder":"b.gguf","vae":"c.safetensors","prompt":"hi","output_dir":"out","image":"s.png","images":["r.png"]}"#).unwrap();
        assert!(VideoRequest::parse(&conflict).is_err());

        let vok = Json::parse(br#"{"transformer":"a.gguf","text_encoder":"b.gguf","vae":"c.safetensors","prompt":"hi","output_dir":"out","frames":20,"audio_offset":1.5}"#).unwrap();
        let vreq = VideoRequest::parse(&vok).unwrap();
        assert_eq!((vreq.frames, vreq.fps, vreq.steps), (22, 24, 8));
        assert!((vreq.audio_offset_secs - 1.5).abs() < 1e-6);

        let bad_off = Json::parse(br#"{"transformer":"a.gguf","text_encoder":"b.gguf","vae":"c.safetensors","prompt":"hi","output_dir":"out","audio_offset":20}"#).unwrap();
        assert!(VideoRequest::parse(&bad_off).is_err());
    }

    #[test]
    fn dialogue_prompt_and_audio_offset_helpers() {
        let mut planes = [vec![0.0f32; 3200], vec![0.0f32; 3200]]; // 0.1 s
        for i in 0..3200 {
            let s = 0.2 * ((i as f32) * 0.1).sin();
            planes[0][i] = s;
            planes[1][i] = s;
        }
        pad_audio_silence(&mut planes, 1.0, 32_000);
        assert_eq!(planes[0].len(), 35_200);
        let (st, en) = detect_speech_span(&planes[0], &planes[1], 32_000).expect("speech span");
        assert!((st - 1.0).abs() <= 0.06, "st={st}");
        assert!((en - 1.1).abs() <= 0.06, "en={en}");

        let immediate = inject_dialogue_prompt("Woman at desk.", "Start Monday.", Some(0.1), Some("English"));
        assert!(immediate.starts_with("On-camera talking shot:"));
        assert!(immediate.contains("<d>[English] Start Monday.</d>"));
        assert!(immediate.contains("no subtitles, no captions, and no on-screen text"));

        let delayed = inject_dialogue_prompt("Woman writes first.", "Once a week.", Some(1.6), None);
        assert!(delayed.starts_with("Woman writes first."));
        assert!(delayed.contains("starting at 1.6 s"));
        assert!(delayed.contains("<d>Once a week.</d>"));
        assert!(delayed.contains("no subtitles, no captions, and no on-screen text"));

        let already_clean = inject_dialogue_prompt("Close-up, no subtitles.", "Hello.", Some(0.0), None);
        assert!(!already_clean.contains("Clean full-bleed frame"));

        let already = inject_dialogue_prompt("She says <d>Hi</d>.", "Hi", Some(0.0), None);
        assert_eq!(already, "She says <d>Hi</d>.");
    }
}
