//! Standalone Rust WebGPU inference engine for the dynamically loadable OAIY Live Video Avatar plugin.
//!
//! Supports:
//! - **Vidu-S3 Avatar** (`GensPI/Vidu-S3` + quantized INT4/INT8 repacks, 24 fps)
//! - **LongCat-Video-Avatar-1.6 / Q4_K_M GGUF** (25 fps, 8 GB RTX 3070 low-VRAM streaming mode)
//! - **`OAIYAVP4` frame packs** with stabilized phoneme sequences for CPU playback
#![forbid(unsafe_code)]

#[cfg(feature = "webgpu")]
mod clip;
#[cfg(feature = "webgpu")]
mod frame_matching;
#[cfg(all(feature = "webgpu", avatar_landmarks))]
mod landmarks;
pub mod longcat_avatar;
pub mod micro_model;
pub mod vidu_s3;
