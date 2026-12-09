//! WebGPU runtime for Ideogram 4.6 dev: Flux.2 VAE loader, streaming Qwen3-VL-8B text encoder,
//! and 34-layer single-stream Ideogram 4.6 DiT transformer.

pub mod text;
pub mod transformer;

use crate::common::weights::Weights;
use candle_core::Result;
use std::path::Path;

pub(crate) fn err(e: impl std::fmt::Display) -> candle_core::Error {
    candle_core::Error::Msg(format!("Ideogram 4.6: {e}"))
}

/// Load a Flux.2 32-channel KL VAE on WebGPU (`flux2-vae.safetensors`, `ae.safetensors`,
/// `ideogram46_vae_bf16.safetensors`, or a diffusers `vae/` folder).
///
/// Unlike `crate::klein::vae::vae_on_webgpu`, this does not require `bn.running_mean`/`bn.running_var`
/// because Ideogram 4.6 always applies its own exact 128-element `LATENT_SHIFT` and `LATENT_SCALE`
/// in `(dy, dx, c)` patch order.
pub fn load_flux2_vae(
    path: &Path,
    gpu: ggml_rs_wgpu::WgpuBackend,
    with_encoder: bool,
) -> Result<crate::sdxl::webgpu::vae::WgpuSdxlVae> {
    let mut w = Weights::open(path)?;
    let original = w.has("decoder.mid.block_1.conv1.weight");
    let cfg = crate::sdxl::config::VaeConfig {
        base_channels: 128,
        channel_mults: vec![1, 2, 4, 4],
        layers_per_block: 2,
        latent_channels: 32,
        scaling_factor: 1.0,
        in_channels: 3,
        out_channels: 3,
        norm_groups: 32,
    };
    let map = |key: &str| {
        if original {
            original_vae_key(key)
        } else {
            diffusers_vae_key(key)
        }
    };
    crate::sdxl::webgpu::vae::WgpuSdxlVae::load_parts(&mut w, "", &cfg, gpu, &map, false, with_encoder)
}

fn original_vae_key(k: &str) -> String {
    if let Some(rest) = k.strip_prefix("decoder.post_quant_conv.") {
        return format!("post_quant_conv.{rest}");
    }
    if let Some(rest) = k.strip_prefix("encoder.quant_conv.") {
        return format!("quant_conv.{rest}");
    }
    k.to_owned()
}

fn diffusers_vae_key(k: &str) -> String {
    let mut s = k
        .replace("conv_norm_out", "norm_out")
        .replace(".conv_shortcut.", ".nin_shortcut.");
    for side in ["encoder", "decoder"] {
        for (source, target) in [
            ("mid_block.resnets.0", "mid.block_1"),
            ("mid_block.resnets.1", "mid.block_2"),
            ("mid_block.attentions.0", "mid.attn_1"),
        ] {
            s = s.replace(&format!("{side}.{source}"), &format!("{side}.{target}"));
        }
    }
    for i in 0..4 {
        s = s.replace(
            &format!("encoder.down_blocks.{i}.resnets."),
            &format!("encoder.down.{i}.block."),
        );
        s = s.replace(
            &format!("encoder.down_blocks.{i}.downsamplers.0.conv"),
            &format!("encoder.down.{i}.downsample.conv"),
        );
        s = s.replace(
            &format!("decoder.up_blocks.{i}.resnets."),
            &format!("decoder.up.{}.block.", 3 - i),
        );
        s = s.replace(
            &format!("decoder.up_blocks.{i}.upsamplers.0.conv"),
            &format!("decoder.up.{}.upsample.conv", 3 - i),
        );
    }
    if s.contains(".mid.attn_1.") {
        s = s
            .replace(".group_norm.", ".norm.")
            .replace(".to_q.", ".q.")
            .replace(".to_k.", ".k.")
            .replace(".to_v.", ".v.")
            .replace(".to_out.0.", ".proj_out.");
    }
    s
}
