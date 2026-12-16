//! The `deepseek41v` GGUF projector. The patch convolution's rows already follow the channel-major patch
//! order of `prepare`. Each ViT block stores gate and up separately where the tower takes them together.

use super::{Block, Linear, VisionConfig, VisionTower, NORM_EPS};
use gguf::{Array, GgufFile, Value};
use oaiy_engine::{Error, Result};
use std::path::Path;

/// The V4.1 tower uses fixed preprocessing, RMSNorm and SwiGLU. Its GGUF omits the rotary base and the
/// maximum number of image tokens, so use the same values as the original V4.1 vision_config.
fn config(g: &GgufFile, width: usize) -> Result<VisionConfig> {
    if g.architecture().ok() != Some("clip") || g.get_str("clip.projector_type").ok() != Some("deepseek41v") {
        return Err(Error::Unsupported("expected a deepseek41v vision projector".into()));
    }
    let projection = g.get_u64("clip.vision.projection_dim").map_err(|e| Error::Format(e.to_string()))?;
    if projection != width as u64 {
        return Err(Error::Arg(format!("vision projector width {projection} does not match model width {width}")));
    }
    for key in ["clip.vision.image_mean", "clip.vision.image_std"] {
        if !matches!(g.get(key), Ok(Value::Array(Array::F32(v))) if v == &[0.5; 3]) {
            return Err(Error::Unsupported(format!("{key} must be [0.5, 0.5, 0.5]")));
        }
    }
    if g.get_f32("clip.vision.attention.layer_norm_epsilon").ok() != Some(NORM_EPS) || g.get_bool("clip.use_silu").ok() != Some(true) {
        return Err(Error::Unsupported("DeepSeek-V4.1 vision requires RMSNorm epsilon 1e-6 and SiLU".into()));
    }
    let expected = |key: &str, value: usize| -> Result<usize> {
        let actual = g.get_u64(&format!("clip.vision.{key}")).map_err(|e| Error::Format(e.to_string()))?;
        if actual != value as u64 {
            return Err(Error::Unsupported(format!("clip.vision.{key} = {actual}, expected {value}")));
        }
        Ok(value)
    };
    Ok(VisionConfig {
        n_layers: expected("block_count", 32)?,
        dim: expected("embedding_length", 1024)?,
        n_heads: expected("attention.head_count", 16)?,
        inter_dim: expected("feed_forward_length", 2816)?,
        patch_size: expected("patch_size", 14)?,
        downsample: expected("projector.scale_factor", 3)?,
        min_pixels: expected("image_min_pixels", 295936)?,
        rope_theta: 10000.0,
        max_tokens: 1024,
        max_wh_ratio: None,
    })
}

/// Check dimensions in GGUF order (fastest axis first) before handing the weights to the tower.
fn weights(g: &GgufFile, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = g.tensor_by_name(name).ok_or_else(|| Error::Format(format!("missing vision tensor {name}")))?;
    if !t.shape.iter().copied().eq(shape.iter().map(|&d| d as u64)) {
        return Err(Error::Format(format!("{name}: expected {shape:?}, got {:?}", t.shape)));
    }
    let bytes = g.tensor_bytes(t).map_err(|e| Error::Format(format!("{name}: {e}")))?;
    let len = usize::try_from(t.numel()).map_err(|_| Error::Format(format!("{name}: tensor too large")))?;
    let mut values = vec![0.0; len];
    ggml_quants::dequantize(t.dtype, &bytes, &mut values).map_err(|e| Error::Format(format!("{name}: {e}")))?;
    Ok(values)
}

fn linear(g: &GgufFile, name: &str, k: usize, n: usize, bias: bool) -> Result<Linear> {
    let w = weights(g, &format!("{name}.weight"), &[k, n])?;
    let b = bias.then(|| weights(g, &format!("{name}.bias"), &[n])).transpose()?;
    Ok(Linear { w, b, k, n })
}

fn block(g: &GgufFile, i: usize, d: usize, ff: usize) -> Result<Block> {
    let p = format!("v.blk.{i}");
    let mut w = weights(g, &format!("{p}.ffn_gate.weight"), &[d, ff])?;
    w.extend(weights(g, &format!("{p}.ffn_up.weight"), &[d, ff])?);
    Ok(Block {
        norm1: weights(g, &format!("{p}.ln1.weight"), &[d])?,
        wqkv: linear(g, &format!("{p}.attn_qkv"), d, 3 * d, true)?,
        wo: linear(g, &format!("{p}.attn_out"), d, d, true)?,
        norm2: weights(g, &format!("{p}.ln2.weight"), &[d])?,
        w1: Linear { w, b: None, k: d, n: 2 * ff },
        w2: linear(g, &format!("{p}.ffn_down"), ff, d, false)?,
    })
}

impl VisionTower {
    pub(crate) fn load_gguf(path: &Path, width: usize) -> Result<Self> {
        let g = GgufFile::open_streaming(path).map_err(|e| Error::Format(e.to_string()))?;
        let cfg = config(&g, width)?;
        let (d, p, r) = (cfg.dim, cfg.patch_size, cfg.downsample);
        Ok(Self {
            patch_embed: Linear {
                w: weights(&g, "v.patch_embd.weight", &[p, p, 3, d])?,
                b: Some(weights(&g, "v.patch_embd.bias", &[d])?),
                k: 3 * p * p,
                n: d,
            },
            blocks: (0..cfg.n_layers).map(|i| block(&g, i, d, cfg.inter_dim)).collect::<Result<_>>()?,
            norm: weights(&g, "v.post_ln.weight", &[d])?,
            aligner: [linear(&g, "mm.1", d * r * r, width, true)?, linear(&g, "mm.2", width, width, true)?],
            start: weights(&g, "v.token_embd.img_start", &[width])?,
            newline: weights(&g, "v.image_newline", &[width])?,
            end: weights(&g, "v.token_embd.img_end", &[width])?,
            cfg,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gguf::{reader::write_to_vec, GgmlType, TensorInfo};

    #[test]
    fn a_gguf_block_fuses_gate_before_up_and_checks_the_axes() {
        let tensor = |name: &str, shape: &[u64], value: f32| {
            let info = TensorInfo { name: format!("v.blk.0.{name}"), shape: shape.to_vec(), dtype: GgmlType::BF16, offset: 0 };
            let bytes = crate::dsv41::formats::f32_to_bf16(value).to_le_bytes().repeat(info.numel() as usize);
            (info, bytes)
        };
        let mut tensors = [
            tensor("ffn_up.weight", &[4, 3], 2.0),
            tensor("ffn_gate.weight", &[4, 3], 1.0),
            tensor("ffn_down.weight", &[3, 4], 3.0),
            tensor("attn_qkv.weight", &[4, 12], 4.0),
            tensor("attn_qkv.bias", &[12], 5.0),
            tensor("attn_out.weight", &[4, 4], 6.0),
            tensor("attn_out.bias", &[4], 7.0),
            tensor("ln1.weight", &[4], 8.0),
            tensor("ln2.weight", &[4], 9.0),
        ];
        let file = |tensors: &[(TensorInfo, Vec<u8>)]| GgufFile::from_bytes(write_to_vec(&Default::default(), tensors, 32).unwrap()).unwrap();
        let b = block(&file(&tensors), 0, 4, 3).unwrap();
        assert_eq!((b.w1.k, b.w1.n), (4, 6));
        assert_eq!(&b.w1.w[..12], &[1.0; 12]);
        assert_eq!(&b.w1.w[12..], &[2.0; 12]);
        assert_eq!(b.wqkv.b.unwrap(), [5.0; 12]);
        tensors[0].0.shape.reverse();
        assert!(matches!(block(&file(&tensors), 0, 4, 3), Err(Error::Format(e)) if e.contains("ffn_up.weight")));
    }

    #[test]
    fn incompatible_projectors_are_rejected_before_loading_weights() {
        let mut meta = std::collections::BTreeMap::from([
            ("general.architecture".into(), Value::String("clip".into())),
            ("clip.projector_type".into(), Value::String("other".into())),
            ("clip.vision.projection_dim".into(), Value::U32(4096)),
        ]);
        let file = GgufFile::from_bytes(write_to_vec(&meta, &[], 32).unwrap()).unwrap();
        assert!(matches!(config(&file, 4096), Err(Error::Unsupported(_))));
        meta.insert("clip.projector_type".into(), Value::String("deepseek41v".into()));
        let file = GgufFile::from_bytes(write_to_vec(&meta, &[], 32).unwrap()).unwrap();
        assert!(matches!(config(&file, 5120), Err(Error::Arg(_))));
    }
}
