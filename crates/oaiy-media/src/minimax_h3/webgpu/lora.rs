//! Safe LoRA adapter loader for MiniMax-H3 (video+audio) and MiniMax-H3-Image.
//!
//! Supports:
//! - Single or stacked safetensors LoRAs (`loras: [{path, strength}]`).
//! - ComfyUI generic & pruned naming (`diffusion_model.blocks.{i}.*`, `blocks.{i}.*`,
//!   `token_refiner.blocks.{i}.*`, `final_layer.adaln_proj.linear.*`) including `lora_A`/`lora_B`,
//!   `lora_A.default`/`lora_B.default`, Kohya `lora_down`/`lora_up`, `.alpha`, and `.diff_b`.
//! - Diffusers / LightX2V PEFT naming (`transformer_blocks.{i}.*`, `token_refiner.refiner_blocks.{i}.*`,
//!   `norm_out.linear.*`) with automatic block-diagonal `to_q`/`to_k`/`to_v` → `qkv_proj` fusion and
//!   automatic `[value; gate]` → `[gate; value]` row-half swap for `ff.net.0.proj` → `mlp.fc1`.
//! - Shape-aware skip of incompatible `adaln_proj` rank/basis tensors (e.g. unpruned `k=2688` LoRA on
//!   a pruned `k=8` checkpoint), while erroring if an adapter matches zero checkpoint layers.

use crate::minimax_h3::LoraSpec;
use candle_core::Result;
use oaiy_engine::safetensors::StIndex;
use std::collections::HashSet;

/// One low-rank update `B @ A` targeting a linear matrix `[out, input]`, with `strength * alpha / rank`
/// already folded into `b` so application is simply `y += B @ (A @ x)`.
pub(crate) struct LoraDelta {
    /// `[rank, input]` row-major F32.
    pub(crate) a: Vec<f32>,
    /// `[out, rank]` row-major F32 (pre-scaled by `strength * alpha / rank`).
    pub(crate) b: Vec<f32>,
    pub(crate) rank: usize,
    pub(crate) out: usize,
    pub(crate) input: usize,
}

/// All LoRA weight and bias deltas collected for one canonical MiniMax-H3 linear module.
#[derive(Default)]
pub(crate) struct ModuleLoras {
    pub(crate) deltas: Vec<LoraDelta>,
    /// Optional summed bias delta `[out]` (e.g. pruned AdaLN `strength * diff_b`).
    pub(crate) bias_delta: Option<Vec<f32>>,
}

impl ModuleLoras {
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.deltas.is_empty() && self.bias_delta.is_none()
    }
}

struct OpenedLora {
    label: String,
    index: StIndex,
    strength: f32,
    matched: usize,
    skipped_shape: usize,
    prefixes: Vec<String>,
}

/// Collection of zero or more opened MiniMax-H3 LoRA safetensors files.
#[derive(Default)]
pub(crate) struct LoraBank {
    files: Vec<OpenedLora>,
}

impl LoraBank {
    pub(crate) fn open(specs: &[LoraSpec]) -> Result<Self> {
        let mut files = Vec::with_capacity(specs.len());
        for spec in specs {
            if spec.strength == 0.0 {
                continue;
            }
            let index = StIndex::open_file(&spec.path).map_err(|e| {
                candle_core::Error::Msg(format!(
                    "MiniMax-H3 LoRA {}: {e}",
                    spec.path.display()
                ))
            })?;
            let mut prefix_set: HashSet<String> = HashSet::new();
            for name in index.names() {
                if let Some(p) = name.strip_prefix("diffusion_model.") {
                    let _ = p;
                    prefix_set.insert("diffusion_model.".to_owned());
                } else if name.starts_with("model.diffusion_model.") {
                    prefix_set.insert("model.diffusion_model.".to_owned());
                } else if name.starts_with("transformer.") {
                    prefix_set.insert("transformer.".to_owned());
                } else if name.starts_with("base_model.model.") {
                    prefix_set.insert("base_model.model.".to_owned());
                } else {
                    prefix_set.insert(String::new());
                }
            }
            let mut prefixes: Vec<String> = prefix_set.into_iter().collect();
            prefixes.sort();
            files.push(OpenedLora {
                label: spec
                    .path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| spec.path.display().to_string()),
                index,
                strength: spec.strength,
                matched: 0,
                skipped_shape: 0,
                prefixes,
            });
        }
        Ok(Self { files })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// Ensure every configured non-zero LoRA matched at least one module of the loaded transformer.
    pub(crate) fn verify_all_matched(&self) -> Result<()> {
        for f in &self.files {
            if f.matched == 0 {
                candle_core::bail!(
                    "MiniMax-H3 LoRA {} matched 0 transformer layers (skipped {} incompatible shapes); verify it is a MiniMax-H3 LoRA",
                    f.label,
                    f.skipped_shape
                );
            }
        }
        Ok(())
    }

    /// Collect all matching LoRA deltas and optional `diff_b` bias delta for canonical module `name`
    /// with target dense shape `[out, input]`.
    pub(crate) fn for_module(
        &mut self,
        name: &str,
        out: usize,
        input: usize,
    ) -> Result<ModuleLoras> {
        let mut res = ModuleLoras::default();
        for f in &mut self.files {
            // 1. Direct ComfyUI / canonical key match (e.g. `blocks.0.attn.qkv_proj`).
            let mut hit = false;
            for pfx in f.prefixes.clone() {
                let stem = format!("{pfx}{name}");
                if let Some(d) = read_pair(&f.index, &stem, f.strength, out, input, false, &mut f.skipped_shape)? {
                    res.deltas.push(d);
                    f.matched += 1;
                    hit = true;
                }
                if let Some(db) = read_diff_b(&f.index, &stem, f.strength, out)? {
                    add_bias(&mut res.bias_delta, &db);
                    if !hit {
                        f.matched += 1;
                    }
                    hit = true;
                }
                if hit {
                    break;
                }
            }
            if hit {
                continue;
            }

            // 2. Diffusers / LightX2V PEFT aliases.
            if let Some(diff_match) = diffusers_alias(name) {
                for pfx in f.prefixes.clone() {
                    match &diff_match {
                        DiffAlias::Single { stem, swap_swiglu } => {
                            let full = format!("{pfx}{stem}");
                            if let Some(d) = read_pair(
                                &f.index,
                                &full,
                                f.strength,
                                out,
                                input,
                                *swap_swiglu,
                                &mut f.skipped_shape,
                            )? {
                                res.deltas.push(d);
                                f.matched += 1;
                                hit = true;
                            }
                            if let Some(db) = read_diff_b(&f.index, &full, f.strength, out)? {
                                add_bias(&mut res.bias_delta, &db);
                                if !hit {
                                    f.matched += 1;
                                }
                                hit = true;
                            }
                        }
                        DiffAlias::FusedQkv { q, k, v } => {
                            if out % 3 == 0 {
                                let part_out = out / 3;
                                let pq = read_pair(&f.index, &format!("{pfx}{q}"), f.strength, part_out, input, false, &mut f.skipped_shape)?;
                                let pk = read_pair(&f.index, &format!("{pfx}{k}"), f.strength, part_out, input, false, &mut f.skipped_shape)?;
                                let pv = read_pair(&f.index, &format!("{pfx}{v}"), f.strength, part_out, input, false, &mut f.skipped_shape)?;
                                if pq.is_some() || pk.is_some() || pv.is_some() {
                                    let total_r = pq.as_ref().map_or(0, |d| d.rank)
                                        + pk.as_ref().map_or(0, |d| d.rank)
                                        + pv.as_ref().map_or(0, |d| d.rank);
                                    if total_r > 0 {
                                        let mut a = vec![0.0f32; total_r * input];
                                        let mut b = vec![0.0f32; out * total_r];
                                        let mut r_off = 0usize;
                                        for (slot, part) in [pq, pk, pv].into_iter().enumerate() {
                                            let Some(d) = part else { continue };
                                            a[r_off * input..(r_off + d.rank) * input].copy_from_slice(&d.a);
                                            let row_base = slot * part_out;
                                            for row in 0..part_out {
                                                let dst = (row_base + row) * total_r + r_off;
                                                let src = row * d.rank;
                                                b[dst..dst + d.rank].copy_from_slice(&d.b[src..src + d.rank]);
                                            }
                                            r_off += d.rank;
                                        }
                                        res.deltas.push(LoraDelta {
                                            a,
                                            b,
                                            rank: total_r,
                                            out,
                                            input,
                                        });
                                        f.matched += 1;
                                        hit = true;
                                    }
                                }
                            }
                        }
                    }
                    if hit {
                        break;
                    }
                }
            }
        }
        Ok(res)
    }
}

enum DiffAlias {
    Single { stem: String, swap_swiglu: bool },
    FusedQkv { q: String, k: String, v: String },
}

fn diffusers_alias(canonical: &str) -> Option<DiffAlias> {
    if canonical == "final_layer.adaln_proj.linear" {
        return Some(DiffAlias::Single {
            stem: "norm_out.linear".to_owned(),
            swap_swiglu: false,
        });
    }
    let (block_pfx, rest) = if let Some(r) = canonical.strip_prefix("blocks.") {
        let (idx, tail) = r.split_once('.')?;
        (format!("transformer_blocks.{idx}"), tail)
    } else if let Some(r) = canonical.strip_prefix("token_refiner.blocks.") {
        let (idx, tail) = r.split_once('.')?;
        (format!("token_refiner.refiner_blocks.{idx}"), tail)
    } else {
        return None;
    };
    match rest {
        "attn.qkv_proj" => Some(DiffAlias::FusedQkv {
            q: format!("{block_pfx}.attn.to_q"),
            k: format!("{block_pfx}.attn.to_k"),
            v: format!("{block_pfx}.attn.to_v"),
        }),
        "attn.q_proj" => Some(DiffAlias::Single { stem: format!("{block_pfx}.attn.to_q"), swap_swiglu: false }),
        "attn.k_proj" => Some(DiffAlias::Single { stem: format!("{block_pfx}.attn.to_k"), swap_swiglu: false }),
        "attn.v_proj" => Some(DiffAlias::Single { stem: format!("{block_pfx}.attn.to_v"), swap_swiglu: false }),
        "attn.out_proj" => Some(DiffAlias::Single { stem: format!("{block_pfx}.attn.to_out.0"), swap_swiglu: false }),
        // Diffusers MiniMax-H3 stores SwiGLU `ff.net.0.proj` as `[value; gate]`;
        // ComfyUI / GGUF / our kernel stores `mlp.fc1` as `[gate; value]`.
        "mlp.fc1" => Some(DiffAlias::Single { stem: format!("{block_pfx}.ff.net.0.proj"), swap_swiglu: true }),
        "mlp.fc2" => Some(DiffAlias::Single { stem: format!("{block_pfx}.ff.net.2"), swap_swiglu: false }),
        "adaln_proj.linear" => Some(DiffAlias::Single { stem: format!("{block_pfx}.norm1.linear"), swap_swiglu: false }),
        _ => None,
    }
}

fn find_ab_keys(s: &StIndex, stem: &str) -> Option<(String, String)> {
    const PAIRS: [(&str, &str); 3] = [
        ("lora_A.weight", "lora_B.weight"),
        ("lora_A.default.weight", "lora_B.default.weight"),
        ("lora_down.weight", "lora_up.weight"),
    ];
    for (ka, kb) in PAIRS {
        let a = format!("{stem}.{ka}");
        let b = format!("{stem}.{kb}");
        if s.get(&a).is_some() && s.get(&b).is_some() {
            return Some((a, b));
        }
    }
    None
}

fn read_alpha(s: &StIndex, stem: &str, rank: usize) -> Result<f32> {
    let key = format!("{stem}.alpha");
    if s.get(&key).is_some() {
        let v = s.read_f32(&key).map_err(candle_core::Error::wrap)?;
        if let Some(&first) = v.first() {
            if first.is_finite() {
                return Ok(first);
            }
        }
    }
    Ok(rank as f32)
}

fn read_diff_b(s: &StIndex, stem: &str, strength: f32, expected_out: usize) -> Result<Option<Vec<f32>>> {
    let key = format!("{stem}.diff_b");
    if s.get(&key).is_none() {
        return Ok(None);
    }
    let mut vals = s.read_f32(&key).map_err(candle_core::Error::wrap)?;
    if vals.len() != expected_out {
        return Ok(None);
    }
    for v in &mut vals {
        *v *= strength;
    }
    Ok(Some(vals))
}

fn add_bias(dst: &mut Option<Vec<f32>>, delta: &[f32]) {
    match dst {
        Some(acc) => {
            for (a, &d) in acc.iter_mut().zip(delta.iter()) {
                *a += d;
            }
        }
        None => *dst = Some(delta.to_vec()),
    }
}

fn read_pair(
    s: &StIndex,
    stem: &str,
    strength: f32,
    expected_out: usize,
    expected_in: usize,
    swap_swiglu: bool,
    skipped_shape: &mut usize,
) -> Result<Option<LoraDelta>> {
    let Some((ak, bk)) = find_ab_keys(s, stem) else {
        return Ok(None);
    };
    let ai = s.info(&ak).map_err(candle_core::Error::wrap)?;
    let bi = s.info(&bk).map_err(candle_core::Error::wrap)?;
    let (&[ra, k], &[n, rb]) = (ai.shape.as_slice(), bi.shape.as_slice()) else {
        *skipped_shape += 1;
        return Ok(None);
    };
    if ra == 0 || ra != rb || n != expected_out || k != expected_in {
        *skipped_shape += 1;
        return Ok(None);
    }
    let alpha = read_alpha(s, stem, ra)?;
    let scale = strength * (alpha / (ra as f32));
    if !scale.is_finite() || scale == 0.0 {
        return Ok(None);
    }
    let a = s.read_f32(&ak).map_err(candle_core::Error::wrap)?;
    let mut b = s.read_f32(&bk).map_err(candle_core::Error::wrap)?;
    if swap_swiglu && n % 2 == 0 {
        let half_elems = (n / 2) * ra;
        let (first, second) = b.split_at_mut(half_elems);
        first.swap_with_slice(second);
    }
    if scale != 1.0 {
        for v in &mut b {
            *v *= scale;
        }
    }
    Ok(Some(LoraDelta {
        a,
        b,
        rank: ra,
        out: n,
        input: k,
    }))
}

/// Merge `B @ A` deltas directly into a row-major F32 weight matrix `[out, input]`.
pub(crate) fn merge_into_f32(weight: &mut [f32], out: usize, input: usize, deltas: &[LoraDelta]) {
    for d in deltas {
        debug_assert_eq!((d.out, d.input), (out, input));
        let r = d.rank;
        for row in 0..out {
            let b_row = &d.b[row * r..(row + 1) * r];
            let w_row = &mut weight[row * input..(row + 1) * input];
            for (l, &bv) in b_row.iter().enumerate() {
                if bv == 0.0 {
                    continue;
                }
                let a_row = &d.a[l * input..(l + 1) * input];
                for (dst, &av) in w_row.iter_mut().zip(a_row.iter()) {
                    *dst += bv * av;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oaiy_engine::json::Json;

    fn write_st(path: &std::path::Path, entries: &[(&str, &[i64], Vec<f32>)]) {
        let mut data = Vec::new();
        let mut header = Vec::new();
        for (name, shape, vals) in entries {
            let s = data.len();
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            header.push((
                (*name).to_string(),
                Json::obj([
                    ("dtype", Json::str("F32")),
                    ("shape", Json::Arr(shape.iter().copied().map(Json::Int).collect())),
                    ("data_offsets", Json::Arr(vec![Json::Int(s as i64), Json::Int(data.len() as i64)])),
                ]),
            ));
        }
        let hj = Json::Obj(header).to_json();
        let mut raw = (hj.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(hj.as_bytes());
        raw.extend_from_slice(&data);
        std::fs::write(path, raw).unwrap();
    }

    #[test]
    fn comfyui_pruned_and_diffusers_qkv_swiglu_match() {
        let dir = std::env::temp_dir().join(format!("oaiy-h3-lora-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        // 1. Pruned ComfyUI LoRA with `diff_b` + `alpha`.
        let p_comfy = dir.join("comfy.safetensors");
        write_st(
            &p_comfy,
            &[
                ("diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight", &[2, 4], vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
                ("diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight", &[2, 2], vec![2.0, 0.0, 0.0, 4.0]),
                ("diffusion_model.blocks.0.adaln_proj.linear.alpha", &[], vec![4.0]),
                ("diffusion_model.blocks.0.adaln_proj.linear.diff_b", &[2], vec![0.5, -1.0]),
            ],
        );
        let mut bank = LoraBank::open(&[LoraSpec { path: p_comfy, strength: 0.5 }]).unwrap();
        // scale = 0.5 * (4.0 / 2.0) = 1.0
        let ml = bank.for_module("blocks.0.adaln_proj.linear", 2, 4).unwrap();
        assert_eq!(ml.deltas.len(), 1);
        let mut w = vec![0.0f32; 8];
        merge_into_f32(&mut w, 2, 4, &ml.deltas);
        assert_eq!(w, vec![2.0, 0.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0]);
        assert_eq!(ml.bias_delta, Some(vec![0.25, -0.5]));
        bank.verify_all_matched().unwrap();

        // 2. Diffusers PEFT LoRA: fused QKV block diagonal + SwiGLU [value;gate] -> [gate;value] swap + incompatible adaln skipped.
        let p_diff = dir.join("diff.safetensors");
        write_st(
            &p_diff,
            &[
                ("transformer_blocks.0.attn.to_q.lora_A.default.weight", &[1, 2], vec![1.0, 2.0]),
                ("transformer_blocks.0.attn.to_q.lora_B.default.weight", &[2, 1], vec![3.0, 4.0]),
                ("transformer_blocks.0.attn.to_v.lora_A.default.weight", &[1, 2], vec![5.0, 6.0]),
                ("transformer_blocks.0.attn.to_v.lora_B.default.weight", &[2, 1], vec![1.0, 1.0]),
                ("transformer_blocks.0.ff.net.0.proj.lora_A.default.weight", &[1, 2], vec![1.0, 0.0]),
                ("transformer_blocks.0.ff.net.0.proj.lora_B.default.weight", &[4, 1], vec![10.0, 20.0, 30.0, 40.0]),
                ("norm_out.linear.lora_A.default.weight", &[1, 2688], vec![0.0; 2688]),
                ("norm_out.linear.lora_B.default.weight", &[4, 1], vec![0.0; 4]),
            ],
        );
        let mut dbank = LoraBank::open(&[LoraSpec { path: p_diff, strength: 1.0 }]).unwrap();
        let qkv = dbank.for_module("blocks.0.attn.qkv_proj", 6, 2).unwrap();
        let mut wqkv = vec![0.0f32; 12];
        merge_into_f32(&mut wqkv, 6, 2, &qkv.deltas);
        assert_eq!(wqkv, vec![3.0, 6.0, 4.0, 8.0, 0.0, 0.0, 0.0, 0.0, 5.0, 6.0, 5.0, 6.0]);
        let fc1 = dbank.for_module("blocks.0.mlp.fc1", 4, 2).unwrap();
        // Swapped halves: [30, 40, 10, 20]
        assert_eq!(fc1.deltas[0].b, vec![30.0, 40.0, 10.0, 20.0]);
        // Incompatible unpruned norm_out [4, 2688] skipped cleanly against pruned [4, 8].
        let skipped = dbank.for_module("final_layer.adaln_proj.linear", 4, 8).unwrap();
        assert!(skipped.is_empty());
        dbank.verify_all_matched().unwrap();

        let _ = std::fs::remove_dir_all(&dir);
    }
}
