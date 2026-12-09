//! Ming-Image (`inclusionAI/Ming-Image-0.2-Design` and compatible generation/edit packages):
//! native text-to-image and single-reference image editing with 4-channel RGBA output on WebGPU,
//! matching the official `inclusionAI/Ming-Image` pipeline (`infer.py`, `modeling_bailingmm2.py`,
//! `modeling_bailing_moe_v2.py`, `diffusion/transformer.py`, `diffusion/pipeline.py`,
//! `diffusion/autoencoder_kl_qwenimage.py`) with no Python runtime or weight conversion.
//!
//! Stages run sequentially to stay well inside a single GPU's VRAM (even at 2048x2048):
//! 1. Optional `Qwen2_5_VisionTransformer` + `linear_proj` (only when a reference image is given).
//! 2. `BailingMoeV2` 20-layer MoE MLLM streamed layer-by-layer (only active routed experts read via
//!    shared file handles), collecting hidden states `[5, 12, 20]` for `proj_directvlm` and final
//!    normed hidden states at the appended 16x16=256 learnable query tokens.
//! 3. `proj_in` -> 28-layer bidirectional `Qwen2` connector (streamed layer-by-layer) -> `proj_out`.
//! 4. Optional 4-channel RGBA `AutoencoderKLQwenImage` encoder for reference image latents (`mode`).
//! 5. 6B single-stream `DiffusionTransformer` (f16, or Q8_0 where needed) over 12 dynamic-shifted
//!    FlowMatch Euler steps (CFG=1.0 default; optional CFG>1.0 with zeroed negative embeddings).
//! 6. 4-channel RGBA `AutoencoderKLQwenImage` decoder (banded row-by-row for large outputs),
//!    optional Lanczos resize to requested `(width, height)`, saved as native RGBA PNG.

#[cfg(feature = "webgpu")]
pub mod webgpu;

use oaiy_engine::json::Json;
use std::path::{Path, PathBuf};

/// Maximum output area (covers all official 2048-bucket resolutions up to `2432 x 1824 = 4,435,968`).
pub const MAX_PIXELS: usize = 4_500_000;
/// Scheduler training steps (`scheduler_config.json`).
pub const TRAINING_STEPS: usize = 1000;
/// Default inference steps for `generation_edit` checkpoints (`inference_profile.py`).
pub const DEFAULT_STEPS: usize = 12;
/// Default classifier-free guidance scale (`inference_profile.py`).
pub const DEFAULT_CFG: f64 = 1.0;

/// Validated checkpoint capability contract derived from `config.json`, `transformer/config.json`,
/// `vae/config.json`, and `mlp/config.json` (matching `inference_profile.py`).
#[derive(Clone, Debug)]
pub struct Profile {
    pub vae_scaling_factor: f32,
    pub vae_shift_factor: f32,
    pub vae_z_dim: usize,
    pub vae_base_dim: usize,
    pub vae_input_channels: usize,
    pub use_identity_mlp: bool,
    pub text_encoder_norm: bool,
    pub connector_norm: bool,
    pub use_vlm_directvlm_condition: bool,
    pub use_learnable_token_condition: bool,
    pub img_gen_scales: Vec<usize>,
    pub selected_hidden_states_layers: Vec<usize>,
    pub diffusion_c_input_dim: usize,
    pub diffusion_inner_dim: usize,
}

fn read_json_obj(path: &Path) -> std::result::Result<Json, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let doc = Json::parse(&bytes).map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;
    if !matches!(doc, Json::Obj(_)) {
        return Err(format!("{} must be a JSON object", path.display()));
    }
    Ok(doc)
}

fn json_usize(obj: &Json, key: &str, default: usize) -> std::result::Result<usize, String> {
    match obj.get(key) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v
            .as_i64()
            .filter(|&n| n >= 0)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("{key} must be a non-negative integer")),
    }
}

fn json_f32(obj: &Json, key: &str, default: f32) -> std::result::Result<f32, String> {
    match obj.get(key) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .filter(|x| x.is_finite())
            .map(|x| x as f32)
            .filter(|x| x.is_finite())
            .ok_or_else(|| format!("{key} must be a finite f32 number")),
    }
}

fn json_bool(obj: &Json, key: &str, default: bool) -> std::result::Result<bool, String> {
    match obj.get(key) {
        None | Some(Json::Null) => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| format!("{key} must be a boolean")),
    }
}

impl Profile {
    /// Load and validate the checkpoint capability contract under `root`.
    pub fn load(root: &Path) -> std::result::Result<Self, String> {
        for sub in ["mllm", "connector", "mlp", "transformer", "vae", "scheduler"] {
            if !root.join(sub).is_dir() {
                return Err(format!("Ming-Image checkpoint missing required folder {sub}/ under {}", root.display()));
            }
        }
        if root.join("byt5").exists() {
            return Err("Ming-Image inference does not support a byt5/ component".into());
        }
        let root_cfg = read_json_obj(&root.join("config.json"))?;
        let model_type = root_cfg.get("model_type").and_then(Json::as_str).unwrap_or("");
        if model_type != "bailingmm_moe_v2_lite" {
            return Err(format!("expected config.json model_type 'bailingmm_moe_v2_lite', got '{model_type}'"));
        }
        let tr_cfg = read_json_obj(&root.join("transformer/config.json"))?;
        let pad_mode = tr_cfg
            .get("alignment_padding_mode")
            .and_then(Json::as_str)
            .ok_or("transformer/config.json missing alignment_padding_mode")?;
        let multi_frame = tr_cfg
            .get("multi_frame_output")
            .and_then(Json::as_bool)
            .ok_or("transformer/config.json missing multi_frame_output")?;
        if pad_mode != "zero_masked" || multi_frame {
            return Err(format!(
                "unsupported Ming-Image capability pair ({pad_mode:?}, multi_frame_output={multi_frame}); only generation_edit ('zero_masked', false) is supported"
            ));
        }

        let vae_cfg = read_json_obj(&root.join("vae/config.json"))?;
        let vae_class = vae_cfg.get("_class_name").and_then(Json::as_str).unwrap_or("");
        if vae_class != "AutoencoderKLQwenImage" {
            return Err(format!("unsupported VAE _class_name '{vae_class}', expected 'AutoencoderKLQwenImage'"));
        }
        let vae_input_channels = match (vae_cfg.get("input_channels"), vae_cfg.get("in_channels")) {
            (Some(a), Some(b)) => {
                let (va, vb) = (a.as_i64(), b.as_i64());
                if va != vb {
                    return Err("vae/config.json input_channels and in_channels disagree".into());
                }
                va.ok_or("invalid vae input_channels")? as usize
            }
            (Some(a), None) | (None, Some(a)) => a
                .as_i64()
                .filter(|&n| n > 0)
                .ok_or("invalid vae input_channels")? as usize,
            (None, None) => return Err("vae/config.json must declare input_channels or in_channels".into()),
        };
        if vae_input_channels != 4 {
            return Err(format!("Ming-Image requires a 4-channel RGBA VAE, got {vae_input_channels}"));
        }
        let vae_scaling_factor = json_f32(&vae_cfg, "scaling_factor", 8.0064)?;
        if vae_scaling_factor <= 0.0 {
            return Err("vae/config.json scaling_factor must be > 0".into());
        }
        let vae_shift_factor = json_f32(&vae_cfg, "shift_factor", 0.0)?;
        let vae_z_dim = json_usize(&vae_cfg, "z_dim", 16)?;
        let vae_base_dim = json_usize(&vae_cfg, "base_dim", 96)?;
        if vae_z_dim == 0 || vae_base_dim == 0 {
            return Err("vae/config.json z_dim and base_dim must be > 0".into());
        }

        let mlp_cfg = read_json_obj(&root.join("mlp/config.json"))?;
        let use_identity_mlp = json_bool(&mlp_cfg, "use_identity_mlp", false)?;
        if !use_identity_mlp {
            return Err("Ming-Image ToClipMLP (use_identity_mlp=false) is not supported".into());
        }
        let text_encoder_norm = json_bool(&mlp_cfg, "text_encoder_norm", false)?;
        let connector_norm = json_bool(&mlp_cfg, "connector_norm", true)?;
        let use_vlm_directvlm_condition = json_bool(&mlp_cfg, "use_vlm_directvlm_condition", false)?;
        let use_learnable_token_condition = json_bool(&mlp_cfg, "use_learnable_token_condition", true)?;
        if !use_vlm_directvlm_condition && !use_learnable_token_condition {
            return Err("mlp/config.json disables both conditioning branches".into());
        }
        let img_gen_scales = match mlp_cfg.get("img_gen_scales") {
            None | Some(Json::Null) => vec![16],
            Some(v) => v
                .as_array()
                .ok_or("mlp/config.json img_gen_scales must be an array")?
                .iter()
                .map(|x| {
                    x.as_i64()
                        .filter(|&n| n > 0 && n <= 64)
                        .map(|n| n as usize)
                        .ok_or_else(|| "invalid scale in img_gen_scales".to_owned())
                })
                .collect::<std::result::Result<Vec<_>, _>>()?,
        };
        if use_learnable_token_condition && img_gen_scales.is_empty() {
            return Err("mlp/config.json img_gen_scales must not be empty when use_learnable_token_condition=true".into());
        }
        let selected_hidden_states_layers = match mlp_cfg.get("selected_hidden_states_layers") {
            None | Some(Json::Null) => Vec::new(),
            Some(v) => v
                .as_array()
                .ok_or("mlp/config.json selected_hidden_states_layers must be an array")?
                .iter()
                .map(|x| {
                    x.as_i64()
                        .filter(|&n| n >= 0)
                        .map(|n| n as usize)
                        .ok_or_else(|| "invalid layer index in selected_hidden_states_layers".to_owned())
                })
                .collect::<std::result::Result<Vec<_>, _>>()?,
        };
        let diffusion_c_input_dim = json_usize(&mlp_cfg, "diffusion_c_input_dim", 2560)?;
        let diffusion_inner_dim = json_usize(&mlp_cfg, "diffusion_inner_dim", 3840)?;
        if diffusion_c_input_dim == 0 || diffusion_inner_dim == 0 {
            return Err("mlp/config.json diffusion_c_input_dim and diffusion_inner_dim must be > 0".into());
        }

        Ok(Self {
            vae_scaling_factor,
            vae_shift_factor,
            vae_z_dim,
            vae_base_dim,
            vae_input_channels,
            use_identity_mlp,
            text_encoder_norm,
            connector_norm,
            use_vlm_directvlm_condition,
            use_learnable_token_condition,
            img_gen_scales,
            selected_hidden_states_layers,
            diffusion_c_input_dim,
            diffusion_inner_dim,
        })
    }
}

#[derive(Debug)]
pub struct Request {
    /// Self-contained Ming-Image checkpoint directory (`config.json`, `mllm/`, `connector/`, `mlp/`,
    /// `transformer/`, `vae/`, `scheduler/`).
    pub base: PathBuf,
    /// Optional override for the diffusion transformer weights: a `.gguf` file (e.g. Q4_K_M),
    /// a single-file `.safetensors`, or a transformer folder. Defaults to `base/transformer/`.
    pub transformer: Option<PathBuf>,
    pub output: PathBuf,
    pub prompts: Vec<String>,
    /// Optional reference image(s) for `image-edit` (first is used as VAE reference, all fed to MLLM).
    pub images: Vec<PathBuf>,
    pub count: usize,
    /// Requested output width and height (`None` for auto: `1024x1024` for T2I, reference size/bucket for edit).
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub steps: usize,
    /// Classifier-free guidance scale (`<= 1.0`: unguided single forward per step, matching upstream
    /// `pipeline.py`'s `guidance_scale > 1`; `> 1.0`: zeroed negative branch with `pos + cfg * (pos - neg)`).
    pub guidance: f64,
    pub seed: u64,
    pub device: usize,
}

impl Request {
    pub fn parse(j: &Json) -> std::result::Result<Self, String> {
        if !crate::common::job::backend_is_webgpu(j, "Ming-Image")? {
            return Err("Ming-Image runs on WebGPU only: leave backend out".into());
        }
        let base_str = j
            .get("base")
            .or_else(|| j.get("model_dir"))
            .and_then(Json::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("Ming-Image requires base (the checkpoint folder)")?;
        let base = PathBuf::from(base_str);
        if !base.is_dir() {
            return Err(format!("base must be an existing directory: {}", base.display()));
        }
        // Validate checkpoint contract upfront before allocating anything.
        Profile::load(&base)?;

        let transformer = match j.get("transformer") {
            None | Some(Json::Null) => None,
            Some(v) => {
                let s = v.as_str().ok_or("transformer must be a path string")?;
                if s.trim().is_empty() {
                    None
                } else {
                    let p = PathBuf::from(s);
                    if !p.is_file() && !p.is_dir() {
                        return Err(format!("transformer not found: {}", p.display()));
                    }
                    Some(p)
                }
            }
        };

        for key in ["adapter", "loras", "distill"] {
            if j.get(key)
                .is_some_and(|v| !matches!(v, Json::Null) && !v.as_array().is_some_and(|a| a.is_empty()))
            {
                return Err(format!("Ming-Image does not support {key}"));
            }
        }
        if j.get("negative_prompt")
            .is_some_and(|v| !matches!(v, Json::Null) && !v.as_str().is_some_and(|s| s.trim().is_empty()))
        {
            return Err("Ming-Image does not use negative_prompt (CFG uses zeroed conditioning)".into());
        }
        if j.get("turbo").is_some_and(|v| v.as_bool() != Some(false)) {
            return Err("Ming-Image does not use Qwen turbo".into());
        }

        let number = |key: &str, default: i64, min: i64, max: i64| -> std::result::Result<usize, String> {
            let v = match j.get(key) {
                None | Some(Json::Null) => default,
                Some(v) => v.as_i64().ok_or_else(|| format!("{key} must be an integer"))?,
            };
            if !(min..=max).contains(&v) {
                return Err(format!("{key} must be between {min} and {max}"));
            }
            Ok(v as usize)
        };
        let opt_dim = |key: &str| -> std::result::Result<Option<usize>, String> {
            match j.get(key) {
                None | Some(Json::Null) => Ok(None),
                Some(v) => {
                    let n = v.as_i64().ok_or_else(|| format!("{key} must be an integer"))?;
                    if !(256..=4096).contains(&n) {
                        return Err(format!("{key} must be between 256 and 4096"));
                    }
                    Ok(Some(n as usize))
                }
            }
        };
        let real = |keys: &[&str], default: f64, min: f64, max: f64| -> std::result::Result<f64, String> {
            match keys.iter().find_map(|k| j.get(k).filter(|v| !matches!(v, Json::Null))) {
                None => Ok(default),
                Some(v) => {
                    let x = v.as_f64().ok_or_else(|| format!("{} must be a number", keys[0]))?;
                    if !x.is_finite() || !(min..=max).contains(&x) {
                        return Err(format!("{} must be between {min} and {max}", keys[0]));
                    }
                    Ok(x)
                }
            }
        };

        let images = match j.get("images") {
            None | Some(Json::Null) => Vec::new(),
            Some(v) => {
                let arr = v.as_array().ok_or("images must be an array of file paths")?;
                if arr.len() > 4 {
                    return Err("Ming-Image accepts at most 4 reference images".into());
                }
                arr.iter()
                    .map(|item| {
                        let p = PathBuf::from(
                            item.as_str()
                                .filter(|s| !s.trim().is_empty())
                                .ok_or("each reference image must be a path string")?,
                        );
                        if !p.is_file() {
                            return Err(format!("reference image not found: {}", p.display()));
                        }
                        Ok(p)
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?
            }
        };

        let (width, height) = (opt_dim("width")?, opt_dim("height")?);
        if width.is_some() != height.is_some() {
            return Err("width and height must be supplied together".into());
        }
        if let (Some(w), Some(h)) = (width, height) {
            let ratio = w as f64 / h as f64;
            if !(0.25..=4.0).contains(&ratio) {
                return Err("Ming-Image width/height ratio must be between 1:4 and 4:1".into());
            }
            if w * h > MAX_PIXELS {
                return Err(format!("Ming-Image output area must be at most {MAX_PIXELS} pixels (got {w}x{h})"));
            }
        }

        let count = number("n", 1, 1, 1000)?;
        let prompt = |v: &Json| v.as_str().filter(|s| !s.trim().is_empty() && s.len() <= 65536).map(str::to_owned);
        let prompts = match j.get("prompts") {
            Some(v) => v
                .as_array()
                .ok_or("prompts must be an array")?
                .iter()
                .map(|v| prompt(v).ok_or_else(|| "invalid prompt".to_owned()))
                .collect::<std::result::Result<Vec<_>, _>>()?,
            None => vec![j.get("prompt").and_then(prompt).ok_or("prompt must contain 1..65536 bytes")?],
        };
        if prompts.len() != 1 && prompts.len() != count {
            return Err("provide one reusable prompt or exactly n prompts".into());
        }
        let seed = number("seed", 42, 0, i64::MAX - count as i64)? as u64;
        let output = j
            .get("output_dir")
            .and_then(Json::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or("output_dir is required")?
            .into();

        Ok(Self {
            base,
            transformer,
            output,
            prompts,
            images,
            count,
            width,
            height,
            steps: number("steps", DEFAULT_STEPS as i64, 1, 100)?,
            guidance: real(&["cfg", "guidance"], DEFAULT_CFG, 0.0, 20.0)?,
            seed,
            device: number("device", 0, 0, 31)?,
        })
    }
}

/// Official `bailingmm_utils.py::ASPECT_RATIO_512` (`(height/width, [h, w])`).
const ASPECT_RATIO_512: &[(f64, [usize; 2])] = &[
    (0.25, [256, 1024]), (0.26, [256, 992]), (0.27, [256, 960]), (0.28, [256, 928]),
    (0.32, [288, 896]), (0.33, [288, 864]), (0.35, [288, 832]), (0.4, [320, 800]),
    (0.42, [320, 768]), (0.48, [352, 736]), (0.5, [352, 704]), (0.52, [352, 672]),
    (0.5455, [384, 704]), (0.57, [384, 672]), (0.6, [384, 640]), (0.65, [416, 640]),
    (0.68, [416, 608]), (0.72, [416, 576]), (0.78, [448, 576]), (0.82, [448, 544]),
    (0.88, [480, 544]), (0.94, [480, 512]), (1.0, [512, 512]), (1.07, [512, 480]),
    (1.13, [544, 480]), (1.21, [544, 448]), (1.29, [576, 448]), (1.38, [576, 416]),
    (1.46, [608, 416]), (1.5385, [640, 416]), (1.67, [640, 384]), (1.75, [672, 384]),
    (1.8333, [704, 384]), (2.0, [704, 352]), (2.09, [736, 352]), (2.4, [768, 320]),
    (2.5, [800, 320]), (2.89, [832, 288]), (3.0, [864, 288]), (3.11, [896, 288]),
    (3.62, [928, 256]), (3.75, [960, 256]), (3.88, [992, 256]), (4.0, [1024, 256]),
];

/// Official `bailingmm_utils.py::ASPECT_RATIO_1024` (`(height/width, [h, w])`).
const ASPECT_RATIO_1024: &[(f64, [usize; 2])] = &[
    (0.25, [512, 2048]), (0.26, [512, 1984]), (0.27, [512, 1920]), (0.28, [512, 1856]),
    (0.32, [576, 1792]), (0.33, [576, 1728]), (0.35, [576, 1664]), (0.4, [640, 1600]),
    (0.42, [640, 1536]), (0.48, [704, 1472]), (0.5, [704, 1408]), (0.52, [704, 1344]),
    (0.5581, [768, 1376]), (0.5625, [720, 1280]), (0.5647, [768, 1360]), (0.57, [768, 1344]),
    (0.6, [768, 1280]), (0.622, [816, 1312]), (0.625, [800, 1280]), (0.65, [832, 1280]),
    (0.6582, [832, 1264]), (0.6667, [832, 1248]), (0.6709, [848, 1264]), (0.68, [832, 1216]),
    (0.7013, [864, 1232]), (0.72, [832, 1152]), (0.7467, [896, 1200]), (0.75, [864, 1152]),
    (0.7568, [896, 1184]), (0.78, [896, 1152]), (0.8, [896, 1120]), (0.8056, [928, 1152]),
    (0.82, [896, 1088]), (0.88, [960, 1088]), (0.94, [960, 1024]), (0.9846, [1024, 1040]),
    (1.0, [1024, 1024]), (1.07, [1024, 960]), (1.13, [1088, 960]), (1.21, [1088, 896]),
    (1.2414, [1152, 928]), (1.25, [1120, 896]), (1.2807, [1168, 912]), (1.29, [1152, 896]),
    (1.3333, [1152, 864]), (1.3393, [1200, 896]), (1.38, [1152, 832]), (1.46, [1216, 832]),
    (1.4906, [1264, 848]), (1.5, [1248, 832]), (1.6, [1280, 800]), (1.67, [1280, 768]),
    (1.75, [1344, 768]), (1.7708, [1360, 768]), (1.7778, [1280, 720]), (2.0, [1408, 704]),
    (2.09, [1472, 704]), (2.4, [1536, 640]), (2.5, [1600, 640]), (2.89, [1664, 576]),
    (3.0, [1728, 576]), (3.11, [1792, 576]), (3.62, [1856, 512]), (3.75, [1920, 512]),
    (3.88, [1984, 512]), (4.0, [2048, 512]),
];

/// Official `bailingmm_utils.py::ASPECT_RATIO_2048` (`(height/width, [h, w])`).
const ASPECT_RATIO_2048: &[(f64, [usize; 2])] = &[
    (0.25, [1024, 4096]), (0.26, [1024, 3968]), (0.27, [1024, 3840]), (0.28, [1024, 3712]),
    (0.32, [1152, 3584]), (0.33, [1152, 3456]), (0.35, [1152, 3328]), (0.4, [1280, 3200]),
    (0.42, [1280, 3072]), (0.48, [1408, 2944]), (0.5, [1408, 2816]), (0.52, [1408, 2688]),
    (0.5625, [1440, 2560]), (0.57, [1536, 2688]), (0.6, [1536, 2560]), (0.6667, [1664, 2496]),
    (0.68, [1664, 2432]), (0.72, [1664, 2304]), (0.75, [1824, 2432]), (0.78, [1792, 2304]),
    (0.7917, [1824, 2304]), (0.8, [1792, 2240]), (0.82, [1792, 2176]), (0.88, [1920, 2176]),
    (0.94, [1920, 2048]), (1.0, [2048, 2048]), (1.07, [2048, 1920]), (1.13, [2176, 1920]),
    (1.21, [2176, 1792]), (1.25, [2240, 1792]), (1.2632, [2304, 1824]), (1.29, [2304, 1792]),
    (1.3333, [2432, 1824]), (1.38, [2304, 1664]), (1.46, [2432, 1664]), (1.5, [2496, 1664]),
    (1.67, [2560, 1536]), (1.75, [2688, 1536]), (1.7778, [2560, 1440]), (2.0, [2816, 1408]),
    (2.09, [2944, 1408]), (2.4, [3072, 1280]), (2.5, [3200, 1280]), (2.89, [3328, 1152]),
    (3.0, [3456, 1152]), (3.11, [3584, 1152]), (3.62, [3712, 1024]), (3.75, [3840, 1024]),
    (3.88, [3968, 1024]), (4.0, [4096, 1024]), (0.2941, [1120, 3808]), (0.3043, [1120, 3680]),
    (0.3679, [1248, 3392]), (0.3846, [1280, 3328]), (0.433, [1344, 3104]), (0.4574, [1376, 3008]),
    (0.4681, [1408, 3008]), (0.5465, [1504, 2752]), (0.6296, [1632, 2592]), (0.6582, [1664, 2528]),
    (0.7432, [1760, 2368]), (0.8551, [1888, 2208]), (0.9692, [2016, 2080]), (1.0317, [2080, 2016]),
    (1.1695, [2208, 1888]), (1.3455, [2368, 1760]), (1.5192, [2528, 1664]), (1.5882, [2592, 1632]),
    (1.8298, [2752, 1504]), (1.913, [2816, 1472]), (2.1364, [3008, 1408]), (2.186, [3008, 1376]),
    (2.3095, [3104, 1344]), (2.6, [3328, 1280]), (2.7179, [3392, 1248]), (3.2857, [3680, 1120]),
    (3.4, [3808, 1120]),
];

/// Closest `(bucket_h, bucket_w)` and intermediate `(resize_h, resize_w)` matching `bailingmm_utils.py::process_ratio`.
pub fn process_ratio(ori_h: usize, ori_w: usize, highres: usize) -> ([usize; 2], [usize; 2]) {
    let table = if highres <= 768 {
        ASPECT_RATIO_512
    } else if highres <= 1536 {
        ASPECT_RATIO_1024
    } else {
        ASPECT_RATIO_2048
    };
    let oh = ori_h.max(1) as f64;
    let ow = ori_w.max(1) as f64;
    let ratio = oh / ow;
    let mut best = table[0].1;
    let mut best_diff = (table[0].0 - ratio).abs();
    for &(r, sz) in &table[1..] {
        let d = (r - ratio).abs();
        if d < best_diff {
            best_diff = d;
            best = sz;
        }
    }
    let resize = if best[0] as f64 / oh > best[1] as f64 / ow {
        [best[0], ((ow * best[0] as f64) / oh).max(1.0) as usize]
    } else {
        [((oh * best[1] as f64) / ow).max(1.0) as usize, best[1]]
    };
    (best, resize)
}

/// Resolve requested text-to-image `(width, height)` into internal diffusion `(bucket_h, bucket_w)`
/// and final output `(out_h, out_w)`, matching `infer.py::resolve_t2i_size` + `get_default_image_gen_hw`.
pub fn resolve_t2i_bucket(width: usize, height: usize) -> ([usize; 2], [usize; 2]) {
    let geom = ((width as f64) * (height as f64)).sqrt().round() as usize;
    // Nearest of (1024, 2048); tie at 1536 picks 1024.
    let highres = if geom.abs_diff(2048) < geom.abs_diff(1024) { 2048 } else { 1024 };
    let aspect = width as f64 / height.max(1) as f64;
    let (closest, _) = process_ratio(512, (512.0 * aspect).max(1.0) as usize, highres);
    (closest, [height, width])
}

/// Official `diffusers==0.36.0` `FlowMatchEulerDiscreteScheduler` schedule with
/// `use_dynamic_shifting = true`, `sigma_min = 0.0`, and `pipeline.py::calculate_shift`.
/// Returns `steps + 1` sigmas (the last entry is the appended terminal `0.0`).
pub fn schedule(steps: usize, image_seq_len: usize) -> Vec<f32> {
    let (max_seq_len, max_shift) = if image_seq_len >= 4096 {
        (image_seq_len as f64, 1.35)
    } else {
        (4096.0, 1.15)
    };
    let (base_seq_len, base_shift) = (256.0, 0.5);
    let m = (max_shift - base_shift) / (max_seq_len - base_seq_len);
    let b = base_shift - m * base_seq_len;
    let mu = image_seq_len as f64 * m + b;
    let exp_mu = mu.exp();

    let mut sigmas = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let t = if steps <= 1 {
            1.0
        } else {
            1.0 - (i as f64) / ((steps - 1) as f64)
        };
        let s = if t <= 0.0 {
            0.0
        } else if t >= 1.0 {
            1.0
        } else {
            exp_mu / (exp_mu + (1.0 / t - 1.0))
        };
        sigmas.push(s as f32);
    }
    sigmas.push(0.0);
    sigmas
}

/// Signed 3D RoPE position IDs `[t, h, w]` matching `modeling_bailing_moe_v2.py::get_t_scale_rope_index`
/// (`scale_factor = 2.0`). Signed `i64` is required because `w_index` / `h_index` subtract `(grid - 1) / 2`,
/// which can be negative for short prompts followed by the `1 x 256` learnable query tokens.
pub fn video_rope_positions(
    input_ids: &[u32],
    image_grid_thw: &[[usize; 3]],
    patch_token_id: u32,
    start_token_id: u32,
    spatial_merge_size: usize,
    scale_factor: i64,
) -> std::result::Result<Vec<[i64; 3]>, String> {
    let n = input_ids.len();
    if image_grid_thw.is_empty() {
        return Ok((0..n as i64).map(|p| [p, p, p]).collect());
    }
    if spatial_merge_size == 0 {
        return Err("video_rope: spatial_merge_size must be > 0".into());
    }
    let image_starts: Vec<usize> = input_ids
        .windows(2)
        .enumerate()
        .filter_map(|(i, w)| (w[0] == start_token_id && w[1] == patch_token_id).then_some(i + 1))
        .collect();
    if image_starts.len() != image_grid_thw.len() {
        return Err(format!(
            "video_rope: found {} image runs in prompt but {} image_grid_thw entries",
            image_starts.len(),
            image_grid_thw.len()
        ));
    }
    let mut out: Vec<[i64; 3]> = Vec::with_capacity(n);
    let mut st = 0usize;
    let mut last_max_t: Option<i64> = None;
    for (&[gt, gh, gw], &ed) in image_grid_thw.iter().zip(&image_starts) {
        if gt == 0 || gh == 0 || gw == 0 || gh % spatial_merge_size != 0 || gw % spatial_merge_size != 0 {
            return Err(format!(
                "video_rope: invalid image_grid_thw [{gt}, {gh}, {gw}] for merge size {spatial_merge_size}"
            ));
        }
        if ed < st || ed > n {
            return Err("video_rope: overlapping or out-of-bounds image run".into());
        }
        let llm_t_u = gt;
        let llm_h_u = gh / spatial_merge_size;
        let llm_w_u = gw / spatial_merge_size;
        let run_len = llm_t_u
            .checked_mul(llm_h_u)
            .and_then(|v| v.checked_mul(llm_w_u))
            .ok_or("video_rope: image token count overflow")?;
        let end = ed
            .checked_add(run_len)
            .filter(|&e| e <= n)
            .ok_or("video_rope: image_grid_thw exceeds input_ids length")?;
        if !input_ids[ed..end].iter().all(|&id| id == patch_token_id) {
            return Err("video_rope: image run does not contain contiguous patch tokens".into());
        }
        let text_len = (ed - st) as i64;
        let st_idx = last_max_t.map_or(0, |m| m + 1);
        for k in 0..text_len {
            let p = st_idx + k;
            out.push([p, p, p]);
        }
        let llm_t = llm_t_u as i64;
        let llm_h = llm_h_u as i64;
        let llm_w = llm_w_u as i64;
        let h_off = (llm_h - 1).div_euclid(2);
        let w_off = (llm_w - 1).div_euclid(2);
        let mut max_t = st_idx + text_len - 1;
        for ti in 0..llm_t {
            let tv = ti * scale_factor + text_len + st_idx;
            if tv > max_t {
                max_t = tv;
            }
            for hi in 0..llm_h {
                let hv = (hi - h_off) + tv;
                for wi in 0..llm_w {
                    let wv = (wi - w_off) + tv;
                    out.push([tv, hv, wv]);
                }
            }
        }
        last_max_t = Some(max_t);
        st = end;
    }
    if st < n {
        let st_idx = last_max_t.map_or(0, |m| m + 1);
        for k in 0..(n - st) as i64 {
            let p = st_idx + k;
            out.push([p, p, p]);
        }
    }
    if out.len() != n {
        return Err(format!("video_rope: produced {} positions for {n} tokens", out.len()));
    }
    Ok(out)
}

/// Build `BailingMoeV2` `video_rope` table (`[seq, rot]`, interleaved `(sin, cos)` pairs for `rope_partial_rows`),
/// matching `apply_3d_rotary_pos_emb(..., mrope_section=[8, 12, 12], rope_type="video_rope")`.
pub fn video_rope_table(positions: &[[i64; 3]], rot_dim: usize, theta: f64, mrope_section: [usize; 3]) -> Vec<f32> {
    let half = rot_dim / 2;
    let hw_len = (mrope_section[1].saturating_add(mrope_section[2])).min(half);
    let inv_freq: Vec<f64> = (0..half)
        .map(|k| 1.0 / theta.powf((2 * k) as f64 / rot_dim as f64))
        .collect();
    let mut table = Vec::with_capacity(positions.len() * rot_dim);
    for &[pt, ph, pw] in positions {
        for (k, &freq) in inv_freq.iter().enumerate() {
            let pos = if k < hw_len {
                if k % 2 == 0 { ph } else { pw }
            } else {
                pt
            };
            let angle = (pos as f64 * freq) as f32;
            table.push(angle.sin());
            table.push(angle.cos());
        }
    }
    table
}

/// Exact `BailingMoeV2Gate::forward`: sigmoid + `expert_bias` group-limited top-k routing,
/// renormalizing the un-biased sigmoid scores of the chosen `top_k` experts times `scale`.
pub fn group_limited_topk(
    logits: &[f32],
    expert_bias: &[f32],
    n_group: usize,
    topk_group: usize,
    top_k: usize,
    scale: f32,
) -> Vec<(usize, f32)> {
    let n = logits.len();
    if n == 0 || expert_bias.len() != n || n_group == 0 || n % n_group != 0 || topk_group == 0 || top_k == 0 {
        return Vec::new();
    }
    let per_group = n / n_group;
    let topk_group = topk_group.min(n_group);
    let top_k = top_k.min(topk_group * per_group);
    let mut scores = vec![0f32; n];
    let mut routing = vec![0f32; n];
    for i in 0..n {
        let s = 1.0 / (1.0 + (-logits[i]).exp());
        scores[i] = s;
        routing[i] = s + expert_bias[i];
    }
    let mut g_scores: Vec<(usize, f32)> = (0..n_group)
        .map(|g| {
            let sl = &routing[g * per_group..(g + 1) * per_group];
            if per_group == 1 {
                return (g, sl[0]);
            }
            let (mut m1, mut m2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &v in sl {
                if v > m1 {
                    m2 = m1;
                    m1 = v;
                } else if v > m2 {
                    m2 = v;
                }
            }
            (g, m1 + m2)
        })
        .collect();
    g_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut allowed = vec![false; n_group];
    for &(g, _) in g_scores.iter().take(topk_group) {
        allowed[g] = true;
    }
    let mut cand: Vec<(usize, f32)> = Vec::with_capacity(topk_group * per_group);
    for (g, &ok) in allowed.iter().enumerate() {
        if ok {
            let base = g * per_group;
            for j in 0..per_group {
                cand.push((base + j, routing[base + j]));
            }
        }
    }
    cand.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    cand.truncate(top_k);
    let sum: f32 = cand.iter().map(|&(e, _)| scores[e]).sum();
    let denom = if top_k > 1 { sum + 1e-20 } else { 1.0 };
    cand.into_iter().map(|(e, _)| (e, scores[e] / denom * scale)).collect()
}

/// Default `BailingMM2` system prompt (`SYSTEM_PROMPT_LINGV2_FLASH_NOTHINK`).
pub const SYSTEM_TEXT: &str = "你是一个友好的AI助手。\n\ndetailed thinking off";

/// Build the BailingMM2 chat prompt string (used for reference/tests and tokenization checks).
pub fn format_chat_prompt(prompt: &str, image_token_counts: &[usize]) -> String {
    let mut s = String::with_capacity(prompt.len() + 128);
    s.push_str("<role>SYSTEM</role>");
    s.push_str(SYSTEM_TEXT);
    s.push_str("<|role_end|><role>HUMAN</role>");
    for &n in image_token_counts {
        s.push_str("<image>");
        for _ in 0..n {
            s.push_str("<imagePatch>");
        }
        s.push_str("</image>\n");
    }
    s.push_str(prompt);
    s.push_str("<|role_end|><role>ASSISTANT</role>");
    s
}

/// Generate image(s) for `r` on WebGPU.
#[cfg(feature = "webgpu")]
pub fn generate(r: &Request, event: impl FnMut(Json)) -> candle_core::Result<Json> {
    webgpu::generate_kept_with(r, None, crate::common::job::noise, event)
}

#[cfg(not(feature = "webgpu"))]
pub fn generate(_: &Request, _: impl FnMut(Json)) -> candle_core::Result<Json> {
    candle_core::bail!("this build has no WebGPU (the webgpu feature)")
}

/// Warm-kept state across `--serve` requests (transformer + VAE decoder + recent prompt embeddings).
#[cfg(feature = "webgpu")]
pub use webgpu::Kept;

#[cfg(feature = "webgpu")]
pub fn generate_kept(r: &Request, kept: &mut Kept, event: impl FnMut(Json)) -> candle_core::Result<Json> {
    webgpu::generate_kept_with(r, Some(kept), crate::common::job::noise, event)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t2i_buckets_match_official_examples() {
        assert_eq!(resolve_t2i_bucket(1024, 1024), ([1024, 1024], [1024, 1024]));
        assert_eq!(resolve_t2i_bucket(2048, 2048), ([2048, 2048], [2048, 2048]));
        assert_eq!(resolve_t2i_bucket(2560, 1440), ([1440, 2560], [1440, 2560]));
        assert_eq!(resolve_t2i_bucket(2432, 1824), ([1824, 2432], [1824, 2432]));
        assert_eq!(resolve_t2i_bucket(1664, 2496), ([2496, 1664], [2496, 1664]));
        assert_eq!(resolve_t2i_bucket(1280, 720), ([720, 1280], [720, 1280]));
    }

    #[test]
    fn schedule_matches_diffusers_v036_dynamic_shift() {
        let s1024 = schedule(12, 4096);
        assert_eq!(s1024.len(), 13);
        assert_eq!(s1024[0], 1.0);
        assert_eq!(s1024[11], 0.0);
        assert_eq!(s1024[12], 0.0);
        let exp_mu = 1.35f64.exp();
        let t1 = 10.0 / 11.0;
        let want1 = (exp_mu / (exp_mu + (1.0 / t1 - 1.0))) as f32;
        assert!((s1024[1] - want1).abs() < 1e-6, "got {} want {want1}", s1024[1]);
        assert!(s1024[..12].windows(2).all(|w| w[0] > w[1]));

        // 2048x2048 also evaluates at mu = 1.35 because max_seq_len = image_seq_len.
        let s2048 = schedule(12, 16384);
        assert_eq!(s1024, s2048);

        // Smaller resolution (< 4096) shifts using max_shift = 1.15.
        let s512 = schedule(12, 1024);
        assert!(s512[1] < s1024[1]);
    }

    #[test]
    fn video_rope_positions_allow_negative_body_diagonal_offsets() {
        // Short prompt (10 tokens) + <image>(157158) + 256 * <imagePatch>(157157) + </image>(157159)
        let mut ids: Vec<u32> = (100..110).collect();
        ids.push(157158);
        ids.extend(std::iter::repeat_n(157157, 256));
        ids.push(157159);
        let pos = video_rope_positions(&ids, &[[1, 2, 512]], 157157, 157158, 2, 2).unwrap();
        assert_eq!(pos.len(), ids.len());
        // Text tokens 0..=10 (includes <image>)
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[10], [10, 10, 10]);
        // First learnable token: t = 11, h = 11, w = 11 - 127 = -116
        assert_eq!(pos[11], [11, 11, -116]);
        // Token 127 (0-indexed in learnable): w = 11
        assert_eq!(pos[11 + 127], [11, 11, 11]);
        // Last learnable token (255): w = 11 + 128 = 139
        assert_eq!(pos[11 + 255], [11, 11, 139]);
        // Closing </image>: st_idx = last_max_t + 1 = 12 (NOT 140!)
        assert_eq!(pos[11 + 256], [12, 12, 12]);

        let tbl = video_rope_table(&pos, 64, 600_000.0, [8, 12, 12]);
        assert_eq!(tbl.len(), pos.len() * 64);
        assert!(tbl.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn group_limited_topk_renormalizes_unbiased_scores_with_scale() {
        let mut logits = vec![-2.0f32; 256];
        let mut bias = vec![0.0f32; 256];
        // Give group 3 high bias so it gets selected, group 0 high logit.
        logits[0] = 2.0;
        logits[1] = 1.5;
        bias[3 * 32] = 5.0;
        bias[3 * 32 + 1] = 4.0;
        let picked = group_limited_topk(&logits, &bias, 8, 4, 8, 2.5);
        assert_eq!(picked.len(), 8);
        let total: f32 = picked.iter().map(|&(_, w)| w).sum();
        assert!((total - 2.5).abs() < 1e-5, "sum={total}");
        // Unbiased sigmoid(-2.0) < sigmoid(2.0), even though group 3 had huge bias.
        let w0 = picked.iter().find(|&&(e, _)| e == 0).unwrap().1;
        let wg3 = picked.iter().find(|&&(e, _)| e == 3 * 32).unwrap().1;
        assert!(w0 > wg3, "expected unbiased weight w0={w0} > wg3={wg3}");
    }

    #[test]
    fn profile_and_request_validation_rejects_bad_configs_and_inputs() {
        let root = std::env::temp_dir().join(format!("oaiy-ming-profile-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for sub in ["mllm", "connector", "mlp", "transformer", "vae", "scheduler"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("config.json"), r#"{"model_type":"bailingmm_moe_v2_lite"}"#).unwrap();
        std::fs::write(
            root.join("transformer/config.json"),
            r#"{"alignment_padding_mode":"zero_masked","multi_frame_output":false}"#,
        )
        .unwrap();
        std::fs::write(
            root.join("vae/config.json"),
            r#"{"_class_name":"AutoencoderKLQwenImage","input_channels":4,"scaling_factor":8.0064,"z_dim":16,"base_dim":96}"#,
        )
        .unwrap();
        std::fs::write(
            root.join("mlp/config.json"),
            r#"{"use_identity_mlp":true,"use_vlm_directvlm_condition":true,"use_learnable_token_condition":true,"img_gen_scales":[16],"diffusion_c_input_dim":2560,"diffusion_inner_dim":3840}"#,
        )
        .unwrap();

        let p = Profile::load(&root).unwrap();
        assert_eq!((p.vae_input_channels, p.vae_z_dim, p.vae_base_dim), (4, 16, 96));

        // Valid Request::parse + rejections (unpaired dim, non-string negative_prompt, >4 refs, bad ratio/area).
        let base = root.to_string_lossy().into_owned();
        let ok_req = Json::obj([
            ("base", Json::str(&base)),
            ("prompt", Json::str("a sleek minimal logo")),
            ("output_dir", Json::str(&base)),
        ]);
        let r = Request::parse(&ok_req).unwrap();
        assert_eq!((r.steps, r.guidance, r.width, r.height), (12, 1.0, None, None));

        assert!(Request::parse(&Json::obj([
            ("base", Json::str(&base)),
            ("prompt", Json::str("x")),
            ("output_dir", Json::str(&base)),
            ("width", Json::Int(1024)),
        ]))
        .is_err());
        assert!(Request::parse(&Json::obj([
            ("base", Json::str(&base)),
            ("prompt", Json::str("x")),
            ("output_dir", Json::str(&base)),
            ("negative_prompt", Json::Int(123)),
        ]))
        .is_err());
        assert!(Request::parse(&Json::obj([
            ("base", Json::str(&base)),
            ("prompt", Json::str("x")),
            ("output_dir", Json::str(&base)),
            ("width", Json::Int(256)),
            ("height", Json::Int(1072)),
        ]))
        .is_err());

        // f32 overflow scaling_factor (1e40) and zero z_dim rejected.
        std::fs::write(
            root.join("vae/config.json"),
            r#"{"_class_name":"AutoencoderKLQwenImage","input_channels":4,"scaling_factor":1e40}"#,
        )
        .unwrap();
        assert!(Profile::load(&root).is_err());
        std::fs::write(
            root.join("vae/config.json"),
            r#"{"_class_name":"AutoencoderKLQwenImage","input_channels":4,"scaling_factor":8.0,"z_dim":0}"#,
        )
        .unwrap();
        assert!(Profile::load(&root).is_err());
        std::fs::write(
            root.join("vae/config.json"),
            r#"{"_class_name":"AutoencoderKLQwenImage","input_channels":4,"scaling_factor":8.0,"z_dim":16,"base_dim":96}"#,
        )
        .unwrap();

        // DirectVLM-only profile allows empty img_gen_scales.
        std::fs::write(
            root.join("mlp/config.json"),
            r#"{"use_identity_mlp":true,"use_vlm_directvlm_condition":true,"use_learnable_token_condition":false,"img_gen_scales":[]}"#,
        )
        .unwrap();
        assert!(Profile::load(&root).is_ok());

        // Layer-decompose variant & byt5/ rejected.
        std::fs::write(
            root.join("transformer/config.json"),
            r#"{"alignment_padding_mode":"learned","multi_frame_output":true}"#,
        )
        .unwrap();
        assert!(Profile::load(&root).is_err());
        std::fs::write(
            root.join("transformer/config.json"),
            r#"{"alignment_padding_mode":"zero_masked","multi_frame_output":false}"#,
        )
        .unwrap();
        std::fs::create_dir_all(root.join("byt5")).unwrap();
        assert!(Profile::load(&root).is_err());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn request_parse_accepts_optional_transformer_gguf_and_rejects_missing() {
        let root = std::env::temp_dir().join(format!("oaiy-ming-req-tr-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for sub in ["mllm", "connector", "mlp", "transformer", "vae", "scheduler"] {
            std::fs::create_dir_all(root.join(sub)).unwrap();
        }
        std::fs::write(root.join("config.json"), r#"{"model_type":"bailingmm_moe_v2_lite"}"#).unwrap();
        std::fs::write(root.join("transformer/config.json"), r#"{"alignment_padding_mode":"zero_masked","multi_frame_output":false}"#).unwrap();
        std::fs::write(root.join("vae/config.json"), r#"{"_class_name":"AutoencoderKLQwenImage","input_channels":4,"scaling_factor":8.0,"z_dim":16,"base_dim":96}"#).unwrap();
        std::fs::write(root.join("mlp/config.json"), r#"{"use_identity_mlp":true,"use_learnable_token_condition":true,"img_gen_scales":[16]}"#).unwrap();
        let gguf = root.join("Ming-Image-0.2-Design-Q4_K_M.gguf");
        std::fs::write(&gguf, b"GGUF").unwrap();
        let out = root.join("out");

        let req_ok = Request::parse(&Json::obj([
            ("base", Json::str(root.to_string_lossy())),
            ("transformer", Json::str(gguf.to_string_lossy())),
            ("prompt", Json::str("minimalist logo")),
            ("output_dir", Json::str(out.to_string_lossy())),
        ]))
        .expect("valid GGUF override");
        assert_eq!(req_ok.transformer.as_deref(), Some(gguf.as_path()));

        let req_missing = Request::parse(&Json::obj([
            ("base", Json::str(root.to_string_lossy())),
            ("transformer", Json::str(root.join("does-not-exist.gguf").to_string_lossy())),
            ("prompt", Json::str("minimalist logo")),
            ("output_dir", Json::str(out.to_string_lossy())),
        ]));
        assert!(req_missing.is_err());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn video_rope_topk_and_process_ratio_guard_malformed_inputs() {
        // Oversized grid exceeding input_ids returns Err instead of panicking.
        let ids = vec![10, 157158, 157157, 157157, 157159];
        assert!(video_rope_positions(&ids, &[[1, 2, 10]], 157157, 157158, 2, 2).is_err());
        // Stray bare patch token before real run does not desync or panic.
        let ids_stray = vec![10, 157157, 157158, 157157, 157157, 157159];
        let pos = video_rope_positions(&ids_stray, &[[1, 2, 4]], 157157, 157158, 2, 2).unwrap();
        assert_eq!(pos.len(), ids_stray.len());
        // Odd grid dim / zero merge size returns Err.
        assert!(video_rope_positions(&ids, &[[1, 3, 4]], 157157, 157158, 2, 2).is_err());
        assert!(video_rope_positions(&ids, &[[1, 2, 4]], 157157, 157158, 0, 2).is_err());

        // group_limited_topk guards mismatched/zero inputs & per_group == 1 without panic.
        assert!(group_limited_topk(&[], &[], 8, 4, 8, 2.5).is_empty());
        assert!(group_limited_topk(&[1.0, 2.0], &[0.0], 1, 1, 1, 1.0).is_empty());
        let one_per_group = group_limited_topk(&[0.5, 2.0], &[0.0, 0.0], 2, 1, 1, 2.5);
        assert_eq!(one_per_group.len(), 1);
        assert_eq!(one_per_group[0].0, 1);

        // process_ratio zero-dim guard does not divide by zero.
        let (closest, resize) = process_ratio(0, 0, 1024);
        assert!(closest[0] >= 256 && closest[1] >= 256 && resize[0] >= 1 && resize[1] >= 1);
    }
}
