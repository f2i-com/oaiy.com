//! Reusable disk-backed Zero-GPU Avatar Packs (`OAIYAVP4` full-frame pose-graph WebP mini-GIFs,
//! plus backward-compatible `OAIYAVP1–3`) and real-time pure-CPU dual-engine audio-to-viseme
//! lip-sync driver for `oaiy-avatar-plugin` (std-only, zero GPU compute).

use crate::detect::Generator;
use crate::util::{bool_or, int_or, str_or};
use oaiy_engine::json::Json;
use std::collections::VecDeque;
use std::path::Path;

pub const PACK_MAGIC_V1: &[u8; 8] = b"OAIYAVP1";
pub const PACK_MAGIC_V2: &[u8; 8] = b"OAIYAVP2";
pub const PACK_MAGIC_V3: &[u8; 8] = b"OAIYAVP3";
pub const PACK_MAGIC_V4: &[u8; 8] = b"OAIYAVP4";
pub const CHUNK_VIDEO_FRAMES: usize = 12;

/// Canonical 12-viseme articulatory schema (`OAIYAVP2`):
/// `0: sil`, `1: PP`, `2: FF`, `3: TH`, `4: DD`, `5: SS`, `6: CH`, `7: IY`, `8: EH`, `9: AA`, `10: OH`, `11: OO`.
pub const VISEME_COUNT_V2: usize = 12;
pub const VISEME_NAMES_V2: [&str; VISEME_COUNT_V2] = [
    "sil", "PP", "FF", "TH", "DD", "SS", "CH", "IY", "EH", "AA", "OH", "OO",
];

/// Avatar rendering efficiency mode selectable per session (and switchable live):
/// - `SmartIdle` (default): Pre-renders seamless choreographed ambient idle loops on GPU, streams
///   from RAM at **0% GPU** while silent, wakes GPU only while speaking, then drops back to 0%.
/// - `AvatarPack`: One-time GPU bake saved as a reusable pack; streams both idle AND 12-viseme
///   audio-synced speech at **0% GPU** via real-time pure-CPU dual-engine lip-sync.
/// - `Live`: Continuous live GPU rendering (supports continuous live direction steering).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    SmartIdle,
    AvatarPack,
    Live,
}

impl RenderMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "smart_idle" | "smart-idle" | "smart" | "idle_loop" | "hybrid" | "efficient" => {
                Some(Self::SmartIdle)
            }
            "avatar_pack" | "avatar-pack" | "pack" | "zero_gpu" | "zero-gpu" | "prebaked" => {
                Some(Self::AvatarPack)
            }
            "live" | "gpu" | "live_gpu" | "continuous" => Some(Self::Live),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::SmartIdle => "smart_idle",
            Self::AvatarPack => "avatar_pack",
            Self::Live => "live",
        }
    }
}

/// Safe pack identifier check (no traversal, no slashes, 1..=64 ASCII alnum/`-`/`_`).
pub fn valid_pack_id(id: &str) -> bool {
    let s = id.trim();
    !s.is_empty()
        && s.len() <= 64
        && !s.starts_with('.')
        && !s.starts_with('-')
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// Persistent metadata stored in `<packs_dir>/<id>/pack.json`.
#[derive(Clone, Debug)]
pub struct PackMeta {
    pub id: String,
    pub name: String,
    pub model: String,
    pub generator: Option<Generator>,
    pub prompt: String,
    pub width: usize,
    pub height: usize,
    pub fps: usize,
    pub idle_loops: usize,
    pub loop_frames: usize,
    pub viseme_count: usize,
    /// Number of mouth variants per active viseme (`1` for v1/v2, `3` for v3/v4: Approach/Peak/Release).
    pub variants_per_viseme: usize,
    /// Number of full-frame sway anchor poses (`0` for v1/v2/v3; `1..=6` for `OAIYAVP4`).
    pub pose_count: usize,
    /// Number of unique full-frame encoded images in the deduplicated pool (`OAIYAVP4`).
    pub pool_frame_count: usize,
    /// Frame encoding inside `frames.bin` (`"jpeg"`, `"webp"`, or `"webp_alpha"`).
    pub codec: String,
    /// True when frames carry a per-pixel RGBA alpha channel for live changeable backgrounds.
    pub transparent: bool,
    pub speaking_frames: usize,
    pub speaking_loop_count: usize,
    pub size_bytes: u64,
    pub bake_ms: u64,
    pub created_at: u64,
    pub used_tts_calibration: Option<bool>,
    /// Frame selection method, absent in older and imported packs.
    pub frame_matching: Option<String>,
}

impl PackMeta {
    pub fn format_version(&self) -> i64 {
        if self.pose_count > 0 {
            4
        } else if self.variants_per_viseme > 1 {
            3
        } else if self.viseme_count >= VISEME_COUNT_V2 || self.speaking_loop_count > 1 {
            2
        } else {
            1
        }
    }

    pub fn to_disk_json(&self) -> Json {
        Json::obj([
            ("format_version", Json::Int(self.format_version())),
            ("id", Json::str(&self.id)),
            ("name", Json::str(&self.name)),
            ("model", Json::str(&self.model)),
            ("generator", self.generator.map_or(Json::Null, |g| Json::str(g.as_str()))),
            ("prompt", Json::str(&self.prompt)),
            ("width", Json::Int(self.width as i64)),
            ("height", Json::Int(self.height as i64)),
            ("fps", Json::Int(self.fps as i64)),
            ("idle_loops", Json::Int(self.idle_loops as i64)),
            ("loop_frames", Json::Int(self.loop_frames as i64)),
            ("pose_count", Json::Int(self.pose_count as i64)),
            ("pool_frame_count", Json::Int(self.pool_frame_count as i64)),
            ("codec", Json::str(if self.codec.is_empty() { "jpeg" } else { &self.codec })),
            ("transparent", Json::Bool(self.transparent)),
            ("viseme_count", Json::Int(self.viseme_count as i64)),
            ("variants_per_viseme", Json::Int(self.variants_per_viseme.max(1) as i64)),
            ("speaking_frames", Json::Int(self.speaking_frames as i64)),
            ("speaking_loop_count", Json::Int(self.speaking_loop_count as i64)),
            ("size_bytes", Json::Int(self.size_bytes as i64)),
            ("bake_ms", Json::Int(self.bake_ms as i64)),
            ("created_at", Json::Int(self.created_at as i64)),
            ("used_tts_calibration", self.used_tts_calibration.map_or(Json::Null, Json::Bool)),
            ("frame_matching", self.frame_matching.as_deref().map_or(Json::Null, Json::str)),
        ])
    }

    pub fn to_api_json(&self, base_url: &str) -> Json {
        let base = base_url.trim_end_matches('/');
        let size_mb = ((self.size_bytes as f64) / (1024.0 * 1024.0) * 100.0).round() / 100.0;
        let viseme_names: Vec<Json> = if self.viseme_count >= VISEME_COUNT_V2 {
            VISEME_NAMES_V2.iter().map(|s| Json::str(*s)).collect()
        } else {
            ["closed", "narrow", "mid_open", "wide_open", "rounded", "sibilant"]
                .iter()
                .map(|s| Json::str(*s))
                .collect()
        };
        Json::obj([
            ("id", Json::str(&self.id)),
            ("object", Json::str("avatar.pack")),
            ("format_version", Json::Int(self.format_version())),
            ("codec", Json::str(if self.codec.is_empty() { "jpeg" } else { &self.codec })),
            ("transparent", Json::Bool(self.transparent)),
            ("name", Json::str(&self.name)),
            ("model", Json::str(&self.model)),
            ("generator", self.generator.map_or(Json::Null, |g| Json::str(g.as_str()))),
            ("prompt", Json::str(&self.prompt)),
            ("width", Json::Int(self.width as i64)),
            ("height", Json::Int(self.height as i64)),
            ("fps", Json::Int(self.fps as i64)),
            ("idle_loops", Json::Int(self.idle_loops as i64)),
            ("loop_frames", Json::Int(self.loop_frames as i64)),
            ("pose_count", Json::Int(self.pose_count as i64)),
            ("pool_frame_count", Json::Int(self.pool_frame_count as i64)),
            ("viseme_count", Json::Int(self.viseme_count as i64)),
            ("variants_per_viseme", Json::Int(self.variants_per_viseme.max(1) as i64)),
            ("viseme_names", Json::Arr(viseme_names)),
            ("speaking_frames", Json::Int(self.speaking_frames as i64)),
            ("speaking_loop_count", Json::Int(self.speaking_loop_count as i64)),
            ("size_bytes", Json::Int(self.size_bytes as i64)),
            ("size_mb", Json::Num(size_mb)),
            ("bake_ms", Json::Int(self.bake_ms as i64)),
            ("created_at", Json::Int(self.created_at as i64)),
            ("used_tts_calibration", self.used_tts_calibration.map_or(Json::Null, Json::Bool)),
            ("frame_matching", self.frame_matching.as_deref().map_or(Json::Null, Json::str)),
            (
                "thumbnail_url",
                Json::str(format!("{base}/v1/avatars/packs/{}/thumbnail", self.id)),
            ),
            (
                "visemes_url",
                Json::str(format!("{base}/v1/avatars/packs/{}/visemes", self.id)),
            ),
            (
                "bundle_url",
                Json::str(format!("{base}/v1/avatars/packs/{}/bundle", self.id)),
            ),
            (
                "micro_model_url",
                Json::str(format!("{base}/v1/avatars/packs/{}/micro-model", self.id)),
            ),
            (
                "embed_bundle_url",
                Json::str(format!("{base}/v1/avatars/packs/{}/embed-bundle", self.id)),
            ),
        ])
    }

    pub fn from_json(j: &Json, fallback_id: &str) -> Self {
        let id = str_or(j, "id", fallback_id).trim();
        let id = if id.is_empty() { fallback_id } else { id }.to_string();
        let name = str_or(j, "name", &id).to_string();
        let loop_frames = int_or(j, "loop_frames", 48).max(12) as usize;
        let speaking_frames = int_or(j, "speaking_frames", loop_frames as i64).max(12) as usize;
        let inferred_spk_loops = (speaking_frames / loop_frames).max(1);
        Self {
            id,
            name,
            model: str_or(j, "model", "vidu-s3").to_string(),
            generator: Generator::parse(str_or(j, "generator", "")),
            prompt: str_or(j, "prompt", "").to_string(),
            width: int_or(j, "width", 448).max(16) as usize,
            height: int_or(j, "height", 256).max(16) as usize,
            fps: int_or(j, "fps", 24).max(1) as usize,
            idle_loops: int_or(j, "idle_loops", 6).max(1) as usize,
            loop_frames,
            viseme_count: int_or(j, "viseme_count", 12).max(1) as usize,
            variants_per_viseme: int_or(j, "variants_per_viseme", 1).max(1) as usize,
            pose_count: int_or(j, "pose_count", 0).max(0) as usize,
            pool_frame_count: int_or(j, "pool_frame_count", 0).max(0) as usize,
            codec: str_or(j, "codec", "jpeg").to_string(),
            transparent: bool_or(j, "transparent", str_or(j, "codec", "") == "webp_alpha"),
            speaking_frames,
            speaking_loop_count: int_or(j, "speaking_loop_count", inferred_spk_loops as i64).max(1) as usize,
            size_bytes: int_or(j, "size_bytes", 0).max(0) as u64,
            bake_ms: int_or(j, "bake_ms", 0).max(0) as u64,
            created_at: int_or(j, "created_at", 0).max(0) as u64,
            used_tts_calibration: j.get("used_tts_calibration").and_then(Json::as_bool),
            frame_matching: j.get("frame_matching").and_then(Json::as_str).map(str::to_owned),
        }
    }
}

/// Fully loaded in-RAM Avatar Pack (0% GPU at runtime; v4 packs also stream directly to browsers!).
#[derive(Clone, Debug)]
pub struct LoadedPack {
    pub meta: PackMeta,
    pub head_jpeg: Vec<u8>,
    pub idle_loops: Vec<Vec<Vec<u8>>>,
    /// Active viseme tracks `(viseme_count - 1) * variants_per_viseme` (for v1/v2/v3), OR empty for v4
    /// (which uses `pose_speaking_indices` + `pool_blobs`).
    pub speaking_visemes: Vec<Vec<Vec<u8>>>,
    /// Variants stored per active viseme (`1` for v1/v2, `3` for v3/v4).
    pub variants_per_viseme: usize,
    /// How many leading idle loops are chained as the speaking upper-face base (`1` for v1, `1..=3` for v2/v3).
    pub speaking_loop_count: usize,
    /// `OAIYAVP4` full-frame pose anchors `(idle_loop_idx, frame_idx)` (empty for v1/v2/v3).
    pub pose_anchors: Vec<(usize, usize)>,
    /// `OAIYAVP4` pose-matched speaking pool indices `[pose][slot]` (empty for v1/v2/v3).
    pub pose_speaking_indices: Vec<Vec<u32>>,
    /// `OAIYAVP4` deduplicated encoded full-frame pool (`WebP` or `JPEG` blobs).
    pub pool_blobs: Vec<Vec<u8>>,
}

impl LoadedPack {
    pub fn is_v4(&self) -> bool {
        !self.pose_anchors.is_empty() && !self.pool_blobs.is_empty()
    }

    /// True if this pack uses the full 12-viseme schema (`OAIYAVP2`, `OAIYAVP3`, or `OAIYAVP4`).
    pub fn is_12_viseme(&self) -> bool {
        if self.is_v4() {
            return self.meta.viseme_count >= VISEME_COUNT_V2;
        }
        let v = self.variants_per_viseme.max(1);
        1 + (self.speaking_visemes.len() / v) >= VISEME_COUNT_V2
    }

    pub fn speaking_cycle_len(&self) -> usize {
        if let Some(first) = self.speaking_visemes.first() {
            if !first.is_empty() {
                return first.len();
            }
        }
        let lp_len = self.idle_loops.first().map_or(1, Vec::len).max(1);
        lp_len * self.speaking_loop_count.clamp(1, self.idle_loops.len().max(1))
    }

    /// Select encoded frame for `(viseme, variant, frame_idx)` (supports v1/v2/v3 AND v4 pose-0 server fallback).
    pub fn frame_for_variant(&self, viseme: usize, variant: usize, frame_idx: usize) -> &[u8] {
        if self.is_v4() {
            let n_poses = self.pose_anchors.len().max(1);
            // Gently cycle sway poses on server fallback every ~3 seconds (72 frames).
            let pose = (frame_idx / 72) % n_poses;
            if viseme == 0 {
                let (lp, fr) = self.pose_anchors[pose];
                if let Some(l) = self.idle_loops.get(lp) {
                    if let Some(b) = l.get(fr) {
                        return b;
                    }
                }
                return &self.pool_blobs[0];
            }
            let n_var = self.variants_per_viseme.max(1);
            let slot = (viseme - 1) * n_var + variant.min(n_var - 1);
            if let Some(slots) = self.pose_speaking_indices.get(pose) {
                if let Some(&pool_idx) = slots.get(slot) {
                    if let Some(b) = self.pool_blobs.get(pool_idx as usize) {
                        return b;
                    }
                }
            }
            return &self.pool_blobs[0];
        }
        let lp_len = self.idle_loops[0].len().max(1);
        let spk_loops = self.speaking_loop_count.clamp(1, self.idle_loops.len());
        let cycle_len = (lp_len * spk_loops).max(1);
        let pos = frame_idx % cycle_len;
        if viseme == 0 || self.speaking_visemes.is_empty() {
            let lp_i = (pos / lp_len).min(spk_loops - 1);
            let in_lp = pos % self.idle_loops[lp_i].len().max(1);
            return &self.idle_loops[lp_i][in_lp];
        }
        let n_var = self.variants_per_viseme.max(1);
        let clamped_var = variant.min(n_var - 1);
        let slot = ((viseme - 1) * n_var + clamped_var).min(self.speaking_visemes.len() - 1);
        let track = &self.speaking_visemes[slot];
        if track.is_empty() {
            let lp_i = (pos / lp_len).min(spk_loops - 1);
            &self.idle_loops[lp_i][pos % self.idle_loops[lp_i].len().max(1)]
        } else {
            &track[frame_idx % track.len()]
        }
    }

    #[allow(dead_code)]
    pub fn frame_for(&self, viseme: usize, frame_idx: usize) -> &[u8] {
        let core_var = if self.variants_per_viseme >= 2 { 1 } else { 0 };
        self.frame_for_variant(viseme, core_var, frame_idx)
    }
}

/// Parsed fields from an `OAIYAVP1`, `OAIYAVP2`, `OAIYAVP3`, or `OAIYAVP4` binary frame bank (`frames.bin`).
pub struct ParsedFramesBin {
    pub width: usize,
    pub height: usize,
    pub fps: usize,
    pub codec: String,
    pub idle_loops: Vec<Vec<Vec<u8>>>,
    pub speaking_visemes: Vec<Vec<Vec<u8>>>,
    pub viseme_count: usize,
    pub variants_per_viseme: usize,
    pub speaking_loop_count: usize,
    pub pose_anchors: Vec<(usize, usize)>,
    pub pose_speaking_indices: Vec<Vec<u32>>,
    pub pool_blobs: Vec<Vec<u8>>,
}

/// Parse an `OAIYAVP1`, `OAIYAVP2`, `OAIYAVP3`, or `OAIYAVP4` (Full-Frame Pose-Graph WebP/JPEG)
/// binary frame bank (`frames.bin`).
pub fn parse_frames_bin(bytes: &[u8]) -> Result<ParsedFramesBin, String> {
    if bytes.len() < 8 + 7 * 4 {
        return Err("truncated avatar pack frames.bin header".into());
    }
    let version: u8 = match &bytes[..8] {
        m if m == PACK_MAGIC_V4 => 4,
        m if m == PACK_MAGIC_V3 => 3,
        m if m == PACK_MAGIC_V2 => 2,
        m if m == PACK_MAGIC_V1 => 1,
        _ => return Err("invalid avatar pack frames.bin header (expected OAIYAVP4, OAIYAVP3, OAIYAVP2, or OAIYAVP1)".into()),
    };
    let mut pos = 8usize;
    let read_u32 = |pos: &mut usize| -> Result<usize, String> {
        if *pos + 4 > bytes.len() {
            return Err("truncated avatar pack frames.bin".into());
        }
        let v = u32::from_le_bytes([bytes[*pos], bytes[*pos + 1], bytes[*pos + 2], bytes[*pos + 3]]) as usize;
        *pos += 4;
        Ok(v)
    };
    let read_frame = |pos: &mut usize| -> Result<Vec<u8>, String> {
        let len = read_u32(pos)?;
        if (version == 4 && len == 0) || len > bytes.len() - *pos {
            return Err("truncated frame entry in avatar pack frames.bin".into());
        }
        let out = bytes[*pos..*pos + len].to_vec();
        *pos += len;
        Ok(out)
    };

    if version == 4 {
        let width = read_u32(&mut pos)?;
        let height = read_u32(&mut pos)?;
        let fps = read_u32(&mut pos)?;
        let codec_id = read_u32(&mut pos)?;
        let codec = match codec_id {
            2 => "webp_alpha".to_string(),
            1 => "webp".to_string(),
            0 => "jpeg".to_string(),
            _ => return Err("avatar pack v4 has invalid frame codec".into()),
        };
        let idle_loop_count = read_u32(&mut pos)?;
        let loop_frames = read_u32(&mut pos)?;
        let pose_count = read_u32(&mut pos)?;
        let viseme_count = read_u32(&mut pos)?;
        let variants_per_viseme = read_u32(&mut pos)?;
        let pool_frame_count = read_u32(&mut pos)?;

        // Keep this in sync with the browser's parseOaiyAvp4. A bad slot must
        // never silently substitute the first frame for a missing phoneme.
        if !(1..=8192).contains(&width) || !(1..=8192).contains(&height)
            || !(1..=120).contains(&fps) || !(1..=32).contains(&idle_loop_count)
            || !(1..=1024).contains(&loop_frames) || !(1..=32).contains(&pose_count)
            || !(2..=32).contains(&viseme_count) || !(1..=8).contains(&variants_per_viseme)
            || !(1..=8192).contains(&pool_frame_count)
        {
            return Err("avatar pack v4 has invalid dimensions".into());
        }
        let read_index = |pos: &mut usize, limit: usize| -> Result<usize, String> {
            let idx = read_u32(pos)?;
            if idx >= limit {
                return Err("avatar pack v4 has an out-of-range frame reference".into());
            }
            Ok(idx)
        };
        let mut pose_anchors = Vec::with_capacity(pose_count);
        for _ in 0..pose_count {
            let lp = read_index(&mut pos, idle_loop_count)?;
            let fr = read_index(&mut pos, loop_frames)?;
            pose_anchors.push((lp, fr));
        }
        let mut idle_idx = Vec::with_capacity(idle_loop_count);
        for _ in 0..idle_loop_count {
            let mut lp = Vec::with_capacity(loop_frames);
            for _ in 0..loop_frames {
                lp.push(read_index(&mut pos, pool_frame_count)?);
            }
            idle_idx.push(lp);
        }
        let slots_per_pose = viseme_count.saturating_sub(1) * variants_per_viseme;
        let mut pose_speaking_indices = Vec::with_capacity(pose_count);
        for _ in 0..pose_count {
            let mut slots = Vec::with_capacity(slots_per_pose);
            for _ in 0..slots_per_pose {
                slots.push(read_index(&mut pos, pool_frame_count)? as u32);
            }
            pose_speaking_indices.push(slots);
        }
        let mut pool_blobs = Vec::with_capacity(pool_frame_count);
        for _ in 0..pool_frame_count {
            pool_blobs.push(read_frame(&mut pos)?);
        }
        let mut idle_loops = Vec::with_capacity(idle_loop_count);
        // Idle loops own their encoded frames. Bound expansion of repeated
        // references before cloning any single user-provided pool blob en masse.
        let mut remaining = 256usize << 20;
        for lp in &idle_idx {
            let mut frames = Vec::with_capacity(loop_frames);
            for &idx in lp {
                let blob = &pool_blobs[idx];
                remaining = remaining.checked_sub(blob.len())
                    .ok_or("avatar pack v4 idle loops exceed 256 MiB")?;
                frames.push(blob.clone());
            }
            idle_loops.push(frames);
        }

        return Ok(ParsedFramesBin {
            width,
            height,
            fps,
            codec,
            idle_loops,
            speaking_visemes: Vec::new(),
            viseme_count,
            variants_per_viseme,
            speaking_loop_count: pose_count,
            pose_anchors,
            pose_speaking_indices,
            pool_blobs,
        });
    }

    let width = read_u32(&mut pos)?;
    let height = read_u32(&mut pos)?;
    let fps = read_u32(&mut pos)?.max(1);
    let idle_loop_count = read_u32(&mut pos)?;
    let loop_frames = read_u32(&mut pos)?;
    let viseme_count = read_u32(&mut pos)?;
    let variants_per_viseme = if version >= 3 {
        read_u32(&mut pos)?.clamp(1, 8)
    } else {
        1
    };
    let speaking_frames = read_u32(&mut pos)?;
    let speaking_loop_count = if version >= 2 {
        read_u32(&mut pos)?.clamp(1, idle_loop_count.max(1))
    } else {
        1
    };

    if idle_loop_count == 0 || loop_frames == 0 || idle_loop_count > 32 || loop_frames > 1024 {
        return Err("avatar pack has invalid idle loop dimensions".into());
    }
    if viseme_count > 32 || speaking_frames > 2048 {
        return Err("avatar pack has invalid viseme dimensions".into());
    }

    let mut idle_loops = Vec::with_capacity(idle_loop_count);
    for _ in 0..idle_loop_count {
        let mut lp = Vec::with_capacity(loop_frames);
        for _ in 0..loop_frames {
            lp.push(read_frame(&mut pos)?);
        }
        idle_loops.push(lp);
    }

    let total_tracks = viseme_count.saturating_sub(1) * variants_per_viseme;
    let mut speaking_visemes = Vec::with_capacity(total_tracks);
    for _ in 0..total_tracks {
        let mut track = Vec::with_capacity(speaking_frames);
        for _ in 0..speaking_frames {
            track.push(read_frame(&mut pos)?);
        }
        speaking_visemes.push(track);
    }

    Ok(ParsedFramesBin {
        width,
        height,
        fps,
        codec: "jpeg".to_string(),
        idle_loops,
        speaking_visemes,
        viseme_count,
        variants_per_viseme,
        speaking_loop_count,
        pose_anchors: Vec::new(),
        pose_speaking_indices: Vec::new(),
        pool_blobs: Vec::new(),
    })
}

pub fn save_pack_meta(pack_dir: &Path, meta: &PackMeta) -> Result<(), String> {
    std::fs::create_dir_all(pack_dir).map_err(|e| format!("create pack folder failed: {e}"))?;
    std::fs::write(pack_dir.join("pack.json"), meta.to_disk_json().to_json())
        .map_err(|e| format!("write pack.json failed: {e}"))
}

pub fn load_pack_meta(root_dir: &Path, id: &str) -> Result<PackMeta, String> {
    if !valid_pack_id(id) {
        return Err(format!("invalid avatar pack id {id:?}"));
    }
    let dir = root_dir.join(id);
    if !dir.is_dir() || !dir.join("frames.bin").is_file() {
        return Err(format!("avatar pack {id:?} not found"));
    }
    let meta = match std::fs::read(dir.join("pack.json"))
        .ok()
        .and_then(|b| Json::parse(&b).ok())
    {
        Some(j) => PackMeta::from_json(&j, id),
        None => {
            let sz = std::fs::metadata(dir.join("frames.bin"))
                .map(|m| m.len())
                .unwrap_or(0);
            let mut m = PackMeta::from_json(&Json::Obj(Vec::new()), id);
            m.size_bytes = sz;
            m
        }
    };
    Ok(meta)
}

/// Validate & save an uploaded `OAIYAVP4` `.avpack` binary directly into `<root_dir>/<pack_id>/`.
pub fn import_avp4_pack(
    root_dir: &Path,
    pack_id: &str,
    name: &str,
    bin_bytes: &[u8],
    thumbnail_bytes: Option<&[u8]>,
    created_at: u64,
) -> Result<PackMeta, String> {
    if !valid_pack_id(pack_id) {
        return Err(format!("invalid avatar pack id {pack_id:?}"));
    }
    let parsed = parse_frames_bin(bin_bytes)?;
    let dir = root_dir.join(pack_id);
    std::fs::create_dir_all(&dir).map_err(|e| format!("create pack folder failed: {e}"))?;
    std::fs::write(dir.join("frames.bin"), bin_bytes)
        .map_err(|e| format!("write frames.bin failed: {e}"))?;
    if let Some(thumb) = thumbnail_bytes.filter(|b| !b.is_empty()) {
        let _ = std::fs::write(dir.join("thumbnail.jpg"), thumb);
    } else if let Some(first_frame) = parsed.idle_loops.first().and_then(|lp| lp.first()) {
        // Fallback: save first frame blob as preview image (browser decodes both JPEG & WebP in <img>).
        let _ = std::fs::write(dir.join("thumbnail.jpg"), first_frame);
    }
    let meta = PackMeta {
        id: pack_id.to_string(),
        name: name.to_string(),
        model: "imported-avpack".to_string(),
        generator: None,
        prompt: String::new(),
        width: parsed.width,
        height: parsed.height,
        fps: parsed.fps,
        idle_loops: parsed.idle_loops.len(),
        loop_frames: parsed.idle_loops.first().map_or(24, Vec::len),
        viseme_count: parsed.viseme_count,
        variants_per_viseme: parsed.variants_per_viseme,
        pose_count: parsed.pose_anchors.len(),
        pool_frame_count: parsed.pool_blobs.len(),
        transparent: parsed.codec == "webp_alpha",
        codec: parsed.codec,
        speaking_frames: parsed.speaking_visemes.first().map_or(24, Vec::len),
        speaking_loop_count: parsed.speaking_loop_count,
        size_bytes: bin_bytes.len() as u64,
        bake_ms: 0,
        created_at,
        used_tts_calibration: None,
        frame_matching: None,
    };
    save_pack_meta(&dir, &meta)?;
    Ok(meta)
}

pub fn load_pack_from_dir(pack_dir: &Path, fallback_id: &str) -> Result<LoadedPack, String> {
    let bin_path = pack_dir.join("frames.bin");
    let bin_bytes = std::fs::read(&bin_path)
        .map_err(|e| format!("could not read avatar pack {}: {e}", bin_path.display()))?;
    let parsed = parse_frames_bin(&bin_bytes)?;

    let mut meta = if let Ok(raw) = std::fs::read(pack_dir.join("pack.json")) {
        if let Ok(j) = Json::parse(&raw) {
            PackMeta::from_json(&j, fallback_id)
        } else {
            PackMeta::from_json(&Json::Obj(Vec::new()), fallback_id)
        }
    } else {
        PackMeta::from_json(&Json::Obj(Vec::new()), fallback_id)
    };
    meta.width = parsed.width;
    meta.height = parsed.height;
    meta.fps = parsed.fps;
    meta.idle_loops = parsed.idle_loops.len();
    meta.loop_frames = parsed.idle_loops[0].len();
    meta.viseme_count = parsed.viseme_count;
    meta.variants_per_viseme = parsed.variants_per_viseme;
    meta.pose_count = parsed.pose_anchors.len();
    meta.pool_frame_count = parsed.pool_blobs.len();
    meta.transparent = parsed.codec == "webp_alpha";
    meta.codec = parsed.codec;
    meta.speaking_frames = parsed.speaking_visemes.first().map_or(meta.loop_frames, Vec::len);
    meta.speaking_loop_count = parsed.speaking_loop_count;
    meta.size_bytes = bin_bytes.len() as u64;

    let head_jpeg = std::fs::read(pack_dir.join("thumbnail.jpg"))
        .ok()
        .filter(|b| !b.is_empty())
        .unwrap_or_else(|| parsed.idle_loops[0][0].clone());

    Ok(LoadedPack {
        meta,
        head_jpeg,
        idle_loops: parsed.idle_loops,
        speaking_visemes: parsed.speaking_visemes,
        variants_per_viseme: parsed.variants_per_viseme,
        speaking_loop_count: parsed.speaking_loop_count,
        pose_anchors: parsed.pose_anchors,
        pose_speaking_indices: parsed.pose_speaking_indices,
        pool_blobs: parsed.pool_blobs,
    })
}

pub fn load_pack(root_dir: &Path, id: &str) -> Result<LoadedPack, String> {
    if !valid_pack_id(id) {
        return Err(format!("invalid avatar pack id {id:?}"));
    }
    let dir = root_dir.join(id);
    if !dir.is_dir() {
        return Err(format!("avatar pack {id:?} not found"));
    }
    load_pack_from_dir(&dir, id)
}

pub fn list_packs(root_dir: &Path, base_url: &str) -> Vec<Json> {
    let Ok(entries) = std::fs::read_dir(root_dir) else {
        return Vec::new();
    };
    let mut metas = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_dir() || !p.join("frames.bin").is_file() {
            continue;
        }
        let Some(id) = entry.file_name().to_str().map(String::from) else {
            continue;
        };
        if !valid_pack_id(&id) {
            continue;
        }
        let meta = match std::fs::read(p.join("pack.json")).ok().and_then(|b| Json::parse(&b).ok()) {
            Some(j) => PackMeta::from_json(&j, &id),
            None => {
                let sz = std::fs::metadata(p.join("frames.bin")).map(|m| m.len()).unwrap_or(0);
                let mut m = PackMeta::from_json(&Json::Obj(Vec::new()), &id);
                m.size_bytes = sz;
                m
            }
        };
        metas.push(meta);
    }
    metas.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| a.name.cmp(&b.name)));
    metas.iter().map(|m| m.to_api_json(base_url)).collect()
}

pub fn delete_pack(root_dir: &Path, id: &str) -> Result<(), String> {
    if !valid_pack_id(id) {
        return Err(format!("invalid avatar pack id {id:?}"));
    }
    let dir = root_dir.join(id);
    if !dir.is_dir() {
        return Err(format!("avatar pack {id:?} not found"));
    }
    std::fs::remove_dir_all(&dir).map_err(|e| format!("failed to delete avatar pack {id}: {e}"))
}

pub fn read_pack_asset(root_dir: &Path, id: &str, filename: &str) -> Option<Vec<u8>> {
    if !valid_pack_id(id) {
        return None;
    }
    let path = root_dir.join(id).join(filename);
    std::fs::read(path).ok().filter(|b| !b.is_empty())
}

// ---------- Organic Non-Repeating Idle Loop Scheduler ----------

/// Organic non-repeating loop schedules across 3, 4, 5, and 6 distinct idle loops (all starting
/// with `[0, 1, 2, ...]` for exact handoff from multi-loop speaking tracks!). With 6 loops of
/// 2 seconds each, `IDLE_CYCLE_6` yields 36 seconds of subtly varied natural motion with zero
/// consecutive repeats and exact return to `head_rgb` at every loop boundary.
const IDLE_CYCLE_6: [usize; 18] = [0, 1, 2, 3, 4, 5, 0, 2, 4, 1, 5, 3, 0, 4, 2, 5, 1, 3];
const IDLE_CYCLE_5: [usize; 15] = [0, 1, 2, 3, 4, 0, 2, 4, 1, 3, 0, 3, 1, 4, 2];
const IDLE_CYCLE_4: [usize; 12] = [0, 1, 2, 3, 0, 2, 1, 3, 0, 3, 2, 1];
const IDLE_CYCLE_3: [usize; 6] = [0, 1, 2, 0, 2, 1];

#[derive(Clone, Debug, Default)]
pub struct CachedIdlePlayer {
    seq_idx: usize,
    frame_pos: usize,
}

impl CachedIdlePlayer {
    pub fn reset(&mut self) {
        self.seq_idx = 0;
        self.frame_pos = 0;
    }

    /// Hand off smoothly from a multi-loop speaking position (`0..speaking_loop_count * loop_frames`)
    /// directly onto the exact matching idle loop and frame index (zero jump!).
    pub fn sync_to_speaking_pos(&mut self, speaking_pos: usize, loop_frames: usize, speaking_loop_count: usize) {
        let lf = loop_frames.max(1);
        let lp_idx = (speaking_pos / lf).min(speaking_loop_count.saturating_sub(1));
        self.seq_idx = lp_idx; // Both IDLE_CYCLE_4 and IDLE_CYCLE_3 start with [0, 1, ...]
        self.frame_pos = speaking_pos % lf;
    }

    fn cycle_loop_idx(seq_idx: usize, loop_count: usize) -> usize {
        if loop_count <= 1 {
            0
        } else if loop_count == 2 {
            seq_idx % 2
        } else if loop_count == 3 {
            IDLE_CYCLE_3[seq_idx % IDLE_CYCLE_3.len()]
        } else if loop_count == 4 {
            IDLE_CYCLE_4[seq_idx % IDLE_CYCLE_4.len()]
        } else if loop_count == 5 {
            IDLE_CYCLE_5[seq_idx % IDLE_CYCLE_5.len()]
        } else {
            IDLE_CYCLE_6[seq_idx % IDLE_CYCLE_6.len()] % loop_count
        }
    }

    fn cycle_len(loop_count: usize) -> usize {
        if loop_count <= 2 {
            loop_count.max(1)
        } else if loop_count == 3 {
            IDLE_CYCLE_3.len()
        } else if loop_count == 4 {
            IDLE_CYCLE_4.len()
        } else if loop_count == 5 {
            IDLE_CYCLE_5.len()
        } else {
            IDLE_CYCLE_6.len()
        }
    }

    /// Emit the next `12`-frame (`0.5 s`) idle chunk from `loops`, seamlessly advancing across
    /// distinct choreographed idle loops at loop wrap boundaries.
    pub fn next_chunk(&mut self, loops: &[Vec<Vec<u8>>]) -> Vec<Vec<u8>> {
        if loops.is_empty() {
            return Vec::new();
        }
        let clen = Self::cycle_len(loops.len());
        let mut out = Vec::with_capacity(CHUNK_VIDEO_FRAMES);
        for _ in 0..CHUNK_VIDEO_FRAMES {
            let loop_idx = Self::cycle_loop_idx(self.seq_idx, loops.len());
            let cur = &loops[loop_idx];
            if cur.is_empty() {
                break;
            }
            let pos = self.frame_pos % cur.len();
            out.push(cur[pos].clone());
            self.frame_pos = pos + 1;
            if self.frame_pos >= cur.len() {
                self.frame_pos = 0;
                self.seq_idx = (self.seq_idx + 1) % clen;
            }
        }
        out
    }

    pub fn current_loop_and_pos(&self, loop_count: usize) -> (usize, usize) {
        (Self::cycle_loop_idx(self.seq_idx, loop_count), self.frame_pos)
    }
}

// ---------- Pure-Rust English Grapheme-to-Viseme (G2P) Hint Queue ----------

/// Phoneme class of a G2P viseme hint, used to lock text hints onto live acoustic events.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhonemeKind {
    Pause,
    Bilabial,  // PP (lips close right before/at plosive or nasal)
    Fricative, // FF, TH, SS, CH (high-frequency friction)
    Stop,      // DD (crisp alveolar/velar consonant)
    Vowel,     // IY, EH, AA, OH, OO (syllable nucleus)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisemeHint {
    pub viseme: u8,
    pub kind: PhonemeKind,
    /// Relative duration weight in 24 fps frames (`1` for brief stops, `2..4` for vowels).
    pub frames: u8,
}

/// High-frequency irregular English pronunciation dictionary (`sil=0, PP=1, FF=2, TH=3, DD=4,
/// SS=5, CH=6, IY=7, EH=8, AA=9, OH=10, OO=11`). Falls back to context-aware English G2P rules
/// for all other words so common conversational words never suffer from naive spelling-to-lip errors.
fn lookup_english_word_visemes(word: &str) -> Option<&'static [(u8, PhonemeKind, u8)]> {
    use PhonemeKind::{Bilabial as B, Fricative as F, Stop as S, Vowel as V};
    match word {
        "a" => Some(&[(8, V, 2)]),
        "about" => Some(&[(8, V, 1), (1, B, 1), (9, V, 2), (11, V, 1), (4, S, 1)]),
        "above" => Some(&[(8, V, 1), (1, B, 1), (8, V, 2), (2, F, 2)]),
        "again" => Some(&[(8, V, 1), (4, S, 1), (8, V, 2), (4, S, 1)]),
        "all" => Some(&[(10, V, 3), (3, S, 1)]),
        "also" => Some(&[(10, V, 2), (3, S, 1), (5, F, 2), (10, V, 3)]),
        "always" => Some(&[(10, V, 2), (3, S, 1), (11, V, 1), (8, V, 2), (7, V, 1), (5, F, 2)]),
        "am" => Some(&[(9, V, 2), (1, B, 1)]),
        "an" => Some(&[(8, V, 2), (4, S, 1)]),
        "and" => Some(&[(9, V, 2), (4, S, 1)]),
        "any" => Some(&[(8, V, 2), (4, S, 1), (7, V, 2)]),
        "are" => Some(&[(9, V, 3), (11, V, 1)]),
        "around" => Some(&[(8, V, 1), (11, V, 1), (9, V, 2), (11, V, 1), (4, S, 1)]),
        "as" => Some(&[(9, V, 2), (5, F, 2)]),
        "at" => Some(&[(9, V, 2), (4, S, 1)]),
        "audio" => Some(&[(10, V, 2), (4, S, 1), (7, V, 2), (10, V, 2)]),
        "avatar" => Some(&[(9, V, 2), (2, F, 1), (8, V, 1), (4, S, 1), (9, V, 3), (11, V, 1)]),
        "avatars" => Some(&[(9, V, 2), (2, F, 1), (8, V, 1), (4, S, 1), (9, V, 2), (5, F, 2)]),
        "background" => Some(&[(1, B, 1), (9, V, 2), (4, S, 1), (11, V, 1), (9, V, 2), (11, V, 1), (4, S, 1)]),
        "backgrounds" => Some(&[(1, B, 1), (9, V, 2), (4, S, 1), (11, V, 1), (9, V, 2), (11, V, 1), (5, F, 2)]),
        "be" => Some(&[(1, B, 1), (7, V, 3)]),
        "beautiful" => Some(&[(1, B, 1), (7, V, 1), (11, V, 2), (4, S, 1), (7, V, 1), (2, F, 2), (8, V, 1), (3, S, 1)]),
        "because" => Some(&[(1, B, 1), (7, V, 1), (4, S, 1), (10, V, 2), (5, F, 2)]),
        "been" => Some(&[(1, B, 1), (7, V, 2), (4, S, 1)]),
        "blue" => Some(&[(1, B, 1), (3, S, 1), (11, V, 3)]),
        "both" => Some(&[(1, B, 1), (10, V, 3), (3, F, 2)]),
        "but" => Some(&[(1, B, 1), (8, V, 2), (4, S, 1)]),
        "by" => Some(&[(1, B, 1), (9, V, 2), (7, V, 1)]),
        "call" => Some(&[(4, S, 1), (10, V, 3), (3, S, 1)]),
        "can" => Some(&[(4, S, 1), (9, V, 2), (4, S, 1)]),
        "change" => Some(&[(6, F, 2), (8, V, 2), (7, V, 1), (4, S, 1), (6, F, 2)]),
        "choose" => Some(&[(6, F, 2), (11, V, 3), (5, F, 2)]),
        "clear" => Some(&[(4, S, 1), (3, S, 1), (7, V, 2), (11, V, 1)]),
        "come" => Some(&[(4, S, 1), (8, V, 2), (1, B, 1)]),
        "could" => Some(&[(4, S, 1), (11, V, 2), (4, S, 1)]),
        "day" => Some(&[(4, S, 1), (8, V, 2), (7, V, 2)]),
        "different" => Some(&[(4, S, 1), (7, V, 2), (2, F, 2), (11, V, 1), (8, V, 1), (4, S, 1)]),
        "do" => Some(&[(4, S, 1), (11, V, 3)]),
        "does" => Some(&[(4, S, 1), (8, V, 2), (5, F, 2)]),
        "done" => Some(&[(4, S, 1), (8, V, 2), (4, S, 1)]),
        "down" => Some(&[(4, S, 1), (9, V, 2), (11, V, 1), (4, S, 1)]),
        "each" => Some(&[(7, V, 3), (6, F, 2)]),
        "even" => Some(&[(7, V, 2), (2, F, 2), (8, V, 1), (4, S, 1)]),
        "every" => Some(&[(8, V, 2), (2, F, 2), (11, V, 1), (7, V, 2)]),
        "eye" => Some(&[(9, V, 2), (7, V, 2)]),
        "eyes" => Some(&[(9, V, 2), (7, V, 2), (5, F, 2)]),
        "face" => Some(&[(2, F, 2), (8, V, 2), (7, V, 1), (5, F, 2)]),
        "fast" => Some(&[(2, F, 2), (9, V, 2), (5, F, 2), (4, S, 1)]),
        "father" => Some(&[(2, F, 2), (9, V, 3), (3, F, 2), (8, V, 2)]),
        "few" => Some(&[(2, F, 2), (7, V, 1), (11, V, 3)]),
        "find" => Some(&[(2, F, 2), (9, V, 2), (7, V, 1), (4, S, 1)]),
        "first" => Some(&[(2, F, 2), (8, V, 2), (5, F, 2), (4, S, 1)]),
        "for" => Some(&[(2, F, 2), (10, V, 2), (11, V, 1)]),
        "from" => Some(&[(2, F, 2), (11, V, 1), (8, V, 2), (1, B, 1)]),
        "get" => Some(&[(4, S, 1), (8, V, 2), (4, S, 1)]),
        "give" => Some(&[(4, S, 1), (7, V, 2), (2, F, 2)]),
        "go" => Some(&[(4, S, 1), (10, V, 3), (11, V, 1)]),
        "going" => Some(&[(4, S, 1), (10, V, 2), (11, V, 1), (7, V, 2), (4, S, 1)]),
        "gone" => Some(&[(4, S, 1), (10, V, 3), (4, S, 1)]),
        "good" => Some(&[(4, S, 1), (11, V, 2), (4, S, 1)]),
        "great" => Some(&[(4, S, 1), (11, V, 1), (8, V, 2), (7, V, 1), (4, S, 1)]),
        "have" => Some(&[(8, S, 1), (9, V, 2), (2, F, 2)]),
        "he" => Some(&[(8, S, 1), (7, V, 3)]),
        "hello" => Some(&[(8, V, 2), (3, S, 1), (10, V, 3), (11, V, 1)]),
        "here" => Some(&[(8, S, 1), (7, V, 2), (11, V, 1)]),
        "hey" => Some(&[(8, V, 2), (7, V, 2)]),
        "hi" => Some(&[(9, V, 2), (7, V, 2)]),
        "how" => Some(&[(9, V, 2), (11, V, 2)]),
        "i" => Some(&[(9, V, 2), (7, V, 2)]),
        "if" => Some(&[(7, V, 2), (2, F, 2)]),
        "in" => Some(&[(7, V, 2), (4, S, 1)]),
        "into" => Some(&[(7, V, 2), (4, S, 1), (11, V, 2)]),
        "is" => Some(&[(7, V, 2), (5, F, 2)]),
        "it" => Some(&[(7, V, 2), (4, S, 1)]),
        "just" => Some(&[(6, F, 2), (8, V, 2), (5, F, 2), (4, S, 1)]),
        "know" => Some(&[(4, S, 1), (10, V, 3), (11, V, 1)]),
        "light" => Some(&[(3, S, 1), (9, V, 2), (7, V, 1), (4, S, 1)]),
        "like" => Some(&[(3, S, 1), (9, V, 2), (7, V, 1), (4, S, 1)]),
        "lip" => Some(&[(3, S, 1), (7, V, 2), (1, B, 1)]),
        "lips" => Some(&[(3, S, 1), (7, V, 2), (1, B, 1), (5, F, 2)]),
        "live" => Some(&[(3, S, 1), (9, V, 2), (7, V, 1), (2, F, 2)]),
        "look" => Some(&[(3, S, 1), (11, V, 2), (4, S, 1)]),
        "love" => Some(&[(3, S, 1), (8, V, 2), (2, F, 2)]),
        "make" => Some(&[(1, B, 1), (8, V, 2), (7, V, 1), (4, S, 1)]),
        "many" => Some(&[(1, B, 1), (8, V, 2), (4, S, 1), (7, V, 2)]),
        "me" => Some(&[(1, B, 1), (7, V, 3)]),
        "more" => Some(&[(1, B, 1), (10, V, 3), (11, V, 1)]),
        "most" => Some(&[(1, B, 1), (10, V, 2), (5, F, 2), (4, S, 1)]),
        "mouth" => Some(&[(1, B, 1), (9, V, 2), (11, V, 1), (3, F, 2)]),
        "move" => Some(&[(1, B, 1), (11, V, 3), (2, F, 2)]),
        "moves" => Some(&[(1, B, 1), (11, V, 3), (2, F, 1), (5, F, 2)]),
        "moving" => Some(&[(1, B, 1), (11, V, 2), (2, F, 1), (7, V, 2), (4, S, 1)]),
        "much" => Some(&[(1, B, 1), (8, V, 2), (6, F, 2)]),
        "my" => Some(&[(1, B, 1), (9, V, 2), (7, V, 1)]),
        "natural" => Some(&[(4, S, 1), (9, V, 2), (6, F, 2), (11, V, 1), (8, V, 1), (3, S, 1)]),
        "new" => Some(&[(4, S, 1), (11, V, 3)]),
        "nice" => Some(&[(4, S, 1), (9, V, 2), (7, V, 1), (5, F, 2)]),
        "night" => Some(&[(4, S, 1), (9, V, 2), (7, V, 1), (4, S, 1)]),
        "no" => Some(&[(4, S, 1), (10, V, 3), (11, V, 1)]),
        "not" => Some(&[(4, S, 1), (9, V, 2), (4, S, 1)]),
        "now" => Some(&[(4, S, 1), (9, V, 2), (11, V, 2)]),
        "of" => Some(&[(8, V, 2), (2, F, 2)]),
        "oh" => Some(&[(10, V, 3), (11, V, 1)]),
        "ok" | "okay" => Some(&[(10, V, 2), (4, S, 1), (8, V, 2), (7, V, 1)]),
        "on" => Some(&[(9, V, 2), (4, S, 1)]),
        "one" => Some(&[(11, V, 1), (8, V, 2), (4, S, 1)]),
        "only" => Some(&[(10, V, 2), (4, S, 1), (3, S, 1), (7, V, 2)]),
        "open" => Some(&[(10, V, 3), (1, B, 1), (8, V, 1), (4, S, 1)]),
        "opens" => Some(&[(10, V, 3), (1, B, 1), (8, V, 1), (4, S, 1), (5, F, 2)]),
        "or" => Some(&[(10, V, 2), (11, V, 1)]),
        "other" => Some(&[(8, V, 2), (3, F, 2), (8, V, 2)]),
        "our" => Some(&[(9, V, 2), (11, V, 2)]),
        "out" => Some(&[(9, V, 2), (11, V, 1), (4, S, 1)]),
        "over" => Some(&[(10, V, 2), (2, F, 2), (8, V, 2)]),
        "people" => Some(&[(1, B, 1), (7, V, 2), (1, B, 1), (8, V, 1), (3, S, 1)]),
        "please" => Some(&[(1, B, 1), (3, S, 1), (7, V, 3), (5, F, 2)]),
        "ready" => Some(&[(11, V, 1), (8, V, 2), (4, S, 1), (7, V, 2)]),
        "real" => Some(&[(11, V, 1), (7, V, 2), (3, S, 1)]),
        "really" => Some(&[(11, V, 1), (7, V, 2), (3, S, 1), (7, V, 2)]),
        "realtime" => Some(&[(11, V, 1), (7, V, 2), (3, S, 1), (4, S, 1), (9, V, 2), (7, V, 1), (1, B, 1)]),
        "right" => Some(&[(11, V, 1), (9, V, 2), (7, V, 1), (4, S, 1)]),
        "said" => Some(&[(5, F, 2), (8, V, 2), (4, S, 1)]),
        "say" => Some(&[(5, F, 2), (8, V, 2), (7, V, 2)]),
        "says" => Some(&[(5, F, 2), (8, V, 2), (5, F, 2)]),
        "see" => Some(&[(5, F, 2), (7, V, 3)]),
        "she" => Some(&[(6, F, 2), (7, V, 3)]),
        "should" => Some(&[(6, F, 2), (11, V, 2), (4, S, 1)]),
        "show" => Some(&[(6, F, 2), (10, V, 3), (11, V, 1)]),
        "single" => Some(&[(5, F, 2), (7, V, 2), (4, S, 1), (3, S, 1)]),
        "slow" => Some(&[(5, F, 2), (3, S, 1), (10, V, 3), (11, V, 1)]),
        "smoothly" => Some(&[(5, F, 2), (1, B, 1), (11, V, 3), (3, F, 2), (3, S, 1), (7, V, 2)]),
        "so" => Some(&[(5, F, 2), (10, V, 3), (11, V, 1)]),
        "some" => Some(&[(5, F, 2), (8, V, 2), (1, B, 1)]),
        "sorry" => Some(&[(5, F, 2), (9, V, 2), (11, V, 1), (7, V, 2)]),
        "sound" => Some(&[(5, F, 2), (9, V, 2), (11, V, 1), (4, S, 1)]),
        "speak" => Some(&[(5, F, 2), (1, B, 1), (7, V, 3), (4, S, 1)]),
        "speaking" => Some(&[(5, F, 2), (1, B, 1), (7, V, 2), (4, S, 1), (7, V, 2), (4, S, 1)]),
        "speech" => Some(&[(5, F, 2), (1, B, 1), (7, V, 2), (6, F, 2)]),
        "stay" => Some(&[(5, F, 2), (4, S, 1), (8, V, 2), (7, V, 2)]),
        "studio" => Some(&[(5, F, 2), (4, S, 1), (11, V, 2), (4, S, 1), (7, V, 1), (10, V, 2)]),
        "sure" => Some(&[(6, F, 2), (11, V, 2), (11, V, 1)]),
        "switch" => Some(&[(5, F, 2), (11, V, 1), (7, V, 2), (6, F, 2)]),
        "sync" => Some(&[(5, F, 2), (7, V, 2), (4, S, 1)]),
        "synced" => Some(&[(5, F, 2), (7, V, 2), (4, S, 1)]),
        "take" => Some(&[(4, S, 1), (8, V, 2), (7, V, 1), (4, S, 1)]),
        "talk" => Some(&[(4, S, 1), (10, V, 3), (4, S, 1)]),
        "talking" => Some(&[(4, S, 1), (10, V, 3), (4, S, 1), (7, V, 2), (4, S, 1)]),
        "thank" => Some(&[(3, F, 2), (9, V, 2), (4, S, 1)]),
        "thanks" => Some(&[(3, F, 2), (9, V, 2), (4, S, 1), (5, F, 2)]),
        "that" => Some(&[(3, F, 2), (9, V, 2), (4, S, 1)]),
        "the" => Some(&[(3, F, 2), (8, V, 2)]),
        "their" | "there" => Some(&[(3, F, 2), (8, V, 3), (11, V, 1)]),
        "they" => Some(&[(3, F, 2), (8, V, 2), (7, V, 2)]),
        "this" => Some(&[(3, F, 2), (7, V, 2), (5, F, 2)]),
        "though" => Some(&[(3, F, 2), (10, V, 3), (11, V, 1)]),
        "thought" => Some(&[(3, F, 2), (10, V, 3), (4, S, 1)]),
        "through" => Some(&[(3, F, 2), (11, V, 3)]),
        "time" => Some(&[(4, S, 1), (9, V, 2), (7, V, 1), (1, B, 1)]),
        "to" => Some(&[(4, S, 1), (11, V, 2)]),
        "today" => Some(&[(4, S, 1), (11, V, 1), (4, S, 1), (8, V, 2), (7, V, 2)]),
        "true" => Some(&[(4, S, 1), (11, V, 3)]),
        "try" => Some(&[(4, S, 1), (11, V, 1), (9, V, 2), (7, V, 1)]),
        "two" => Some(&[(4, S, 1), (11, V, 3)]),
        "use" => Some(&[(7, V, 1), (11, V, 3), (5, F, 2)]),
        "using" => Some(&[(7, V, 1), (11, V, 2), (5, F, 2), (7, V, 2), (4, S, 1)]),
        "very" => Some(&[(2, F, 2), (8, V, 2), (11, V, 1), (7, V, 2)]),
        "video" => Some(&[(2, F, 2), (7, V, 2), (4, S, 1), (7, V, 1), (10, V, 2)]),
        "voice" => Some(&[(2, F, 2), (10, V, 2), (7, V, 1), (5, F, 2)]),
        "walk" => Some(&[(11, V, 1), (10, V, 3), (4, S, 1)]),
        "want" => Some(&[(11, V, 1), (9, V, 2), (4, S, 1)]),
        "was" => Some(&[(11, V, 1), (8, V, 2), (5, F, 2)]),
        "watch" => Some(&[(11, V, 1), (9, V, 3), (6, F, 2)]),
        "water" => Some(&[(11, V, 1), (10, V, 2), (4, S, 1), (8, V, 2)]),
        "we" => Some(&[(11, V, 1), (7, V, 3)]),
        "welcome" => Some(&[(11, V, 1), (8, V, 2), (3, S, 1), (4, S, 1), (8, V, 2), (1, B, 1)]),
        "were" => Some(&[(11, V, 1), (8, V, 2), (11, V, 1)]),
        "what" => Some(&[(11, V, 1), (8, V, 2), (4, S, 1)]),
        "where" => Some(&[(11, V, 1), (8, V, 3), (11, V, 1)]),
        "while" => Some(&[(11, V, 1), (9, V, 2), (7, V, 1), (3, S, 1)]),
        "who" => Some(&[(11, V, 3)]),
        "why" => Some(&[(11, V, 1), (9, V, 2), (7, V, 1)]),
        "with" => Some(&[(11, V, 1), (7, V, 2), (3, F, 2)]),
        "word" => Some(&[(11, V, 1), (8, V, 3), (4, S, 1)]),
        "words" => Some(&[(11, V, 1), (8, V, 2), (4, S, 1), (5, F, 2)]),
        "work" => Some(&[(11, V, 1), (8, V, 2), (4, S, 1)]),
        "world" => Some(&[(11, V, 1), (8, V, 2), (3, S, 1), (4, S, 1)]),
        "would" => Some(&[(11, V, 3), (4, S, 1)]),
        "wow" => Some(&[(11, V, 1), (9, V, 3), (11, V, 2)]),
        "yes" => Some(&[(7, V, 1), (8, V, 2), (5, F, 2)]),
        "you" => Some(&[(7, V, 1), (11, V, 3)]),
        "your" => Some(&[(7, V, 1), (10, V, 2), (11, V, 1)]),
        _ => None,
    }
}

/// Convert spoken English text into an ordered sequence of 12-viseme articulatory hints
/// (`sil=0, PP=1, FF=2, TH=3, DD=4, SS=5, CH=6, IY=7, EH=8, AA=9, OH=10, OO=11`), combining
/// an English pronunciation dictionary with context-aware grapheme-to-phoneme fallback rules
/// and optional inter-word `Pause` anchors for monotonic Viterbi forced alignment.
pub fn text_to_visemes(text: &str) -> Vec<VisemeHint> {
    let bytes: Vec<u8> = text.bytes().map(|b| b.to_ascii_lowercase()).collect();
    let n = bytes.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;

    let push_h = |out: &mut Vec<VisemeHint>, v: u8, kind: PhonemeKind, frames: u8| {
        if let Some(last) = out.last_mut() {
            if last.viseme == v && kind != PhonemeKind::Bilabial {
                last.frames = last.frames.saturating_add(1).min(5);
                return;
            }
        }
        out.push(VisemeHint { viseme: v, kind, frames });
    };

    while i < n {
        let c = bytes[i];
        if c.is_ascii_alphabetic() {
            let w_start = i;
            let mut w_end = i;
            while w_end < n && bytes[w_end].is_ascii_alphabetic() {
                w_end += 1;
            }
            if let Ok(word) = std::str::from_utf8(&bytes[w_start..w_end]) {
                if let Some(entries) = lookup_english_word_visemes(word) {
                    for &(v, kind, frames) in entries {
                        push_h(&mut out, v, kind, frames);
                    }
                    i = w_end;
                    continue;
                }
            }
        }
        let next = bytes.get(i + 1).copied().unwrap_or(0);
        let next2 = bytes.get(i + 2).copied().unwrap_or(0);

        match c {
            b',' | b';' | b':' => {
                push_h(&mut out, 0, PhonemeKind::Pause, 2);
                i += 1;
            }
            b'.' | b'!' | b'?' | b'\n' => {
                push_h(&mut out, 0, PhonemeKind::Pause, 4);
                i += 1;
            }
            b' ' | b'\t' | b'\r' | b'-' => {
                // Optional 1-frame inter-word pause state (freely skipped by Viterbi during
                // fluent connected speech, or occupied during real breath/word gaps!).
                if !out.is_empty() && out.last().is_some_and(|h| h.kind != PhonemeKind::Pause) {
                    out.push(VisemeHint {
                        viseme: 0,
                        kind: PhonemeKind::Pause,
                        frames: 1,
                    });
                }
                i += 1;
            }
            // Trigraphs
            b't' if next == b'c' && next2 == b'h' => {
                push_h(&mut out, 6, PhonemeKind::Fricative, 2);
                i += 3;
            }
            b'i' if next == b'g' && next2 == b'h' => {
                push_h(&mut out, 9, PhonemeKind::Vowel, 2);
                push_h(&mut out, 7, PhonemeKind::Vowel, 2);
                i += 3;
            }
            b'o' if next == b'u' && next2 == b'g' => {
                push_h(&mut out, 10, PhonemeKind::Vowel, 3);
                i += 3;
            }
            // Consonant digraphs
            b't' if next == b'h' => {
                push_h(&mut out, 3, PhonemeKind::Fricative, 2);
                i += 2;
            }
            b's' if next == b'h' => {
                push_h(&mut out, 6, PhonemeKind::Fricative, 2);
                i += 2;
            }
            b'c' if next == b'h' => {
                push_h(&mut out, 6, PhonemeKind::Fricative, 2);
                i += 2;
            }
            b'p' if next == b'h' => {
                push_h(&mut out, 2, PhonemeKind::Fricative, 2);
                i += 2;
            }
            b'w' if next == b'h' => {
                push_h(&mut out, 11, PhonemeKind::Vowel, 2);
                i += 2;
            }
            b'w' if next == b'r' => {
                push_h(&mut out, 11, PhonemeKind::Vowel, 1);
                i += 2;
            }
            b'k' if next == b'n' => {
                push_h(&mut out, 4, PhonemeKind::Stop, 1);
                i += 2;
            }
            b'n' if next == b'g' => {
                push_h(&mut out, 4, PhonemeKind::Stop, 2);
                i += 2;
            }
            b'c' if next == b'k' => {
                push_h(&mut out, 4, PhonemeKind::Stop, 1);
                i += 2;
            }
            b'q' if next == b'u' => {
                push_h(&mut out, 4, PhonemeKind::Stop, 1);
                push_h(&mut out, 11, PhonemeKind::Vowel, 1);
                i += 2;
            }
            // Vowel digraphs
            b'e' if next == b'e' || next == b'a' => {
                push_h(&mut out, 7, PhonemeKind::Vowel, 3);
                i += 2;
            }
            b'o' if next == b'o' => {
                push_h(&mut out, 11, PhonemeKind::Vowel, 3);
                i += 2;
            }
            b'o' if next == b'a' || next == b'w' || next == b'u' => {
                push_h(&mut out, 10, PhonemeKind::Vowel, 2);
                push_h(&mut out, 11, PhonemeKind::Vowel, 1);
                i += 2;
            }
            b'o' if next == b'i' || next == b'y' => {
                push_h(&mut out, 10, PhonemeKind::Vowel, 2);
                push_h(&mut out, 7, PhonemeKind::Vowel, 1);
                i += 2;
            }
            b'a' if next == b'w' || next == b'u' => {
                push_h(&mut out, 10, PhonemeKind::Vowel, 3);
                i += 2;
            }
            b'a' if next == b'i' || next == b'y' => {
                push_h(&mut out, 8, PhonemeKind::Vowel, 2);
                push_h(&mut out, 7, PhonemeKind::Vowel, 1);
                i += 2;
            }
            b'a' if next == b'h' || next == b'a' => {
                push_h(&mut out, 9, PhonemeKind::Vowel, 3);
                i += 2;
            }
            b'e' if next == b'w' => {
                push_h(&mut out, 11, PhonemeKind::Vowel, 3);
                i += 2;
            }
            b'i' if next == b'e' => {
                push_h(&mut out, 7, PhonemeKind::Vowel, 2);
                i += 2;
            }
            b'u' if next == b'e' => {
                push_h(&mut out, 11, PhonemeKind::Vowel, 2);
                i += 2;
            }
            // Single letters
            b'p' | b'b' | b'm' => {
                push_h(&mut out, 1, PhonemeKind::Bilabial, 1);
                i += 1;
            }
            b'f' | b'v' => {
                push_h(&mut out, 2, PhonemeKind::Fricative, 2);
                i += 1;
            }
            b'l' => {
                push_h(&mut out, 3, PhonemeKind::Stop, 1);
                i += 1;
            }
            b't' | b'd' | b'n' | b'k' | b'g' => {
                push_h(&mut out, 4, PhonemeKind::Stop, 1);
                i += 1;
            }
            b'c' => {
                if matches!(next, b'e' | b'i' | b'y') {
                    push_h(&mut out, 5, PhonemeKind::Fricative, 2);
                } else {
                    push_h(&mut out, 4, PhonemeKind::Stop, 1);
                }
                i += 1;
            }
            b's' | b'z' => {
                push_h(&mut out, 5, PhonemeKind::Fricative, 2);
                i += 1;
            }
            b'x' => {
                push_h(&mut out, 4, PhonemeKind::Stop, 1);
                push_h(&mut out, 5, PhonemeKind::Fricative, 1);
                i += 1;
            }
            b'j' => {
                push_h(&mut out, 6, PhonemeKind::Fricative, 2);
                i += 1;
            }
            b'w' | b'r' => {
                push_h(&mut out, 11, PhonemeKind::Vowel, 1);
                i += 1;
            }
            b'i' | b'y' => {
                push_h(&mut out, 7, PhonemeKind::Vowel, 2);
                i += 1;
            }
            b'e' => {
                // Skip silent word-final 'e' after a consonant when the word already had a vowel.
                let at_word_end = i + 1 == n || !bytes[i + 1].is_ascii_alphabetic();
                let prev_cons = i > 0 && bytes[i - 1].is_ascii_alphabetic()
                    && !matches!(bytes[i - 1], b'a' | b'e' | b'i' | b'o' | b'u' | b'y');
                if at_word_end && prev_cons && out.len() >= 2 {
                    i += 1;
                } else {
                    push_h(&mut out, 8, PhonemeKind::Vowel, 2);
                    i += 1;
                }
            }
            b'a' => {
                push_h(&mut out, 9, PhonemeKind::Vowel, 2);
                i += 1;
            }
            b'o' => {
                push_h(&mut out, 10, PhonemeKind::Vowel, 2);
                i += 1;
            }
            b'u' => {
                if matches!(next, b'r' | b'n' | b'p' | b't' | b's' | b'd' | b'g' | b'm') {
                    push_h(&mut out, 8, PhonemeKind::Vowel, 2);
                } else {
                    push_h(&mut out, 11, PhonemeKind::Vowel, 2);
                }
                i += 1;
            }
            b'h' => {
                // Aspirated onset gently parts lips if followed by a vowel.
                if matches!(next, b'a' | b'e' | b'i' | b'o' | b'u') {
                    push_h(&mut out, 8, PhonemeKind::Stop, 1);
                }
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    out
}

// ---------- 512-Point FFT Cepstral F1/F2 Formant + Viterbi Forced-Alignment Lip-Sync ----------

#[derive(Clone, Copy, Debug, Default)]
struct AcousticFrame {
    rms: f32,
    b0_sub: f32,
    b1_f1_lo: f32,
    b2_f1_hi: f32,
    b3_f2_mid: f32,
    b4_f2_hi: f32,
    b5_sibil: f32,
    zcr: f32,
    /// First vocal-tract formant frequency (jaw openness, 240–1050 Hz) via cepstral liftering.
    f1_hz: f32,
    /// Second vocal-tract formant frequency (lip rounding / tongue spread, 700–3000 Hz).
    f2_hz: f32,
    /// Normalized pitch autocorrelation voicing confidence in `[0.0, 1.0]` (separates vowels from fricatives).
    voicing: f32,
    /// Spectral centroid in Hz (`0..8000 Hz`).
    centroid_hz: f32,
}

const FFT_N: usize = 512;
const FFT_SR: f32 = 16_000.0; // 48 kHz cleanly decimated 3x -> 31.25 Hz bin spacing!

/// Pure std-only in-place Radix-2 Cooley-Tukey FFT (`N = 512`).
fn fft_radix2_512(re: &mut [f32; FFT_N], im: &mut [f32; FFT_N], inverse: bool) {
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..FFT_N {
        let mut bit = FFT_N >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut len = 2usize;
    while len <= FFT_N {
        let half = len >> 1;
        let ang = sign * 2.0 * std::f32::consts::PI / (len as f32);
        let w_re = ang.cos();
        let w_im = ang.sin();
        let mut start = 0usize;
        while start < FFT_N {
            let (mut cur_re, mut cur_im) = (1.0f32, 0.0f32);
            for k in 0..half {
                let u = start + k;
                let v = u + half;
                let t_re = cur_re * re[v] - cur_im * im[v];
                let t_im = cur_re * im[v] + cur_im * re[v];
                re[v] = re[u] - t_re;
                im[v] = im[u] - t_im;
                re[u] += t_re;
                im[u] += t_im;
                let next_re = cur_re * w_re - cur_im * w_im;
                let next_im = cur_re * w_im + cur_im * w_re;
                cur_re = next_re;
                cur_im = next_im;
            }
            start += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (FFT_N as f32);
        for k in 0..FFT_N {
            re[k] *= inv_n;
            im[k] *= inv_n;
        }
    }
}

/// Analyze a `48 kHz` stereo i16 LE audio frame (`~41.67 ms`) using a 512-point Hann-windowed FFT,
/// real cepstral liftering (isolating smooth vocal-tract F1/F2 formants independent of speaker pitch),
/// pitch-range autocorrelation voicing, and exact 6-band spectral energy ratios.
fn analyze_pcm_frame_48k_stereo(pcm_stereo_i16: &[u8]) -> AcousticFrame {
    let n_samples = pcm_stereo_i16.len() / 4;
    if n_samples == 0 {
        return AcousticFrame::default();
    }

    // 1) Convert stereo 48 kHz -> mono, measure RMS & ZCR, and decimate 3x with box anti-aliasing to 16 kHz.
    let mut e_tot = 0.0f64;
    let mut zc = 0usize;
    let mut prev_x = 0.0f32;
    let mut mono_16k = Vec::with_capacity(n_samples / 3 + 2);
    let mut acc = 0.0f32;
    let mut acc_n = 0usize;

    for i in 0..n_samples {
        let off = i * 4;
        let l = i16::from_le_bytes([pcm_stereo_i16[off], pcm_stereo_i16[off + 1]]) as f32;
        let r = i16::from_le_bytes([pcm_stereo_i16[off + 2], pcm_stereo_i16[off + 3]]) as f32;
        let x = (l + r) * (0.5 / 32768.0);
        e_tot += (x as f64) * (x as f64);
        if i > 0 && (x >= 0.0) != (prev_x >= 0.0) && (x - prev_x).abs() > 0.002 {
            zc += 1;
        }
        prev_x = x;
        acc += x;
        acc_n += 1;
        if acc_n == 3 {
            mono_16k.push(acc * (1.0 / 3.0));
            acc = 0.0;
            acc_n = 0;
        }
    }
    if acc_n > 0 {
        mono_16k.push(acc / acc_n as f32);
    }

    let rms = (e_tot / n_samples as f64).sqrt() as f32;
    let zcr = zc as f32 / n_samples as f32;
    if rms < 1e-5 || mono_16k.len() < 32 {
        return AcousticFrame {
            rms,
            zcr,
            ..AcousticFrame::default()
        };
    }

    // 2) Center a 512-sample (32 ms) window at 16 kHz, extract voicing via pitch-lag autocorrelation.
    let mlen = mono_16k.len();
    let win_start = mlen.saturating_sub(FFT_N) / 2;
    let win_len = mlen.min(FFT_N);
    let win = &mono_16k[win_start..win_start + win_len];

    let mut raw_energy = 0.0f32;
    for &s in win {
        raw_energy += s * s;
    }
    let mut voicing = 0.0f32;
    if raw_energy > 1e-6 && win_len >= 220 {
        // Human F0 pitch range: 76 Hz (lag 210) .. 420 Hz (lag 38) at 16 kHz (step 2 for speed).
        let max_lag = 210.min(win_len - 32);
        let mut best_r = 0.0f32;
        let mut lag = 38usize;
        while lag <= max_lag {
            let mut dot = 0.0f32;
            let mut e1 = 0.0f32;
            let mut e2 = 0.0f32;
            let lim = win_len - lag;
            let mut k = 0usize;
            while k < lim {
                let a = win[k];
                let b = win[k + lag];
                dot += a * b;
                e1 += a * a;
                e2 += b * b;
                k += 2;
            }
            let denom = (e1 * e2).sqrt();
            if denom > 1e-7 {
                let r = dot / denom;
                if r > best_r {
                    best_r = r;
                }
            }
            lag += 2;
        }
        voicing = best_r.clamp(0.0, 1.0);
    }

    // 3) Hann-windowed + mild pre-emphasized 512-point FFT -> exact 6-band power ratios & centroid.
    let mut re = [0.0f32; FFT_N];
    let mut im = [0.0f32; FFT_N];
    let denom_w = (win_len.saturating_sub(1)).max(1) as f32;
    for k in 0..win_len {
        let pe = if k > 0 { win[k] - 0.65 * win[k - 1] } else { win[k] };
        let hann = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * (k as f32) / denom_w).cos();
        re[k] = pe * hann;
    }
    fft_radix2_512(&mut re, &mut im, false);

    let bin_hz = FFT_SR / (FFT_N as f32); // 31.25 Hz
    let mut e = [0.0f64; 6];
    let mut mag = [0.0f32; FFT_N / 2 + 1];
    let mut cent_num = 0.0f64;
    let mut cent_den = 0.0f64;

    for k in 2..=(FFT_N / 2) {
        let p = (re[k] * re[k] + im[k] * im[k]) as f64;
        let m = (p as f32).sqrt();
        mag[k] = m;
        let hz = (k as f32) * bin_hz;
        cent_num += (hz as f64) * p;
        cent_den += p;
        if hz < 350.0 {
            e[0] += p;
        } else if hz < 680.0 {
            e[1] += p;
        } else if hz < 1180.0 {
            e[2] += p;
        } else if hz < 2150.0 {
            e[3] += p;
        } else if hz < 3900.0 {
            e[4] += p;
        } else {
            e[5] += p;
        }
    }
    let sum = e.iter().sum::<f64>().max(1e-12);
    let centroid_hz = if cent_den > 1e-12 {
        (cent_num / cent_den) as f32
    } else {
        0.0
    };

    // 4) Real Cepstral Liftering (keep quefrencies 0..=15) -> smooth vocal-tract formant envelope
    //    completely stripping pitch harmonics to locate clean F1 (240–1050 Hz) & F2 (700–3000 Hz)!
    let mut cep_re = [0.0f32; FFT_N];
    let mut cep_im = [0.0f32; FFT_N];
    for k in 0..=(FFT_N / 2) {
        let lm = (mag[k] + 1e-5).ln();
        cep_re[k] = lm;
        if k > 0 && k < FFT_N / 2 {
            cep_re[FFT_N - k] = lm;
        }
    }
    fft_radix2_512(&mut cep_re, &mut cep_im, true);
    const LIFTER_Q: usize = 16;
    for q in 1..FFT_N {
        let dist = q.min(FFT_N - q);
        if dist >= LIFTER_Q {
            cep_re[q] = 0.0;
            cep_im[q] = 0.0;
        } else {
            let w = 0.5 * (1.0 + (std::f32::consts::PI * (dist as f32) / (LIFTER_Q as f32)).cos());
            cep_re[q] *= w;
            cep_im[q] *= w;
        }
    }
    fft_radix2_512(&mut cep_re, &mut cep_im, false);

    // Find F1 peak in bins 8..=33 (250..1031 Hz)
    let mut f1_bin = 14usize;
    let mut f1_val = f32::NEG_INFINITY;
    for k in 8..=33 {
        let is_peak = cep_re[k] >= cep_re[k - 1] && cep_re[k] >= cep_re[k + 1];
        let bonus = if is_peak { 0.35 } else { 0.0 };
        let sc = cep_re[k] + bonus;
        if sc > f1_val {
            f1_val = sc;
            f1_bin = k;
        }
    }
    let f1_hz = (f1_bin as f32) * bin_hz;

    // Find F2 peak in bins max(23, f1_bin + 6)..=96 (718..3000 Hz)
    let f2_lo = 23usize.max(f1_bin + 6);
    let mut f2_bin = f2_lo;
    let mut f2_val = f32::NEG_INFINITY;
    for k in f2_lo..=96 {
        let is_peak = cep_re[k] >= cep_re[k - 1] && cep_re[k] >= cep_re[k + 1];
        let bonus = if is_peak { 0.55 } else { 0.0 };
        let sc = cep_re[k] + bonus;
        if sc > f2_val {
            f2_val = sc;
            f2_bin = k;
        }
    }
    let f2_hz = (f2_bin as f32) * bin_hz;

    AcousticFrame {
        rms,
        b0_sub: (e[0] / sum) as f32,
        b1_f1_lo: (e[1] / sum) as f32,
        b2_f1_hi: (e[2] / sum) as f32,
        b3_f2_mid: (e[3] / sum) as f32,
        b4_f2_hi: (e[4] / sum) as f32,
        b5_sibil: (e[5] / sum) as f32,
        zcr,
        f1_hz,
        f2_hz,
        voicing,
        centroid_hz,
    }
}

/// Acoustic log-likelihood of emitting `viseme` (`0..=11`) at frame `f` for monotonic Viterbi
/// forced alignment against Qwen3-TTS audio.
fn viseme_acoustic_score(
    f: &AcousticFrame,
    prev_rms: f32,
    next_rms: f32,
    speech_ref_rms: f32,
    viseme: u8,
) -> f32 {
    let ref_r = speech_ref_rms.max(0.08);
    let rel_rms = f.rms / ref_r;
    let low = f.b0_sub + f.b1_f1_lo;
    let high = f.b4_f2_hi + f.b5_sibil;
    let gauss = |val: f32, center: f32, sigma: f32| -> f32 {
        let d = (val - center) / sigma;
        (-0.5 * d * d).exp()
    };

    match viseme {
        // 0: sil — strongly locks onto real pauses and silence; severely penalized on active voice!
        0 => {
            if f.rms < 0.013 {
                3.4
            } else if f.rms < 0.024 {
                1.2
            } else if rel_rms < 0.25 {
                -0.6
            } else {
                -4.8 * rel_rms.min(1.5)
            }
        }
        // 1: PP (p/b/m) — brief bilabial closure dip or soft low-frequency nasal murmur
        1 => {
            if f.rms < 0.012 {
                return if next_rms > 0.032 || prev_rms > 0.032 { 1.4 } else { -1.2 };
            }
            let local_peak = prev_rms.max(next_rms).max(ref_r * 0.6);
            let is_dip = f.rms < local_peak * 0.62;
            let dip_bonus = if is_dip { 1.8 } else { 0.0 };
            let nasal_bonus = if f.b0_sub > 0.35 && high < 0.16 && rel_rms < 0.72 {
                1.5
            } else {
                0.0
            };
            let sibil_pen = if f.b5_sibil > 0.28 { -2.4 } else { 0.0 };
            let loud_open_pen = if rel_rms > 0.85 && f.f1_hz > 560.0 { -1.8 } else { 0.0 };
            0.2 + dip_bonus + nasal_bonus + sibil_pen + loud_open_pen
        }
        // 2: FF (f/v) — soft labiodental friction (broad high energy, low voicing, moderate RMS)
        2 => {
            if f.rms < 0.010 {
                return -2.2;
            }
            let unvoiced = (1.0 - f.voicing).clamp(0.0, 1.0);
            let fric = (high * 2.2).min(1.6) + unvoiced * 1.1;
            let hiss_pen = if f.b5_sibil > 0.48 && f.centroid_hz > 5000.0 { -0.8 } else { 0.0 };
            let loud_vow_pen = if f.voicing > 0.68 && rel_rms > 0.75 && high < 0.22 { -1.5 } else { 0.0 };
            fric + hiss_pen + loud_vow_pen - 0.3
        }
        // 3: TH (th/l) — dental friction or soft liquid L transition
        3 => {
            if f.rms < 0.011 {
                return -2.2;
            }
            let dental = (f.b3_f2_mid + f.b4_f2_hi) * 1.4 + (1.0 - f.voicing) * 0.7;
            let liquid = if f.voicing > 0.45 && f.f1_hz < 520.0 && rel_rms < 0.85 { 1.0 } else { 0.0 };
            dental.max(liquid) - if f.b5_sibil > 0.45 { 0.9 } else { 0.0 }
        }
        // 4: DD (t/d/n/k/g) — brief alveolar/velar stop or nasal transition
        4 => {
            if f.rms < 0.011 {
                return if next_rms > 0.030 { 0.8 } else { -2.0 };
            }
            let onset_burst = ((f.rms - prev_rms).max(0.0) / ref_r).min(1.0) * 1.3;
            let mid_cons = (f.b3_f2_mid * 1.5 + (1.0 - rel_rms.min(1.0)) * 0.9).min(1.5);
            0.3 + onset_burst + mid_cons - if rel_rms > 0.95 && f.f1_hz > 650.0 { 0.9 } else { 0.0 }
        }
        // 5: SS (s/z) — strong unvoiced high-frequency >4 kHz hiss
        5 => {
            if f.rms < 0.010 {
                return -2.6;
            }
            let unvoiced = (1.0 - f.voicing).clamp(0.0, 1.0);
            let sibil = f.b5_sibil * 3.6 + gauss(f.centroid_hz, 5400.0, 1500.0) * 1.6 + unvoiced * 1.0;
            let vow_pen = if f.voicing > 0.62 && f.b5_sibil < 0.14 { -2.4 } else { 0.0 };
            sibil + vow_pen - 0.6
        }
        // 6: CH (sh/ch/j) — strong 2.2-4.2 kHz palatal friction
        6 => {
            if f.rms < 0.010 {
                return -2.5;
            }
            let unvoiced = (1.0 - f.voicing).clamp(0.0, 1.0);
            let pal = f.b4_f2_hi * 3.2 + gauss(f.centroid_hz, 3200.0, 1100.0) * 1.5 + unvoiced * 0.9;
            let vow_pen = if f.voicing > 0.65 && high < 0.18 { -2.1 } else { 0.0 };
            pal + vow_pen - 0.5
        }
        // 7: IY (ee/ih) — voiced, low F1 (~340 Hz), very high F2 (~2350 Hz)
        7 => {
            if f.rms < 0.015 {
                return -3.2;
            }
            let vow = f.voicing * 1.1 + rel_rms.min(1.0) * 0.9;
            let form = gauss(f.f1_hz, 360.0, 170.0) * 1.4
                + gauss(f.f2_hz, 2350.0, 520.0) * 1.7
                + f.b4_f2_hi * 1.1;
            let round_pen = if f.f2_hz < 1200.0 && low > 0.58 { -1.2 } else { 0.0 };
            let hiss_pen = if f.b5_sibil > 0.36 && f.voicing < 0.35 { -2.4 } else { 0.0 };
            vow + form + round_pen + hiss_pen - 0.5
        }
        // 8: EH (eh/ae/uh) — voiced, mid F1 (~570 Hz), mid F2 (~1680 Hz)
        8 => {
            if f.rms < 0.015 {
                return -3.2;
            }
            let vow = f.voicing * 1.0 + rel_rms.min(1.0) * 1.0;
            let form = gauss(f.f1_hz, 560.0, 180.0) * 1.3
                + gauss(f.f2_hz, 1680.0, 480.0) * 1.2
                + f.b3_f2_mid * 0.9;
            let hiss_pen = if f.b5_sibil > 0.36 && f.voicing < 0.35 { -2.4 } else { 0.0 };
            vow + form + hiss_pen - 0.5
        }
        // 9: AA (ah/aw) — voiced, high F1 (~780 Hz), open jaw + strong energy
        9 => {
            if f.rms < 0.016 {
                return -3.6;
            }
            let vow = f.voicing * 1.0 + rel_rms.min(1.2) * 1.3;
            let form = gauss(f.f1_hz, 780.0, 210.0) * 1.9
                + gauss(f.f2_hz, 1280.0, 460.0) * 0.9
                + f.b2_f1_hi * 1.4;
            let hiss_pen = if f.b5_sibil > 0.34 && f.voicing < 0.35 { -2.6 } else { 0.0 };
            vow + form + hiss_pen - 0.5
        }
        // 10: OH (oh/aw) — voiced, mid F1 (~540 Hz), low F2 (~980 Hz)
        10 => {
            if f.rms < 0.015 {
                return -3.4;
            }
            let vow = f.voicing * 1.1 + rel_rms.min(1.1) * 1.0;
            let form = gauss(f.f1_hz, 540.0, 170.0) * 1.5
                + gauss(f.f2_hz, 980.0, 360.0) * 1.6
                + f.b1_f1_lo * 1.2;
            let spread_pen = if f.f2_hz > 2100.0 && high > 0.35 { -1.2 } else { 0.0 };
            let hiss_pen = if f.b5_sibil > 0.34 && f.voicing < 0.35 { -2.5 } else { 0.0 };
            vow + form + spread_pen + hiss_pen - 0.5
        }
        // 11: OO (oo/w/r) — voiced, low F1 (~330 Hz), very low F2 (~820 Hz)
        11 => {
            if f.rms < 0.014 {
                return -3.2;
            }
            let vow = f.voicing * 1.1 + rel_rms.min(1.0) * 0.9;
            let form = gauss(f.f1_hz, 340.0, 150.0) * 1.6
                + gauss(f.f2_hz, 840.0, 340.0) * 1.7
                + f.b0_sub * 1.4;
            let spread_pen = if f.f2_hz > 1950.0 && high > 0.30 { -1.4 } else { 0.0 };
            let hiss_pen = if f.b5_sibil > 0.34 && f.voicing < 0.35 { -2.5 } else { 0.0 };
            vow + form + spread_pen + hiss_pen - 0.5
        }
        _ => 0.0,
    }
}

/// True monotonic Viterbi forced alignment of a phoneme state sequence (`states[0..S]`) to
/// real audio acoustic frames (`feats[0..T]`).
///
/// - When `force_end == true` (**Global Utterance Alignment**): aligns all remaining audio frames
///   end-to-end against the full remaining phoneme sequence (ZERO drift across long utterances!).
/// - When `force_end == false` (**Streaming Prefix Alignment**): aligns a short live chunk (`12`
///   frames = `0.5 s`) against the reachable phoneme prefix and returns `(visemes, consumed_states)`.
fn align_viterbi_frames(
    feats: &[AcousticFrame],
    states: &[VisemeHint],
    speech_ref_rms: f32,
    force_end: bool,
) -> Option<(Vec<u8>, usize)> {
    let t_len = feats.len();
    let s_len = states.len();
    if t_len == 0 || s_len == 0 {
        return None;
    }

    const NEG_INF: f32 = -1.0e20;
    let mut dp = vec![NEG_INF; t_len * s_len];
    let mut bp = vec![0u16; t_len * s_len];

    // Allow starting at state 0 (or skipping a leading optional pause into state 1).
    let prev0 = 0.0f32;
    let next0 = feats.get(1).map_or(0.0, |f| f.rms);
    dp[0] = viseme_acoustic_score(&feats[0], prev0, next0, speech_ref_rms, states[0].viseme);
    if s_len > 1 && states[0].kind == PhonemeKind::Pause {
        dp[1] = viseme_acoustic_score(&feats[0], prev0, next0, speech_ref_rms, states[1].viseme) - 0.05;
    }

    let allow_compress_skip = force_end && s_len > t_len;
    for t in 1..t_len {
        let prev_rms = feats[t - 1].rms;
        let next_rms = feats.get(t + 1).map_or(0.0, |f| f.rms);
        let row = t * s_len;
        let prev_row = (t - 1) * s_len;
        for s in 0..s_len {
            let st = states[s];
            let emit = viseme_acoustic_score(&feats[t], prev_rms, next_rms, speech_ref_rms, st.viseme);
            let mut best = NEG_INF;
            let mut best_prev = s;

            // 1) Stay in same state `s -> s` (vowels comfortably sustain; stops prefer brief 1-2f duration).
            let stay_sc = dp[prev_row + s];
            if stay_sc > NEG_INF * 0.5 {
                let stay_bias = match st.kind {
                    PhonemeKind::Pause => 0.05,
                    PhonemeKind::Vowel => 0.16,
                    PhonemeKind::Fricative => -0.08,
                    PhonemeKind::Bilabial => -0.55,
                    PhonemeKind::Stop => -0.45,
                };
                let cand = stay_sc + stay_bias;
                if cand > best {
                    best = cand;
                    best_prev = s;
                }
            }

            // 2) Normal advance `s - 1 -> s`
            if s >= 1 {
                let adv_sc = dp[prev_row + s - 1];
                if adv_sc > NEG_INF * 0.5 {
                    let cand = adv_sc;
                    if cand > best {
                        best = cand;
                        best_prev = s - 1;
                    }
                }
            }

            // 3) Skip `s - 1` (`s - 2 -> s`): free over optional Pause, small cost over brief Stop,
            //    or emergency compression skip if utterance had more phonemes than frames.
            if s >= 2 {
                let skip_sc = dp[prev_row + s - 2];
                if skip_sc > NEG_INF * 0.5 {
                    let skipped = states[s - 1].kind;
                    let pen = if skipped == PhonemeKind::Pause {
                        Some(-0.04)
                    } else if skipped == PhonemeKind::Stop {
                        Some(-0.72)
                    } else if allow_compress_skip {
                        Some(-1.45)
                    } else {
                        None
                    };
                    if let Some(p) = pen {
                        let cand = skip_sc + p;
                        if cand > best {
                            best = cand;
                            best_prev = s - 2;
                        }
                    }
                }
            }

            // 4) Skip a Pause + brief Stop (`s - 3 -> s`) during fast fluent connected speech
            if s >= 3 && (states[s - 2].kind == PhonemeKind::Pause && states[s - 1].kind == PhonemeKind::Stop) {
                let skip2 = dp[prev_row + s - 3];
                if skip2 > NEG_INF * 0.5 {
                    let cand = skip2 - 0.85;
                    if cand > best {
                        best = cand;
                        best_prev = s - 3;
                    }
                }
            }

            if best > NEG_INF * 0.5 {
                dp[row + s] = best + emit;
                bp[row + s] = best_prev as u16;
            }
        }
    }

    let last_row = (t_len - 1) * s_len;
    let end_s = if force_end {
        let mut best_s = s_len - 1;
        let mut best_val = dp[last_row + best_s];
        // Allow finishing on final phoneme right before trailing optional pause.
        if s_len >= 2 && states[s_len - 1].kind == PhonemeKind::Pause {
            let alt = dp[last_row + s_len - 2];
            if alt > best_val {
                best_val = alt;
                best_s = s_len - 2;
            }
        }
        if best_val <= NEG_INF * 0.5 {
            // Fallback to highest reachable state if utterance was dramatically truncated.
            let mut fb_s = 0usize;
            let mut fb_v = NEG_INF;
            for s in 0..s_len {
                if dp[last_row + s] > fb_v {
                    fb_v = dp[last_row + s];
                    fb_s = s;
                }
            }
            if fb_v <= NEG_INF * 0.5 {
                return None;
            }
            fb_s
        } else {
            best_s
        }
    } else {
        // Streaming prefix mode: pick best ending state in reachable window with mild speaking-rate prior.
        let active_frames = feats.iter().filter(|f| f.rms >= 0.018).count() as f32;
        let expected_adv = (active_frames * 0.55).clamp(1.0, (s_len - 1) as f32);
        let mut best_s = 0usize;
        let mut best_val = NEG_INF;
        for s in 0..s_len {
            let v = dp[last_row + s];
            if v <= NEG_INF * 0.5 {
                continue;
            }
            let rate_pen = -0.06 * ((s as f32) - expected_adv).abs();
            let sc = v + rate_pen;
            if sc > best_val {
                best_val = sc;
                best_s = s;
            }
        }
        if best_val <= NEG_INF * 0.5 {
            return None;
        }
        best_s
    };

    let mut path_states = vec![0usize; t_len];
    let mut cur = end_s;
    for t in (0..t_len).rev() {
        path_states[t] = cur;
        cur = bp[t * s_len + cur] as usize;
    }

    let mut visemes: Vec<u8> = path_states.iter().map(|&s| states[s].viseme).collect();

    // Anticipatory visual co-articulation lead (1 frame = 41.67 ms): real human lips begin
    // closing for P/B/M or shaping opening vowels/fricatives ~40 ms before acoustic energy peaks!
    for t in 0..t_len.saturating_sub(1) {
        if visemes[t] == 0 && visemes[t + 1] != 0 && feats[t + 1].rms >= 0.025 {
            visemes[t] = visemes[t + 1];
        }
    }

    let consumed = (end_s + 1).min(s_len);
    Some((visemes, consumed))
}

/// Stateful real-time 0%-GPU audio-to-viseme driver for `AvatarPack` sessions.
///
/// Combines:
/// 1. **512-point Hann-Windowed FFT + Cepstral Liftered F1/F2 Formant + Pitch Voicing Engine**
///    (works on any live audio: TTS, uploaded WAV, raw PCM, microphone).
/// 2. **English Pronunciation Dictionary G2P + Real-Time Monotonic Viterbi Forced Aligner**:
///    - Runs fast Streaming Prefix Viterbi on Chunk 0–1 (`< 0.05 ms`, zero extra latency!)
///    - Automatically upgrades to **Exact Global Utterance Viterbi Forced Alignment** across all
///      remaining queued Qwen3-TTS audio chunks as soon as TTS finishes streaming (4× faster than
///      real time!), locking every single word, bilabial `PP`, fricative `SS/CH/FF/TH`, vowel
///      `AA/OH/OO/IY/EH`, and pause to the exact 41.67 ms audio frame with ZERO drift!
#[derive(Clone, Debug, Default)]
pub struct PackPlaybackDriver {
    pub idle: CachedIdlePlayer,
    speak_pos: usize,
    env: f32,
    prev_rms: f32,
    /// Adaptive running speech loudness reference (`[0.06, 0.28]`).
    speech_ref_rms: f32,
    prev_viseme: usize,
    prev_variant: usize,
    viseme_run_frames: u8,
    hold_frames: u8,
    bridge_viseme: usize,
    bridge_rem: u8,
    was_speaking: bool,
    /// Queued G2P viseme hints for active text-driven turns (aligned via Streaming Prefix & Global Viterbi).
    hint_queue: VecDeque<VisemeHint>,
    active_hint: Option<(VisemeHint, u8)>,
    /// Pre-aligned exact frame-by-frame viseme plan produced by Global Utterance Viterbi Forced Alignment.
    planned_visemes: VecDeque<u8>,
    silent_streak: u8,
}

impl PackPlaybackDriver {
    pub fn reset(&mut self) {
        self.idle.reset();
        self.speak_pos = 0;
        self.env = 0.0;
        self.prev_rms = 0.0;
        self.speech_ref_rms = 0.0;
        self.prev_viseme = 0;
        self.prev_variant = 1;
        self.viseme_run_frames = 0;
        self.hold_frames = 0;
        self.bridge_viseme = 0;
        self.bridge_rem = 0;
        self.was_speaking = false;
        self.hint_queue.clear();
        self.active_hint = None;
        self.planned_visemes.clear();
        self.silent_streak = 0;
    }

    pub fn clear_text_hints(&mut self) {
        self.hint_queue.clear();
        self.active_hint = None;
        self.planned_visemes.clear();
    }

    /// Keep TTS.computer's frame boundaries. A single tongue consonant
    /// between identical vowels can be articulated behind the held lips.
    /// Never erase short lip contacts (P/B/M or F/V), vowels or pauses.
    pub fn push_planned_visemes(&mut self, raw: &[u8]) {
        for (i, &vis) in raw.iter().enumerate() {
            let vis = if matches!(vis, 3 | 4) && i > 0 && i + 1 < raw.len()
                && matches!(raw[i - 1], 7..=11) && raw[i - 1] == raw[i + 1]
            {
                raw[i - 1]
            } else {
                vis
            };
            self.planned_visemes.push_back(vis.min((VISEME_COUNT_V2 - 1) as u8));
        }
    }

    /// Run exact Global Utterance Viterbi Forced Alignment across all queued 0.5 s audio chunks
    /// once Qwen3-TTS finishes streaming an utterance (~4× faster than real time!).
    ///
    /// - If `queued_chunks.len() <= utterance_chunks`: aligns all currently queued chunks of the
    ///   active utterance against the remaining `hint_queue` (replacing `planned_visemes`).
    /// - If `queued_chunks.len() > utterance_chunks` (multi-sentence `/chat` pipeline): aligns
    ///   only the trailing `utterance_chunks` against `utterance_text` and appends to `planned_visemes`.
    pub fn align_queued_chunks_globally(
        &mut self,
        queued_chunks: &[&[u8]],
        utterance_text: &str,
        utterance_chunks: usize,
    ) -> bool {
        if queued_chunks.is_empty() || utterance_chunks == 0 {
            return false;
        }
        let is_front_utterance = queued_chunks.len() <= utterance_chunks;
        let slice_start = if is_front_utterance {
            0
        } else {
            queued_chunks.len() - utterance_chunks
        };
        let target_chunks = &queued_chunks[slice_start..];
        let mut feats = Vec::with_capacity(target_chunks.len() * CHUNK_VIDEO_FRAMES);
        for chunk in target_chunks {
            let bpf = (chunk.len() / CHUNK_VIDEO_FRAMES).max(4) & !3;
            for f in 0..CHUNK_VIDEO_FRAMES {
                let s = f * bpf;
                let e = (s + bpf).min(chunk.len());
                feats.push(if s < e {
                    analyze_pcm_frame_48k_stereo(&chunk[s..e])
                } else {
                    AcousticFrame::default()
                });
            }
        }
        if feats.is_empty() {
            return false;
        }

        // Estimate robust 75th-percentile active loudness across the entire utterance so loud/quiet
        // voices calibrate automatically without guessing!
        let mut active_rms: Vec<f32> = feats.iter().map(|f| f.rms).filter(|&r| r > 0.020).collect();
        let ref_rms = if !active_rms.is_empty() {
            active_rms.sort_by(|a, b| a.total_cmp(b));
            active_rms[(active_rms.len() * 3) / 4].clamp(0.08, 0.28)
        } else {
            self.speech_ref_rms.max(0.14)
        };
        self.speech_ref_rms = ref_rms;

        let raw_hints: Vec<VisemeHint> = if is_front_utterance && !self.hint_queue.is_empty() {
            self.hint_queue.iter().copied().collect()
        } else {
            text_to_visemes(utterance_text)
        };
        if raw_hints.is_empty() {
            return false;
        }

        // Wrap with optional leading & trailing silence states so initial/final silence aligns cleanly.
        let mut states = Vec::with_capacity(raw_hints.len() + 2);
        if raw_hints.first().is_none_or(|h| h.kind != PhonemeKind::Pause) {
            states.push(VisemeHint {
                viseme: 0,
                kind: PhonemeKind::Pause,
                frames: 1,
            });
        }
        states.extend_from_slice(&raw_hints);
        if states.last().is_none_or(|h| h.kind != PhonemeKind::Pause) {
            states.push(VisemeHint {
                viseme: 0,
                kind: PhonemeKind::Pause,
                frames: 1,
            });
        }

        let Some((aligned, _)) = align_viterbi_frames(&feats, &states, ref_rms, true) else {
            return false;
        };

        if is_front_utterance {
            self.planned_visemes.clear();
            self.planned_visemes.extend(aligned);
            self.hint_queue.clear();
            self.active_hint = None;
        } else {
            // Trim raw hints appended by `push_text_hints` for this trailing sentence since
            // we now have exact frame-by-frame Viterbi alignment appended in `planned_visemes`.
            self.planned_visemes.extend(aligned);
        }
        true
    }

    /// Queue G2P articulatory phoneme hints for an upcoming spoken utterance so `OAIYAVP2`
    /// packs align exact lip shapes (`PP/FF/TH/SS/CH/OO/OH/AA/IY/EH`) to the live audio energy.
    pub fn push_text_hints(&mut self, text: &str) {
        let hints = text_to_visemes(text);
        if hints.is_empty() {
            return;
        }
        // Bound queue to ~40 seconds of phonemes so runaway inputs stay tiny.
        if self.hint_queue.len() > 1600 {
            self.hint_queue.drain(..self.hint_queue.len() - 1200);
        }
        if !self.hint_queue.is_empty() {
            self.hint_queue.push_back(VisemeHint {
                viseme: 0,
                kind: PhonemeKind::Pause,
                frames: 2,
            });
        }
        self.hint_queue.extend(hints);
    }

    pub fn next_idle_chunk(&mut self, pack: &LoadedPack) -> Vec<Vec<u8>> {
        if self.was_speaking {
            let loop_len = pack.idle_loops[0].len().max(1);
            self.idle.sync_to_speaking_pos(self.speak_pos, loop_len, pack.speaking_loop_count);
            self.was_speaking = false;
            self.env = 0.0;
            self.prev_rms = 0.0;
            self.prev_viseme = 0;
            self.hold_frames = 0;
            self.bridge_viseme = 0;
            self.bridge_rem = 0;
            self.silent_streak = 0;
            self.clear_text_hints();
        }
        self.idle.next_chunk(&pack.idle_loops)
    }

    /// Analyze a 0.5-second `48 kHz` stereo i16 LE PCM chunk (`96,000` bytes = `12` video frames)
    /// with 1-frame (42 ms) co-articulation lookahead and return BOTH the server-side frames AND
    /// the lightweight `(viseme, variant)` timeline for zero-video-bandwidth client-side browser rendering!
    pub fn next_speaking_chunk_with_timeline(
        &mut self,
        pack: &LoadedPack,
        pcm_48k_stereo: &[u8],
    ) -> (Vec<Vec<u8>>, Vec<(u8, u8)>) {
        let cycle_len = pack.speaking_cycle_len().max(1);
        let loop_len = pack.idle_loops[0].len().max(1);
        if !self.was_speaking {
            let (cur_lp, cur_pos) = self.idle.current_loop_and_pos(pack.idle_loops.len());
            self.speak_pos = if cur_lp < pack.speaking_loop_count {
                (cur_lp * loop_len + (cur_pos % loop_len)) % cycle_len
            } else {
                0
            };
            self.was_speaking = true;
        }

        let bytes_per_frame = (pcm_48k_stereo.len() / CHUNK_VIDEO_FRAMES).max(4) & !3;
        let is_v2 = pack.is_12_viseme();

        let mut feats = [AcousticFrame::default(); CHUNK_VIDEO_FRAMES];
        for f in 0..CHUNK_VIDEO_FRAMES {
            let start = f * bytes_per_frame;
            let end = (start + bytes_per_frame).min(pcm_48k_stereo.len());
            if start < end {
                feats[f] = analyze_pcm_frame_48k_stereo(&pcm_48k_stereo[start..end]);
            }
        }

        // Use the TTS or Viterbi plan if available, then prefix alignment,
        // otherwise fall back to PCM analysis. Peek two labels into the
        // next packet so a held vowel can release before a quiet boundary.
        let mut window = [0u8; CHUNK_VIDEO_FRAMES + 2];
        let mut known = 0;
        if is_v2 {
            if self.planned_visemes.len() >= CHUNK_VIDEO_FRAMES {
                known = window.len().min(self.planned_visemes.len());
                for (dst, &label) in window.iter_mut().zip(&self.planned_visemes) {
                    *dst = label;
                }
                self.planned_visemes.drain(..CHUNK_VIDEO_FRAMES);
            } else if !self.hint_queue.is_empty() {
                let win_n = self.hint_queue.len().min(18);
                let mut prefix = Vec::with_capacity(win_n + 1);
                let has_lead_pause = self
                    .hint_queue
                    .front()
                    .is_some_and(|h| h.kind == PhonemeKind::Pause);
                let prepended = !has_lead_pause;
                if prepended {
                    prefix.push(VisemeHint {
                        viseme: 0,
                        kind: PhonemeKind::Pause,
                        frames: 1,
                    });
                }
                for h in self.hint_queue.iter().take(win_n) {
                    prefix.push(*h);
                }
                let ref_rms = {
                    let mut m = self.speech_ref_rms.max(0.12);
                    for ft in &feats {
                        if ft.rms > 0.035 {
                            m = (m * 0.90 + ft.rms * 0.10).clamp(0.08, 0.28);
                        }
                    }
                    m
                };
                if let Some((vis, consumed)) = align_viterbi_frames(&feats, &prefix, ref_rms, false) {
                    if vis.len() == CHUNK_VIDEO_FRAMES {
                        known = CHUNK_VIDEO_FRAMES;
                        window[..known].copy_from_slice(&vis);
                        let drop_n = consumed
                            .saturating_sub(usize::from(prepended))
                            .min(self.hint_queue.len());
                        self.hint_queue.drain(..drop_n);
                        self.active_hint = None;
                    }
                }
            }
        }

        let mut out = Vec::with_capacity(CHUNK_VIDEO_FRAMES);
        let mut timeline = Vec::with_capacity(CHUNK_VIDEO_FRAMES);
        let variants_n = pack.variants_per_viseme.max(1);
        for f in 0..CHUNK_VIDEO_FRAMES {
            let next_feat = feats.get(f + 1).copied();
            let plan = &window[f.min(known)..(f + 3).min(known)];
            let (viseme, variant) = if is_v2 {
                self.classify_frame_viseme_12_with_variant_guided(feats[f], next_feat, variants_n, plan)
            } else {
                (self.classify_frame_viseme_6_from_feat(feats[f]), 0)
            };
            timeline.push((viseme as u8, variant as u8));
            out.push(pack.frame_for_variant(viseme, variant, self.speak_pos).to_vec());
            self.speak_pos = (self.speak_pos + 1) % cycle_len;
        }
        (out, timeline)
    }

    #[allow(dead_code)]
    pub fn next_speaking_chunk(&mut self, pack: &LoadedPack, pcm_48k_stereo: &[u8]) -> Vec<Vec<u8>> {
        self.next_speaking_chunk_with_timeline(pack, pcm_48k_stereo).0
    }

    /// Legacy 6-viseme public classifier (`0..=5`) preserved for `OAIYAVP1` packs & unit tests:
    /// `0: closed`, `1: narrow`, `2: mid_open`, `3: wide_open`, `4: rounded`, `5: sibilant`.
    #[cfg(test)]
    pub fn classify_frame_viseme(&mut self, pcm_stereo_i16: &[u8]) -> usize {
        if pcm_stereo_i16.len() < 4 {
            self.env *= 0.4;
            self.prev_viseme = 0;
            return 0;
        }
        let feat = analyze_pcm_frame_48k_stereo(pcm_stereo_i16);
        self.classify_frame_viseme_6_from_feat(feat)
    }

    fn classify_frame_viseme_6_from_feat(&mut self, f: AcousticFrame) -> usize {
        let low_ratio = f.b0_sub + f.b1_f1_lo;
        let mid_ratio = f.b2_f1_hi + f.b3_f2_mid;
        let high_ratio = f.b4_f2_hi + f.b5_sibil;

        if f.rms > self.env {
            self.env = self.env * 0.28 + f.rms * 0.72;
        } else {
            self.env = self.env * 0.56 + f.rms * 0.44;
        }
        self.prev_rms = f.rms;

        let raw = if self.env < 0.015 {
            0usize
        } else if f.zcr > 0.13 || (high_ratio > 0.42 && self.env < 0.11) {
            5usize
        } else if self.env > 0.105 && mid_ratio > 0.30 {
            3usize
        } else if low_ratio > 0.48 && high_ratio < 0.20 {
            4usize
        } else if high_ratio > 0.22 && self.env < 0.105 {
            1usize
        } else {
            2usize
        };

        let chosen = if raw == 0 {
            if self.prev_viseme == 3 { 2 } else { 0 }
        } else if self.prev_viseme == 0 && raw == 3 {
            2
        } else if raw != self.prev_viseme && self.prev_viseme != 0 && self.hold_frames > 0 {
            self.hold_frames = self.hold_frames.saturating_sub(1);
            self.prev_viseme
        } else {
            if raw != self.prev_viseme {
                self.hold_frames = 1;
            }
            raw
        };
        self.prev_viseme = chosen;
        chosen
    }

    /// Dual-engine 12-viseme classifier (`0..=11`) directly from raw stereo 48 kHz PCM
    /// (`sil=0, PP=1, FF=2, TH=3, DD=4, SS=5, CH=6, IY=7, EH=8, AA=9, OH=10, OO=11`).
    #[cfg(test)]
    pub fn classify_frame_viseme_12_pcm(&mut self, pcm_stereo_i16: &[u8], next_pcm: Option<&[u8]>) -> usize {
        if pcm_stereo_i16.len() < 4 {
            self.env *= 0.4;
            self.prev_viseme = 0;
            return 0;
        }
        let f = analyze_pcm_frame_48k_stereo(pcm_stereo_i16);
        let next_f = next_pcm.filter(|b| b.len() >= 4).map(analyze_pcm_frame_48k_stereo);
        self.classify_frame_viseme_12(f, next_f)
    }

    #[cfg(test)]
    fn classify_frame_viseme_12(&mut self, f: AcousticFrame, next_f: Option<AcousticFrame>) -> usize {
        self.classify_frame_viseme_12_with_variant(f, next_f, 3).0
    }

    /// Transition-aware 12-viseme + multi-frame mini-GIF classifier (backward-compatible helper
    /// without Viterbi forced-alignment target).
    #[cfg(test)]
    fn classify_frame_viseme_12_with_variant(
        &mut self,
        f: AcousticFrame,
        next_f: Option<AcousticFrame>,
        variants_per_viseme: usize,
    ) -> (usize, usize) {
        self.classify_frame_viseme_12_with_variant_guided(f, next_f, variants_per_viseme, &[])
    }

    /// A nonempty plan starts on this frame and includes up to two future
    /// labels. With no plan the classifier follows the PCM envelope.
    fn classify_frame_viseme_12_with_variant_guided(
        &mut self,
        f: AcousticFrame,
        next_f: Option<AcousticFrame>,
        variants_per_viseme: usize,
        plan: &[u8],
    ) -> (usize, usize) {
        let is_gif5 = variants_per_viseme >= 5;
        // Responsive attack (tight syllable lock) + smooth natural jaw release (prompt pause closure).
        let (atk_keep, rel_keep) = if is_gif5 { (0.42, 0.68) } else { (0.35, 0.62) };
        if f.rms > self.env {
            self.env = self.env * atk_keep + f.rms * (1.0 - atk_keep);
        } else {
            self.env = self.env * rel_keep + f.rms * (1.0 - rel_keep);
        }
        if self.speech_ref_rms < 0.01 {
            self.speech_ref_rms = 0.16;
        }
        if f.rms > 0.035 {
            self.speech_ref_rms = (self.speech_ref_rms * 0.94 + f.rms * 0.06).clamp(0.08, 0.28);
        }
        let onset = (f.rms - self.prev_rms).max(0.0);
        let next_onset = next_f.map_or(0.0, |nf| (nf.rms - f.rms).max(0.0));
        self.prev_rms = f.rms;

        let target = if let Some(&fv) = plan.first() {
            self.hold_frames = 0;
            // Stops and labiodentals can be intentionally very quiet.
            if fv > 2 && f.rms < 0.010 && self.env < 0.015 && next_f.is_none_or(|nf| nf.rms < 0.025) {
                0
            } else {
                (fv as usize).min(VISEME_COUNT_V2 - 1)
            }
        } else {
            let acoustic_raw = self.acoustic_viseme_12(f, onset, next_f, next_onset);
            let holding_active = is_gif5
                && self.env >= 0.015
                && (self.bridge_rem > 0 || (self.hold_frames > 0 && self.prev_viseme != 0 && self.prev_viseme != 1));
            if self.env < 0.015 && acoustic_raw == 0 {
                self.hold_frames = 0;
                self.bridge_rem = 0;
                self.align_g2p_hint(f, onset, next_onset, 0, is_gif5).unwrap_or(0)
            } else if holding_active {
                if self.bridge_rem == 0 && self.hold_frames > 0 {
                    self.hold_frames = self.hold_frames.saturating_sub(1);
                }
                self.prev_viseme
            } else if let Some(guided) = self.align_g2p_hint(f, onset, next_onset, acoustic_raw, is_gif5) {
                guided
            } else {
                acoustic_raw
            }
        };

        // With a timed plan, the calibrated variants already supply the
        // transition. An extra EH or DD bridge can swallow a whole 42 ms P.
        let prev = self.prev_viseme;
        let (chosen, bridge) = if !plan.is_empty() {
            self.bridge_rem = 0;
            (target, false)
        } else {
            self.coarticulate_transition_12(target, if is_gif5 { 2 } else { 1 }, is_gif5)
        };
        self.viseme_run_frames = if chosen != prev {
            0
        } else {
            self.viseme_run_frames.saturating_add(1)
        };

        let peak = variants_per_viseme / 2;
        let run = self.viseme_run_frames;
        let variant = if chosen == 0 || variants_per_viseme <= 1 {
            0
        } else if bridge {
            peak.saturating_sub(1)
        } else if chosen <= 6 {
            // Preserve a full closure or contact even on a one-frame phone.
            // Cycling through adjacent frames makes sustained fricatives chatter.
            peak
        } else {
            // One attack, a stable hold, then a release only when moving
            // toward a closure or rest. Adjacent open vowels share the jaw.
            let closes_next = plan.get(1).is_some_and(|&v| v <= 2);
            let closes_soon = plan.get(1) == Some(&(chosen as u8))
                && plan.get(2).is_some_and(|&v| v <= 2);
            let fading = plan.is_empty()
                && next_f.is_some_and(|nf| nf.rms < 0.015 && self.env > 0.035);
            if run >= 2 && (closes_next || fading) {
                variants_per_viseme - 1
            } else if run >= 3 && closes_soon && is_gif5 {
                (peak + 1).min(variants_per_viseme - 1)
            } else if run == 0 && (prev <= 2 || plan.is_empty()) {
                0
            } else if run == 1 && is_gif5 && self.prev_variant == 0 && !closes_next && !closes_soon {
                1
            } else {
                peak
            }
        };

        self.prev_viseme = chosen;
        self.prev_variant = variant;
        (chosen, variant)
    }

    fn acoustic_viseme_12(
        &self,
        f: AcousticFrame,
        onset: f32,
        next_f: Option<AcousticFrame>,
        next_onset: f32,
    ) -> usize {
        let low = f.b0_sub + f.b1_f1_lo;
        let high = f.b4_f2_hi + f.b5_sibil;
        let is_fricative = f.zcr > 0.145 || (high > 0.46 && low < 0.28);

        // 1) Silence / Anticipatory Co-Articulation Lookahead
        if self.env < 0.014 {
            // 1-frame (42 ms) lookahead: if speech is about to burst on the next frame, prepare lips!
            if let Some(nf) = next_f {
                if next_onset > 0.045 && nf.rms > 0.045 {
                    let nf_hi = nf.b4_f2_hi + nf.b5_sibil;
                    if nf.zcr > 0.16 || nf_hi > 0.45 {
                        return 5; // anticipate SS/FF consonant
                    } else if nf.b0_sub + nf.b1_f1_lo > 0.55 {
                        return 1; // anticipate bilabial PP closure right before plosive/rounded syllable
                    } else {
                        return 4; // gentle DD pre-parting
                    }
                }
            }
            return 0; // sil
        }

        // 2) Unvoiced / Fricative Consonants (SS, CH, FF, TH)
        if is_fricative {
            if f.b5_sibil > 0.34 && f.zcr > 0.16 {
                return if self.env > 0.032 { 5 } else { 2 }; // SS (strong hiss) vs FF (soft lip friction)
            }
            if f.b4_f2_hi > f.b5_sibil && f.b4_f2_hi > 0.26 {
                return 6; // CH / SH (2.2-4 kHz flared palatal friction)
            }
            if f.b5_sibil > 0.22 {
                return 2; // FF / V (broad high-frequency labiodental)
            }
            return 3; // TH (diffuse mid-high dental friction)
        }

        // 3) Quiet Bilabial Murmur / Stop Onset (PP, DD)
        if self.env < 0.036 && f.b0_sub > 0.42 && high < 0.15 {
            return 1; // PP (pressed bilabial nasal/plosive murmur)
        }
        if onset > 0.055 && f.b3_f2_mid > 0.25 && self.env < 0.085 {
            return 4; // DD (crisp alveolar onset)
        }

        // 4) Voiced Vowels & Glides (AA, OH, OO, IY, EH) — guided by exact cepstral F1/F2 formants + band ratios!
        let ref_rms = self.speech_ref_rms.max(0.10);
        let rel_env = self.env / ref_rms;
        // Wide Open AA: high F1 (640-1050 Hz) + strong energy
        if rel_env > 0.62
            && (f.b2_f1_hi > 0.25
                || (f.voicing > 0.35 && f.f1_hz >= 650.0)
                || (f.b2_f1_hi + f.b1_f1_lo > 0.46 && f.b2_f1_hi > f.b0_sub))
        {
            return 9; // AA
        }
        // Tight Puckered OO/W: low F1 (<460 Hz) & low F2 (<1150 Hz) or strong sub-350 Hz
        if (f.b0_sub > 0.44 && high < 0.17 && f.b2_f1_hi < 0.25)
            || (f.voicing > 0.42 && f.f1_hz < 450.0 && f.f2_hz < 1150.0 && high < 0.18)
        {
            return 11; // OO
        }
        // Rounded Oval OH: mid F1 + low F2 (700-1320 Hz)
        if (low > 0.45 && high < 0.22) || (f.voicing > 0.40 && f.f1_hz >= 430.0 && f.f1_hz < 680.0 && f.f2_hz < 1300.0) {
            return if f.b0_sub > f.b1_f1_lo * 1.45 && rel_env < 0.72 {
                11 // OO
            } else if rel_env < 0.26 {
                4 // subtle DD only on whisper-quiet rounded murmurs
            } else {
                10 // OH
            };
        }
        // Spread Bright IY/EE: low F1 (<520 Hz) + high F2 (>1950 Hz) with voiced fundamental
        if f.b4_f2_hi > 0.21
            || (f.voicing > 0.38 && f.f1_hz < 520.0 && f.f2_hz > 1950.0)
            || (high > 0.25 && f.b0_sub + f.b1_f1_lo > 0.20 && rel_env < 0.88)
        {
            return 7; // IY
        }
        // Subtle quiet dental/alveolar transition
        if rel_env < 0.26 {
            return if f.b3_f2_mid > 0.28 { 4 } else { 3 };
        }
        // Mid-Front Neutral EH/AE/UH
        8
    }

    /// Lock queued G2P phoneme hints to live acoustic speech events so text-driven TTS turns
    /// hit exact articulatory shapes (`PP`, `FF`, `TH`, `SS`, `CH`, `OO`, `OH`, `AA`, `IY`, `EH`)
    /// without ever drifting out of sync with the real audio!
    fn align_g2p_hint(
        &mut self,
        f: AcousticFrame,
        onset: f32,
        next_onset: f32,
        acoustic_raw: usize,
        is_gif5: bool,
    ) -> Option<usize> {
        if self.active_hint.is_none() && self.hint_queue.is_empty() {
            return None;
        }

        // Always respect real audio silence — never move the mouth during pauses!
        if self.env < 0.014 {
            self.silent_streak = self.silent_streak.saturating_add(1);
            if self.silent_streak >= 2 {
                // Consume any queued punctuation pause cleanly during real pauses.
                while self.hint_queue.front().is_some_and(|h| h.kind == PhonemeKind::Pause) {
                    self.hint_queue.pop_front();
                }
                self.active_hint = None;
            }
            // Lookahead bilabial anticipation: if next frame bursts into speech AND next hint is PP,
            // press lips together 1 frame early!
            if next_onset > 0.045 {
                if let Some(front) = self.hint_queue.front().copied() {
                    if front.kind == PhonemeKind::Bilabial {
                        return Some(1);
                    }
                }
            }
            return Some(0);
        }
        self.silent_streak = 0;

        // Skip leading pauses once voice energy is present.
        while self.hint_queue.front().is_some_and(|h| h.kind == PhonemeKind::Pause) {
            self.hint_queue.pop_front();
        }

        let is_acoustic_fric = matches!(acoustic_raw, 2 | 3 | 5 | 6);
        let is_acoustic_vowel = matches!(acoustic_raw, 7 | 8 | 9 | 10 | 11);

        // Check whether to advance to the next hint (expired duration OR strong acoustic class transition).
        let should_pop = match self.active_hint {
            None => true,
            Some((cur, rem)) => {
                if rem == 0 {
                    true
                } else if cur.kind == PhonemeKind::Vowel && is_acoustic_fric && self.next_hint_within(2, PhonemeKind::Fricative) {
                    true
                } else if cur.kind != PhonemeKind::Vowel && is_acoustic_vowel && onset > 0.035 {
                    true
                } else {
                    false
                }
            }
        };

        if should_pop {
            // If acoustics strongly signal a fricative and a fricative hint is 1 step ahead, fast-forward to it!
            if is_acoustic_fric && self.hint_queue.front().is_some_and(|h| h.kind != PhonemeKind::Fricative) {
                if self.hint_queue.get(1).is_some_and(|h| h.kind == PhonemeKind::Fricative) {
                    self.hint_queue.pop_front();
                }
            } else if is_acoustic_vowel && onset > 0.04 {
                // On a sharp syllable onset, keep a leading bilabial PP for 1 crisp frame, otherwise jump cleanly to the vowel!
                if self.hint_queue.front().is_some_and(|h| h.kind == PhonemeKind::Stop)
                    && self.hint_queue.get(1).is_some_and(|h| h.kind == PhonemeKind::Vowel)
                {
                    self.hint_queue.pop_front();
                }
            }

            if let Some(next_h) = self.hint_queue.pop_front() {
                if next_h.kind == PhonemeKind::Pause {
                    self.active_hint = None;
                    return Some(acoustic_raw);
                }
                // For 5-frame mini-GIF packs, pace vowels at natural unhurried syllable durations
                // (~180-240 ms) and skip rapid neutral stop chatter when a vowel immediately follows.
                let mut h = next_h;
                if is_gif5 && h.kind == PhonemeKind::Stop {
                    if let Some(peek) = self.hint_queue.front().copied() {
                        if peek.kind == PhonemeKind::Vowel {
                            h = self.hint_queue.pop_front().unwrap_or(h);
                        }
                    }
                }
                let dur = if is_gif5 {
                    match h.kind {
                        PhonemeKind::Vowel => h.frames.clamp(2, 4),
                        PhonemeKind::Fricative => h.frames.clamp(1, 2),
                        PhonemeKind::Bilabial => 1,
                        _ => 1,
                    }
                } else {
                    h.frames
                };
                let rem = dur.saturating_sub(1);
                self.active_hint = Some((h, rem));
            } else {
                self.active_hint = None;
                return None;
            }
        } else if let Some((_, ref mut rem)) = self.active_hint {
            *rem = rem.saturating_sub(1);
        }

        let (h, _) = self.active_hint?;
        let mut v = h.viseme as usize;

        // Preserve expressive natural vowel openings (`AA`, `OH`, `OO`, `IY`, `EH`) on voiced
        // speech and only soften genuinely quiet trailing syllables so mouth motion is crisp!
        let rel_env = self.env / self.speech_ref_rms.max(0.10);
        if h.kind == PhonemeKind::Vowel {
            if v == 9 && rel_env < 0.38 {
                v = 8; // soften only quiet unstressed AA -> EH
            } else if v == 10 && rel_env < 0.24 {
                v = 4; // soften only whisper-quiet OH -> DD
            } else if v == 8 && rel_env > 1.05 && f.b2_f1_hi > 0.26 {
                v = 9; // boost stressed loud EH -> AA
            }
        }
        Some(v)
    }

    fn next_hint_within(&self, max_look: usize, kind: PhonemeKind) -> bool {
        self.hint_queue.iter().take(max_look).any(|h| h.kind == kind)
    }

    /// Map `prev_viseme -> target` through natural phoneme-to-phoneme co-articulation bridges,
    /// returning `(next_viseme, is_transition_bridge)` so cross-family jumps (e.g. `sil <-> AA`,
    /// `IY/SS <-> OH/OO`, `AA <-> OO`, `AA <-> PP/sil`) always glide naturally through intermediate
    /// positions instead of teleporting between extreme mouth shapes at 25 Hz!
    fn coarticulate_transition_12(&mut self, target: usize, min_hold: u8, is_gif5: bool) -> (usize, bool) {
        // Finish any active 2-frame transition bridge so the mouth visibly animates through
        // intermediate shapes before landing on the destination phoneme!
        if self.bridge_rem > 0 && target != 0 {
            self.bridge_rem = self.bridge_rem.saturating_sub(1);
            return (self.bridge_viseme, true);
        }
        let prev = self.prev_viseme;
        let bridge_extra: u8 = 0;
        let start_bridge = |this: &mut Self, v: usize| -> (usize, bool) {
            this.hold_frames = 0;
            this.bridge_viseme = v;
            this.bridge_rem = bridge_extra;
            (v, true)
        };

        // Always let crisp bilabial PP (1) pass through after a smooth bridge from wide vowels.
        if target == 1 {
            if matches!(prev, 9 | 10) {
                return start_bridge(self, 8);
            }
            self.hold_frames = if is_gif5 { 1 } else if min_hold >= 3 { 1 } else { 0 };
            return (1, false);
        }
        // Smooth multi-step closure into silence (`AA/OH -> EH -> DD -> sil`).
        if target == 0 {
            self.hold_frames = 0;
            self.bridge_rem = 0;
            return match prev {
                9 | 10 => (8, true),
                8 | 11 | 7 => (4, true),
                _ => (0, false),
            };
        }
        // Smooth opening from closed (`sil`/`PP`) into wide/rounded vowels (`AA`/`OH`/`OO`) via mid bridge!
        if matches!(prev, 0 | 1) && matches!(target, 9 | 10 | 11) {
            return start_bridge(self, if target == 11 { 4 } else { 8 });
        }
        // Debounce switches inferred from raw audio. This does not delay
        // closures from a timed speech plan.
        if prev != 0 && prev != 1 && target != prev && self.hold_frames > 0 {
            self.hold_frames = self.hold_frames.saturating_sub(1);
            return (prev, false);
        }
        // Smooth wide AA <-> tight OO transition through intermediate oval OH!
        if (prev == 9 && target == 11) || (prev == 11 && target == 9) {
            return start_bridge(self, 10);
        }
        // Smooth wide AA <-> spread IY/SS transition through neutral mid EH!
        if (prev == 9 && matches!(target, 5 | 7)) || (matches!(prev, 5 | 7) && target == 9) {
            return start_bridge(self, 8);
        }
        // Cross-family spread (`IY=7`, `SS=5`) <-> rounded (`OH=10`, `OO=11`) bridge through neutral
        // mid (`EH=8` or `DD=4`) so lip corners relax naturally instead of teleporting!
        let prev_spread = matches!(prev, 5 | 7);
        let prev_round = matches!(prev, 10 | 11);
        let tgt_spread = matches!(target, 5 | 7);
        let tgt_round = matches!(target, 10 | 11);
        if (prev_spread && tgt_round) || (prev_round && tgt_spread) {
            return start_bridge(self, if matches!(target, 5 | 11) { 4 } else { 8 });
        }
        if target != prev {
            self.hold_frames = if is_gif5 {
                match target {
                    7 | 8 | 9 | 10 | 11 => min_hold,        // vowels (~125 ms min arc -> hits peak 2)
                    2 | 3 | 4 | 5 | 6 => min_hold.min(1),   // consonants (~83 ms crisp articulation)
                    _ => 0,
                }
            } else if matches!(target, 2..=11) {
                min_hold
            } else {
                0
            };
        }
        (target, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synth_stereo_sine(freq: f32, amp: f32, n: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 4);
        for i in 0..n {
            let s = ((2.0 * std::f32::consts::PI * freq * (i as f32) / 48_000.0).sin() * amp * 32767.0)
                .round() as i16;
            out.extend_from_slice(&s.to_le_bytes());
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn render_mode_parsing_accepts_canonical_and_aliases() {
        assert_eq!(RenderMode::parse("smart_idle"), Some(RenderMode::SmartIdle));
        assert_eq!(RenderMode::parse("avatar_pack"), Some(RenderMode::AvatarPack));
        assert_eq!(RenderMode::parse("zero-gpu"), Some(RenderMode::AvatarPack));
        assert_eq!(RenderMode::parse("live"), Some(RenderMode::Live));
        assert_eq!(RenderMode::parse("bogus"), None);
    }

    #[test]
    fn timed_contacts_survive_short_vowels_and_quiet_closures() {
        let mut drv = PackPlaybackDriver::default();
        let labels = [0, 9, 9, 1, 8, 2, 0, 11, 4, 11, 1, 0];
        drv.push_planned_visemes(&labels);
        let plan: Vec<_> = drv.planned_visemes.iter().copied().collect();
        assert_eq!(plan, [0, 9, 9, 1, 8, 2, 0, 11, 11, 11, 1, 0]);
        let voiced = AcousticFrame { rms: 0.12, ..Default::default() };
        for (i, &v) in plan.iter().enumerate() {
            let f = if v <= 2 { AcousticFrame::default() } else { voiced };
            let (chosen, variant) = drv.classify_frame_viseme_12_with_variant_guided(f, None, 5, &plan[i..]);
            assert_eq!(chosen, v as usize, "shifted label at frame {i}");
            if v == 1 || v == 2 {
                assert_eq!(variant, 2, "missed peak contact at frame {i}");
            }
        }
    }

    #[test]
    fn sustained_visemes_hold_the_peak_until_the_next_closure() {
        let voiced = AcousticFrame { rms: 0.13, ..Default::default() };
        for variants in [1, 3, 5] {
            for v in [1, 2, 5, 7, 8, 9, 10, 11] {
                let mut drv = PackPlaybackDriver::default();
                let mut plan = vec![v; 24];
                plan.push(1);
                let seq: Vec<_> = (0..24)
                    .map(|i| drv.classify_frame_viseme_12_with_variant_guided(voiced, Some(voiced), variants, &plan[i..]).1)
                    .collect();
                assert!(seq.iter().all(|&x| x < variants));
                assert!(seq.windows(2).all(|w| w[0] <= w[1]), "backtracking on {v}: {seq:?}");
                assert!(seq[2..22].iter().all(|&x| x == variants / 2), "pumping on {v}: {seq:?}");
                if v >= 7 && variants == 5 {
                    assert_eq!(&seq[..3], &[0, 1, 2]);
                    assert_eq!(&seq[21..], &[2, 3, 4]);
                }
            }
        }
    }

    #[test]
    fn viseme_classifier_distinguishes_silence_rounded_wide_and_sibilant() {
        let mut drv = PackPlaybackDriver::default();
        let silence = vec![0u8; 2_000 * 4];
        assert_eq!(drv.classify_frame_viseme(&silence), 0);

        // Low-frequency strong tone -> Rounded (4)
        let low = synth_stereo_sine(260.0, 0.25, 2_000);
        let _ = drv.classify_frame_viseme(&low);
        let v_low = drv.classify_frame_viseme(&low);
        assert_eq!(v_low, 4, "low tone should select rounded viseme");

        // Strong mid-band tone -> Wide Open (3) after smooth jaw slew
        let mut drv2 = PackPlaybackDriver::default();
        let mid = synth_stereo_sine(1100.0, 0.35, 2_000);
        let first = drv2.classify_frame_viseme(&mid);
        let second = drv2.classify_frame_viseme(&mid);
        assert_eq!(first, 2, "0 -> 3 should step smoothly through mid-open (2)");
        assert_eq!(second, 3, "sustained loud mid-band should reach wide-open (3)");

        // High-frequency bright tone -> Sibilant (5)
        let mut drv3 = PackPlaybackDriver::default();
        let hi = synth_stereo_sine(5500.0, 0.12, 2_000);
        let v_hi = drv3.classify_frame_viseme(&hi);
        assert_eq!(v_hi, 5, "high ZCR / high-band energy should select sibilant (5)");
    }

    #[test]
    fn v2_12viseme_acoustic_and_g2p_lip_sync_accuracy() {
        // 1) Pure 6-band acoustics distinguish sil, OO, OH, AA, SS, CH
        let mut drv = PackPlaybackDriver::default();
        let sil = vec![0u8; 2_000 * 4];
        assert_eq!(drv.classify_frame_viseme_12_pcm(&sil, None), 0);

        let sub_oo = synth_stereo_sine(220.0, 0.15, 2_000);
        let _ = drv.classify_frame_viseme_12_pcm(&sub_oo, None);
        assert_eq!(drv.classify_frame_viseme_12_pcm(&sub_oo, None), 11, "220 Hz should map to OO (11)");

        let mut drv_aa = PackPlaybackDriver::default();
        let open_aa = synth_stereo_sine(950.0, 0.35, 2_000);
        assert_eq!(drv_aa.classify_frame_viseme_12_pcm(&open_aa, None), 8, "0 -> AA should slew via EH (8)");
        assert_eq!(drv_aa.classify_frame_viseme_12_pcm(&open_aa, None), 9, "sustained 950 Hz loud tone -> AA (9)");

        let mut drv_ss = PackPlaybackDriver::default();
        let hiss = synth_stereo_sine(6000.0, 0.12, 2_000);
        assert_eq!(drv_ss.classify_frame_viseme_12_pcm(&hiss, None), 5, "6 kHz hiss -> SS (5)");

        let mut drv_ch = PackPlaybackDriver::default();
        let shh = synth_stereo_sine(3000.0, 0.12, 2_000);
        assert_eq!(drv_ch.classify_frame_viseme_12_pcm(&shh, None), 6, "3 kHz shh -> CH (6)");

        // 2) G2P text-to-viseme parses English digraphs & bilabials accurately
        let hints = text_to_visemes("pop five ships three woo");
        let vis: Vec<u8> = hints.iter().map(|h| h.viseme).collect();
        assert!(vis.contains(&1), "expected PP(1) for 'pop', got {vis:?}");
        assert!(vis.contains(&2), "expected FF(2) for 'five', got {vis:?}");
        assert!(vis.contains(&6), "expected CH(6) for 'ships', got {vis:?}");
        assert!(vis.contains(&3), "expected TH(3) for 'three', got {vis:?}");
        assert!(vis.contains(&11), "expected OO(11) for 'woo', got {vis:?}");

        // 3) Text-guided energy alignment closes on silence & hits PP/FF on live speech!
        let mut drv_g = PackPlaybackDriver::default();
        drv_g.push_text_hints("pop five");
        assert_eq!(drv_g.classify_frame_viseme_12_pcm(&sil, None), 0, "must stay closed during silence");
        let speech = synth_stereo_sine(800.0, 0.22, 2_000);
        let first_v = drv_g.classify_frame_viseme_12_pcm(&speech, None);
        assert_eq!(first_v, 1, "leading 'p' in 'pop' must trigger crisp PP (1) closure on speech onset");
    }

    #[test]
    fn v4_import_validates_counts_indices_and_unknown_calibration() {
        let mut bytes = PACK_MAGIC_V4.to_vec();
        // One idle frame and one speaking slot refer to the same tiny image.
        for n in [32u32, 32, 25, 1, 1, 1, 1, 2, 1, 1, 0, 0, 0, 0, 2] {
            bytes.extend_from_slice(&n.to_le_bytes());
        }
        bytes.extend_from_slice(&[1, 2]);
        assert!(parse_frames_bin(&bytes).is_ok());
        for (field, value) in [
            (0, 0u32), (1, 8193), (2, 0), (2, 121), (3, 3), (4, 0), (5, 1025),
            (6, 33), (7, 1), (8, 9), (9, 8193), (10, 1), (11, 1), (12, 1),
            (13, 1), (14, 0), (14, u32::MAX),
        ] {
            let mut invalid = bytes.clone();
            let start = 8 + field * 4;
            invalid[start..start + 4].copy_from_slice(&value.to_le_bytes());
            assert!(parse_frames_bin(&invalid).is_err(), "field {field} accepted {value}");
        }
        let root = std::env::temp_dir().join(crate::util::random_id("oaiy-avp4-"));
        let pack = import_avp4_pack(&root, "test", "Test", &bytes, None, 0).unwrap();
        assert_eq!(pack.used_tts_calibration, None);
        assert_eq!(pack.frame_matching, None);
        assert_eq!(load_pack_meta(&root, "test").unwrap().used_tts_calibration, None);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn frames_bin_v1_and_v2_roundtrip_and_pack_store_lifecycle() {
        let tmp = std::env::temp_dir().join(format!("oaiy-avp-test-{}", crate::util::random_id("p")));
        // Test legacy OAIYAVP1 backward compatibility
        let pack_v1 = tmp.join("pack_v1");
        std::fs::create_dir_all(&pack_v1).unwrap();
        let mut bin1 = Vec::new();
        bin1.extend_from_slice(PACK_MAGIC_V1);
        for v in [448u32, 256, 24, 2, 12, 6, 12] {
            bin1.extend_from_slice(&v.to_le_bytes());
        }
        for i in 0..(2 * 12 + 5 * 12) {
            let fake_jpg = vec![0xFF, 0xD8, (i & 0xFF) as u8, 0xFF, 0xD9];
            bin1.extend_from_slice(&(fake_jpg.len() as u32).to_le_bytes());
            bin1.extend_from_slice(&fake_jpg);
        }
        std::fs::write(pack_v1.join("frames.bin"), &bin1).unwrap();
        let loaded1 = load_pack(&tmp, "pack_v1").unwrap();
        assert!(!loaded1.is_12_viseme());
        assert_eq!(loaded1.speaking_visemes.len(), 5);
        assert_eq!(loaded1.speaking_loop_count, 1);

        // Test new OAIYAVP2 (4 idle loops x 12 frames, 12 visemes across 2 chained speaking loops = 24 frames)
        let pack_v2 = tmp.join("pack_v2");
        std::fs::create_dir_all(&pack_v2).unwrap();
        let mut bin2 = Vec::new();
        bin2.extend_from_slice(PACK_MAGIC_V2);
        for v in [448u32, 256, 24, 4, 12, 12, 24, 2] {
            bin2.extend_from_slice(&v.to_le_bytes());
        }
        for i in 0..(4 * 12 + 11 * 24) {
            let fake_jpg = vec![0xFF, 0xD8, (i & 0xFF) as u8, 0xFF, 0xD9];
            bin2.extend_from_slice(&(fake_jpg.len() as u32).to_le_bytes());
            bin2.extend_from_slice(&fake_jpg);
        }
        std::fs::write(pack_v2.join("frames.bin"), &bin2).unwrap();
        std::fs::write(pack_v2.join("thumbnail.jpg"), &[0xFF, 0xD8, 0xAA, 0xFF, 0xD9]).unwrap();

        let meta2 = PackMeta {
            id: "pack_v2".into(),
            name: "V2 12-Viseme Host".into(),
            model: "vidu-s3-int4".into(),
            generator: Some(Generator::Vidu),
            prompt: "Friendly host".into(),
            width: 448,
            height: 256,
            fps: 24,
            idle_loops: 4,
            loop_frames: 12,
            viseme_count: 12,
            variants_per_viseme: 1,
            pose_count: 0,
            pool_frame_count: 0,
            codec: "jpeg".into(),
            transparent: false,
            speaking_frames: 24,
            speaking_loop_count: 2,
            size_bytes: bin2.len() as u64,
            bake_ms: 11500,
            created_at: 234567,
            used_tts_calibration: Some(true),
            frame_matching: Some("landmarks".to_owned()),
        };
        save_pack_meta(&pack_v2, &meta2).unwrap();

        let listed = list_packs(&tmp, "http://127.0.0.1:8080");
        assert_eq!(listed.len(), 2);
        assert_eq!(str_or(&listed[0], "name", ""), "V2 12-Viseme Host");
        assert_eq!(str_or(&listed[0], "frame_matching", ""), "landmarks");
        assert_eq!(int_or(&listed[0], "viseme_count", 0), 12);

        let loaded2 = load_pack(&tmp, "pack_v2").unwrap();
        assert_eq!(loaded2.meta.generator, Some(Generator::Vidu));
        assert!(loaded2.is_12_viseme());
        assert_eq!(loaded2.idle_loops.len(), 4);
        assert_eq!(loaded2.speaking_visemes.len(), 11);
        assert_eq!(loaded2.variants_per_viseme, 1);
        assert_eq!(loaded2.speaking_loop_count, 2);
        // Viseme 0 chains idle_loops[0] (frames 0..12) and idle_loops[1] (frames 12..24)!
        assert_eq!(loaded2.frame_for(0, 3), &loaded2.idle_loops[0][3]);
        assert_eq!(loaded2.frame_for(0, 15), &loaded2.idle_loops[1][3]);
        assert_eq!(loaded2.frame_for(9, 17), &loaded2.speaking_visemes[8][17]);

        // Test new OAIYAVP3 (6 idle loops x 12 frames, 12 visemes x 3 variants = 33 tracks across 3 speaking loops = 36 frames)
        let pack_v3 = tmp.join("pack_v3");
        std::fs::create_dir_all(&pack_v3).unwrap();
        let mut bin3 = Vec::new();
        bin3.extend_from_slice(PACK_MAGIC_V3);
        for v in [384u32, 224, 25, 6, 12, 12, 3, 36, 3] {
            bin3.extend_from_slice(&v.to_le_bytes());
        }
        for i in 0..(6 * 12 + 11 * 3 * 36) {
            let fake_jpg = vec![0xFF, 0xD8, (i & 0xFF) as u8, 0xFF, 0xD9];
            bin3.extend_from_slice(&(fake_jpg.len() as u32).to_le_bytes());
            bin3.extend_from_slice(&fake_jpg);
        }
        std::fs::write(pack_v3.join("frames.bin"), &bin3).unwrap();
        std::fs::write(pack_v3.join("thumbnail.jpg"), &[0xFF, 0xD8, 0xBB, 0xFF, 0xD9]).unwrap();
        let loaded3 = load_pack(&tmp, "pack_v3").unwrap();
        assert!(loaded3.is_12_viseme());
        assert_eq!(loaded3.meta.format_version(), 3);
        assert_eq!(loaded3.idle_loops.len(), 6);
        assert_eq!(loaded3.variants_per_viseme, 3);
        assert_eq!(loaded3.speaking_visemes.len(), 33);
        assert_eq!(loaded3.speaking_loop_count, 3);
        assert_eq!(loaded3.frame_for_variant(9, 0, 5), &loaded3.speaking_visemes[8 * 3][5]);
        assert_eq!(loaded3.frame_for_variant(9, 1, 5), &loaded3.speaking_visemes[8 * 3 + 1][5]);
        assert_eq!(loaded3.frame_for_variant(9, 2, 5), &loaded3.speaking_visemes[8 * 3 + 2][5]);

        let mut drv = PackPlaybackDriver::default();
        drv.push_text_hints("five crisp ships woo");
        let speak_chunk = drv.next_speaking_chunk(&loaded3, &synth_stereo_sine(950.0, 0.3, 24_000));
        assert_eq!(speak_chunk.len(), 12);
        let idle_chunk = drv.next_idle_chunk(&loaded3);
        assert_eq!(idle_chunk.len(), 12);

        // Test new OAIYAVP4 (4 idle loops x 12 frames, 4 sway poses x 33 full-frame slots, WebP pool!)
        let pack_v4 = tmp.join("pack_v4");
        std::fs::create_dir_all(&pack_v4).unwrap();
        let mut bin4 = Vec::new();
        bin4.extend_from_slice(PACK_MAGIC_V4);
        let pool_n = 48 + 4 * 12;
        for v in [448u32, 256, 25, 1, 4, 12, 4, 12, 3, pool_n as u32] {
            bin4.extend_from_slice(&v.to_le_bytes());
        }
        // 4 pose anchors
        for (lp, fr) in [(0u32, 0u32), (1, 5), (2, 5), (3, 5)] {
            bin4.extend_from_slice(&lp.to_le_bytes());
            bin4.extend_from_slice(&fr.to_le_bytes());
        }
        // 4 x 12 idle indices
        for i in 0u32..48 {
            bin4.extend_from_slice(&i.to_le_bytes());
        }
        // 4 x 33 speaking slot indices
        for p in 0u32..4 {
            for s in 0u32..33 {
                let idx = 48 + p * 12 + (s % 12);
                bin4.extend_from_slice(&idx.to_le_bytes());
            }
        }
        for i in 0..pool_n {
            let fake_webp = vec![0x52u8, 0x49, 0x46, 0x46, (i & 0xFF) as u8];
            bin4.extend_from_slice(&(fake_webp.len() as u32).to_le_bytes());
            bin4.extend_from_slice(&fake_webp);
        }
        std::fs::write(pack_v4.join("frames.bin"), &bin4).unwrap();
        std::fs::write(pack_v4.join("thumbnail.jpg"), &[0xFF, 0xD8, 0xCC, 0xFF, 0xD9]).unwrap();
        let loaded4 = load_pack(&tmp, "pack_v4").unwrap();
        assert!(loaded4.is_v4());
        assert!(loaded4.is_12_viseme());
        assert_eq!(loaded4.meta.format_version(), 4);
        assert_eq!(loaded4.meta.codec, "webp");
        assert_eq!(loaded4.pose_anchors.len(), 4);
        assert_eq!(loaded4.pool_blobs.len(), pool_n);
        let (spk4, tl4) = drv.next_speaking_chunk_with_timeline(&loaded4, &synth_stereo_sine(950.0, 0.3, 24_000));
        assert_eq!(spk4.len(), 12);
        assert_eq!(tl4.len(), 12);

        // A packet boundary in the middle of a vowel is not a release.
        let mut guided = PackPlaybackDriver::default();
        let mut plan = [9; 24];
        plan[23] = 1;
        guided.push_planned_visemes(&plan);
        let pcm = synth_stereo_sine(950.0, 0.3, 24_000);
        let (_, first) = guided.next_speaking_chunk_with_timeline(&loaded4, &pcm);
        let (_, second) = guided.next_speaking_chunk_with_timeline(&loaded4, &pcm);
        assert_eq!(&first[2..], &[(9, 1); 10]);
        assert_eq!(&second[..10], &[(9, 1); 10]);
        assert_eq!(&second[10..], &[(9, 2), (1, 1)]);
        // A closure *at* the next boundary should release the current
        // vowel one frame before it, retaining the contact on the next packet.
        plan[12] = 1;
        guided.reset();
        guided.push_planned_visemes(&plan);
        let (_, first) = guided.next_speaking_chunk_with_timeline(&loaded4, &pcm);
        let (_, second) = guided.next_speaking_chunk_with_timeline(&loaded4, &pcm);
        assert_eq!(first[11], (9, 2));
        assert_eq!(second[0], (1, 1));

        // With only an acoustic signal, sustain the vowel until an actual
        // release is audible rather than looping the attack and release.
        let mut drv5 = PackPlaybackDriver::default();
        let sustained = synth_stereo_sine(950.0, 0.25, 2_000);
        let feat = analyze_pcm_frame_48k_stereo(&sustained);
        let mut seq = Vec::new();
        for _ in 0..8 {
            seq.push(drv5.classify_frame_viseme_12_with_variant(feat, Some(feat), 5));
        }
        assert_eq!(&seq[1..4], &[(9, 0), (9, 1), (9, 2)]);
        assert_eq!(&seq[4..], &[(9, 2); 4]);
        assert_eq!(drv5.classify_frame_viseme_12_with_variant(feat, Some(AcousticFrame::default()), 5), (9, 4));

        // Regression test: multi-word sentence on 5-frame mini-GIF pack must NEVER deadlock on a
        // single viseme (like DD/EH) and must emit rich diverse active mouth shapes!
        let mut drv_sent = PackPlaybackDriver::default();
        drv_sent.push_text_hints("Hello! Watch how smoothly my lips stay synced while talking to you today.");
        let mut sent_visemes = Vec::new();
        let mut distinct = std::collections::HashSet::new();
        let freqs = [950.0f32, 320.0, 2600.0, 520.0, 1500.0, 5200.0, 880.0, 280.0];
        for step in 0..84usize {
            let amp = if step % 16 == 15 { 0.0 } else { 0.24 };
            let pcm = synth_stereo_sine(freqs[(step / 3) % freqs.len()], amp, 2_000);
            let f = analyze_pcm_frame_48k_stereo(&pcm);
            let (v, _) = drv_sent.classify_frame_viseme_12_with_variant(f, Some(f), 5);
            sent_visemes.push(v);
            if v > 0 {
                distinct.insert(v);
            }
        }
        assert!(
            distinct.len() >= 6,
            "expected >= 6 distinct active visemes across sentence, got {:?} in {sent_visemes:?}",
            distinct
        );
        let mut max_run = 0usize;
        let mut cur_run = 0usize;
        let mut last_v = 999usize;
        for &v in &sent_visemes {
            if v > 0 && v == last_v {
                cur_run += 1;
            } else {
                cur_run = 1;
                last_v = v;
            }
            max_run = max_run.max(cur_run);
        }
        assert!(
            max_run <= 10,
            "viseme deadlocked for {max_run} consecutive frames in {sent_visemes:?}"
        );

        delete_pack(&tmp, "pack_v1").unwrap();
        delete_pack(&tmp, "pack_v2").unwrap();
        delete_pack(&tmp, "pack_v3").unwrap();
        delete_pack(&tmp, "pack_v4").unwrap();
        assert!(list_packs(&tmp, "http://127.0.0.1:8080").is_empty());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn fft_cepstral_formant_and_global_viterbi_alignment_lock_pauses_and_vowels() {
        // 1) Verify 512-pt FFT + cepstral liftering accurately tracks F1/F2 & high-frequency hiss
        let low_oo = analyze_pcm_frame_48k_stereo(&synth_stereo_sine(310.0, 0.25, 2_000));
        let open_aa = analyze_pcm_frame_48k_stereo(&synth_stereo_sine(840.0, 0.25, 2_000));
        let hiss_ss = analyze_pcm_frame_48k_stereo(&synth_stereo_sine(5200.0, 0.20, 2_000));
        assert!(low_oo.f1_hz < 420.0 && low_oo.voicing > 0.7, "OO formant: {low_oo:?}");
        assert!(open_aa.f1_hz > 720.0 && open_aa.voicing > 0.7, "AA formant: {open_aa:?}");
        assert!(hiss_ss.b5_sibil > 0.7 && hiss_ss.centroid_hz > 4500.0, "SS centroid: {hiss_ss:?}");

        // 2) Synthesize a 3-chunk (36-frame = 1.5 s) utterance: "Hello! [0.5 s silence] Watch!"
        //    Chunk 0 (frames 0..12): "Hello" (mid EH + rounded OH/OO)
        //    Chunk 1 (frames 12..24): real 0.5 s silence pause
        //    Chunk 2 (frames 24..36): "Watch" (OO + wide AA + palatal CH 3200 Hz)
        let mut c0 = Vec::new();
        for f in 0..12 {
            let hz = if f < 4 { 560.0 } else if f < 9 { 480.0 } else { 310.0 };
            c0.extend_from_slice(&synth_stereo_sine(hz, 0.25, 2_000));
        }
        let c1 = vec![0u8; 96_000]; // 0.5 s exact silence!
        let mut c2 = Vec::new();
        for f in 0..12 {
            let hz = if f < 3 { 320.0 } else if f < 8 { 850.0 } else { 3200.0 };
            c2.extend_from_slice(&synth_stereo_sine(hz, 0.25, 2_000));
        }

        let mut drv = PackPlaybackDriver::default();
        drv.push_text_hints("Hello! Watch");
        let queued: [&[u8]; 3] = [&c0, &c1, &c2];
        assert!(drv.align_queued_chunks_globally(&queued, "Hello! Watch", 3));
        assert_eq!(drv.planned_visemes.len(), 36);

        let plan: Vec<u8> = drv.planned_visemes.iter().copied().collect();
        // Chunk 0 must contain Hello's rounded OH/OO (10/11)
        assert!(
            plan[0..12].iter().any(|&v| v == 10 || v == 11),
            "expected Hello rounded vowel in chunk 0, got {plan:?}"
        );
        // Middle of Chunk 1 (frames 13..22) must lock cleanly to silence (0)!
        let sil_mid = plan[13..22].iter().filter(|&&v| v == 0).count();
        assert!(
            sil_mid >= 7,
            "expected Viterbi to lock middle pause to sil(0), got {sil_mid}/9 in {:?}",
            &plan[12..24]
        );
        // Chunk 2 must align Watch's wide open AA (9) and palatal CH (6)!
        assert!(
            plan[24..36].contains(&9) && plan[24..36].contains(&6),
            "expected Watch AA(9) + CH(6) in chunk 2, got {:?}",
            &plan[24..36]
        );
    }
}
