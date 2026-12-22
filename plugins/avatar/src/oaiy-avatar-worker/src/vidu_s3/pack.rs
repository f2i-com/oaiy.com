//! Zero-GPU Avatar Pack baking (`OAIYAVP2`), C1 seamless idle-loop blending,
//! 12-viseme phonetic calibration synthesis, automatic mouth-region discovery,
//! visually-diverse 12-viseme exemplar selection, and color-matched lower-face compositing.
//!
//! All heavy pixel work and parallel JPEG encoding happen once during baking inside
//! `oaiy-media`, producing a compact binary frame bank (`frames.bin`, ~8-14 MB) that
//! std-only `oaiy-studio` streams at 24 fps with **0% GPU** and **<0.5% CPU**.

use candle_core::Result;
use std::f32::consts::PI;
use std::path::Path;

pub const PACK_MAGIC_V1: &[u8; 8] = b"OAIYAVP1";
pub const PACK_MAGIC_V2: &[u8; 8] = b"OAIYAVP2";
pub const PACK_MAGIC_V3: &[u8; 8] = b"OAIYAVP3";
pub const PACK_MAGIC_V4: &[u8; 8] = b"OAIYAVP4";
pub const PACK_MAGIC: &[u8; 8] = PACK_MAGIC_V2;
pub const PACK_CODEC_JPEG: u32 = 0;
pub const PACK_CODEC_WEBP: u32 = 1;
/// Lossy/alpha RGBA WebP (`image/webp` with per-frame transparent alpha channel for changeable backgrounds!).
pub const PACK_CODEC_WEBP_ALPHA: u32 = 2;
/// Neutral mid-slate studio backdrop used when pre-compositing a BiRefNet cutout before baking so
/// diffusion has zero background clutter and per-frame hair-edge matte extraction is halo-free.
pub const NEUTRAL_MATTE_BG: [u8; 3] = [138, 146, 156];
pub const DEFAULT_SWAY_POSES: usize = 4;
/// Contiguous real video frames per phoneme mini-GIF clip in `OAIYAVP4` (`[t-2, t-1, t, t+1, t+2]` = 200 ms @ 25 fps).
pub const GIF_FRAMES_PER_VISEME: usize = 5;
/// Number of distinct natural mouth variants baked per active viseme in `OAIYAVP3`:
/// - `0`: subtle / transition-in / quiet co-articulation shape
/// - `1`: natural everyday conversational core shape
/// - `2`: context-alt / secondary natural variation (prevents robotic single-stamp repetition)
pub const VARIANTS_PER_VISEME: usize = 3;

/// Full 12-viseme articulatory mouth bank (aligned with MPEG-4 / ARKit / English phoneme classes):
/// - `0`:  `sil` — Resting closed mouth (reuses the animated idle loops directly)
/// - `1`:  `PP`  — Pressed bilabial (`P, B, M`)
/// - `2`:  `FF`  — Labiodental (`F, V` — upper teeth on lower lip)
/// - `3`:  `TH`  — Dental (`TH, DH, L` — slight narrow opening, tongue/teeth)
/// - `4`:  `DD`  — Alveolar (`T, D, N` — relaxed small parting)
/// - `5`:  `SS`  — Sibilant (`S, Z` — crisp narrow horizontal teeth gap)
/// - `6`:  `CH`  — Postalveolar (`SH, ZH, CH, JH` — slightly flared/square lips)
/// - `7`:  `IY`  — Spread bright vowel (`EE, IH, Y` — wide corners, narrow vertical gap)
/// - `8`:  `EH`  — Mid-front / neutral vowel (`EH, AE, ER, UH` — medium jaw drop)
/// - `9`:  `AA`  — Wide open vowel (`AA, AH, AY` — fullest jaw drop, dark cavity)
/// - `10`: `OH`  — Rounded oval vowel (`OH, AO, AW, OY` — tall rounded opening)
/// - `11`: `OO`  — Tight puckered vowel/glide (`OO, UW, W, R` — pursed forward lips)
pub const VISEME_COUNT: usize = 12;
pub const VISEME_NAMES: [&str; VISEME_COUNT] = [
    "sil", "PP", "FF", "TH", "DD", "SS", "CH", "IY", "EH", "AA", "OH", "OO",
];

fn err(msg: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(msg.into())
}

/// Stabilize per-frame global illumination against `head_rgb` using the outer frame border
/// (keeping the center face completely unbiased), then apply dual-sided C1 smoothstep closure
/// (gentle 3-frame head ease-in + `blend_frames` tail ease-out landing identically on `head_rgb`).
///
/// This eliminates both wrap-around jump AND any subtle brightness pop when transitioning
/// between distinct idle loops (`Loop 0 -> Loop 1 -> Loop 2 -> Loop 3`).
pub fn blend_seamless_loop_tail(frames: &mut [Vec<u8>], head_rgb: &[u8], blend_frames: usize) {
    let n = frames.len();
    if n < 4 || head_rgb.is_empty() {
        return;
    }

    // 1) Gentle outer-border illumination stabilization (prevents subtle diffusion exposure drift
    //    between the middle of a 2-second loop and `head_rgb`, capped at ±6 RGB units).
    let n_px = head_rgb.len() / 3;
    if n_px >= 64 {
        let step = (n_px / 256).max(1);
        let mut hr_s = 0.0f64;
        let mut hg_s = 0.0f64;
        let mut hb_s = 0.0f64;
        let mut ref_cnt = 0usize;
        // Sample first 12% + last 12% of pixels (top/bottom edges away from face center).
        let band = (n_px * 12) / 100;
        for idx in (0..band).step_by(step).chain((n_px - band..n_px).step_by(step)) {
            let p = idx * 3;
            hr_s += head_rgb[p] as f64;
            hg_s += head_rgb[p + 1] as f64;
            hb_s += head_rgb[p + 2] as f64;
            ref_cnt += 1;
        }
        if ref_cnt > 8 {
            let inv = 1.0 / ref_cnt as f64;
            let (hr_m, hg_m, hb_m) = (hr_s * inv, hg_s * inv, hb_s * inv);
            for frame in frames.iter_mut() {
                if frame.len() != head_rgb.len() {
                    continue;
                }
                let mut fr_s = 0.0f64;
                let mut fg_s = 0.0f64;
                let mut fb_s = 0.0f64;
                for idx in (0..band).step_by(step).chain((n_px - band..n_px).step_by(step)) {
                    let p = idx * 3;
                    fr_s += frame[p] as f64;
                    fg_s += frame[p + 1] as f64;
                    fb_s += frame[p + 2] as f64;
                }
                let dr = ((hr_m - fr_s * inv) * 0.65).clamp(-6.0, 6.0) as f32;
                let dg = ((hg_m - fg_s * inv) * 0.65).clamp(-6.0, 6.0) as f32;
                let db = ((hb_m - fb_s * inv) * 0.65).clamp(-6.0, 6.0) as f32;
                if dr.abs() > 0.35 || dg.abs() > 0.35 || db.abs() > 0.35 {
                    for px in frame.chunks_exact_mut(3) {
                        px[0] = (px[0] as f32 + dr).round().clamp(0.0, 255.0) as u8;
                        px[1] = (px[1] as f32 + dg).round().clamp(0.0, 255.0) as u8;
                        px[2] = (px[2] as f32 + db).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
    }

    // 2) Smooth 4-frame ease-in from `head_rgb` so frame 0 connects identically after any previous
    //    loop's final frame (`head_rgb`) while preserving natural movement from frame 4 onward.
    let head_ease = 4usize.min(n / 5);
    for k in 0..head_ease {
        let frame = &mut frames[k];
        if frame.len() != head_rgb.len() {
            continue;
        }
        // Frame 0 starts strongly anchored near `head_rgb` (alpha 0.72 -> 0.42 -> 0.18 -> 0.05).
        let t = (k + 1) as f32 / (head_ease + 1) as f32;
        let alpha_head = 0.85 * (1.0 - t) * (1.0 - t);
        let inv = 1.0 - alpha_head;
        for (dst, &ref_px) in frame.iter_mut().zip(head_rgb.iter()) {
            let v = (*dst as f32) * inv + (ref_px as f32) * alpha_head;
            *dst = v.round().clamp(0.0, 255.0) as u8;
        }
    }

    // 3) Smooth C2 quintic-cosine tail closure landing identically on `head_rgb` at the final frame.
    let k_total = blend_frames.clamp(2, n / 2);
    let start = n - k_total;
    for k in 0..k_total {
        let frame = &mut frames[start + k];
        if frame.len() != head_rgb.len() {
            continue;
        }
        let t = (k + 1) as f32 / k_total as f32;
        let alpha = 0.5 - 0.5 * (PI * t).cos();
        let inv = 1.0 - alpha;
        for (dst, &ref_px) in frame.iter_mut().zip(head_rgb.iter()) {
            let v = (*dst as f32) * inv + (ref_px as f32) * alpha;
            *dst = v.round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// 6-band Bark/Formant + ZCR + voicing acoustic features extracted from one 1/24 s
/// (`2,000`-sample @ 48 kHz) audio window.
/// Matches the exact filter bank used in `oaiy-studio`'s real-time 12-viseme lip-sync driver.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameAudioFeatures {
    pub rms: f32,
    /// Sub-350 Hz (fundamental, bilabial murmur, low F1 for `IY`/`OO`).
    pub b0_sub: f32,
    /// 350–700 Hz (rounded `OH` & mid `EH` F1).
    pub b1_f1_lo: f32,
    /// 700–1200 Hz (wide open `AA` F1 & rounded `OH`/`OO` F2).
    pub b2_f1_hi: f32,
    /// 1200–2200 Hz (mid-front `EH`, dental `TH`, alveolar `DD` F2).
    pub b3_f2_mid: f32,
    /// 2200–4000 Hz (bright spread `IY` F2 & postalveolar `CH/SH` energy).
    pub b4_f2_hi: f32,
    /// >4000 Hz (crisp sibilant `SS/Z` & labiodental `FF/V` friction).
    pub b5_sibil: f32,
    /// Legacy 3-band summaries for quick readability/tests.
    pub low_ratio: f32,
    pub mid_ratio: f32,
    pub high_ratio: f32,
    pub zcr: f32,
    /// Approximate spectral centroid in [0..1] (normalized to ~6 kHz).
    pub centroid: f32,
}

/// Unity-gain RBJ 2-pole biquad bandpass filter for crisp formant/fricative separation.
#[derive(Clone, Copy)]
struct BandpassBiquad {
    b0: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl BandpassBiquad {
    fn new(fc: f32, q: f32, sr: f32) -> Self {
        let w0 = 2.0 * PI * fc / sr;
        let alpha = w0.sin() / (2.0 * q);
        let norm = 1.0 / (1.0 + alpha);
        Self {
            b0: alpha * norm,
            a1: -2.0 * w0.cos() * norm,
            a2: (1.0 - alpha) * norm,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    #[inline]
    fn step(&mut self, x: f32) -> f32 {
        let y = self.b0 * (x - self.x2) - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Analyze one mono 48 kHz audio frame into 6 unity-gain biquad formant/fricative bands + ZCR + centroid.
pub fn analyze_audio_frame_48k(mono: &[f32]) -> FrameAudioFeatures {
    if mono.is_empty() {
        return FrameAudioFeatures::default();
    }
    let mut bp = [
        BandpassBiquad::new(240.0, 1.0, 48_000.0),
        BandpassBiquad::new(500.0, 1.1, 48_000.0),
        BandpassBiquad::new(880.0, 1.0, 48_000.0),
        BandpassBiquad::new(1680.0, 1.1, 48_000.0),
        BandpassBiquad::new(2950.0, 1.2, 48_000.0),
        BandpassBiquad::new(5600.0, 1.0, 48_000.0),
    ];

    let mut e_tot = 0.0f64;
    let mut e = [0.0f64; 6];
    let mut zc = 0usize;
    let mut prev = mono[0];

    for &x in mono {
        e_tot += (x as f64) * (x as f64);
        // Mild vocal-tract pre-emphasis flattens glottal -6 dB/oct rolloff so F1/F2/F3 formants
        // stand out cleanly on real human speech while pure tones still map 100% to their band.
        let x_pe = x - 0.65 * prev;
        for b in 0..6 {
            let y = bp[b].step(x_pe) as f64;
            e[b] += y * y;
        }
        if (x >= 0.0) != (prev >= 0.0) && (x - prev).abs() > 0.002 {
            zc += 1;
        }
        prev = x;
    }

    let n = mono.len() as f64;
    let rms = (e_tot / n).sqrt() as f32;
    let sum = e.iter().sum::<f64>().max(1e-12);
    let r = [
        (e[0] / sum) as f32,
        (e[1] / sum) as f32,
        (e[2] / sum) as f32,
        (e[3] / sum) as f32,
        (e[4] / sum) as f32,
        (e[5] / sum) as f32,
    ];
    let centroid = ((r[0] * 0.24 + r[1] * 0.52 + r[2] * 0.96 + r[3] * 1.68 + r[4] * 2.95 + r[5] * 5.60) / 5.60)
        .clamp(0.0, 1.0);
    FrameAudioFeatures {
        rms,
        b0_sub: r[0],
        b1_f1_lo: r[1],
        b2_f1_hi: r[2],
        b3_f2_mid: r[3],
        b4_f2_hi: r[4],
        b5_sibil: r[5],
        low_ratio: r[0] + r[1],
        mid_ratio: r[2] + r[3],
        high_ratio: r[4] + r[5],
        zcr: (zc as f64 / n) as f32,
        centroid,
    }
}

/// Pure-Rust formant + consonant calibration speech (`48 kHz` stereo f32, `num_bursts * 1.0 s`).
/// Automatic fallback when Qwen3-TTS calibration audio is unavailable.
/// Covers all 12 articulatory viseme classes across 5 distinct 1-second phonetic bursts:
/// `sil`, `PP`, `FF`, `TH`, `DD`, `SS`, `CH`, `IY`, `EH`, `AA`, `OH`, `OO`.
pub fn synthesize_calibration_speech_48k(num_bursts: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
    let sr = 48_000.0f32;
    let burst_samples = 48_000usize;

    #[derive(Clone, Copy)]
    struct Seg {
        dur: f32,
        f1: f32,
        f2: f32,
        f3: f32,
        voiced: f32,
        noise: f32,
        noise_hp: f32,
        f0_a: f32,
        f0_b: f32,
    }

    let templates: [&[Seg]; 5] = [
        // Burst 0: Bilabial murmur PP (/m/-/b/) -> Wide AA (/a/) -> Bilabial PP -> Wide AA -> Mid EH
        &[
            Seg { dur: 0.10, f1: 260.0, f2: 950.0, f3: 2200.0, voiced: 0.28, noise: 0.0, noise_hp: 0.5, f0_a: 140.0, f0_b: 145.0 },
            Seg { dur: 0.05, f1: 300.0, f2: 1000.0, f3: 2400.0, voiced: 0.0, noise: 0.0, noise_hp: 0.5, f0_a: 145.0, f0_b: 145.0 },
            Seg { dur: 0.25, f1: 780.0, f2: 1200.0, f3: 2600.0, voiced: 0.90, noise: 0.02, noise_hp: 0.7, f0_a: 150.0, f0_b: 175.0 },
            Seg { dur: 0.12, f1: 250.0, f2: 900.0, f3: 2150.0, voiced: 0.25, noise: 0.0, noise_hp: 0.5, f0_a: 150.0, f0_b: 140.0 },
            Seg { dur: 0.22, f1: 750.0, f2: 1240.0, f3: 2580.0, voiced: 0.92, noise: 0.02, noise_hp: 0.7, f0_a: 168.0, f0_b: 142.0 },
            Seg { dur: 0.18, f1: 560.0, f2: 1820.0, f3: 2550.0, voiced: 0.72, noise: 0.02, noise_hp: 0.7, f0_a: 148.0, f0_b: 136.0 },
            Seg { dur: 0.08, f1: 300.0, f2: 1000.0, f3: 2400.0, voiced: 0.0, noise: 0.0, noise_hp: 0.5, f0_a: 136.0, f0_b: 136.0 },
        ],
        // Burst 1: Sibilant SS (/s/) -> Spread IY (/i/) -> Postalveolar CH (/sh/) -> Spread IY -> Alveolar DD
        &[
            Seg { dur: 0.16, f1: 420.0, f2: 3200.0, f3: 5600.0, voiced: 0.0, noise: 0.44, noise_hp: 0.92, f0_a: 155.0, f0_b: 155.0 },
            Seg { dur: 0.22, f1: 280.0, f2: 2380.0, f3: 3100.0, voiced: 0.80, noise: 0.02, noise_hp: 0.8, f0_a: 155.0, f0_b: 178.0 },
            Seg { dur: 0.16, f1: 480.0, f2: 2350.0, f3: 3100.0, voiced: 0.0, noise: 0.42, noise_hp: 0.74, f0_a: 160.0, f0_b: 160.0 },
            Seg { dur: 0.20, f1: 300.0, f2: 2320.0, f3: 3050.0, voiced: 0.76, noise: 0.02, noise_hp: 0.8, f0_a: 172.0, f0_b: 152.0 },
            Seg { dur: 0.18, f1: 430.0, f2: 1680.0, f3: 2650.0, voiced: 0.52, noise: 0.14, noise_hp: 0.82, f0_a: 150.0, f0_b: 140.0 },
            Seg { dur: 0.08, f1: 300.0, f2: 1000.0, f3: 2400.0, voiced: 0.0, noise: 0.0, noise_hp: 0.5, f0_a: 140.0, f0_b: 140.0 },
        ],
        // Burst 2: Rounded OH (/o/) -> Puckered OO (/u/) -> silence -> Rounded OH -> Tight OO (/w/)
        &[
            Seg { dur: 0.08, f1: 300.0, f2: 900.0, f3: 2400.0, voiced: 0.0, noise: 0.0, noise_hp: 0.5, f0_a: 140.0, f0_b: 140.0 },
            Seg { dur: 0.26, f1: 500.0, f2: 880.0, f3: 2450.0, voiced: 0.84, noise: 0.01, noise_hp: 0.5, f0_a: 140.0, f0_b: 165.0 },
            Seg { dur: 0.24, f1: 300.0, f2: 720.0, f3: 2280.0, voiced: 0.78, noise: 0.01, noise_hp: 0.5, f0_a: 165.0, f0_b: 145.0 },
            Seg { dur: 0.08, f1: 300.0, f2: 900.0, f3: 2400.0, voiced: 0.0, noise: 0.0, noise_hp: 0.5, f0_a: 145.0, f0_b: 145.0 },
            Seg { dur: 0.18, f1: 520.0, f2: 920.0, f3: 2480.0, voiced: 0.86, noise: 0.01, noise_hp: 0.5, f0_a: 160.0, f0_b: 142.0 },
            Seg { dur: 0.16, f1: 290.0, f2: 680.0, f3: 2250.0, voiced: 0.72, noise: 0.01, noise_hp: 0.5, f0_a: 142.0, f0_b: 132.0 },
        ],
        // Burst 3: Labiodental FF (/f/-/v/) -> Mid EH -> Dental TH (/th/) -> Wide AA -> Sibilant SS
        &[
            Seg { dur: 0.16, f1: 620.0, f2: 1950.0, f3: 4400.0, voiced: 0.12, noise: 0.32, noise_hp: 0.86, f0_a: 148.0, f0_b: 148.0 },
            Seg { dur: 0.22, f1: 580.0, f2: 1800.0, f3: 2560.0, voiced: 0.80, noise: 0.02, noise_hp: 0.7, f0_a: 148.0, f0_b: 168.0 },
            Seg { dur: 0.16, f1: 480.0, f2: 1600.0, f3: 3600.0, voiced: 0.22, noise: 0.26, noise_hp: 0.80, f0_a: 155.0, f0_b: 150.0 },
            Seg { dur: 0.22, f1: 760.0, f2: 1180.0, f3: 2600.0, voiced: 0.88, noise: 0.02, noise_hp: 0.7, f0_a: 166.0, f0_b: 145.0 },
            Seg { dur: 0.16, f1: 450.0, f2: 3000.0, f3: 5400.0, voiced: 0.0, noise: 0.40, noise_hp: 0.92, f0_a: 150.0, f0_b: 150.0 },
            Seg { dur: 0.08, f1: 300.0, f2: 1000.0, f3: 2400.0, voiced: 0.0, noise: 0.0, noise_hp: 0.5, f0_a: 135.0, f0_b: 135.0 },
        ],
        // Burst 4: Alveolar DD (/t/-/d/-/n/) -> Postalveolar CH (/ch/) -> Labiodental FF -> Mid EH -> Tight OO
        &[
            Seg { dur: 0.14, f1: 420.0, f2: 1750.0, f3: 2700.0, voiced: 0.45, noise: 0.16, noise_hp: 0.84, f0_a: 152.0, f0_b: 158.0 },
            Seg { dur: 0.16, f1: 500.0, f2: 2400.0, f3: 3150.0, voiced: 0.10, noise: 0.44, noise_hp: 0.74, f0_a: 158.0, f0_b: 152.0 },
            Seg { dur: 0.16, f1: 580.0, f2: 1900.0, f3: 4500.0, voiced: 0.18, noise: 0.30, noise_hp: 0.88, f0_a: 150.0, f0_b: 148.0 },
            Seg { dur: 0.22, f1: 550.0, f2: 1850.0, f3: 2580.0, voiced: 0.78, noise: 0.02, noise_hp: 0.7, f0_a: 152.0, f0_b: 168.0 },
            Seg { dur: 0.22, f1: 310.0, f2: 740.0, f3: 2300.0, voiced: 0.76, noise: 0.01, noise_hp: 0.5, f0_a: 162.0, f0_b: 138.0 },
            Seg { dur: 0.10, f1: 260.0, f2: 920.0, f3: 2200.0, voiced: 0.20, noise: 0.0, noise_hp: 0.5, f0_a: 138.0, f0_b: 132.0 },
        ],
    ];

    struct Resonator {
        y1: f32,
        y2: f32,
    }
    impl Resonator {
        fn new() -> Self {
            Self { y1: 0.0, y2: 0.0 }
        }
        fn step(&mut self, x: f32, freq: f32, bw: f32, sr: f32) -> f32 {
            let r = (-PI * bw / sr).exp();
            let a1 = -2.0 * r * (2.0 * PI * freq / sr).cos();
            let a2 = r * r;
            let gain = (1.0 - r) * (1.0 - a2).max(0.05).sqrt();
            let y = gain * x - a1 * self.y1 - a2 * self.y2;
            self.y2 = self.y1;
            self.y1 = y;
            y
        }
    }

    let mut out = Vec::with_capacity(num_bursts);
    let mut rng: u64 = 0x517cc1b7_27220a95;
    let mut next_noise = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    };

    for b in 0..num_bursts {
        let segs = templates[b % templates.len()];
        let mut mono = vec![0.0f32; burst_samples];
        let mut r1 = Resonator::new();
        let mut r2 = Resonator::new();
        let mut r3 = Resonator::new();
        let mut phase = 0.0f32;
        let mut prev_glot = 0.0f32;
        let mut prev_n = 0.0f32;
        let mut cursor = 0usize;

        for seg in segs {
            let len = ((seg.dur * sr).round() as usize).min(burst_samples.saturating_sub(cursor));
            for i in 0..len {
                let u = i as f32 / len.max(1) as f32;
                let ramp = (0.014 * sr).min(len as f32 * 0.35).max(1.0);
                let env = if (i as f32) < ramp {
                    0.5 - 0.5 * (PI * (i as f32) / ramp).cos()
                } else if (len - 1 - i) as f32 <= ramp {
                    0.5 - 0.5 * (PI * ((len - 1 - i) as f32) / ramp).cos()
                } else {
                    1.0
                };
                let f0 = seg.f0_a + (seg.f0_b - seg.f0_a) * u;
                phase = (phase + f0 / sr).fract();
                let glot_raw = if phase < 0.42 {
                    (PI * phase / 0.42).sin()
                } else if phase < 0.55 {
                    -0.35 * (PI * (phase - 0.42) / 0.13).sin()
                } else {
                    0.0
                };
                // First-order lip radiation (+6 dB/oct) excites vocal-tract formants F1/F2/F3 naturally.
                let glot = (glot_raw - 0.85 * prev_glot) * 2.4;
                prev_glot = glot_raw;
                let wn = next_noise();
                let hp_n = wn - seg.noise_hp * prev_n;
                prev_n = wn;

                let src = seg.voiced * glot + seg.noise * hp_n;
                let y = 0.55 * r1.step(src, seg.f1, 95.0, sr)
                    + 0.32 * r2.step(src, seg.f2, 135.0, sr)
                    + 0.16 * r3.step(src, seg.f3, 220.0, sr)
                    + 0.24 * seg.noise * hp_n;
                mono[cursor + i] = (y * env * 1.45).clamp(-0.92, 0.92);
            }
            cursor += len;
        }
        out.push((mono.clone(), mono));
    }
    out
}

/// Automatically located mouth + lower-face compositing ellipse in pixel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct MouthBox {
    pub cx: f32,
    pub cy: f32,
    pub rx: f32,
    pub ry: f32,
}

fn sampled_mean_luma(rgb: &[u8]) -> f32 {
    if rgb.len() < 3 {
        return 0.0;
    }
    let pixels = rgb.len() / 3;
    let step = (pixels / 256).max(1);
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for p in (0..pixels).step_by(step) {
        let i = p * 3;
        sum += 0.299 * rgb[i] as f64 + 0.587 * rgb[i + 1] as f64 + 0.114 * rgb[i + 2] as f64;
        cnt += 1;
    }
    (sum / cnt.max(1) as f64) as f32
}

/// Automatically discover the avatar's mouth region by correlating per-cell median pixel delta
/// (against resting `head_rgb`) with speech audio loudness across the baked speaking bursts.
pub fn detect_mouth_box(
    head_rgb: &[u8],
    speaking_frames: &[Vec<u8>],
    audio_feats: &[FrameAudioFeatures],
    width: usize,
    height: usize,
) -> MouthBox {
    let min_dim = width.min(height) as f32;
    let default_box = MouthBox {
        cx: width as f32 * 0.50,
        cy: height as f32 * 0.56,
        rx: (min_dim * 0.155).clamp(20.0, width as f32 * 0.23),
        ry: (min_dim * 0.135).clamp(18.0, height as f32 * 0.23),
    };
    if speaking_frames.len() < 12 || speaking_frames.len() != audio_feats.len() || head_rgb.len() != width * height * 3 {
        return default_box;
    }
    let head_luma = sampled_mean_luma(head_rgb);

    let mut rms_sorted: Vec<f32> = audio_feats.iter().map(|f| f.rms).collect();
    rms_sorted.sort_by(|a, b| a.total_cmp(b));
    let q_low = rms_sorted[(rms_sorted.len() * 25) / 100];
    let q_high = rms_sorted[(rms_sorted.len() * 55) / 100];

    const GRID: usize = 24;
    let mut loud_vals: Vec<Vec<f32>> = vec![Vec::new(); GRID * GRID];
    let mut quiet_sum = vec![0.0f64; GRID * GRID];
    let mut quiet_n = 0usize;
    // Track warm skin/lip presence during loud speech too so hallucinated gray/dark props
    // (like a studio microphone near the cheek) are cleanly rejected!
    let mut loud_warm_sum = vec![0.0f64; GRID * GRID];
    let mut loud_warm_den = vec![0u32; GRID * GRID];

    let stride_x = (width / 120).max(1);
    let stride_y = (height / 120).max(1);

    for (frame, feat) in speaking_frames.iter().zip(audio_feats.iter()) {
        if frame.len() != head_rgb.len() {
            continue;
        }
        if head_luma > 25.0 && sampled_mean_luma(frame) < 8.0 {
            continue;
        }
        let is_loud = feat.rms >= q_high && feat.rms > 0.02;
        let is_quiet = feat.rms <= q_low;
        if !is_loud && !is_quiet {
            continue;
        }
        let mut cell_sum = vec![0.0f32; GRID * GRID];
        let mut cell_cnt = vec![0u32; GRID * GRID];
        for y in (0..height).step_by(stride_y) {
            let gy = (y * GRID / height).min(GRID - 1);
            let row_off = y * width * 3;
            for x in (0..width).step_by(stride_x) {
                let gx = (x * GRID / width).min(GRID - 1);
                let idx = row_off + x * 3;
                let dr = (frame[idx] as i32 - head_rgb[idx] as i32).abs();
                let dg = (frame[idx + 1] as i32 - head_rgb[idx + 1] as i32).abs();
                let db = (frame[idx + 2] as i32 - head_rgb[idx + 2] as i32).abs();
                let gi = gy * GRID + gx;
                cell_sum[gi] += (dr + dg + db) as f32 / 3.0;
                cell_cnt[gi] += 1;
                if is_loud {
                    let (r, g, b) = (frame[idx] as i32, frame[idx + 1] as i32, frame[idx + 2] as i32);
                    if r > 45 && r > g && r > b + 6 {
                        loud_warm_sum[gi] += 1.0;
                    }
                    loud_warm_den[gi] += 1;
                }
            }
        }
        if is_loud {
            for gi in 0..GRID * GRID {
                let avg = if cell_cnt[gi] > 0 { cell_sum[gi] / cell_cnt[gi] as f32 } else { 0.0 };
                loud_vals[gi].push(avg);
            }
        } else {
            quiet_n += 1;
            for gi in 0..GRID * GRID {
                let avg = if cell_cnt[gi] > 0 { cell_sum[gi] / cell_cnt[gi] as f32 } else { 0.0 };
                quiet_sum[gi] += avg as f64;
            }
        }
    }

    if loud_vals[0].is_empty() {
        return default_box;
    }
    let mut raw_score = vec![0.0f64; GRID * GRID];
    for gi in 0..GRID * GRID {
        let v = &mut loud_vals[gi];
        v.sort_by(|a, b| a.total_cmp(b));
        let med_loud = v[v.len() / 2] as f64;
        let quiet_avg = if quiet_n > 0 { quiet_sum[gi] / quiet_n as f64 } else { 0.0 };
        raw_score[gi] = (med_loud - 0.75 * quiet_avg).max(0.0);
    }

    // Skin/lip warm-pixel prior from `head_rgb`: rejects hallucinated background objects (like
    // dark studio mics/shadows on neutral backgrounds) while remaining 1.0 on grayscale tests.
    let mut cell_warm = vec![0.0f64; GRID * GRID];
    let mut cell_warm_n = vec![0u32; GRID * GRID];
    for y in (0..height).step_by(stride_y) {
        let gy = (y * GRID / height).min(GRID - 1);
        let row_off = y * width * 3;
        for x in (0..width).step_by(stride_x) {
            let gx = (x * GRID / width).min(GRID - 1);
            let idx = row_off + x * 3;
            let (r, g, b) = (head_rgb[idx] as i32, head_rgb[idx + 1] as i32, head_rgb[idx + 2] as i32);
            let gi = gy * GRID + gx;
            if r > 55 && r > g && r > b + 8 {
                cell_warm[gi] += 1.0;
            }
            cell_warm_n[gi] += 1;
        }
    }
    let has_color_skin = cell_warm.iter().sum::<f64>() >= 12.0;

    let mut best_val = 0.0f64;
    let mut best_gx = GRID / 2;
    let mut best_gy = (GRID * 53) / 100;
    // Stay tightly centered horizontally on the nose/mouth axis (`0.42..0.58`) and strictly below
    // the eyes/upper cheeks (`y >= 0.46`) and above the collar (`y <= 0.66`), so cheek motion,
    // blinks, or peripheral props can never pull the mouth box off the lips!
    let x_min = (GRID * 42) / 100;
    let x_max = (GRID * 58) / 100;
    let y_min = (GRID * 46) / 100;
    let y_max = (GRID * 66) / 100;

    for gy in y_min..y_max {
        for gx in x_min..x_max {
            let mut s = 0.0;
            let mut warm_acc = 0.0;
            let mut warm_den = 0.0;
            let mut loud_warm_acc = 0.0;
            let mut loud_warm_cnt = 0.0;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let ny = (gy as i32 + dy).clamp(y_min as i32, (y_max - 1) as i32) as usize;
                    let nx = (gx as i32 + dx).clamp(x_min as i32, (x_max - 1) as i32) as usize;
                    let ni = ny * GRID + nx;
                    s += raw_score[ni];
                    warm_acc += cell_warm[ni];
                    warm_den += cell_warm_n[ni] as f64;
                    loud_warm_acc += loud_warm_sum[ni];
                    loud_warm_cnt += loud_warm_den[ni] as f64;
                }
            }
            let fx = (gx as f64 + 0.5) / GRID as f64;
            let fy = (gy as f64 + 0.5) / GRID as f64;
            let prior = (1.0 - 3.20 * (fx - 0.5).powi(2) - 0.70 * (fy - 0.54).powi(2)).max(0.25);
            let skin_w = if has_color_skin && warm_den > 0.0 {
                let head_frac = warm_acc / warm_den;
                let loud_frac = if loud_warm_cnt > 0.0 { loud_warm_acc / loud_warm_cnt } else { head_frac };
                let both = head_frac.min(loud_frac * 1.15);
                0.10 + 0.90 * (both * 2.5).min(1.0)
            } else {
                1.0
            };
            let val = s * prior * skin_w;
            if val > best_val {
                best_val = val;
                best_gx = gx;
                best_gy = gy;
            }
        }
    }

    if best_val <= 0.5 {
        return default_box;
    }

    let mut wx = 0.0f64;
    let mut wy = 0.0f64;
    let mut wsum = 0.0f64;
    for dy in -1i32..=1 {
        for dx in -1i32..=1 {
            let ny = (best_gy as i32 + dy).clamp(y_min as i32, (y_max - 1) as i32) as usize;
            let nx = (best_gx as i32 + dx).clamp(x_min as i32, (x_max - 1) as i32) as usize;
            let w = raw_score[ny * GRID + nx].max(0.0);
            wx += (nx as f64 + 0.5) * w;
            wy += (ny as f64 + 0.5) * w;
            wsum += w;
        }
    }
    let cx = if wsum > 0.0 {
        ((wx / wsum) / GRID as f64) as f32 * width as f32
    } else {
        ((best_gx as f32 + 0.5) / GRID as f32) * width as f32
    };
    let cy = if wsum > 0.0 {
        ((wy / wsum) / GRID as f64) as f32 * height as f32
    } else {
        ((best_gy as f32 + 0.5) / GRID as f32) * height as f32
    };

    MouthBox {
        cx: cx.clamp(width as f32 * 0.42, width as f32 * 0.58),
        // Offset composite anchor slightly below the lip line (+0.015 H) and pair with asymmetric
        // downward jaw extension in `composite_viseme_onto_base` so chin & jaw move with the lips!
        cy: (cy + height as f32 * 0.015).clamp(height as f32 * 0.47, height as f32 * 0.66),
        rx: (min_dim * 0.148).clamp(18.0, width as f32 * 0.22),
        ry: (min_dim * 0.125).clamp(15.0, height as f32 * 0.20),
    }
}

#[derive(Clone, Debug)]
struct FrameVisualMetrics {
    mouth_delta: f32,
    mouth_dark: f32,
    mouth_bright: f32,
    mouth_aspect: f32,
    vert_extent: f32,
    /// True horizontal span of dark oral cavity pixels (`dark > 18 && fluma < 108`), immune to
    /// lip-corner pursing motion! Large for wide `AA`/`EH`, small for compact pursed `OO`.
    cav_w: f32,
    /// True vertical span of dark oral cavity pixels.
    cav_h: f32,
    /// True width / height aspect ratio of the dark oral cavity opening.
    cav_aspect: f32,
    /// Fraction of mouth ROI pixels that are inside the dark oral cavity (`0..1`).
    cav_area: f32,
    /// Aligned inner-eye pupil brightening vs open-eyed anchor (`0..7` open, `14..28+` blinking).
    pupil_brighten: f32,
    head_diff: f32,
    /// Excess chromatic saturation drift inside the mouth box relative to `head_rgb` (penalizes
    /// over-saturated neon/pink lip artifacts from long autoregressive diffusion chains).
    sat_drift: f32,
    /// Downsampled 12x8 grayscale mouth ROI signature for visual diversity scoring.
    roi_sig: Vec<f32>,
}

/// Extract the darkest 12.5% pixels (pupils & iris cores) inside the inner eye sockets
/// (`x ∈ [41%..59%]`, `y ∈ [29%..41%]`) of the open-eyed anchor portrait `head_rgb`.
fn extract_pupil_dark_points(head_rgb: &[u8], width: usize, height: usize) -> Vec<(f32, usize, usize)> {
    if width < 24 || height < 24 || head_rgb.len() != width * height * 3 {
        return Vec::new();
    }
    let ex0 = (width * 41) / 100;
    let ex1 = ((width * 59) / 100).max(ex0 + 2);
    let ey0 = (height * 29) / 100;
    let ey1 = ((height * 41) / 100).max(ey0 + 2);
    let mut pts = Vec::with_capacity((ex1 - ex0) * (ey1 - ey0));
    for y in ey0..ey1 {
        let row = y * width * 3;
        for x in ex0..ex1 {
            let i = row + x * 3;
            let l = 0.299 * head_rgb[i] as f32 + 0.587 * head_rgb[i + 1] as f32 + 0.114 * head_rgb[i + 2] as f32;
            pts.push((l, x, y));
        }
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let keep = (pts.len() / 8).clamp(24, 240).min(pts.len());
    pts.truncate(keep);
    pts
}

/// Measure aligned pupil brightening (`0..255`) between `frame_rgb` and `head_rgb`'s darkest
/// inner-eye pixels across `dx, dy ∈ -5..=5`. Open swaying eyes score `~0..7.5`; closed/blinking
/// pale eyelids covering dark pupils jump to `~15..28+`!
fn measure_aligned_pupil_brighten(
    frame_rgb: &[u8],
    width: usize,
    height: usize,
    dark_pts: &[(f32, usize, usize)],
) -> f32 {
    if dark_pts.is_empty() || frame_rgb.len() != width * height * 3 {
        return 0.0;
    }
    let w_max = width as isize - 1;
    let h_max = height as isize - 1;
    let inv_n = 1.0 / dark_pts.len() as f32;
    let eval = |dx: isize, dy: isize| -> f32 {
        let mut sum = 0.0f32;
        for &(hl, x, y) in dark_pts {
            let nx = (x as isize + dx).clamp(0, w_max) as usize;
            let ny = (y as isize + dy).clamp(0, h_max) as usize;
            let i = (ny * width + nx) * 3;
            let fl = 0.299 * frame_rgb[i] as f32 + 0.587 * frame_rgb[i + 1] as f32 + 0.114 * frame_rgb[i + 2] as f32;
            sum += (fl - hl).max(0.0);
        }
        sum * inv_n
    };
    let mut best = eval(0, 0);
    let mut best_d = (0isize, 0isize);
    for dy in (-4..=4).step_by(2) {
        for dx in (-4..=4).step_by(2) {
            let v = eval(dx, dy);
            if v < best {
                best = v;
                best_d = (dx, dy);
            }
        }
    }
    let (bx, by) = best_d;
    for dy in (by - 1).max(-5)..=(by + 1).min(5) {
        for dx in (bx - 1).max(-5)..=(bx + 1).min(5) {
            let v = eval(dx, dy);
            if v < best {
                best = v;
            }
        }
    }
    best
}

fn measure_frame_visual(
    head_rgb: &[u8],
    frame_rgb: &[u8],
    width: usize,
    height: usize,
    mb: MouthBox,
    pupil_pts: &[(f32, usize, usize)],
) -> FrameVisualMetrics {
    let x0 = ((mb.cx - mb.rx * 0.72).floor() as isize).clamp(0, width as isize - 1) as usize;
    let x1 = ((mb.cx + mb.rx * 0.72).ceil() as isize).clamp(x0 as isize + 1, width as isize) as usize;
    let y0 = ((mb.cy - mb.ry * 0.72).floor() as isize).clamp(0, height as isize - 1) as usize;
    let y1 = ((mb.cy + mb.ry * 0.72).ceil() as isize).clamp(y0 as isize + 1, height as isize) as usize;

    let mut delta_sum = 0.0f64;
    let mut dark_sum = 0.0f64;
    let mut bright_sum = 0.0f64;
    let mut sat_drift_sum = 0.0f64;
    let mut count = 0usize;
    let mut wx_sum = 0.0f64;
    let mut wy_sum = 0.0f64;
    let mut w_tot = 0.0f64;
    let mut cav_w_tot = 0.0f64;
    let mut cav_mx = 0.0f64;
    let mut cav_my = 0.0f64;
    let mut cav_cnt = 0usize;
    let mut cav_pixels: Vec<(f32, f32, f32)> = Vec::new();

    for y in y0..y1 {
        let row = y * width * 3;
        let dy = (y as f32 - mb.cy).abs() as f64;
        for x in x0..x1 {
            let idx = row + x * 3;
            let hr = head_rgb[idx] as f32;
            let hg = head_rgb[idx + 1] as f32;
            let hb = head_rgb[idx + 2] as f32;
            let fr = frame_rgb[idx] as f32;
            let fg = frame_rgb[idx + 1] as f32;
            let fb = frame_rgb[idx + 2] as f32;
            let d = ((fr - hr).abs() + (fg - hg).abs() + (fb - hb).abs()) / 3.0;
            let hluma = 0.299 * hr + 0.587 * hg + 0.114 * hb;
            let fluma = 0.299 * fr + 0.587 * fg + 0.114 * fb;
            let dark = (hluma - fluma).max(0.0);
            if dark > 18.0 && fluma < 108.0 {
                let cw = dark as f64;
                cav_mx += x as f64 * cw;
                cav_my += y as f64 * cw;
                cav_w_tot += cw;
                cav_cnt += 1;
                cav_pixels.push((x as f32, y as f32, dark));
            }
            let max_c = fr.max(fg).max(fb);
            let min_c = fr.min(fg).min(fb);
            let h_sat = hr.max(hg).max(hb) - hr.min(hg).min(hb);
            let f_sat = max_c - min_c;
            let magenta_spike = ((fr - fg) - (hr - hg) - 32.0).max(0.0)
                + ((fb - fg) - (hb - hg) - 24.0).max(0.0) * 1.5;
            let cyan_teeth_glitch = if fluma > 110.0 {
                ((fb - fr) - 10.0).max(0.0) * 3.5 + ((fb - fg) - 12.0).max(0.0) * 2.5
            } else {
                0.0
            };
            sat_drift_sum += (f_sat - h_sat - 18.0).max(0.0) as f64
                + (magenta_spike * 5.0) as f64
                + cyan_teeth_glitch as f64;
            let sat_ok = if f_sat < 55.0 { 1.0f32 } else { 0.35f32 };
            let bright = (fluma - hluma).max(0.0) * sat_ok;

            delta_sum += d as f64;
            dark_sum += dark as f64;
            bright_sum += bright as f64;
            if d > 8.0 {
                let w = d as f64;
                wx_sum += (x as f32 - mb.cx).abs() as f64 * w;
                wy_sum += dy * w;
                w_tot += w;
            }
            count += 1;
        }
    }

    let (cav_w, cav_h, cav_aspect) = if cav_w_tot > 40.0 && cav_cnt >= 6 {
        let cx_c = (cav_mx / cav_w_tot) as f32;
        let cy_c = (cav_my / cav_w_tot) as f32;
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        for &(px, py, cw) in &cav_pixels {
            sx += (px - cx_c).abs() as f64 * cw as f64;
            sy += (py - cy_c).abs() as f64 * cw as f64;
        }
        let cw_span = (2.0 * sx / cav_w_tot) as f32;
        let ch_span = (2.0 * sy / cav_w_tot) as f32;
        (cw_span, ch_span, cw_span / ch_span.max(1.8))
    } else {
        (0.0, 0.0, 1.5)
    };
    let cav_area = cav_cnt as f32 / count.max(1) as f32;

    const SW: usize = 12;
    const SH: usize = 8;
    let mut roi_sig = vec![0.0f32; SW * SH];
    let roi_w = (x1 - x0).max(1);
    let roi_h = (y1 - y0).max(1);
    for sy in 0..SH {
        let py = y0 + (sy * roi_h) / SH;
        let row = py * width * 3;
        for sx in 0..SW {
            let px = x0 + (sx * roi_w) / SW;
            let idx = row + px * 3;
            let fl = 0.299 * frame_rgb[idx] as f32 + 0.587 * frame_rgb[idx + 1] as f32 + 0.114 * frame_rgb[idx + 2] as f32;
            let hl = 0.299 * head_rgb[idx] as f32 + 0.587 * head_rgb[idx + 1] as f32 + 0.114 * head_rgb[idx + 2] as f32;
            roi_sig[sy * SW + sx] = (fl - hl) / 64.0;
        }
    }

    let (adx, ady) = align_face_offset(head_rgb, frame_rgb, width, height, mb);
    let shift_pen = ((adx.abs() + ady.abs()) as f64 - 4.0).max(0.0) * 3.5;

    let ux0 = ((mb.cx - mb.rx * 1.1).floor() as isize).clamp(0, width as isize - 1) as usize;
    let ux1 = ((mb.cx + mb.rx * 1.1).ceil() as isize).clamp(ux0 as isize + 1, width as isize) as usize;
    let uy0 = ((mb.cy - mb.ry * 2.1).floor() as isize).clamp(0, height as isize - 1) as usize;
    let uy1 = ((mb.cy - mb.ry * 0.85).ceil() as isize).clamp(uy0 as isize + 1, height as isize) as usize;
    let mut h_sum = 0.0f64;
    let mut h_cnt = 0usize;
    for y in (uy0..uy1).step_by(2) {
        let row = y * width * 3;
        for x in (ux0..ux1).step_by(2) {
            let idx = row + x * 3;
            let d = ((frame_rgb[idx] as i32 - head_rgb[idx] as i32).abs()
                + (frame_rgb[idx + 1] as i32 - head_rgb[idx + 1] as i32).abs()
                + (frame_rgb[idx + 2] as i32 - head_rgb[idx + 2] as i32).abs()) as f64
                / 3.0;
            h_sum += d;
            h_cnt += 1;
        }
    }

    let pupil_brighten = measure_aligned_pupil_brighten(frame_rgb, width, height, pupil_pts) as f64;
    let eye_blink_pen = (pupil_brighten - 8.5).max(0.0) * 3.5;

    let c = count.max(1) as f64;
    let vert_extent = if w_tot > 0.0 { (wy_sum / w_tot) as f32 } else { 0.0 };
    let mouth_aspect = if w_tot > 0.0 {
        ((wx_sum / w_tot) / ((wy_sum / w_tot).max(1.5))) as f32
    } else {
        1.0
    };
    FrameVisualMetrics {
        mouth_delta: (delta_sum / c) as f32,
        mouth_dark: (dark_sum / c) as f32,
        mouth_bright: (bright_sum / c) as f32,
        mouth_aspect,
        vert_extent,
        cav_w,
        cav_h,
        cav_aspect,
        cav_area,
        pupil_brighten: pupil_brighten as f32,
        head_diff: (h_sum / h_cnt.max(1) as f64 + eye_blink_pen + shift_pen) as f32,
        sat_drift: (sat_drift_sum / c) as f32,
        roi_sig,
    }
}

fn roi_visual_dist(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 1.0;
    }
    let sum: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
    sum / a.len() as f32
}

/// Estimate central-face visual sharpness (`mean(|dx| + |dy|)` on luma over the middle 40%×54% face box).
/// Clean portrait frames score ~10–25+, while occasional diffusion/VAE chunk-rollover washout frames
/// drop to ~4–7 (< 72% of the anchor portrait's sharpness).
pub fn face_sharpness(rgb: &[u8], width: usize, height: usize) -> f32 {
    if width < 8 || height < 8 || rgb.len() < width * height * 3 {
        return 0.0;
    }
    let x0 = (width * 30 / 100).max(1);
    let x1 = (width * 70 / 100).min(width - 1);
    let y0 = (height * 18 / 100).max(1);
    let y1 = (height * 72 / 100).min(height - 1);
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let luma_at = |x: usize, y: usize| -> f32 {
        let p = (y * width + x) * 3;
        0.299 * rgb[p] as f32 + 0.587 * rgb[p + 1] as f32 + 0.114 * rgb[p + 2] as f32
    };
    let mut sum = 0.0f64;
    let mut cnt = 0u64;
    for y in y0..y1 {
        for x in x0..x1 {
            let c = luma_at(x, y);
            let r = luma_at(x + 1, y);
            let d = luma_at(x, y + 1);
            sum += ((r - c).abs() + (d - c).abs()) as f64;
            cnt += 1;
        }
    }
    if cnt == 0 {
        0.0
    } else {
        (sum / cnt as f64) as f32
    }
}

/// Detect and repair occasional blurred/washed-out VAE chunk-rollover frames inside an idle loop
/// using the nearest sharp neighbor frames (or `head_rgb` fallback), avoiding ghosted long crossfades.
pub fn repair_blurred_loop_frames(
    frames: &mut [Vec<u8>],
    head_rgb: &[u8],
    width: usize,
    height: usize,
) -> usize {
    let n = frames.len();
    if n == 0 || head_rgb.len() != width * height * 3 {
        return 0;
    }
    let head_sharp = face_sharpness(head_rgb, width, height);
    if head_sharp <= 5.0 {
        return 0;
    }
    let min_sharp = head_sharp * 0.72;
    let ok: Vec<bool> = frames
        .iter()
        .map(|f| face_sharpness(f, width, height) >= min_sharp)
        .collect();
    if ok.iter().all(|&v| v) {
        return 0;
    }
    let orig: Vec<Vec<u8>> = frames.to_vec();
    let mut repaired = 0usize;
    for i in 0..n {
        if ok[i] {
            continue;
        }
        let mut left_idx: Option<usize> = None;
        for d in 1..=n {
            if i >= d && ok[i - d] {
                left_idx = Some(i - d);
                break;
            }
        }
        let mut right_idx: Option<usize> = None;
        for d in 1..=n {
            if i + d < n && ok[i + d] {
                right_idx = Some(i + d);
                break;
            }
        }
        let (a_buf, b_buf, t): (&[u8], &[u8], f32) = match (left_idx, right_idx) {
            (Some(l), Some(r)) => {
                let span = r - l;
                if span <= 2 {
                    (&orig[l], &orig[r], (i - l) as f32 / span.max(1) as f32)
                } else {
                    let dl = i - l;
                    let dr = r - i;
                    if dl < dr {
                        (&orig[l], &orig[l], 0.0)
                    } else if dr < dl {
                        (&orig[r], &orig[r], 0.0)
                    } else {
                        (&orig[l], &orig[r], 0.5)
                    }
                }
            }
            (Some(l), None) => (&orig[l], &orig[l], 0.0),
            (None, Some(r)) => (&orig[r], &orig[r], 0.0),
            (None, None) => (head_rgb, head_rgb, 0.0),
        };
        let inv = 1.0 - t;
        let out = &mut frames[i];
        if out.len() == a_buf.len() && out.len() == b_buf.len() {
            for k in 0..out.len() {
                out[k] = (a_buf[k] as f32 * inv + b_buf[k] as f32 * t)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
            repaired += 1;
        }
    }
    repaired
}

/// Select the 11 best canonical active viseme frame indices:
/// `[PP, FF, TH, DD, SS, CH, IY, EH, AA, OH, OO]` (viseme indices `1..=11`;
/// viseme `0 = sil` reuses the animated resting idle loops directly).
///
/// Combines visual mouth-cavity darkness, teeth brightness, horizontal/vertical opening geometry,
/// upper-face stability, 6-band acoustic formant/fricative energy, AND pairwise visual diversity
/// so all 11 active mouth shapes are clearly differentiated!
pub fn select_viseme_exemplars(
    head_rgb: &[u8],
    speaking_frames: &[Vec<u8>],
    audio_feats: &[FrameAudioFeatures],
    width: usize,
    height: usize,
    mb: MouthBox,
) -> [usize; VISEME_COUNT - 1] {
    select_viseme_exemplars_guided(head_rgb, speaking_frames, audio_feats, width, height, mb, None)
}

/// Ground-truth-guided variant of [`select_viseme_exemplars`]: when `gt_visemes` (exact per-frame
/// viseme IDs `0..=11` from `tts.computer` v1.6.0) is provided, locks each viseme's exemplar frame
/// directly onto the real ground-truth phoneme frames rendered by LongCat/Vidu-S3!
pub fn select_viseme_exemplars_guided(
    head_rgb: &[u8],
    speaking_frames: &[Vec<u8>],
    audio_feats: &[FrameAudioFeatures],
    width: usize,
    height: usize,
    mb: MouthBox,
    gt_visemes: Option<&[u8]>,
) -> [usize; VISEME_COUNT - 1] {
    let n = speaking_frames.len();
    if n == 0 {
        return [0; VISEME_COUNT - 1];
    }
    let head_luma = sampled_mean_luma(head_rgb);
    let head_sharp = face_sharpness(head_rgb, width, height);
    let min_sharp = if head_sharp > 5.0 { head_sharp * 0.72 } else { 0.0 };
    let frame_valid: Vec<bool> = speaking_frames
        .iter()
        .map(|f| {
            !(head_luma > 25.0 && sampled_mean_luma(f) < 8.0)
                && (min_sharp <= 0.0 || face_sharpness(f, width, height) >= min_sharp)
        })
        .collect();
    let any_valid = frame_valid.iter().any(|&ok| ok);
    let pupil_pts = extract_pupil_dark_points(head_rgb, width, height);
    let metrics: Vec<FrameVisualMetrics> = speaking_frames
        .iter()
        .map(|f| measure_frame_visual(head_rgb, f, width, height, mb, &pupil_pts))
        .collect();

    let norm_vec = |vals: &[f32]| -> Vec<f32> {
        let mut s: Vec<f32> = vals
            .iter()
            .enumerate()
            .filter(|&(i, _)| !any_valid || frame_valid[i])
            .map(|(_, &v)| v)
            .collect();
        s.sort_by(|a, b| a.total_cmp(b));
        let lo = s[(s.len() * 5) / 100];
        let hi = s[(s.len() * 95) / 100].max(lo + 1e-4);
        vals.iter().map(|&v| ((v - lo) / (hi - lo)).clamp(0.0, 1.0)).collect()
    };

    let n_delta = norm_vec(&metrics.iter().map(|m| m.mouth_delta).collect::<Vec<_>>());
    let n_dark = norm_vec(&metrics.iter().map(|m| m.mouth_dark).collect::<Vec<_>>());
    let n_bright = norm_vec(&metrics.iter().map(|m| m.mouth_bright).collect::<Vec<_>>());
    let n_aspect = norm_vec(&metrics.iter().map(|m| m.mouth_aspect).collect::<Vec<_>>());
    let n_vert = norm_vec(&metrics.iter().map(|m| m.vert_extent).collect::<Vec<_>>());
    let n_cav_w = norm_vec(&metrics.iter().map(|m| m.cav_w).collect::<Vec<_>>());
    let n_cav_h = norm_vec(&metrics.iter().map(|m| m.cav_h).collect::<Vec<_>>());
    let n_cav_asp = norm_vec(&metrics.iter().map(|m| m.cav_aspect).collect::<Vec<_>>());
    let n_cav_area = norm_vec(&metrics.iter().map(|m| m.cav_area).collect::<Vec<_>>());
    let n_head = norm_vec(&metrics.iter().map(|m| m.head_diff + 1.5 * m.sat_drift).collect::<Vec<_>>());

    let n_rms = norm_vec(&audio_feats.iter().map(|a| a.rms).collect::<Vec<_>>());
    let n_b0 = norm_vec(&audio_feats.iter().map(|a| a.b0_sub).collect::<Vec<_>>());
    let n_b1 = norm_vec(&audio_feats.iter().map(|a| a.b1_f1_lo).collect::<Vec<_>>());
    let n_b2 = norm_vec(&audio_feats.iter().map(|a| a.b2_f1_hi).collect::<Vec<_>>());
    let n_b3 = norm_vec(&audio_feats.iter().map(|a| a.b3_f2_mid).collect::<Vec<_>>());
    let n_b4 = norm_vec(&audio_feats.iter().map(|a| a.b4_f2_hi).collect::<Vec<_>>());
    let n_b5 = norm_vec(&audio_feats.iter().map(|a| a.b5_sibil).collect::<Vec<_>>());
    let n_zcr = norm_vec(&audio_feats.iter().map(|a| a.zcr).collect::<Vec<_>>());

    // Measure mouth-opening proximity target (peaks at 1.0 when `v == target`).
    let near = |v: f32, target: f32, width_inv: f32| (1.0 - (v - target).abs() * width_inv).clamp(-0.5, 1.0);

    let mut used = Vec::<usize>::with_capacity(VISEME_COUNT - 1);
    let mut pick_best = |target: u8, score_fn: &dyn Fn(usize) -> f32| -> usize {
        // Pick the peak from the correct phoneme whenever that window contains a
        // clean frame. Fall back to the audiovisual scorer for missing or unusable
        // windows (e.g. a blink covering the only occurrence of a consonant).
        let timed_candidate = |i: usize| {
            gt_visemes.and_then(|gt| gt.get(i)) == Some(&target)
                && frame_valid[i] && metrics[i].pupil_brighten <= 10.5
        };
        let has_timed_candidate = (0..n).any(timed_candidate);
        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for i in 0..n {
            if has_timed_candidate && !timed_candidate(i) {
                continue;
            }
            // Penalize corrupted dark frames, blinking frames, already-picked frames, immediate temporal neighbors, and near-duplicate mouth ROIs.
            let mut pen = if any_valid && !frame_valid[i] { 100.0f32 } else { 0.0f32 };
            // Penalize mid-blink frames in the unlabelled fallback.
            if metrics[i].pupil_brighten > 10.5 {
                pen += 2.8 + (metrics[i].pupil_brighten - 10.5) * 0.6;
            }
            if used.contains(&i) {
                pen += 3.0;
            } else {
                for &u in &used {
                    if u.abs_diff(i) <= 1 {
                        pen += 0.35;
                    }
                    let vdist = roi_visual_dist(&metrics[i].roi_sig, &metrics[u].roi_sig);
                    if vdist < 0.052 {
                        pen += (0.052 - vdist) * 4.0;
                    }
                }
            }
            let sc = score_fn(i) - pen;
            if sc > best_score {
                best_score = sc;
                best_idx = i;
            }
        }
        used.push(best_idx);
        best_idx
    };

    // True visual mouth opening (dark oral cavity + revealed teeth), immune to chin/head sway!
    let open_vis = |i: usize| -> f32 { 0.65 * n_dark[i] + 0.35 * n_bright[i] };

    // Select genuinely distinct, natural everyday conversational viseme peaks where every vowel &
    // fricative shows unmistakable real lip/jaw opening AND natural open-eyed expression:

    // 9: AA (Natural Conversational Open "ah": clear WIDE open oral cavity — MUST NOT pick a tiny pursed OO hole!)
    let aa = pick_best(9, &|i| {
        0.72 * near(n_dark[i], 0.76, 1.6)
            + 0.56 * n_cav_w[i]
            + 0.42 * near(n_cav_h[i], 0.68, 2.0)
            + 0.36 * near(n_cav_asp[i], 0.56, 2.0)
            + 0.22 * n_b2[i]
            + 0.14 * n_rms[i]
            - if n_dark[i] < 0.38 || n_cav_area[i] < 0.30 { 1.35 } else { 0.0 }
            - if n_cav_w[i] < 0.36 || n_cav_asp[i] < 0.25 { 1.15 } else { 0.0 }
            - (n_cav_h[i] - 0.90).max(0.0) * 3.0
            - 0.75 * n_head[i]
    });

    // 11: OO (Compact Pursed "oo": genuinely NARROW horizontal dark cavity, zero wide grin/teeth!)
    let oo = pick_best(11, &|i| {
        0.54 * near(n_dark[i], 0.52, 1.8)
            + 0.62 * (1.0 - n_cav_w[i])
            + 0.56 * (1.0 - n_cav_asp[i])
            + 0.36 * n_b0[i]
            + 0.22 * n_b1[i]
            + 0.20 * near(n_cav_area[i], 0.42, 2.0)
            - if n_dark[i] < 0.22 || n_cav_area[i] < 0.16 { 0.95 } else { 0.0 }
            - if n_cav_w[i] > 0.64 || n_bright[i] > 0.50 { 1.25 } else { 0.0 }
            - 0.24 * n_bright[i]
            - 0.20 * n_b4[i]
            - 0.75 * n_head[i]
    });

    // 10: OH (Rounded Oval "oh": real open medium-rounded oval cavity, rounder than AA, wider/taller than OO)
    let oh = pick_best(10, &|i| {
        0.64 * near(n_dark[i], 0.68, 1.7)
            + 0.46 * near(n_cav_w[i], 0.44, 2.2)
            + 0.44 * near(n_cav_asp[i], 0.36, 2.2)
            + 0.32 * near(n_cav_h[i], 0.60, 2.0)
            + 0.32 * n_b1[i]
            + 0.20 * n_b2[i]
            - if n_dark[i] < 0.32 || n_cav_area[i] < 0.22 { 1.15 } else { 0.0 }
            - if n_cav_asp[i] > 0.78 || n_bright[i] > 0.58 { 0.95 } else { 0.0 }
            - 0.32 * n_bright[i]
            - 0.75 * n_head[i]
    });

    // 5: SS (Crisp Sibilant S/Z: highest >4 kHz + ZCR, subtle parted teeth line, NOT overly wide grin)
    let ss = pick_best(5, &|i| {
        0.44 * n_b5[i]
            + 0.38 * n_zcr[i]
            + 0.40 * near(n_bright[i], 0.55, 2.0)
            + 0.30 * near(n_aspect[i], 0.68, 2.2)
            + 0.26 * near(n_delta[i], 0.36, 2.4)
            - if open_vis(i) < 0.18 { 0.65 } else { 0.0 }
            - 0.28 * n_dark[i]
            - 0.75 * n_head[i]
    });

    // 7: IY (Spread Vowel EE/IH: natural wider conversational smile showing upper teeth, strong F2)
    let iy = pick_best(7, &|i| {
        0.48 * n_aspect[i]
            + 0.42 * near(n_bright[i], 0.66, 2.0)
            + 0.36 * n_b4[i]
            + 0.26 * near(n_delta[i], 0.44, 2.2)
            + 0.14 * n_rms[i]
            - if open_vis(i) < 0.20 { 0.70 } else { 0.0 }
            - 0.24 * n_dark[i]
            - 0.75 * n_head[i]
    });

    // 6: CH (Postalveolar SH/CH/J: strong 2200-4000 Hz friction + ZCR, softly flared lips)
    let ch = pick_best(6, &|i| {
        0.42 * open_vis(i)
            + 0.38 * n_b4[i]
            + 0.30 * n_zcr[i]
            + 0.32 * near(n_cav_asp[i], 0.45, 2.2)
            + 0.22 * near(n_delta[i], 0.46, 2.2)
            + 0.14 * n_b5[i]
            - if open_vis(i) < 0.20 { 0.65 } else { 0.0 }
            - 0.75 * n_head[i]
    });

    // 8: EH (Mid-Front Vowel EH/AE/UH: relaxed medium-wide open mouth — MUST NOT pick a pursed OO shape!)
    let eh = pick_best(8, &|i| {
        0.54 * open_vis(i)
            + 0.38 * near(n_dark[i], 0.48, 2.0)
            + 0.40 * near(n_cav_asp[i], 0.66, 2.2)
            + 0.28 * n_b3[i]
            + 0.24 * n_b2[i]
            + 0.22 * near(n_delta[i], 0.50, 2.2)
            - if n_cav_asp[i] < 0.34 { 1.25 } else { 0.0 }
            - if open_vis(i) < 0.24 { 0.90 } else { 0.0 }
            - 0.75 * n_head[i]
    });

    // 2: FF (Labiodental F/V: subtle upper-teeth-on-lower-lip contact, wider neutral aspect, low jaw drop)
    let ff = pick_best(2, &|i| {
        0.38 * n_bright[i]
            + 0.34 * near(n_delta[i], 0.28, 2.4)
            + 0.28 * near(n_aspect[i], 0.60, 2.2)
            + 0.28 * n_b5[i]
            + 0.20 * n_b3[i]
            + 0.18 * n_zcr[i]
            - 0.32 * n_dark[i]
            - 0.75 * n_head[i]
    });

    // 3: TH (Dental TH/L: light relaxed tongue/teeth parting — MUST NOT pick a pursed OO shape!)
    let th = pick_best(3, &|i| {
        0.36 * open_vis(i)
            + 0.36 * near(n_cav_asp[i], 0.62, 2.2)
            - if n_cav_asp[i] < 0.34 { 1.15 } else { 0.0 }
            + 0.34 * near(n_delta[i], 0.36, 2.4)
            + 0.28 * n_b3[i]
            + 0.24 * n_bright[i]
            + 0.18 * n_zcr[i]
            - 0.75 * n_head[i]
    });

    // 4: DD (Alveolar T/D/N: clearly parted relaxed mouth opening, crisp mid-band, voiced onset)
    let dd = pick_best(4, &|i| {
        0.42 * open_vis(i)
            + 0.34 * near(n_delta[i], 0.42, 2.4)
            + 0.30 * n_b3[i]
            + 0.18 * n_b1[i]
            + 0.14 * n_rms[i]
            - if open_vis(i) < 0.20 { 0.55 } else { 0.0 }
            - 0.75 * n_head[i]
    });

    // 1: PP (Pressed Bilabial P/B/M: STRICTLY closed pressed lips — ZERO dark cavity AND ZERO open teeth!)
    let pp = pick_best(1, &|i| {
        0.58 * (1.0 - n_dark[i])
            + 0.58 * (1.0 - n_bright[i])
            + 0.42 * (1.0 - n_cav_area[i])
            + 0.40 * near(n_delta[i], 0.12, 3.0)
            + 0.24 * (1.0 - n_vert[i])
            + 0.22 * n_b0[i]
            + 0.16 * (1.0 - n_zcr[i])
            - if n_dark[i] > 0.24 || n_bright[i] > 0.26 || n_cav_area[i] > 0.20 { 1.65 } else { 0.0 }
            - 0.75 * n_head[i]
    });

    [pp, ff, th, dd, ss, ch, iy, eh, aa, oh, oo]
}

/// Select `VARIANTS_PER_VISEME = 3` real motion states `[approach, core, release]` for each of
/// the 11 active visemes (`[PP, FF, TH, DD, SS, CH, IY, EH, AA, OH, OO]`):
/// - Variant `0` (**Approach / Transition-In**): prefers the ACTUAL preceding real video frame
///   (`core - 1` or `core - 2` within the same continuous burst) where the lips & jaw are
///   physically traveling INTO that phoneme; falls back to a gentler aperture frame at burst boundaries.
/// - Variant `1` (**Core / Articulation Peak**): the clear natural phoneme shape.
/// - Variant `2` (**Release / Follow-Through**): prefers the ACTUAL following real video frame
///   (`core + 1` or `core + 2` within the same continuous burst) where the lips & jaw are
///   physically releasing / co-articulating OUT of that phoneme!
///
/// Playing `0 -> 1 -> 2` in sequence turns frozen still visemes into continuous real lip & jaw motion!
pub fn select_viseme_variants(
    head_rgb: &[u8],
    speaking_frames: &[Vec<u8>],
    audio_feats: &[FrameAudioFeatures],
    width: usize,
    height: usize,
    mb: MouthBox,
) -> [[usize; VARIANTS_PER_VISEME]; VISEME_COUNT - 1] {
    let cores = select_viseme_exemplars(head_rgb, speaking_frames, audio_feats, width, height, mb);
    let n = speaking_frames.len();
    if n < 3 {
        let mut out = [[0usize; VARIANTS_PER_VISEME]; VISEME_COUNT - 1];
        for (v, &c) in cores.iter().enumerate() {
            out[v] = [c, c, c];
        }
        return out;
    }

    let head_luma = sampled_mean_luma(head_rgb);
    let head_sharp = face_sharpness(head_rgb, width, height);
    let min_sharp = if head_sharp > 5.0 { head_sharp * 0.72 } else { 0.0 };
    let frame_valid: Vec<bool> = speaking_frames
        .iter()
        .map(|f| {
            !(head_luma > 25.0 && sampled_mean_luma(f) < 8.0)
                && (min_sharp <= 0.0 || face_sharpness(f, width, height) >= min_sharp)
        })
        .collect();
    let any_valid = frame_valid.iter().any(|&ok| ok);
    let pupil_pts = extract_pupil_dark_points(head_rgb, width, height);
    let metrics: Vec<FrameVisualMetrics> = speaking_frames
        .iter()
        .map(|f| measure_frame_visual(head_rgb, f, width, height, mb, &pupil_pts))
        .collect();

    let norm_vec = |vals: &[f32]| -> Vec<f32> {
        let mut s: Vec<f32> = vals
            .iter()
            .enumerate()
            .filter(|&(i, _)| !any_valid || frame_valid[i])
            .map(|(_, &v)| v)
            .collect();
        s.sort_by(|a, b| a.total_cmp(b));
        let lo = s[(s.len() * 5) / 100];
        let hi = s[(s.len() * 95) / 100].max(lo + 1e-4);
        vals.iter().map(|&v| ((v - lo) / (hi - lo)).clamp(0.0, 1.0)).collect()
    };

    let n_delta = norm_vec(&metrics.iter().map(|m| m.mouth_delta).collect::<Vec<_>>());
    let n_dark = norm_vec(&metrics.iter().map(|m| m.mouth_dark).collect::<Vec<_>>());
    let n_aspect = norm_vec(&metrics.iter().map(|m| m.mouth_aspect).collect::<Vec<_>>());
    let n_head = norm_vec(&metrics.iter().map(|m| m.head_diff + 1.5 * m.sat_drift).collect::<Vec<_>>());

    let near = |v: f32, target: f32, width_inv: f32| (1.0 - (v - target).abs() * width_inv).clamp(-0.5, 1.0);

    // Calibration bursts are generated in contiguous 24- or 36-frame segments; keep real temporal
    // neighbors (`core - 1`, `core + 1`) inside the same burst via frame continuity.
    let same_burst = |a: usize, b: usize| -> bool {
        let fa = &speaking_frames[a];
        let fb = &speaking_frames[b];
        if fa.len() != fb.len() || fa.is_empty() {
            return false;
        }
        let mut diff = 0u64;
        let mut cnt = 0u64;
        let step = (fa.len() / 240).max(1) * 3;
        let mut i = 0usize;
        while i + 2 < fa.len() {
            diff += (fa[i] as i32 - fb[i] as i32).unsigned_abs() as u64
                + (fa[i + 1] as i32 - fb[i + 1] as i32).unsigned_abs() as u64
                + (fa[i + 2] as i32 - fb[i + 2] as i32).unsigned_abs() as u64;
            cnt += 3;
            i += step;
        }
        let mean_diff = if cnt > 0 { diff as f32 / cnt as f32 } else { 0.0 };
        mean_diff < 12.0 && (metrics[a].head_diff - metrics[b].head_diff).abs() < 10.0
    };

    let mut out = [[0usize; VARIANTS_PER_VISEME]; VISEME_COUNT - 1];

    for (slot, &core_idx) in cores.iter().enumerate() {
        // 1) Variant 0 (Approach / Transition-In): prefer immediate 40 ms predecessor `core - 1`
        //    (then `core - 2` only if `core - 1` barely moved) while enforcing phoneme-family
        //    coherence so Approach stays on the SAME lip trajectory (never jumping across phonemes!).
        let mut approach_idx = None;
        for step in [1usize, 2usize] {
            if core_idx >= step {
                let cand = core_idx - step;
                if (!any_valid || frame_valid[cand]) && same_burst(cand, core_idx) {
                    let vdist = roi_visual_dist(&metrics[cand].roi_sig, &metrics[core_idx].roi_sig);
                    let aspect_ok = (n_aspect[cand] - n_aspect[core_idx]).abs() <= 0.35;
                    let aperture_ok = n_delta[cand] <= n_delta[core_idx] + 0.16;
                    if (0.008..=0.075).contains(&vdist) && aspect_ok && aperture_ok {
                        approach_idx = Some(cand);
                        break;
                    }
                }
            }
        }
        let best_sub = match approach_idx {
            Some(idx) => idx,
            None => {
                // Phoneme-coherent gentler-aperture fallback with matching lip aspect & steady head.
                let sub_d = (n_delta[core_idx] * 0.72).clamp(0.06, 0.70);
                let sub_k = (n_dark[core_idx] * 0.72).clamp(0.04, 0.66);
                let mut best = if core_idx > 0 { core_idx - 1 } else { (core_idx + 1).min(n - 1) };
                let mut best_sc = f32::NEG_INFINITY;
                for i in 0..n {
                    if i == core_idx || (any_valid && !frame_valid[i]) {
                        continue;
                    }
                    let d_core = roi_visual_dist(&metrics[i].roi_sig, &metrics[core_idx].roi_sig);
                    let sc = 0.45 * near(n_delta[i], sub_d, 2.5)
                        + 0.25 * near(n_dark[i], sub_k, 2.3)
                        + 0.35 * near(n_aspect[i], n_aspect[core_idx], 2.4)
                        + 0.25 * near(d_core, 0.035, 10.0)
                        - 0.50 * n_head[i];
                    if sc > best_sc {
                        best_sc = sc;
                        best = i;
                    }
                }
                best
            }
        };

        // 2) Variant 2 (Release / Follow-Through): prefer immediate 40 ms successor `core + 1`
        //    (then `core + 2`) inside the SAME phoneme shape family so Release smoothly follows through!
        let mut release_idx = None;
        for step in [1usize, 2usize] {
            if core_idx + step < n {
                let cand = core_idx + step;
                if cand != best_sub && (!any_valid || frame_valid[cand]) && same_burst(cand, core_idx) {
                    let vdist = roi_visual_dist(&metrics[cand].roi_sig, &metrics[core_idx].roi_sig);
                    let aspect_ok = (n_aspect[cand] - n_aspect[core_idx]).abs() <= 0.35;
                    if (0.008..=0.075).contains(&vdist) && aspect_ok {
                        release_idx = Some(cand);
                        break;
                    }
                }
            }
        }
        let best_rel = match release_idx {
            Some(idx) => idx,
            None => {
                // Phoneme-coherent alternative release frame matching core aspect & smooth visual proximity.
                let alt_d = (n_delta[core_idx] * 0.85).clamp(0.08, 0.78);
                let mut best = if core_idx + 1 < n { core_idx + 1 } else { core_idx.saturating_sub(2) };
                if best == core_idx || best == best_sub {
                    best = (0..n).find(|&i| i != core_idx && i != best_sub).unwrap_or(core_idx);
                }
                let mut best_sc = f32::NEG_INFINITY;
                for i in 0..n {
                    if i == core_idx || i == best_sub || (any_valid && !frame_valid[i]) {
                        continue;
                    }
                    let d_core = roi_visual_dist(&metrics[i].roi_sig, &metrics[core_idx].roi_sig);
                    let sc = 0.42 * near(n_delta[i], alt_d, 2.4)
                        + 0.35 * near(n_aspect[i], n_aspect[core_idx], 2.4)
                        + 0.28 * near(d_core, 0.04, 10.0)
                        - 0.50 * n_head[i];
                    if sc > best_sc {
                        best_sc = sc;
                        best = i;
                    }
                }
                best
            }
        };

        out[slot] = [best_sub, core_idx, best_rel];
    }
    out
}

/// Find small integer `(dx, dy)` face shift (within `±6 px`) aligning `vis_rgb` onto `base_rgb`
/// using the nose/upper-cheek strip directly above the mouth box.
fn align_face_offset(
    base_rgb: &[u8],
    vis_rgb: &[u8],
    width: usize,
    height: usize,
    mb: MouthBox,
) -> (isize, isize) {
    let x0 = ((mb.cx - mb.rx * 0.95).floor() as isize).clamp(8, width as isize - 9) as usize;
    let x1 = ((mb.cx + mb.rx * 0.95).ceil() as isize).clamp(x0 as isize + 1, width as isize - 8) as usize;
    let y0 = ((mb.cy - mb.ry * 1.95).floor() as isize).clamp(8, height as isize - 9) as usize;
    let y1 = ((mb.cy - mb.ry * 0.78).ceil() as isize).clamp(y0 as isize + 1, height as isize - 8) as usize;

    let sad = |dx: isize, dy: isize| -> u64 {
        let mut s = 0u64;
        for y in (y0..y1).step_by(2) {
            let vy = (y as isize - dy).clamp(0, height as isize - 1) as usize;
            let brow = y * width * 3;
            let vrow = vy * width * 3;
            for x in (x0..x1).step_by(2) {
                let vx = (x as isize - dx).clamp(0, width as isize - 1) as usize;
                let bi = brow + x * 3;
                let vi = vrow + vx * 3;
                s += (base_rgb[bi] as i32 - vis_rgb[vi] as i32).unsigned_abs() as u64
                    + (base_rgb[bi + 1] as i32 - vis_rgb[vi + 1] as i32).unsigned_abs() as u64
                    + (base_rgb[bi + 2] as i32 - vis_rgb[vi + 2] as i32).unsigned_abs() as u64;
            }
        }
        s + ((dx.abs() + dy.abs()) as u64) * 16
    };

    let mut best = (0isize, 0isize);
    let mut best_cost = sad(0, 0);
    for dy in (-6..=6).step_by(2) {
        for dx in (-6..=6).step_by(2) {
            let c = sad(dx, dy);
            if c < best_cost {
                best_cost = c;
                best = (dx, dy);
            }
        }
    }
    let (cx, cy) = best;
    for dy in (cy - 1).max(-6)..=(cy + 1).min(6) {
        for dx in (cx - 1).max(-6)..=(cx + 1).min(6) {
            let c = sad(dx, dy);
            if c < best_cost {
                best_cost = c;
                best = (dx, dy);
            }
        }
    }
    best
}

/// Composite a canonical viseme lower-face patch onto an animated base frame (`base_rgb`) with
/// automatic `(dx, dy)` face alignment, feather-ring RGB illumination matching, and C2 cosine-squared
/// elliptical feathering so there is zero visible seam while the eyes/head keep moving naturally.
pub fn composite_viseme_onto_base(
    base_rgb: &[u8],
    vis_rgb: &[u8],
    width: usize,
    height: usize,
    mb: MouthBox,
) -> Vec<u8> {
    let mut out = base_rgb.to_vec();
    if base_rgb.len() != width * height * 3 || vis_rgb.len() != width * height * 3 {
        return out;
    }
    let (dx, dy) = align_face_offset(base_rgb, vis_rgb, width, height, mb);
    let cx = mb.cx + dx as f32;
    let cy = mb.cy + dy as f32;
    let rx = mb.rx.max(12.0);
    // Asymmetric jaw-hugging vertical radii: tight above the upper lip (`0.88 * ry`, keeping the
    // nose and moving cheeks 100% untouched!) and generously extended downward (`1.65 * ry`) over
    // the entire chin and jawline so the chin naturally rises and drops in lockstep with the lips!
    let ry_up = (mb.ry * 0.88).max(11.0);
    let ry_down = (mb.ry * 1.65).max(18.0);

    let x0 = ((cx - rx).floor() as isize).clamp(0, width as isize - 1) as usize;
    let x1 = ((cx + rx).ceil() as isize).clamp(0, width as isize) as usize;
    let y0 = ((cy - ry_up).floor() as isize).clamp(0, height as isize - 1) as usize;
    let y1 = ((cy + ry_down).ceil() as isize).clamp(0, height as isize) as usize;

    let mut dr_sum = 0.0f64;
    let mut dg_sum = 0.0f64;
    let mut db_sum = 0.0f64;
    let mut ring_n = 0usize;
    for y in y0..y1 {
        let dy_f = y as f32 - cy;
        let ry_eff = if dy_f < 0.0 { ry_up } else { ry_down };
        let ny = dy_f / ry_eff;
        let ny2 = ny * ny;
        let vy = (y as isize - dy).clamp(0, height as isize - 1) as usize;
        for x in x0..x1 {
            let nx = (x as f32 - cx) / rx;
            let r2 = nx * nx + ny2;
            if (0.72..=0.98).contains(&r2) {
                let vx = (x as isize - dx).clamp(0, width as isize - 1) as usize;
                let bi = (y * width + x) * 3;
                let vi = (vy * width + vx) * 3;
                dr_sum += base_rgb[bi] as f64 - vis_rgb[vi] as f64;
                dg_sum += base_rgb[bi + 1] as f64 - vis_rgb[vi + 1] as f64;
                db_sum += base_rgb[bi + 2] as f64 - vis_rgb[vi + 2] as f64;
                ring_n += 1;
            }
        }
    }
    let (dr, dg, db) = if ring_n > 8 {
        let inv = 1.0 / ring_n as f64;
        (
            (dr_sum * inv).clamp(-14.0, 14.0) as f32,
            (dg_sum * inv).clamp(-14.0, 14.0) as f32,
            (db_sum * inv).clamp(-14.0, 14.0) as f32,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    let core_r = 0.50f32;
    let feather_span = 1.0 - core_r;
    for y in y0..y1 {
        let dy_f = y as f32 - cy;
        let ry_eff = if dy_f < 0.0 { ry_up } else { ry_down };
        let ny = dy_f / ry_eff;
        let ny2 = ny * ny;
        let vy = (y as isize - dy).clamp(0, height as isize - 1) as usize;
        for x in x0..x1 {
            let nx = (x as f32 - cx) / rx;
            let r2 = nx * nx + ny2;
            if r2 >= 1.0 {
                continue;
            }
            let r = r2.sqrt();
            let alpha = if r <= core_r {
                1.0f32
            } else {
                let t = ((r - core_r) / feather_span).clamp(0.0, 1.0);
                let c = 0.5 + 0.5 * (PI * t).cos();
                c * c
            };
            let inv = 1.0 - alpha;
            let vx = (x as isize - dx).clamp(0, width as isize - 1) as usize;
            let bi = (y * width + x) * 3;
            let vi = (vy * width + vx) * 3;

            let vr = (vis_rgb[vi] as f32 + dr).clamp(0.0, 255.0);
            let vg = (vis_rgb[vi + 1] as f32 + dg).clamp(0.0, 255.0);
            let vb = (vis_rgb[vi + 2] as f32 + db).clamp(0.0, 255.0);

            out[bi] = (base_rgb[bi] as f32 * inv + vr * alpha).round().clamp(0.0, 255.0) as u8;
            out[bi + 1] = (base_rgb[bi + 1] as f32 * inv + vg * alpha).round().clamp(0.0, 255.0) as u8;
            out[bi + 2] = (base_rgb[bi + 2] as f32 * inv + vb * alpha).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Render a crisp contact grid of baked viseme panels (4 columns for 12-panel v2; 6 columns × 6 rows
/// showing all **34** real motion positions — `sil` + 11 visemes × 3 `[Approach, Peak, Release]` — for v3!).
pub fn build_viseme_contact_grid(
    panels: &[Vec<u8>],
    width: usize,
    height: usize,
) -> (Vec<u8>, usize, usize) {
    let cols = if panels.len() > 16 { 6usize } else { 4usize };
    let rows = panels.len().div_ceil(cols).max(1);
    // For large 34-panel grids, downsample each tile 2x when source is wide so the preview JPEG
    // stays crisp, fast to load, and cleanly proportioned (~1152×672 instead of 2304×1344).
    let (tw, th) = if panels.len() > 16 && width >= 256 && height >= 160 {
        (width / 2, height / 2)
    } else {
        (width, height)
    };
    let grid_w = tw * cols;
    let grid_h = th * rows;
    let mut out = vec![16u8; grid_w * grid_h * 3];
    for (pi, panel) in panels.iter().enumerate() {
        if panel.len() != width * height * 3 {
            continue;
        }
        let col = pi % cols;
        let row = pi / cols;
        let x0 = col * tw;
        let y0 = row * th;
        if tw == width && th == height {
            for y in 0..height {
                let src = y * width * 3;
                let dst = ((y0 + y) * grid_w + x0) * 3;
                out[dst..dst + width * 3].copy_from_slice(&panel[src..src + width * 3]);
            }
        } else {
            for y in 0..th {
                let sy0 = (y * 2).min(height - 1);
                let sy1 = (sy0 + 1).min(height - 1);
                for x in 0..tw {
                    let sx0 = (x * 2).min(width - 1);
                    let sx1 = (sx0 + 1).min(width - 1);
                    let i00 = (sy0 * width + sx0) * 3;
                    let i01 = (sy0 * width + sx1) * 3;
                    let i10 = (sy1 * width + sx0) * 3;
                    let i11 = (sy1 * width + sx1) * 3;
                    let dst = ((y0 + y) * grid_w + x0 + x) * 3;
                    for c in 0..3 {
                        let s = panel[i00 + c] as u16
                            + panel[i01 + c] as u16
                            + panel[i10 + c] as u16
                            + panel[i11 + c] as u16;
                        out[dst + c] = (s / 4) as u8;
                    }
                }
            }
        }
        // Thin 1 px dark divider around panel for clean visual inspection.
        for x in 0..tw {
            let top = (y0 * grid_w + x0 + x) * 3;
            out[top] = 24;
            out[top + 1] = 28;
            out[top + 2] = 36;
        }
        for y in 0..th {
            let left = ((y0 + y) * grid_w + x0) * 3;
            out[left] = 24;
            out[left + 1] = 28;
            out[left + 2] = 36;
        }
    }
    (out, grid_w, grid_h)
}

/// Write the binary `OAIYAVP2` Avatar Pack frame bank (`frames.bin`) to `path`.
///
/// Header (40 bytes):
/// - `b"OAIYAVP2"` (8 bytes)
/// - `width`, `height`, `fps`, `idle_loop_count`, `loop_frames`, `viseme_count`,
///   `speaking_frames`, `speaking_loop_count` (`8 × u32` little-endian)
///
/// Body:
/// - `idle_loop_count × loop_frames` JPEG blobs (`u32 len + bytes`)
/// - `(viseme_count - 1) × speaking_frames` JPEG blobs (viseme `0 = sil` reuses
///   `idle_loops[0..speaking_loop_count]` directly for zero seam & zero duplication!)
#[allow(clippy::too_many_arguments)]
pub fn write_pack_binary(
    path: &Path,
    width: usize,
    height: usize,
    fps: usize,
    idle_loops_jpeg: &[Vec<Vec<u8>>],
    speaking_visemes_jpeg: &[Vec<Vec<u8>>],
    speaking_loop_count: usize,
) -> Result<u64> {
    if idle_loops_jpeg.is_empty() {
        candle_core::bail!("write_pack_binary: idle_loops_jpeg cannot be empty");
    }
    let loop_frames = idle_loops_jpeg[0].len();
    let speaking_frames = speaking_visemes_jpeg.first().map_or(0, Vec::len);
    let viseme_count = 1 + speaking_visemes_jpeg.len();
    let spk_loops = speaking_loop_count.clamp(1, idle_loops_jpeg.len());

    let mut buf = Vec::with_capacity(8 * 1024 * 1024);
    buf.extend_from_slice(PACK_MAGIC);
    buf.extend_from_slice(&(width as u32).to_le_bytes());
    buf.extend_from_slice(&(height as u32).to_le_bytes());
    buf.extend_from_slice(&(fps as u32).to_le_bytes());
    buf.extend_from_slice(&(idle_loops_jpeg.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(loop_frames as u32).to_le_bytes());
    buf.extend_from_slice(&(viseme_count as u32).to_le_bytes());
    buf.extend_from_slice(&(speaking_frames as u32).to_le_bytes());
    buf.extend_from_slice(&(spk_loops as u32).to_le_bytes());

    for lp in idle_loops_jpeg {
        if lp.len() != loop_frames {
            candle_core::bail!("idle loop frame count mismatch: {} != {loop_frames}", lp.len());
        }
        for jpg in lp {
            buf.extend_from_slice(&(jpg.len() as u32).to_le_bytes());
            buf.extend_from_slice(jpg);
        }
    }
    for vis in speaking_visemes_jpeg {
        if vis.len() != speaking_frames {
            candle_core::bail!("viseme frame count mismatch: {} != {speaking_frames}", vis.len());
        }
        for jpg in vis {
            buf.extend_from_slice(&(jpg.len() as u32).to_le_bytes());
            buf.extend_from_slice(jpg);
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| err(format!("create pack dir failed: {e}")))?;
    }
    std::fs::write(path, &buf).map_err(|e| err(format!("write pack frames.bin failed: {e}")))?;
    Ok(buf.len() as u64)
}

/// Write the binary `OAIYAVP3` Multi-Variant Co-Articulation Avatar Pack (`frames.bin`) to `path`.
///
/// Header (44 bytes):
/// - `b"OAIYAVP3"` (8 bytes)
/// - `width`, `height`, `fps`, `idle_loop_count`, `loop_frames`, `viseme_count`,
///   `variants_per_viseme`, `speaking_frames`, `speaking_loop_count` (`9 × u32` little-endian)
///
/// Body:
/// - `idle_loop_count × loop_frames` JPEG blobs (`u32 len + bytes`)
/// - `(viseme_count - 1) × variants_per_viseme × speaking_frames` JPEG blobs, stored in order
///   `slot = (viseme - 1) * variants_per_viseme + variant` (`variant 0 = subtle/transition`,
///   `variant 1 = conversational core`, `variant 2 = context-alt`).
#[allow(clippy::too_many_arguments)]
pub fn write_pack_binary_v3(
    path: &Path,
    width: usize,
    height: usize,
    fps: usize,
    idle_loops_jpeg: &[Vec<Vec<u8>>],
    speaking_tracks_jpeg: &[Vec<Vec<u8>>],
    viseme_count: usize,
    variants_per_viseme: usize,
    speaking_loop_count: usize,
) -> Result<u64> {
    if idle_loops_jpeg.is_empty() {
        candle_core::bail!("write_pack_binary_v3: idle_loops_jpeg cannot be empty");
    }
    let loop_frames = idle_loops_jpeg[0].len();
    let speaking_frames = speaking_tracks_jpeg.first().map_or(0, Vec::len);
    let variants = variants_per_viseme.max(1);
    let expected_tracks = viseme_count.saturating_sub(1) * variants;
    if speaking_tracks_jpeg.len() != expected_tracks {
        candle_core::bail!(
            "write_pack_binary_v3: expected {expected_tracks} speaking tracks ({} visemes x {variants} variants), got {}",
            viseme_count.saturating_sub(1),
            speaking_tracks_jpeg.len()
        );
    }
    let spk_loops = speaking_loop_count.clamp(1, idle_loops_jpeg.len());

    let mut buf = Vec::with_capacity(16 * 1024 * 1024);
    buf.extend_from_slice(PACK_MAGIC_V3);
    buf.extend_from_slice(&(width as u32).to_le_bytes());
    buf.extend_from_slice(&(height as u32).to_le_bytes());
    buf.extend_from_slice(&(fps as u32).to_le_bytes());
    buf.extend_from_slice(&(idle_loops_jpeg.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(loop_frames as u32).to_le_bytes());
    buf.extend_from_slice(&(viseme_count as u32).to_le_bytes());
    buf.extend_from_slice(&(variants as u32).to_le_bytes());
    buf.extend_from_slice(&(speaking_frames as u32).to_le_bytes());
    buf.extend_from_slice(&(spk_loops as u32).to_le_bytes());

    for lp in idle_loops_jpeg {
        if lp.len() != loop_frames {
            candle_core::bail!("idle loop frame count mismatch: {} != {loop_frames}", lp.len());
        }
        for jpg in lp {
            buf.extend_from_slice(&(jpg.len() as u32).to_le_bytes());
            buf.extend_from_slice(jpg);
        }
    }
    for trk in speaking_tracks_jpeg {
        if trk.len() != speaking_frames {
            candle_core::bail!("viseme track frame count mismatch: {} != {speaking_frames}", trk.len());
        }
        for jpg in trk {
            buf.extend_from_slice(&(jpg.len() as u32).to_le_bytes());
            buf.extend_from_slice(jpg);
        }
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| err(format!("create pack dir failed: {e}")))?;
    }
    std::fs::write(path, &buf).map_err(|e| err(format!("write pack frames.bin failed: {e}")))?;
    Ok(buf.len() as u64)
}

/// Select `max_poses` distinct, open-eyed sway anchor frames `(idle_loop_idx, frame_idx)` directly
/// from the baked seamless idle loops.
///
/// - Pose `0` is always `(0, 0)` (the exact center resting anchor).
/// - Poses `1..max_poses` pick the peak gentle sway moment (`f ∈ [25%, 65%]` of each subsequent
///   idle loop) where the head/shoulders have visibly moved into that loop's gentle pose while the
///   eyes remain open and bright (avoiding mid-blink frames!).
pub fn select_sway_pose_anchors(
    idle_loops_rgb: &[Vec<Vec<u8>>],
    head_rgb: &[u8],
    width: usize,
    height: usize,
    max_poses: usize,
) -> Vec<(usize, usize)> {
    if idle_loops_rgb.is_empty() || max_poses == 0 {
        return Vec::new();
    }
    let mut anchors = vec![(0usize, 0usize)];
    let target_poses = max_poses.min(idle_loops_rgb.len());
    if target_poses <= 1 || width < 16 || height < 16 || head_rgb.len() != width * height * 3 {
        return anchors;
    }

    let pupil_pts = extract_pupil_dark_points(head_rgb, width, height);
    let head_luma = sampled_mean_luma(head_rgb);

    for lp_idx in 1..target_poses {
        let lp = &idle_loops_rgb[lp_idx];
        let n = lp.len();
        if n < 6 {
            anchors.push((lp_idx, 0));
            continue;
        }
        let lo = (n / 4).max(3);
        let hi = ((n * 2) / 3).min(n - 3).max(lo);
        let mut best_f = (lo + hi) / 2;
        let mut best_sc = f64::NEG_INFINITY;
        for f in lo..=hi {
            let fr = &lp[f];
            if fr.len() != width * height * 3 {
                continue;
            }
            if head_luma > 25.0 && sampled_mean_luma(fr) < 8.0 {
                continue;
            }
            let mut diff_sum = 0.0f64;
            let mut d_cnt = 0usize;
            for y in ((height * 12) / 100..(height * 82) / 100).step_by(4) {
                let row = y * width * 3;
                for x in ((width * 24) / 100..(width * 76) / 100).step_by(4) {
                    let i = row + x * 3;
                    diff_sum += ((fr[i] as i32 - head_rgb[i] as i32).abs()
                        + (fr[i + 1] as i32 - head_rgb[i + 1] as i32).abs()
                        + (fr[i + 2] as i32 - head_rgb[i + 2] as i32).abs()) as f64
                        / 3.0;
                    d_cnt += 1;
                }
            }
            let sway_diff = diff_sum / d_cnt.max(1) as f64;
            // Aligned pupil brightening reliably rejects closed/blinking eyes (even with head sway)!
            let pupil_brighten = measure_aligned_pupil_brighten(fr, width, height, &pupil_pts) as f64;
            let blink_pen = (pupil_brighten - 7.5).max(0.0) * 6.5
                + if pupil_brighten > 11.5 { 60.0 } else { 0.0 };
            let sway_score = sway_diff.min(18.0) - (sway_diff - 22.0).max(0.0) * 1.5;
            let center_pref = 1.0 - ((f as f64 - (lo + hi) as f64 * 0.5).abs() / ((hi - lo).max(1) as f64));
            let sc = sway_score + 1.5 * center_pref - blink_pen;
            if sc > best_sc {
                best_sc = sc;
                best_f = f;
            }
        }
        anchors.push((lp_idx, best_f));
    }
    anchors
}

fn smooth_ramp(start: f32, end: f32, value: f32) -> f32 {
    let t = ((value - start) / (end - start)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy)]
pub struct NoseRegistration {
    pub dx: isize,
    pub dy: isize,
    pub base_y: f32,
}

/// Align a rendered speaking frame to its idle pose. Keep the eyes, hair and
/// background of that pose stable as the player changes phonemes. Retain the
/// generated motion of the lips, cheeks, jaw and the shadow under the chin.
pub fn stabilize_full_frame_to_pose(
    pose_rgb: &[u8],
    frame_rgb: &[u8],
    width: usize,
    height: usize,
    mb: MouthBox,
    registration: Option<NoseRegistration>,
) -> Vec<u8> {
    if width < 17 || height < 17 || pose_rgb.len() != width * height * 3 || frame_rgb.len() != width * height * 3 {
        return frame_rgb.to_vec();
    }
    // Register against the nose. A blink in the wider cheek strip can
    // otherwise shift the jaw by up to six pixels between phonemes.
    let nose = MouthBox { rx: mb.rx * 0.55, ..mb };
    let (dx, dy) = match registration {
        Some(r) => (r.dx, r.dy),
        None => align_face_offset(pose_rgb, frame_rgb, width, height, nose),
    };

    // Outer-border global exposure lock (±4 RGB max) so consecutive full frames never flicker.
    let mut dr_s = 0.0f64;
    let mut dg_s = 0.0f64;
    let mut db_s = 0.0f64;
    let mut cnt = 0usize;
    let bx = (width / 8).max(4);
    let by = (height / 8).max(4);
    for y in (0..height).step_by(4) {
        let vy = (y as isize - dy).clamp(0, height as isize - 1) as usize;
        for x in (0..width).step_by(4) {
            if x >= bx && x + bx < width && y >= by && y + by < height {
                continue;
            }
            let vx = (x as isize - dx).clamp(0, width as isize - 1) as usize;
            let pi = (y * width + x) * 3;
            let fi = (vy * width + vx) * 3;
            dr_s += pose_rgb[pi] as f64 - frame_rgb[fi] as f64;
            dg_s += pose_rgb[pi + 1] as f64 - frame_rgb[fi + 1] as f64;
            db_s += pose_rgb[pi + 2] as f64 - frame_rgb[fi + 2] as f64;
            cnt += 1;
        }
    }
    let (dr, dg, db) = if cnt > 16 {
        let inv = 1.0 / cnt as f64;
        (
            (dr_s * inv).clamp(-4.0, 4.0) as f32,
            (dg_s * inv).clamp(-4.0, 4.0) as f32,
            (db_s * inv).clamp(-4.0, 4.0) as f32,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    let mut out = pose_rgb.to_vec();
    // A full-width crossfade through the eyes leaves a step in the hair
    // silhouette when the generated head moves. When landmarks are available,
    // feather through the skin between the nose and the upper lip. This keeps
    // the nostrils stationary even when the generator moves the whole face.
    let rx = mb.rx.max(1.0);
    let ry = mb.ry.max(1.0);
    let base = registration.map(|r| ((r.base_y - mb.cy) / ry).clamp(-1., -0.5));
    let x0 = (mb.cx - 1.7 * rx).floor().max(0.0) as usize;
    let x1 = ((mb.cx + 1.7 * rx).ceil() as usize).min(width);

    // Mouth ROI bounds for subtle diffusion cyan-teeth neutralization (zero effect on warm skin/lips!).
    let mx0 = ((mb.cx - mb.rx * 0.85).floor() as isize).clamp(0, width as isize) as usize;
    let mx1 = ((mb.cx + mb.rx * 0.85).ceil() as isize).clamp(0, width as isize) as usize;
    let my0 = ((mb.cy - mb.ry * 0.65).floor() as isize).clamp(0, height as isize) as usize;
    let my1 = ((mb.cy + mb.ry * 0.65).ceil() as isize).clamp(0, height as isize) as usize;

    for y in 0..height {
        let ny = (y as f32 - mb.cy) / ry;
        if ny <= -1.5 || ny >= 2.9 {
            continue;
        }
        // Narrow the blend below the cheeks, then ease back to the pose
        // across the neck, beyond the full travel of the jaw.
        let taper = 0.4 * smooth_ramp(0.6, 1.8, ny);
        let neck = 1.0 - smooth_ramp(2.0, 2.9, ny);
        let vy = (y as isize - dy).clamp(0, height as isize - 1) as usize;
        let dst_row = y * width * 3;
        let src_row = vy * width * 3;
        let in_my = y >= my0 && y < my1;
        for x in x0..x1 {
            let nx = (x as f32 - mb.cx).abs() / rx;
            let upper_weight = match base {
                Some(nose_y) => {
                    let top = nose_y - 0.28 * smooth_ramp(0.35, 0.95, nx);
                    smooth_ramp(top, top + 0.32, ny)
                }
                None => {
                    let top = -1.5 + 0.6 * smooth_ramp(0.2, 0.95, nx);
                    smooth_ramp(top, top + 0.48, ny)
                }
            };
            let side = 1.0 - smooth_ramp(1.02, 1.7, nx + taper);
            let w_spk = neck * side * upper_weight;
            if w_spk == 0.0 {
                continue;
            }
            let w_pose = 1.0 - w_spk;
            let vx = (x as isize - dx).clamp(0, width as isize - 1) as usize;
            let di = dst_row + x * 3;
            let si = src_row + vx * 3;
            let mut sr = (frame_rgb[si] as f32 + dr).clamp(0.0, 255.0);
            let mut sg = (frame_rgb[si + 1] as f32 + dg).clamp(0.0, 255.0);
            let mut sb = (frame_rgb[si + 2] as f32 + db).clamp(0.0, 255.0);
            if in_my && x >= mx0 && x < mx1 {
                let luma = 0.299 * sr + 0.587 * sg + 0.114 * sb;
                let cyan_excess = (sb - sr).max(sg - sr);
                if luma > 105.0 && cyan_excess > 6.0 {
                    // Gently pull unnatural cool-cyan/teal teeth pixels back to warm natural ivory.
                    let k = ((cyan_excess - 6.0) / 18.0).clamp(0.0, 1.0);
                    let iv_r = luma.clamp(0.0, 255.0);
                    let iv_g = (luma * 0.985).clamp(0.0, 255.0);
                    let iv_b = (luma * 0.96).clamp(0.0, 255.0);
                    sr = sr * (1.0 - k) + iv_r * k;
                    sg = sg * (1.0 - k) + iv_g * k;
                    sb = sb * (1.0 - k) + iv_b * k;
                }
            }
            out[di] = (pose_rgb[di] as f32 * w_pose + sr * w_spk).round().clamp(0.0, 255.0) as u8;
            out[di + 1] = (pose_rgb[di + 1] as f32 * w_pose + sg * w_spk).round().clamp(0.0, 255.0) as u8;
            out[di + 2] = (pose_rgb[di + 2] as f32 * w_pose + sb * w_spk).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Encode a batch of full-frame RGB24 images into compact, high-quality lossy WebP (`Q=86`) via
/// FFmpeg `libwebp` (~5–8 KB/frame at 448×256 -> ~1.1–1.6 MB for 200+ HD full frames!), falling
/// back cleanly to parallel JPEG (`Q=88`) if FFmpeg is unavailable.
pub fn encode_frames_compact_batch(
    ffmpeg: &Path,
    frames_rgb: &[Vec<u8>],
    width: usize,
    height: usize,
    webp_quality: u8,
    jpeg_fallback_quality: u8,
) -> Result<(Vec<Vec<u8>>, u32)> {
    if frames_rgb.is_empty() {
        return Ok((Vec::new(), PACK_CODEC_WEBP));
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp_dir = std::env::temp_dir().join(format!("oaiy_avp4_webp_{}_{stamp}", std::process::id()));
    let webp_try = (|| -> std::io::Result<Vec<Vec<u8>>> {
        std::fs::create_dir_all(&tmp_dir)?;
        let out_pat = tmp_dir.join("f_%05d.webp");
        let mut cmd = std::process::Command::new(ffmpeg);
        cmd.args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            "25",
            "-i",
            "pipe:0",
            "-c:v",
            "libwebp",
            "-quality",
            &webp_quality.clamp(60, 96).to_string(),
            "-compression_level",
            "5",
        ])
        .arg(&out_pat)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd.spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            for fr in frames_rgb {
                stdin.write_all(fr)?;
            }
        }
        let out = child.wait_with_output()?;
        if !out.status.success() {
            return Err(std::io::Error::other(
                String::from_utf8_lossy(&out.stderr).trim().to_string(),
            ));
        }
        let mut blobs = Vec::with_capacity(frames_rgb.len());
        for i in 1..=frames_rgb.len() {
            let p = tmp_dir.join(format!("f_{i:05}.webp"));
            blobs.push(std::fs::read(&p)?);
        }
        Ok(blobs)
    })();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    if let Ok(blobs) = webp_try {
        if blobs.len() == frames_rgb.len() && blobs.iter().all(|b| b.len() > 16) {
            return Ok((blobs, PACK_CODEC_WEBP));
        }
    }

    // Parallel pure-Rust JPEG fallback when FFmpeg `libwebp` is unavailable.
    let n = frames_rgb.len();
    let workers = std::thread::available_parallelism().map_or(4, |k| k.get()).min(n).max(1);
    let chunk = n.div_ceil(workers);
    let jpegs = std::thread::scope(|sc| -> Result<Vec<Vec<u8>>> {
        let mut handles = Vec::with_capacity(workers);
        for wi in 0..workers {
            let lo = wi * chunk;
            let hi = (lo + chunk).min(n);
            if lo >= hi {
                continue;
            }
            let sl = &frames_rgb[lo..hi];
            handles.push(sc.spawn(move || -> Result<Vec<Vec<u8>>> {
                let mut part = Vec::with_capacity(sl.len());
                for fr in sl {
                    part.push(super::encode_jpeg_rgb8(fr, width, height, jpeg_fallback_quality)?);
                }
                Ok(part)
            }));
        }
        let mut all = Vec::with_capacity(n);
        for h in handles {
            all.extend(h.join().map_err(|_| err("JPEG encode worker panicked"))??);
        }
        Ok(all)
    })?;
    Ok((jpegs, PACK_CODEC_JPEG))
}

/// Build a crisp multi-pose full-frame overview contact grid (`pose_rows.len()` rows × `cols`
/// columns) showing each sway pose across key phoneme shapes (`sil, PP, FF, SS, IY, EH, AA, OH, OO`).
pub fn build_pose_contact_grid(
    pose_rows: &[Vec<Vec<u8>>],
    width: usize,
    height: usize,
) -> (Vec<u8>, usize, usize) {
    let rows = pose_rows.len().max(1);
    let cols = pose_rows.iter().map(Vec::len).max().unwrap_or(1).max(1);
    let (tw, th) = if cols >= 6 && width >= 256 && height >= 160 {
        (width / 2, height / 2)
    } else {
        (width, height)
    };
    let grid_w = tw * cols;
    let grid_h = th * rows;
    let mut out = vec![16u8; grid_w * grid_h * 3];
    for (row, panels) in pose_rows.iter().enumerate() {
        for (col, panel) in panels.iter().enumerate() {
            if panel.len() != width * height * 3 {
                continue;
            }
            let x0 = col * tw;
            let y0 = row * th;
            if tw == width && th == height {
                for y in 0..height {
                    let src = y * width * 3;
                    let dst = ((y0 + y) * grid_w + x0) * 3;
                    out[dst..dst + width * 3].copy_from_slice(&panel[src..src + width * 3]);
                }
            } else {
                for y in 0..th {
                    let sy0 = (y * 2).min(height - 1);
                    let sy1 = (sy0 + 1).min(height - 1);
                    for x in 0..tw {
                        let sx0 = (x * 2).min(width - 1);
                        let sx1 = (sx0 + 1).min(width - 1);
                        let i00 = (sy0 * width + sx0) * 3;
                        let i01 = (sy0 * width + sx1) * 3;
                        let i10 = (sy1 * width + sx0) * 3;
                        let i11 = (sy1 * width + sx1) * 3;
                        let dst = ((y0 + y) * grid_w + x0 + x) * 3;
                        for c in 0..3 {
                            let s = panel[i00 + c] as u16
                                + panel[i01 + c] as u16
                                + panel[i10 + c] as u16
                                + panel[i11 + c] as u16;
                            out[dst + c] = (s / 4) as u8;
                        }
                    }
                }
            }
            for x in 0..tw {
                let top = (y0 * grid_w + x0 + x) * 3;
                out[top] = 24;
                out[top + 1] = 28;
                out[top + 2] = 36;
            }
            for y in 0..th {
                let left = ((y0 + y) * grid_w + x0) * 3;
                out[left] = 24;
                out[left + 1] = 28;
                out[left + 2] = 36;
            }
        }
    }
    (out, grid_w, grid_h)
}

/// Write the compact, browser-downloadable **`OAIYAVP4` Full-Frame Pose-Graph Avatar Pack**
/// (`frames.bin`) to `path`.
///
/// Header (48 bytes):
/// - `b"OAIYAVP4"` (8 bytes)
/// - `width`, `height`, `fps`, `codec` (`0=JPEG, 1=WebP`), `idle_loop_count`, `loop_frames`,
///   `pose_count`, `viseme_count`, `variants_per_viseme`, `pool_frame_count` (`10 × u32` LE)
///
/// Body:
/// 1. Pose anchors (`pose_count × 2 × u32` LE): `(anchor_idle_loop, anchor_idle_frame)`
/// 2. Idle loop index table (`idle_loop_count × loop_frames × u32` LE)
/// 3. Pose-matched speaking index table (`pose_count × (viseme_count - 1) × variants_per_viseme × u32` LE)
/// 4. Deduplicated full-frame image pool (`pool_frame_count` entries of `u32 len + encoded bytes`)
#[allow(clippy::too_many_arguments)]
pub fn write_pack_binary_v4(
    path: &Path,
    width: usize,
    height: usize,
    fps: usize,
    codec: u32,
    pose_anchors: &[(usize, usize)],
    idle_loop_indices: &[Vec<u32>],
    pose_speaking_indices: &[Vec<u32>],
    viseme_count: usize,
    variants_per_viseme: usize,
    pool_blobs: &[Vec<u8>],
) -> Result<u64> {
    if idle_loop_indices.is_empty() || pose_anchors.is_empty() || pool_blobs.is_empty() {
        candle_core::bail!("write_pack_binary_v4: idle loops, pose anchors, and pool cannot be empty");
    }
    let loop_frames = idle_loop_indices[0].len();
    let expected_slots = viseme_count.saturating_sub(1) * variants_per_viseme.max(1);
    if pose_speaking_indices.len() != pose_anchors.len() {
        candle_core::bail!(
            "write_pack_binary_v4: pose_speaking_indices len {} != pose_anchors len {}",
            pose_speaking_indices.len(),
            pose_anchors.len()
        );
    }

    let est_bytes: usize = 64 + pool_blobs.iter().map(|b| b.len() + 4).sum::<usize>() + 4096;
    let mut buf = Vec::with_capacity(est_bytes);
    buf.extend_from_slice(PACK_MAGIC_V4);
    for v in [
        width as u32,
        height as u32,
        fps as u32,
        codec,
        idle_loop_indices.len() as u32,
        loop_frames as u32,
        pose_anchors.len() as u32,
        viseme_count as u32,
        variants_per_viseme.max(1) as u32,
        pool_blobs.len() as u32,
    ] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    for &(lp, fr) in pose_anchors {
        buf.extend_from_slice(&(lp as u32).to_le_bytes());
        buf.extend_from_slice(&(fr as u32).to_le_bytes());
    }
    for lp in idle_loop_indices {
        if lp.len() != loop_frames {
            candle_core::bail!("write_pack_binary_v4: idle loop len mismatch {} != {loop_frames}", lp.len());
        }
        for &idx in lp {
            buf.extend_from_slice(&idx.to_le_bytes());
        }
    }
    for (pi, slots) in pose_speaking_indices.iter().enumerate() {
        if slots.len() != expected_slots {
            candle_core::bail!(
                "write_pack_binary_v4: pose {pi} slot len {} != {expected_slots}",
                slots.len()
            );
        }
        for &idx in slots {
            buf.extend_from_slice(&idx.to_le_bytes());
        }
    }
    for blob in pool_blobs {
        buf.extend_from_slice(&(blob.len() as u32).to_le_bytes());
        buf.extend_from_slice(blob);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| err(format!("create pack dir failed: {e}")))?;
    }
    std::fs::write(path, &buf).map_err(|e| err(format!("write pack v4 frames.bin failed: {e}")))?;
    Ok(buf.len() as u64)
}

/// Detect hallucinated bottom-strip captions/subtitles or corner logos/watermarks by checking for
/// sharp unexpected high-contrast horizontal text edges or anomalous saturated corner pixels that
/// were NOT present in the clean original portrait (`head_rgb`).
pub fn has_border_text_or_logo_artifact(
    frame_rgb: &[u8],
    head_rgb: &[u8],
    width: usize,
    height: usize,
) -> bool {
    if frame_rgb.len() != width * height * 3 || head_rgb.len() != width * height * 3 || width < 32 || height < 32 {
        return false;
    }
    let y_bot = (height * 76) / 100;
    let x_left = (width * 22) / 100;
    let x_right = (width * 78) / 100;
    let mut text_edges = 0usize;
    let mut chroma_spikes = 0usize;
    let mut total = 0usize;

    for y in y_bot..height {
        let row = y * width * 3;
        for x in 1..(width - 1) {
            let i = row + x * 3;
            let i_prev = row + (x - 1) * 3;
            let fl = 0.299 * frame_rgb[i] as f32 + 0.587 * frame_rgb[i + 1] as f32 + 0.114 * frame_rgb[i + 2] as f32;
            let fl_p = 0.299 * frame_rgb[i_prev] as f32 + 0.587 * frame_rgb[i_prev + 1] as f32 + 0.114 * frame_rgb[i_prev + 2] as f32;
            let hl = 0.299 * head_rgb[i] as f32 + 0.587 * head_rgb[i + 1] as f32 + 0.114 * head_rgb[i + 2] as f32;
            let hl_p = 0.299 * head_rgb[i_prev] as f32 + 0.587 * head_rgb[i_prev + 1] as f32 + 0.114 * head_rgb[i_prev + 2] as f32;
            let f_edge = (fl - fl_p).abs();
            let h_edge = (hl - hl_p).abs();
            if f_edge > 34.0 && h_edge < 14.0 && (fl - hl).abs() > 24.0 {
                text_edges += 1;
            }
            if x < x_left || x >= x_right || y >= (height * 86) / 100 {
                let f_sat = frame_rgb[i].max(frame_rgb[i + 1]).max(frame_rgb[i + 2]) as i32
                    - frame_rgb[i].min(frame_rgb[i + 1]).min(frame_rgb[i + 2]) as i32;
                let h_sat = head_rgb[i].max(head_rgb[i + 1]).max(head_rgb[i + 2]) as i32
                    - head_rgb[i].min(head_rgb[i + 1]).min(head_rgb[i + 2]) as i32;
                if f_sat - h_sat > 38 {
                    chroma_spikes += 1;
                }
            }
            total += 1;
        }
    }
    let frac_edges = text_edges as f32 / total.max(1) as f32;
    let frac_chroma = chroma_spikes as f32 / total.max(1) as f32;
    frac_edges > 0.008 || frac_chroma > 0.006
}

/// Suppress anomalous overlay pixels at the image margins. Restoring the
/// lower quarter of a close-up can copy the resting jaw over the moving chin.
pub fn clean_border_artifacts_to_head(
    frame_rgb: &mut [u8],
    head_rgb: &[u8],
    width: usize,
    height: usize,
) {
    if frame_rgb.len() != width * height * 3 || head_rgb.len() != width * height * 3 || width < 32 || height < 32 {
        return;
    }
    for y in 0..height {
        let fy = (y as f32 + 0.5) / height as f32;
        let top = 1.0 - smooth_ramp(0.04, 0.10, fy);
        let bottom = smooth_ramp(0.89, 0.96, fy);
        for x in 0..width {
            let edge = (x.min(width - 1 - x) as f32 + 0.5) / width as f32;
            let side = 1.0 - smooth_ramp(0.12, 0.20, edge);
            let outer = side.max(top);
            let margin = outer.max(bottom);
            if margin == 0.0 {
                continue;
            }
            let i = (y * width + x) * 3;
            let dr = (frame_rgb[i] as i32 - head_rgb[i] as i32).abs();
            let dg = (frame_rgb[i + 1] as i32 - head_rgb[i + 1] as i32).abs();
            let db = (frame_rgb[i + 2] as i32 - head_rgb[i + 2] as i32).abs();
            let diff = (dr + dg + db) as f32 / 3.0;
            let f_sat = frame_rgb[i].max(frame_rgb[i + 1]).max(frame_rgb[i + 2]) as i32
                - frame_rgb[i].min(frame_rgb[i + 1]).min(frame_rgb[i + 2]) as i32;
            let h_sat = head_rgb[i].max(head_rgb[i + 1]).max(head_rgb[i + 2]) as i32
                - head_rgb[i].min(head_rgb[i + 1]).min(head_rgb[i + 2]) as i32;
            let sat_spike = (f_sat - h_sat).max(0);

            // Feather both the margin and the confidence. A hard difference
            // threshold cuts a serrated outline into moving hair and clothing.
            let contrast = smooth_ramp(34.0 - 16.0 * outer, 64.0, diff);
            let chroma = smooth_ramp(28.0 - 8.0 * outer, 52.0, sat_spike as f32);
            let alpha = 0.92 * margin * contrast.max(chroma);
            if alpha > 0.0 {
                let inv = 1.0 - alpha;
                frame_rgb[i] = (frame_rgb[i] as f32 * inv + head_rgb[i] as f32 * alpha).round().clamp(0.0, 255.0) as u8;
                frame_rgb[i + 1] = (frame_rgb[i + 1] as f32 * inv + head_rgb[i + 1] as f32 * alpha).round().clamp(0.0, 255.0) as u8;
                frame_rgb[i + 2] = (frame_rgb[i + 2] as f32 * inv + head_rgb[i + 2] as f32 * alpha).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Select a smooth, peak-centered **`GIF_FRAMES_PER_VISEME = 5`-frame (`200 ms`) real neural video
/// mini-GIF** `[f0, f1, peak, f3, f4]` for each of the 11 active visemes inside a pose's continuous
/// speaking bank:
/// - Prefers true real-video `[c-2, c-1, c, c+1, c+2]` when both approach (`c-2..c`) and release
///   (`c..c+2`) flow coherently on the same phoneme trajectory without abruptly cutting to another shape.
/// - When one side cuts away into a different syllable, cleanly reflects the coherent real-video side
///   (`[c-2, c-1, c, c-1, c-2]` or `[c+2, c+1, c, c+1, c+2]`) so every single viseme mini-GIF animates
///   smoothly **approach → peak → relax** with zero jarring mid-clip jumps!
pub fn select_viseme_gif_clips(
    head_rgb: &[u8],
    speaking_frames: &[Vec<u8>],
    audio_feats: &[FrameAudioFeatures],
    width: usize,
    height: usize,
    mb: MouthBox,
) -> [[usize; GIF_FRAMES_PER_VISEME]; VISEME_COUNT - 1] {
    select_viseme_gif_clips_guided(head_rgb, speaking_frames, audio_feats, width, height, mb, None)
}

pub fn select_viseme_gif_clips_guided(
    head_rgb: &[u8],
    speaking_frames: &[Vec<u8>],
    audio_feats: &[FrameAudioFeatures],
    width: usize,
    height: usize,
    mb: MouthBox,
    gt_visemes: Option<&[u8]>,
) -> [[usize; GIF_FRAMES_PER_VISEME]; VISEME_COUNT - 1] {
    let cores = select_viseme_exemplars_guided(head_rgb, speaking_frames, audio_feats, width, height, mb, gt_visemes);
    let n = speaking_frames.len();
    if n < 3 {
        let mut out = [[0usize; GIF_FRAMES_PER_VISEME]; VISEME_COUNT - 1];
        for (slot, &c) in cores.iter().enumerate() {
            out[slot] = [c; GIF_FRAMES_PER_VISEME];
        }
        return out;
    }

    let head_luma = sampled_mean_luma(head_rgb);
    let head_sharp = face_sharpness(head_rgb, width, height);
    let min_sharp = if head_sharp > 5.0 { head_sharp * 0.72 } else { 0.0 };
    let frame_valid: Vec<bool> = speaking_frames
        .iter()
        .map(|f| {
            !(head_luma > 25.0 && sampled_mean_luma(f) < 8.0)
                && (min_sharp <= 0.0 || face_sharpness(f, width, height) >= min_sharp)
        })
        .collect();
    let any_valid = frame_valid.iter().any(|&ok| ok);
    let pupil_pts = extract_pupil_dark_points(head_rgb, width, height);
    let metrics: Vec<FrameVisualMetrics> = speaking_frames
        .iter()
        .map(|f| measure_frame_visual(head_rgb, f, width, height, mb, &pupil_pts))
        .collect();

    let contiguous = |a: usize, b: usize| -> bool {
        if a >= n || b >= n || (any_valid && (!frame_valid[a] || !frame_valid[b])) {
            return false;
        }
        let fa = &speaking_frames[a];
        let fb = &speaking_frames[b];
        if fa.len() != fb.len() || fa.is_empty() {
            return false;
        }
        let mut diff = 0u64;
        let mut cnt = 0u64;
        let step = (fa.len() / 240).max(1) * 3;
        let mut i = 0usize;
        while i + 2 < fa.len() {
            diff += (fa[i] as i32 - fb[i] as i32).unsigned_abs() as u64
                + (fa[i + 1] as i32 - fb[i + 1] as i32).unsigned_abs() as u64
                + (fa[i + 2] as i32 - fb[i + 2] as i32).unsigned_abs() as u64;
            cnt += 3;
            i += step;
        }
        (diff as f32 / cnt.max(1) as f32) < 12.0
    };

    // Check whether moving `from -> to` stays smoothly on the same phoneme gesture (gentle mouth
    // transition without jumping across an opposite syllable or dropping abruptly to closed).
    let smooth_step = |a: usize, b: usize| -> bool {
        contiguous(a, b) && roi_visual_dist(&metrics[a].roi_sig, &metrics[b].roi_sig) < 0.14
    };

    let mut out = [[0usize; GIF_FRAMES_PER_VISEME]; VISEME_COUNT - 1];
    for (slot, &c) in cores.iter().enumerate() {
        let has_m1 = c >= 1 && smooth_step(c - 1, c);
        let has_m2 = has_m1 && c >= 2 && smooth_step(c - 2, c - 1);
        let has_p1 = c + 1 < n && smooth_step(c, c + 1);
        let has_p2 = has_p1 && c + 2 < n && smooth_step(c + 1, c + 2);

        // Prefer gentler approach/release ends than the peak `c` (so `f0 -> f1 -> peak -> f3 -> f4`
        // visibly eases INTO the phoneme and eases OUT of it!).
        let core_delta = metrics[c].mouth_delta;
        let left_eases = has_m1 && metrics[c - 1].mouth_delta <= core_delta * 1.12;
        let right_eases = has_p1 && metrics[c + 1].mouth_delta <= core_delta * 1.12;

        out[slot] = if has_m2 && has_p2 && left_eases && right_eases {
            [c - 2, c - 1, c, c + 1, c + 2]
        } else if has_m2 && left_eases && (!has_p1 || !right_eases) {
            [c - 2, c - 1, c, c - 1, c - 2]
        } else if has_p2 && right_eases && (!has_m1 || !left_eases) {
            [c + 2, c + 1, c, c + 1, c + 2]
        } else if has_m1 && has_p1 {
            let m2 = if has_m2 { c - 2 } else { c - 1 };
            let p2 = if has_p2 { c + 2 } else { c + 1 };
            [m2, c - 1, c, c + 1, p2]
        } else if has_m1 {
            let m2 = if has_m2 { c - 2 } else { c - 1 };
            [m2, c - 1, c, c - 1, m2]
        } else if has_p1 {
            let p2 = if has_p2 { c + 2 } else { c + 1 };
            [p2, c + 1, c, c + 1, p2]
        } else {
            [c; GIF_FRAMES_PER_VISEME]
        };
    }
    out
}

// ── Transparent RGBA WebP Pack Matte Extraction & Color Decontamination ──────

/// Decode a base64 RGBA PNG (e.g. from OAIY Studio's BiRefNet `/v1/images/background_removal`),
/// composite the cutout onto a spotless uniform neutral studio backdrop (`NEUTRAL_MATTE_BG`),
/// and return `(data_url_png, resized_alpha_u8_at_target_dims_when_requested)` so baking works
/// cleanly even when the user uploads a photo with a cluttered room or outdoor background!
pub fn prepare_neutral_backdrop_portrait_from_png_b64(png_b64: &str) -> Option<(String, Vec<u8>, usize, usize)> {
    let raw = super::b64_decode(png_b64).ok()?;
    let dyn_img = image::load_from_memory(&raw).ok()?;
    let rgba = dyn_img.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w < 16 || h < 16 {
        return None;
    }
    let mut comp = image::RgbImage::new(w, h);
    let mut alpha = Vec::with_capacity((w * h) as usize);
    let [br, bg, bb] = NEUTRAL_MATTE_BG;
    for y in 0..h {
        for x in 0..w {
            let p = rgba.get_pixel(x, y);
            let a = p[3] as f32 / 255.0;
            let inv = 1.0 - a;
            let r = (p[0] as f32 * a + br as f32 * inv).round().clamp(0.0, 255.0) as u8;
            let g = (p[1] as f32 * a + bg as f32 * inv).round().clamp(0.0, 255.0) as u8;
            let b = (p[2] as f32 * a + bb as f32 * inv).round().clamp(0.0, 255.0) as u8;
            comp.put_pixel(x, y, image::Rgb([r, g, b]));
            alpha.push(p[3]);
        }
    }
    let mut png_out = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(comp)
        .write_to(&mut png_out, image::ImageFormat::Png)
        .ok()?;
    let url = format!("data:image/png;base64,{}", super::b64_encode(&png_out.into_inner()));
    Some((url, alpha, w as usize, h as usize))
}

/// Resize a single-channel alpha matte (`src_w × src_h`) to `(dst_w × dst_h)` using bilinear
/// sampling (matching how `start_session` center-crops/resizes the portrait!).
pub fn resize_alpha_matte_cover(
    alpha: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h && alpha.len() == src_w * src_h {
        return alpha.to_vec();
    }
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 || alpha.len() != src_w * src_h {
        return vec![255u8; dst_w * dst_h];
    }
    // Match cover-crop aspect ratio cleanly so alpha aligns pixel-for-pixel with `head_rgb`.
    let src_ar = src_w as f32 / src_h as f32;
    let dst_ar = dst_w as f32 / dst_h as f32;
    let (crop_x, crop_y, crop_w, crop_h) = if src_ar > dst_ar {
        let cw = (src_h as f32 * dst_ar).min(src_w as f32);
        ((src_w as f32 - cw) * 0.5, 0.0f32, cw, src_h as f32)
    } else {
        let ch = (src_w as f32 / dst_ar).min(src_h as f32);
        (0.0f32, (src_h as f32 - ch) * 0.5, src_w as f32, ch)
    };
    let mut out = vec![0u8; dst_w * dst_h];
    for dy in 0..dst_h {
        let sy = (crop_y + ((dy as f32 + 0.5) / dst_h as f32) * crop_h - 0.5)
            .clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        for dx in 0..dst_w {
            let sx = (crop_x + ((dx as f32 + 0.5) / dst_w as f32) * crop_w - 0.5)
                .clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let a00 = alpha[y0 * src_w + x0] as f32;
            let a10 = alpha[y0 * src_w + x1] as f32;
            let a01 = alpha[y1 * src_w + x0] as f32;
            let a11 = alpha[y1 * src_w + x1] as f32;
            let top = a00 + (a10 - a00) * fx;
            let bot = a01 + (a11 - a01) * fx;
            out[dy * dst_w + dx] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// Pure-Rust border-seeded studio portrait alpha matte fallback when BiRefNet isn't configured.
/// Flood-fills connected backdrop pixels from the outer top/left/right borders with adaptive
/// tolerance, protects the central face/torso region, and softly feathers hair/shoulder edges.
pub fn estimate_border_matte(head_rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    let n = width * height;
    if head_rgb.len() != n * 3 || width < 16 || height < 16 {
        return vec![255u8; n];
    }
    // Sample left/right/top outer border median RGB for the studio backdrop reference.
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    for x in 0..width {
        for y in 0..(height / 14).max(2) {
            let i = (y * width + x) * 3;
            rs.push(head_rgb[i]);
            gs.push(head_rgb[i + 1]);
            bs.push(head_rgb[i + 2]);
        }
    }
    for y in 0..(height * 85 / 100) {
        for x in [0, 1, 2, width - 3, width - 2, width - 1] {
            let i = (y * width + x) * 3;
            rs.push(head_rgb[i]);
            gs.push(head_rgb[i + 1]);
            bs.push(head_rgb[i + 2]);
        }
    }
    rs.sort_unstable();
    gs.sort_unstable();
    bs.sort_unstable();
    let mid = rs.len() / 2;
    let bg = [rs[mid] as f32, gs[mid] as f32, bs[mid] as f32];

    // Measure backdrop variance along the border to adapt gradient tolerance cleanly.
    let mut border_dists = Vec::with_capacity(rs.len());
    for i in 0..rs.len() {
        let d = ((rs[i] as f32 - bg[0]).powi(2)
            + (gs[i] as f32 - bg[1]).powi(2)
            + (bs[i] as f32 - bg[2]).powi(2))
        .sqrt();
        border_dists.push(d);
    }
    border_dists.sort_by(|a, b| a.total_cmp(b));
    let p90 = border_dists[(border_dists.len() * 90) / 100];
    let hard_tol = (p90 * 1.45 + 16.0).clamp(24.0, 62.0);
    let step_tol = 22.0f32;

    let mut is_bg = vec![false; n];
    let mut queue = std::collections::VecDeque::new();
    let seed_if_bg = |x: usize, y: usize, is_bg: &mut [bool], q: &mut std::collections::VecDeque<(usize, usize)>| {
        let idx = y * width + x;
        if is_bg[idx] {
            return;
        }
        let pi = idx * 3;
        let d = ((head_rgb[pi] as f32 - bg[0]).powi(2)
            + (head_rgb[pi + 1] as f32 - bg[1]).powi(2)
            + (head_rgb[pi + 2] as f32 - bg[2]).powi(2))
        .sqrt();
        if d <= hard_tol * 1.15 {
            is_bg[idx] = true;
            q.push_back((x, y));
        }
    };
    for x in 0..width {
        seed_if_bg(x, 0, &mut is_bg, &mut queue);
    }
    for y in 0..height {
        seed_if_bg(0, y, &mut is_bg, &mut queue);
        seed_if_bg(width - 1, y, &mut is_bg, &mut queue);
    }

    while let Some((x, y)) = queue.pop_front() {
        let ci = (y * width + x) * 3;
        let cr = head_rgb[ci] as f32;
        let cg = head_rgb[ci + 1] as f32;
        let cb = head_rgb[ci + 2] as f32;
        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
            if nx >= width || ny >= height {
                continue;
            }
            let nidx = ny * width + nx;
            if is_bg[nidx] {
                continue;
            }
            let ni = nidx * 3;
            let nr = head_rgb[ni] as f32;
            let ng = head_rgb[ni + 1] as f32;
            let nb = head_rgb[ni + 2] as f32;
            let d_bg = ((nr - bg[0]).powi(2) + (ng - bg[1]).powi(2) + (nb - bg[2]).powi(2)).sqrt();
            let d_nb = ((nr - cr).powi(2) + (ng - cg).powi(2) + (nb - cb).powi(2)).sqrt();
            if d_bg <= hard_tol && d_nb <= step_tol {
                is_bg[nidx] = true;
                queue.push_back((nx, ny));
            }
        }
    }

    let raw_a: Vec<u8> = is_bg.into_iter().map(|b| if b { 0 } else { 255 }).collect();
    // 3x3 soft feather pass for smooth anti-aliased portrait edges.
    let mut out = raw_a.clone();
    for y in 1..(height - 1) {
        for x in 1..(width - 1) {
            let mut sum = 0u32;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    let w = if dx == 0 && dy == 0 { 4 } else if dx == 0 || dy == 0 { 2 } else { 1 };
                    sum += raw_a[((y as isize + dy) as usize) * width + ((x as isize + dx) as usize)] as u32 * w;
                }
            }
            out[y * width + x] = (sum / 16) as u8;
        }
    }
    out
}

/// Fast 2-pass Manhattan/Chamfer distance transform (clamped to `0..=64` px) for binary masks.
fn chamfer_distance(mask: &[bool], width: usize, height: usize) -> Vec<u8> {
    const INF: u16 = 64;
    let mut d = vec![INF; width * height];
    for (i, &m) in mask.iter().enumerate() {
        if m {
            d[i] = 0;
        }
    }
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let mut v = d[idx];
            if x > 0 {
                v = v.min(d[idx - 1].saturating_add(1));
            }
            if y > 0 {
                v = v.min(d[idx - width].saturating_add(1));
            }
            d[idx] = v;
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let idx = y * width + x;
            let mut v = d[idx];
            if x + 1 < width {
                v = v.min(d[idx + 1].saturating_add(1));
            }
            if y + 1 < height {
                v = v.min(d[idx + width].saturating_add(1));
            }
            d[idx] = v;
        }
    }
    d.into_iter().map(|v| v.min(64) as u8).collect()
}

/// Estimate a smooth full-frame background RGB model from the background region (`head_alpha < 20`)
/// so per-frame silhouette matting & halo color decontamination track gradient studio backdrops too!
fn estimate_full_backdrop_rgb(
    head_rgb: &[u8],
    head_alpha: &[u8],
    width: usize,
    height: usize,
    uniform_bg: Option<[u8; 3]>,
) -> Vec<u8> {
    let n = width * height;
    if let Some([r, g, b]) = uniform_bg {
        let mut out = Vec::with_capacity(n * 3);
        for _ in 0..n {
            out.push(r);
            out.push(g);
            out.push(b);
        }
        return out;
    }
    let mut bg = head_rgb.to_vec();
    // Compute global fallback median from definitely-background pixels.
    let mut rs = Vec::new();
    let mut gs = Vec::new();
    let mut bs = Vec::new();
    for i in 0..n {
        if head_alpha[i] < 20 {
            rs.push(head_rgb[i * 3]);
            gs.push(head_rgb[i * 3 + 1]);
            bs.push(head_rgb[i * 3 + 2]);
        }
    }
    let global = if rs.len() >= 16 {
        rs.sort_unstable();
        gs.sort_unstable();
        bs.sort_unstable();
        let m = rs.len() / 2;
        [rs[m], gs[m], bs[m]]
    } else {
        NEUTRAL_MATTE_BG
    };

    // Horizontally interpolate across the foreground silhouette per scanline so studio vignettes
    // smoothly continue right behind the hair and shoulders!
    for y in 0..height {
        let row = y * width;
        let mut left_rgb = global;
        for x in 0..width {
            if head_alpha[row + x] < 20 {
                let pi = (row + x) * 3;
                left_rgb = [head_rgb[pi], head_rgb[pi + 1], head_rgb[pi + 2]];
                break;
            }
        }
        let mut right_rgb = left_rgb;
        for x in (0..width).rev() {
            if head_alpha[row + x] < 20 {
                let pi = (row + x) * 3;
                right_rgb = [head_rgb[pi], head_rgb[pi + 1], head_rgb[pi + 2]];
                break;
            }
        }
        for x in 0..width {
            if head_alpha[row + x] >= 20 {
                let t = x as f32 / (width.saturating_sub(1).max(1)) as f32;
                let pi = (row + x) * 3;
                bg[pi] = (left_rgb[0] as f32 * (1.0 - t) + right_rgb[0] as f32 * t).round() as u8;
                bg[pi + 1] = (left_rgb[1] as f32 * (1.0 - t) + right_rgb[1] as f32 * t).round() as u8;
                bg[pi + 2] = (left_rgb[2] as f32 * (1.0 - t) + right_rgb[2] as f32 * t).round() as u8;
            }
        }
    }
    bg
}

/// The border matte can mark a half-covered pixel as opaque. Look across
/// the edge for a solid foreground sample and estimate coverage from the
/// projection onto the line between the two colors. Keep the existing
/// matte for low contrast and for unrelated colors such as highlights.
fn edge_coverage(pixel: [f32; 3], fg: &[u8], bg: [f32; 3]) -> Option<f32> {
    let mut dot = 0.;
    let mut contrast = 0.;
    let mut distance = 0.;
    for c in 0..3 {
        let d = pixel[c] - bg[c];
        let f = fg[c] as f32 - bg[c];
        dot += d * f;
        contrast += f * f;
        distance += d * d;
    }
    if contrast < 64. * 64. || dot <= 0. || dot >= contrast {
        return None;
    }
    let coverage = dot / contrast;
    (distance - coverage * dot <= 3. * 22. * 22.).then_some(coverage)
}

/// Convert the frame pool to RGBA using either the neural portrait matte
/// or the border matte, with per-frame registration and edge refinement.
pub fn extract_transparent_rgba_frames(
    pool_rgb: &[Vec<u8>],
    head_rgb: &[u8],
    head_alpha: &[u8],
    width: usize,
    height: usize,
    mb: MouthBox,
    uniform_bg: Option<[u8; 3]>,
) -> Vec<Vec<u8>> {
    let n = width * height;
    if width < 17 || height < 17 || pool_rgb.is_empty() || head_rgb.len() != n * 3 || head_alpha.len() != n {
        return pool_rgb
            .iter()
            .map(|fr| {
                let mut out = Vec::with_capacity(n * 4);
                for px in fr.chunks_exact(3) {
                    out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
                out
            })
            .collect();
    }

    let bg_rgb = estimate_full_backdrop_rgb(head_rgb, head_alpha, width, height, uniform_bg);
    let fg_mask: Vec<bool> = head_alpha.iter().map(|&a| a >= 128).collect();
    let bg_mask: Vec<bool> = fg_mask.iter().map(|&f| !f).collect();
    // `dist_in[i]`: pixels deep inside the solid person (>= 7 px inside -> guaranteed opaque 255)
    let dist_in = chamfer_distance(&bg_mask, width, height);
    // `dist_out[i]`: pixels far outside the person (>= 18 px outside -> guaranteed transparent 0)
    let dist_out = chamfer_distance(&fg_mask, width, height);

    // Tighter, halo-free color thresholds measured against EACH frame's own background RGB!
    let (lo_d, hi_d) = if uniform_bg.is_some() { (18.0f32, 46.0f32) } else { (22.0f32, 52.0f32) };
    let inv_span = 1.0 / (hi_d - lo_d);

    let process_one = |frame_rgb: &[u8]| -> Vec<u8> {
        let mut rgba = vec![0u8; n * 4];
        if frame_rgb.len() != n * 3 {
            return rgba;
        }
        // Registration samples frame(x - dx, y - dy) for each anchor pixel.
        // Here we need the inverse, the anchor matte at each frame pixel.
        let (dx, dy) = align_face_offset(head_rgb, frame_rgb, width, height, mb);
        let anchor_x = |x: usize| (x as isize + dx).clamp(0, width as isize - 1) as usize;
        let anchor_y = |y: usize| (y as isize + dy).clamp(0, height as isize - 1) as usize;

        // Estimate this frame's OWN per-frame background exposure offset from definite-background
        // pixels (`dist_out >= 16`), so slight diffusion brightness drift never leaves halos or patches!
        let mut d_r = 0.0f64;
        let mut d_g = 0.0f64;
        let mut d_b = 0.0f64;
        let mut bg_cnt = 0usize;
        for y in (0..height).step_by(3) {
            let row = y * width;
            let srow = anchor_y(y) * width;
            for x in (0..width).step_by(3) {
                let si = srow + anchor_x(x);
                if dist_out[si] >= 16 {
                    let pi = (row + x) * 3;
                    d_r += frame_rgb[pi] as f64 - bg_rgb[pi] as f64;
                    d_g += frame_rgb[pi + 1] as f64 - bg_rgb[pi + 1] as f64;
                    d_b += frame_rgb[pi + 2] as f64 - bg_rgb[pi + 2] as f64;
                    bg_cnt += 1;
                }
            }
        }
        let (off_r, off_g, off_b) = if bg_cnt >= 32 {
            let inv = 1.0 / bg_cnt as f64;
            (
                (d_r * inv).clamp(-45.0, 45.0) as f32,
                (d_g * inv).clamp(-45.0, 45.0) as f32,
                (d_b * inv).clamp(-45.0, 45.0) as f32,
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        for y in 0..height {
            let row = y * width;
            let srow = anchor_y(y) * width;
            for x in 0..width {
                let i = row + x;
                let si = srow + anchor_x(x);
                let pi = i * 3;
                let fr = frame_rgb[pi] as f32;
                let fg = frame_rgb[pi + 1] as f32;
                let fb = frame_rgb[pi + 2] as f32;
                let br = (bg_rgb[pi] as f32 + off_r).clamp(0.0, 255.0);
                let bg_g = (bg_rgb[pi + 1] as f32 + off_g).clamp(0.0, 255.0);
                let bb = (bg_rgb[pi + 2] as f32 + off_b).clamp(0.0, 255.0);

                let di = dist_in[si];
                let do_ = dist_out[si];
                let prior_a = head_alpha[si] as f32 / 255.0;

                let a_f: f32 = if di >= 12 {
                    1.0
                } else if do_ >= 10 {
                    // Strictly zero outside the 10-px silhouette halo margin -> zero stray patches!
                    0.0
                } else {
                    let dr = fr - br;
                    let dg = fg - bg_g;
                    let db = fb - bb;
                    let dist = (0.30 * dr * dr + 0.59 * dg * dg + 0.11 * db * db).sqrt() * 1.732;
                    let raw_c = ((dist - lo_d) * inv_span).clamp(0.0, 1.0);
                    let color_a = raw_c * raw_c * (3.0 - 2.0 * raw_c);
                    // Measure whether the anchor portrait pixel at `si` contrasted strongly against
                    // the neutral studio backdrop (true for hair/skin/ears, false for grey clothing).
                    let hpi = si * 3;
                    let hdr = head_rgb[hpi] as f32 - bg_rgb[hpi] as f32;
                    let hdg = head_rgb[hpi + 1] as f32 - bg_rgb[hpi + 1] as f32;
                    let hdb = head_rgb[hpi + 2] as f32 - bg_rgb[hpi + 2] as f32;
                    let head_bg_dist = (0.30 * hdr * hdr + 0.59 * hdg * hdg + 0.11 * hdb * hdb).sqrt() * 1.732;
                    if di >= 2 {
                        // Inside nominal silhouette (2..11 px): if head tilt/sway exposed neutral
                        // studio backdrop where high-contrast hair/skin used to be, cleanly key
                        // out the exposed rim while keeping grey clothing 100% solid!
                        if uniform_bg.is_some() && head_bg_dist > 40.0 && color_a < 0.35 {
                            color_a
                        } else if di >= 6 {
                            1.0
                        } else {
                            let t = (di as f32 - 2.0) / 4.0;
                            let edge_a = prior_a.max(color_a * 0.90);
                            edge_a * (1.0 - t) + 1.0 * t
                        }
                    } else {
                        // Crisp 9-px hair & shoulder edge zone: follow neural BiRefNet alpha gated
                        // cleanly by per-frame backdrop distance so there is ZERO grey halo!
                        let falloff = (1.0 - (do_ as f32 / 10.0)).clamp(0.0, 1.0);
                        let live_a = color_a * falloff * falloff;
                        let base_keep = if uniform_bg.is_some() && head_bg_dist > 40.0 { 0.05 } else { 0.20 };
                        let fused = if prior_a > 0.08 {
                            (prior_a * (base_keep + (1.0 - base_keep) * color_a)).max(live_a)
                        } else {
                            live_a
                        };
                        if fused < 0.06 { 0.0 } else { fused.clamp(0.0, 1.0) }
                    }
                };

                let mut a_f = a_f;
                if a_f > 0. && di <= 4 && do_ <= 5 {
                    // Sample along the local matte normal. Use only pairs
                    // that straddle the contour in both coordinate systems.
                    let mut best = 0;
                    let mut sample = None;
                    for (sx, sy) in [(5isize, 0isize), (0, 5), (4, 4), (4, -4)] {
                        if x.min(width - 1 - x) < sx.unsigned_abs() || y.min(height - 1 - y) < sy.unsigned_abs() {
                            continue;
                        }
                        let delta = sy * width as isize + sx;
                        for d in [delta, -delta] {
                            let inner = i.checked_add_signed(d).unwrap();
                            let outer = i.checked_add_signed(-d).unwrap();
                            let a = dist_in[anchor_y(inner / width) * width + anchor_x(inner % width)];
                            let b = dist_out[anchor_y(outer / width) * width + anchor_x(outer % width)];
                            if a >= 2 && b >= 2 && a.min(b) > best {
                                best = a.min(b);
                                sample = Some(inner * 3);
                            }
                        }
                    }
                    if let Some(f) = sample {
                        if let Some(coverage) = edge_coverage([fr, fg, fb], &frame_rgb[f..f+3], [br, bg_g, bb]) {
                            a_f = a_f.min(coverage);
                        }
                    }
                }
                let a_u8 = (a_f * 255.0).round().clamp(0.0, 255.0) as u8;
                let oi = i * 4;
                if a_u8 == 0 {
                    rgba[oi] = 0;
                    rgba[oi + 1] = 0;
                    rgba[oi + 2] = 0;
                    rgba[oi + 3] = 0;
                } else if a_u8 >= 246 {
                    rgba[oi] = frame_rgb[pi];
                    rgba[oi + 1] = frame_rgb[pi + 1];
                    rgba[oi + 2] = frame_rgb[pi + 2];
                    rgba[oi + 3] = 255;
                } else {
                    // Halo-free edge color decontamination: strip residual studio backdrop tint
                    // from semi-transparent hair & shoulder border pixels!
                    let inv = 1.0 - a_f;
                    let denom = a_f.max(0.32);
                    let cr = ((fr - inv * br) / denom).clamp(0.0, 255.0);
                    let cg = ((fg - inv * bg_g) / denom).clamp(0.0, 255.0);
                    let cb = ((fb - inv * bb) / denom).clamp(0.0, 255.0);
                    rgba[oi] = cr.round() as u8;
                    rgba[oi + 1] = cg.round() as u8;
                    rgba[oi + 2] = cb.round() as u8;
                    rgba[oi + 3] = a_u8;
                }
            }
        }
        rgba
    };

    let workers = std::thread::available_parallelism().map_or(4, |k| k.get()).min(pool_rgb.len()).max(1);
    let chunk = pool_rgb.len().div_ceil(workers);
    std::thread::scope(|sc| {
        let mut handles = Vec::with_capacity(workers);
        for wi in 0..workers {
            let lo = wi * chunk;
            let hi = (lo + chunk).min(pool_rgb.len());
            if lo >= hi {
                continue;
            }
            let slice = &pool_rgb[lo..hi];
            let p_ref = &process_one;
            handles.push(sc.spawn(move || slice.iter().map(|fr| p_ref(fr)).collect::<Vec<_>>()));
        }
        let mut all = Vec::with_capacity(pool_rgb.len());
        for h in handles {
            if let Ok(part) = h.join() {
                all.extend(part);
            }
        }
        all
    })
}

/// Encode a batch of transparent RGBA32 full frames into compact lossy RGBA WebP (`Q=86`,
/// `alpha_quality=92`) via FFmpeg `libwebp` (~6–9 KB/frame at 448×256 -> ~1.6–2.3 MB for 250+
/// transparent HD frames!). Falls back cleanly to parallel RGBA PNG if FFmpeg is unavailable.
pub fn encode_frames_compact_rgba_batch(
    ffmpeg: &Path,
    frames_rgba: &[Vec<u8>],
    width: usize,
    height: usize,
    webp_quality: u8,
) -> Result<(Vec<Vec<u8>>, u32)> {
    if frames_rgba.is_empty() {
        return Ok((Vec::new(), PACK_CODEC_WEBP_ALPHA));
    }
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp_dir = std::env::temp_dir().join(format!("oaiy_avp4_webpa_{}_{stamp}", std::process::id()));
    let webp_try = (|| -> std::io::Result<Vec<Vec<u8>>> {
        std::fs::create_dir_all(&tmp_dir)?;
        let out_pat = tmp_dir.join("f_%05d.webp");
        let mut cmd = std::process::Command::new(ffmpeg);
        cmd.args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            &format!("{width}x{height}"),
            "-r",
            "25",
            "-i",
            "pipe:0",
            "-c:v",
            "libwebp",
            "-quality",
            &webp_quality.clamp(60, 96).to_string(),
            "-compression_level",
            "5",
        ])
        .arg(&out_pat)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let mut child = cmd.spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            for fr in frames_rgba {
                stdin.write_all(fr)?;
            }
        }
        let out = child.wait_with_output()?;
        if !out.status.success() {
            return Err(std::io::Error::other(
                String::from_utf8_lossy(&out.stderr).trim().to_string(),
            ));
        }
        let mut blobs = Vec::with_capacity(frames_rgba.len());
        for i in 1..=frames_rgba.len() {
            let p = tmp_dir.join(format!("f_{i:05}.webp"));
            blobs.push(std::fs::read(&p)?);
        }
        Ok(blobs)
    })();
    let _ = std::fs::remove_dir_all(&tmp_dir);
    if let Ok(blobs) = webp_try {
        if blobs.len() == frames_rgba.len() && blobs.iter().all(|b| b.len() > 16) {
            return Ok((blobs, PACK_CODEC_WEBP_ALPHA));
        }
    }

    // Fallback: lossless RGBA WebP via `image` crate (built-in pure Rust!).
    let mut out = Vec::with_capacity(frames_rgba.len());
    for fr in frames_rgba {
        let Some(img) = image::RgbaImage::from_raw(width as u32, height as u32, fr.clone()) else {
            candle_core::bail!("invalid RGBA buffer size for fallback WebP encode");
        };
        let mut cur = std::io::Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut cur, image::ImageFormat::WebP)
            .map_err(|e| err(format!("RGBA WebP fallback encode failed: {e}")))?;
        out.push(cur.into_inner());
    }
    Ok((out, PACK_CODEC_WEBP_ALPHA))
}

/// High-level helper used by both LongCat & Vidu-S3 `OAIYAVP4` baking: encodes either transparent
/// RGBA WebP (`PACK_CODEC_WEBP_ALPHA`) when `transparent == true` or compact opaque WebP/JPEG.
#[allow(clippy::too_many_arguments)]
pub fn encode_v4_pool_frames(
    ffmpeg: &Path,
    pool_rgb: &[Vec<u8>],
    head_rgb: &[u8],
    head_alpha_opt: Option<&[u8]>,
    uniform_bg: Option<[u8; 3]>,
    width: usize,
    height: usize,
    mb: MouthBox,
    transparent: bool,
    webp_quality: u8,
    jpeg_fallback_quality: u8,
) -> Result<(Vec<Vec<u8>>, u32)> {
    if !transparent {
        return encode_frames_compact_batch(
            ffmpeg,
            pool_rgb,
            width,
            height,
            webp_quality,
            jpeg_fallback_quality,
        );
    }
    let fallback_alpha;
    let alpha_slice = match head_alpha_opt {
        Some(a) if a.len() == width * height => a,
        _ => {
            fallback_alpha = estimate_border_matte(head_rgb, width, height);
            &fallback_alpha
        }
    };
    let rgba_pool = extract_transparent_rgba_frames(
        pool_rgb,
        head_rgb,
        alpha_slice,
        width,
        height,
        mb,
        uniform_bg,
    );
    encode_frames_compact_rgba_batch(ffmpeg, &rgba_pool, width, height, webp_quality)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seamless_loop_tail_blends_smoothly_to_head() {
        let head = vec![100u8; 32 * 32 * 3];
        let mut frames = vec![vec![200u8; 32 * 32 * 3]; 24];
        blend_seamless_loop_tail(&mut frames, &head, 6);
        // Frame 0 eases smoothly from head (between 100 and 200), middle stays near 200 (capped ±6 luma),
        // and tail lands identically on head (100).
        assert!(frames[0][0] < 200 && frames[0][0] > 100);
        assert!(frames[10][0] >= 194);
        assert!(frames[18][0] < frames[10][0] && frames[18][0] > 100);
        assert!(frames[20][0] < frames[18][0]);
        assert_eq!(frames[23][0], 100);
    }

    #[test]
    fn calibration_speech_covers_all_12_phoneme_bands() {
        let bursts = synthesize_calibration_speech_48k(5);
        assert_eq!(bursts.len(), 5);
        assert_eq!(bursts[0].0.len(), 48_000);
        let mut max_rms = 0.0f32;
        let mut min_rms = 1.0f32;
        let mut max_zcr = 0.0f32;
        let mut max_b0 = 0.0f32;
        let mut max_b2 = 0.0f32;
        let mut max_b4 = 0.0f32;
        let mut max_b5 = 0.0f32;
        for (l, _) in &bursts {
            for win in l.chunks_exact(2_000) {
                let f = analyze_audio_frame_48k(win);
                max_rms = max_rms.max(f.rms);
                min_rms = min_rms.min(f.rms);
                max_zcr = max_zcr.max(f.zcr);
                if f.rms > 0.02 {
                    max_b0 = max_b0.max(f.b0_sub);
                    max_b2 = max_b2.max(f.b2_f1_hi);
                    max_b4 = max_b4.max(f.b4_f2_hi);
                    max_b5 = max_b5.max(f.b5_sibil);
                }
            }
        }
        assert!(max_rms > 0.08, "expected voiced speech energy, got {max_rms}");
        assert!(min_rms < 0.005, "expected silent stop segments, got {min_rms}");
        assert!(max_zcr > 0.14, "expected high-ZCR fricatives, got {max_zcr}");
        assert!(max_b0 > 0.25, "expected sub-350 Hz OO/PP murmur energy, got {max_b0}");
        assert!(max_b2 > 0.16, "expected open AA F1 energy, got {max_b2}");
        assert!(max_b4 > 0.15, "expected bright IY/CH energy, got {max_b4}");
        assert!(max_b5 > 0.15, "expected >4 kHz SS/FF energy, got {max_b5}");
    }

    #[test]
    fn mouth_box_discovery_pinpoints_audio_correlated_region() {
        let (w, h) = (128usize, 128usize);
        let head = vec![180u8; w * h * 3];
        let mut frames = Vec::new();
        let mut feats = Vec::new();
        for t in 0..24 {
            let loud = t % 2 == 1;
            let mut f = head.clone();
            if loud {
                for y in 70..84 {
                    for x in 54..74 {
                        let i = (y * w + x) * 3;
                        f[i] = 40;
                        f[i + 1] = 30;
                        f[i + 2] = 35;
                    }
                }
                if t == 3 || t == 7 {
                    for y in 36..48 {
                        for x in 42..86 {
                            let i = (y * w + x) * 3;
                            f[i] = 0;
                            f[i + 1] = 0;
                            f[i + 2] = 0;
                        }
                    }
                }
            }
            frames.push(f);
            feats.push(FrameAudioFeatures {
                rms: if loud { 0.18 } else { 0.002 },
                b2_f1_hi: 0.4,
                low_ratio: 0.3,
                mid_ratio: 0.5,
                high_ratio: 0.2,
                zcr: 0.04,
                ..Default::default()
            });
        }
        let mb = detect_mouth_box(&head, &frames, &feats, w, h);
        assert!((mb.cx - 64.0).abs() < 12.0, "expected cx near 64, got {}", mb.cx);
        assert!((mb.cy - 78.0).abs() < 14.0, "expected cy near 78, got {}", mb.cy);
    }

    #[test]
    fn select_11_distinct_viseme_exemplars_from_synthetic_bank() {
        let (w, h) = (96usize, 96usize);
        let head = vec![160u8; w * h * 3];
        let mb = MouthBox { cx: 48.0, cy: 56.0, rx: 16.0, ry: 14.0 };
        let mut frames = Vec::new();
        let mut feats = Vec::new();
        // Generate 36 varied candidate mouth shapes (open dark, bright teeth, wide smile, tight round, closed press).
        for t in 0..36 {
            let mut f = head.clone();
            let rad_x = 3 + (t % 9) as isize;
            let rad_y = 1 + ((t * 5) % 8) as isize;
            let bright_teeth = t % 3 == 0;
            for y in (56 - rad_y)..=(56 + rad_y) {
                for x in (48 - rad_x)..=(48 + rad_x) {
                    let i = (y as usize * w + x as usize) * 3;
                    if bright_teeth {
                        f[i] = 235;
                        f[i + 1] = 235;
                        f[i + 2] = 230;
                    } else {
                        f[i] = (30 + (t * 3) % 40) as u8;
                        f[i + 1] = 24;
                        f[i + 2] = 26;
                    }
                }
            }
            frames.push(f);
            let mut af = FrameAudioFeatures::default();
            af.rms = 0.04 + 0.02 * (t % 7) as f32;
            match t % 6 {
                0 => af.b0_sub = 0.7,
                1 => af.b1_f1_lo = 0.7,
                2 => af.b2_f1_hi = 0.7,
                3 => af.b3_f2_mid = 0.7,
                4 => af.b4_f2_hi = 0.7,
                _ => {
                    af.b5_sibil = 0.7;
                    af.zcr = 0.25;
                }
            }
            feats.push(af);
        }
        let ex = select_viseme_exemplars(&head, &frames, &feats, w, h, mb);
        assert_eq!(ex.len(), 11);
        let mut uniq = ex.to_vec();
        uniq.sort();
        uniq.dedup();
        assert_eq!(uniq.len(), 11, "all 11 active visemes should pick distinct frames, got {ex:?}");

        // Deliberately unrelated audio features must not move the articulation
        // peak to another phoneme when a labelled, clean video frame is available.
        let labels: Vec<u8> = (0..36).map(|t| (t / 3) as u8).collect();
        let clips = select_viseme_gif_clips_guided(&head, &frames, &feats, w, h, mb, Some(&labels));
        for (slot, clip) in clips.iter().enumerate() {
            assert_eq!(labels[clip[GIF_FRAMES_PER_VISEME / 2]] as usize, slot + 1);
        }
        let vars = select_viseme_variants(&head, &frames, &feats, w, h, mb);
        assert_eq!(vars.len(), 11);
        for (slot, triple) in vars.iter().enumerate() {
            assert_ne!(triple[0], triple[1], "viseme {slot} subtle variant must differ from core");
            assert_ne!(triple[2], triple[1], "viseme {slot} alt variant must differ from core");
            assert_ne!(triple[0], triple[2], "viseme {slot} subtle and alt variants must differ");
        }
    }

    #[test]
    fn composite_viseme_blends_inside_ellipse_and_leaves_background_untouched() {
        let (w, h) = (96usize, 96usize);
        let base = vec![120u8; w * h * 3];
        let mut vis = vec![120u8; w * h * 3];
        for y in 44..60 {
            for x in 40..56 {
                let i = (y * w + x) * 3;
                vis[i] = 30;
                vis[i + 1] = 20;
                vis[i + 2] = 20;
            }
        }
        let mb = MouthBox { cx: 48.0, cy: 52.0, rx: 16.0, ry: 14.0 };
        let out = composite_viseme_onto_base(&base, &vis, w, h, mb);
        assert_eq!(out[(52 * w + 48) * 3], 30);
        assert_eq!(out[0], 120);
        assert_eq!(out[(95 * w + 95) * 3], 120);
    }

    #[test]
    fn viseme_contact_grid_dimensions_and_v2_binary_header() {
        let panels = vec![vec![128u8; 32 * 24 * 3]; VISEME_COUNT];
        let (grid, gw, gh) = build_viseme_contact_grid(&panels, 32, 24);
        assert_eq!((gw, gh), (128, 72));
        assert_eq!(grid.len(), 128 * 72 * 3);

        let tmp = std::env::temp_dir().join("oaiy_avp2_unit_test.bin");
        let idle = vec![vec![vec![0xFFu8, 0xD8, 0xFF, 0xD9]; 12]; 4];
        let spk = vec![vec![vec![0xFFu8, 0xD8, 0xAA, 0xFF, 0xD9]; 24]; 11];
        let sz = write_pack_binary(&tmp, 32, 24, 24, &idle, &spk, 2).unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(bytes.len() as u64, sz);
        assert_eq!(&bytes[..8], PACK_MAGIC);
        assert_eq!(u32::from_le_bytes(bytes[36..40].try_into().unwrap()), 2);
    }

    #[test]
    fn transparent_edges_do_not_carry_the_old_light_background() {
        let (w, h) = (96, 80);
        let mb = MouthBox { cx: 48., cy: 52., rx: 16., ry: 14. };
        let mut image = vec![200; w * h * 3];
        let mut matte = vec![0; w * h];
        for y in 0..h {
            for x in 22..74 {
                let i = y * w + x;
                matte[i] = 255;
                image[i * 3..i * 3 + 3].fill(if x == 22 { 120 } else { 40 });
            }
        }
        let frames = extract_transparent_rgba_frames(&[image.clone()], &image, &matte, w, h, mb, None);
        let i = (40 * w + 22) * 4;
        assert_eq!(&frames[0][i..i + 8], &[40, 40, 40, 128, 40, 40, 40, 255]);
        assert_eq!(edge_coverage([120.; 3], &[122; 3], [130.; 3]), None);
        assert_eq!(edge_coverage([140., 210., 180.], &[40; 3], [200.; 3]), None);
    }

    #[test]
    fn transparent_matte_follows_sway_in_both_axes() {
        let (w, h) = (96usize, 80usize);
        let mb = MouthBox { cx: 48.0, cy: 52.0, rx: 16.0, ry: 14.0 };
        let mut pose = vec![180u8; w * h * 3];
        let mut frame = pose.clone();
        let mut matte = vec![0u8; w * h];
        // Move an opaque rectangle with a bright nose six pixels right and up.
        for y in 10..66 {
            for x in 20..76 {
                let src = y * w + x;
                let dst = (y - 6) * w + x + 6;
                let value = if (40..56).contains(&x) && (26..36).contains(&y) {
                    (100 + x + 2 * y) as u8
                } else {
                    45
                };
                pose[src * 3..src * 3 + 3].fill(value);
                frame[dst * 3..dst * 3 + 3].fill(value);
                matte[src] = 255;
            }
        }
        assert_eq!(align_face_offset(&pose, &frame, w, h, mb), (-6, 6));
        let rgba = extract_transparent_rgba_frames(&[frame], &pose, &matte, w, h, mb, Some([180; 3]));
        let alpha = |x: usize, y: usize| rgba[0][(y * w + x) * 4 + 3];
        assert_eq!(alpha(81, 36), 255);
        assert_eq!(alpha(52, 4), 255);
        assert_eq!(alpha(25, 36), 0);
        assert_eq!(alpha(52, 60), 0);
    }

    #[test]
    fn speaking_pose_locks_blinks_and_hair_but_preserves_the_moving_chin() {
        let (w, h) = (448usize, 256usize);
        let index = |x: usize, y: usize| (y * w + x) * 3;
        let mb = MouthBox { cx: 224.0, cy: 156.0, rx: 38.0, ry: 32.0 };
        let pose = vec![150u8; w * h * 3];
        let mut frame = pose.clone();
        // A blink, a shifted hair edge and an open mouth with a lowered jaw.
        for (x0, x1, y0, y1) in [(181, 199, 95, 107), (125, 141, 72, 219), (206, 242, 151, 174), (210, 238, 190, 216)] {
            for y in y0..y1 {
                frame[index(x0, y)..index(x1, y)].fill(65);
            }
        }
        let mut out = stabilize_full_frame_to_pose(&pose, &frame, w, h, mb, None);
        clean_border_artifacts_to_head(&mut out, &pose, w, h);
        assert_eq!(out[index(190, 104)], 150);
        for y in 72..219 {
            assert_eq!(out[index(130, y)], 150, "hair shifted at row {y}");
        }
        assert_eq!(out[index(224, 162)], 65);
        for y in 190..216 {
            assert_eq!(out[index(224, y)], 65, "resting chin at row {y}");
        }
    }

    #[test]
    fn measured_registration_keeps_nostrils_still_on_a_shifted_speaking_frame() {
        let (w, h) = (192, 160);
        let mb = MouthBox { cx: 96., cy: 98., rx: 27., ry: 24. };
        let pose = vec![145; w * h * 3];
        let mut frame = pose.clone();
        let pos = |x: usize, y: usize| (y * w + x) * 3;
        // Generated face has moved three pixels left and nine pixels up.
        frame[pos(93, 73)..pos(94, 73)].fill(22);
        frame[pos(93, 89)..pos(94, 89)].fill(38);
        let reg = NoseRegistration { dx: 3, dy: 9, base_y: 83. };
        let out = stabilize_full_frame_to_pose(&pose, &frame, w, h, mb, Some(reg));
        assert_eq!(out[pos(96, 82)], 145);
        assert_eq!(out[pos(96, 98)], 38);
    }

    #[test]
    fn border_cleanup_fades_in_below_the_jaw_and_suppresses_corner_artifacts() {
        let (w, h) = (160usize, 100usize);
        let pose = vec![80u8; w * h * 3];
        let mut frame = vec![240u8; w * h * 3];
        clean_border_artifacts_to_head(&mut frame, &pose, w, h);
        let at = |x: usize, y: usize| frame[(y * w + x) * 3];
        assert_eq!(at(80, 76), 240);
        assert!(at(2, 20) < 100 && at(80, 99) < 100);
        assert!((89..96).all(|y| at(80, y) >= at(80, y + 1) && at(80, y) - at(80, y + 1) <= 32));
    }

    #[test]
    fn pack_v4_pose_anchors_stabilization_and_binary_header() {
        let (w, h) = (64usize, 48usize);
        let head = vec![140u8; w * h * 3];
        let mut lp0 = vec![head.clone(); 12];
        let mut lp1 = vec![head.clone(); 12];
        // Give loop 1 a gentle sway at frame 5 with steady bright eyes!
        for y in 20..40 {
            for x in 20..44 {
                let i = (y * w + x) * 3;
                lp1[5][i] = 152;
                lp1[5][i + 1] = 150;
                lp1[5][i + 2] = 148;
            }
        }
        lp0[0][0] = 140;
        let anchors = select_sway_pose_anchors(&[lp0, lp1], &head, w, h, 2);
        assert_eq!(anchors.len(), 2);
        assert_eq!(anchors[0], (0, 0));
        assert_eq!(anchors[1].0, 1);
        assert!((3..=8).contains(&anchors[1].1));

        let stab = stabilize_full_frame_to_pose(&head, &head, w, h, MouthBox { cx: 32.0, cy: 30.0, rx: 10.0, ry: 8.0 }, None);
        assert_eq!(stab, head);

        let tmp = std::env::temp_dir().join("oaiy_avp4_unit_test.bin");
        let idle_idx = vec![(0u32..12).collect::<Vec<_>>(), (12u32..24).collect::<Vec<_>>()];
        let spk_idx = vec![vec![0u32; 33], vec![12u32; 33]];
        let pool = vec![vec![0x52u8, 0x49, 0x46, 0x46]; 24];
        let sz = write_pack_binary_v4(
            &tmp,
            w,
            h,
            25,
            PACK_CODEC_WEBP,
            &anchors,
            &idle_idx,
            &spk_idx,
            VISEME_COUNT,
            VARIANTS_PER_VISEME,
            &pool,
        )
        .unwrap();
        let bytes = std::fs::read(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(bytes.len() as u64, sz);
        assert_eq!(&bytes[..8], PACK_MAGIC_V4);
        assert_eq!(u32::from_le_bytes(bytes[20..24].try_into().unwrap()), PACK_CODEC_WEBP);
        assert_eq!(u32::from_le_bytes(bytes[32..36].try_into().unwrap()), 2); // pose_count
        assert_eq!(u32::from_le_bytes(bytes[44..48].try_into().unwrap()), 24); // pool_frame_count
    }

    #[test]
    fn face_sharpness_and_blurred_loop_repair_work() {
        let (w, h) = (64usize, 48usize);
        // High-contrast facial texture pattern in center face box -> sharp
        let mut sharp = vec![120u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                let v = if ((x / 2) + (y / 2)) % 2 == 0 { 200u8 } else { 90u8 };
                sharp[p] = v;
                sharp[p + 1] = v;
                sharp[p + 2] = v;
            }
        }
        // Washed-out blurry frame -> flat luma
        let blurry = vec![145u8; w * h * 3];
        assert!(face_sharpness(&sharp, w, h) > 20.0);
        assert!(face_sharpness(&blurry, w, h) < 1.0);

        let mut lp = vec![sharp.clone(), blurry.clone(), blurry.clone(), sharp.clone()];
        let repaired = repair_blurred_loop_frames(&mut lp, &sharp, w, h);
        assert_eq!(repaired, 2);
        for fr in &lp {
            assert!(face_sharpness(fr, w, h) > 20.0);
        }
    }
}
