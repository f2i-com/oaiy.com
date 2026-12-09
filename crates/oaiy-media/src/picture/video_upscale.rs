//! Real-ESRGAN video upscaling (`kind: "video_upscale"`): enlarges every frame of a video 2× or 4×
//! using [`crate::picture::esrgan`] loaded once on the GPU, streaming raw `rgb24` frames through
//! FFmpeg while preserving the original audio track.

use crate::picture::esrgan::{Esrgan, SCALE};
use candle_core::{Device, Result};
use image::{imageops::FilterType, RgbImage};
use oaiy_engine::json::Json;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Largest input frame area accepted by video upscaling (1920×1088).
pub const MAX_VIDEO_UPSCALE_PIXELS: u64 = 1920 * 1088;
/// Largest output side allowed after scaling.
pub const MAX_VIDEO_OUTPUT_SIDE: usize = 8192;
/// Default H.264 CRF used for high-quality upscaled output.
pub const DEFAULT_CRF: u32 = 16;

#[derive(Debug)]
pub struct Request {
    pub video: PathBuf,
    /// `RealESRGAN_x4plus.pth` weights path.
    pub model: PathBuf,
    pub output: PathBuf,
    pub ffmpeg: PathBuf,
    /// `2` or `4` (default `2`; 2× super-samples 4× Real-ESRGAN down via Lanczos3).
    pub scale: u32,
    /// H.264 CRF (`0..=51`, default `16`).
    pub crf: u32,
    pub device: usize,
    pub webgpu: bool,
    pub webgpu_asked: bool,
}

impl Request {
    pub fn parse(j: &Json) -> std::result::Result<Self, String> {
        let s = |k: &str| j.get(k).and_then(Json::as_str).map(str::trim).filter(|v| !v.is_empty()).map(str::to_string);
        let scale = match j.get("scale") {
            None | Some(Json::Null) => 2,
            Some(v) => v.as_i64().filter(|n| *n == 2 || *n == 4).ok_or("video_upscale: scale must be 2 or 4")?,
        };
        let crf = match j.get("crf") {
            None | Some(Json::Null) => DEFAULT_CRF as i64,
            Some(v) => v.as_i64().filter(|n| (0..=51).contains(n)).ok_or("video_upscale: crf must be an integer between 0 and 51")?,
        };
        let webgpu_asked = s("backend").as_deref() == Some("webgpu");
        let webgpu = crate::common::job::backend_is_webgpu(j, "video_upscale")?;
        if webgpu && !cfg!(feature = "webgpu") {
            return Err("video_upscale: this build has no WebGPU (the webgpu feature)".into());
        }
        Ok(Self {
            video: PathBuf::from(s("video").ok_or("video_upscale: video is required")?),
            model: PathBuf::from(s("model").ok_or("video_upscale: model is required")?),
            output: PathBuf::from(s("output_dir").ok_or("video_upscale: output_dir is required")?),
            ffmpeg: PathBuf::from(s("ffmpeg").unwrap_or_else(|| "ffmpeg".into())),
            scale: scale as u32,
            crf: crf as u32,
            device: j.get("device").and_then(Json::as_i64).unwrap_or(0).max(0) as usize,
            webgpu,
            webgpu_asked,
        })
    }
}

struct ProbeInfo {
    width: usize,
    height: usize,
    fps_str: String,
    fps: f64,
    est_frames: usize,
    audio_codec: Option<String>,
}

enum Upscaler {
    #[cfg(feature = "webgpu")]
    WebGpu(crate::picture::esrgan::webgpu::WgpuEsrgan),
    Cpu(Esrgan),
}

impl Upscaler {
    fn backend_name(&self) -> &'static str {
        match self {
            #[cfg(feature = "webgpu")]
            Upscaler::WebGpu(_) => "webgpu",
            Upscaler::Cpu(_) => "cpu",
        }
    }

    fn upscale_4x(&self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<u8>> {
        match self {
            #[cfg(feature = "webgpu")]
            Upscaler::WebGpu(net) => net.upscale_with(rgb, w, h, |_, _| {}),
            Upscaler::Cpu(net) => net.upscale_with(rgb, w, h, |_, _| {}),
        }
    }
}

fn event(stage: &str, current: usize, total: usize) -> Json {
    Json::obj([
        ("stage", Json::str(stage)),
        ("current", Json::Int(current as i64)),
        ("total", Json::Int(total as i64)),
    ])
}

fn hidden_command(program: &Path) -> Command {
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

fn ffprobe_beside(ffmpeg: &Path) -> PathBuf {
    let stem_is_ffmpeg = ffmpeg
        .file_stem()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("ffmpeg"));
    if stem_is_ffmpeg {
        let name = if ffmpeg.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe")) {
            "ffprobe.exe"
        } else {
            "ffprobe"
        };
        let sibling = ffmpeg.with_file_name(name);
        if sibling.is_file() || ffmpeg.parent().is_none_or(|p| p.as_os_str().is_empty()) {
            return sibling;
        }
    }
    PathBuf::from(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" })
}

fn parse_fps_ratio(raw: &str) -> Option<(String, f64)> {
    let t = raw.trim();
    if let Some((a, b)) = t.split_once('/') {
        let num: f64 = a.trim().parse().ok()?;
        let den: f64 = b.trim().parse().ok()?;
        if num > 0.0 && den > 0.0 && num.is_finite() && den.is_finite() {
            let fps = num / den;
            if (1.0..=240.0).contains(&fps) {
                return Some((format!("{}/{}", a.trim(), b.trim()), fps));
            }
        }
        return None;
    }
    let fps: f64 = t.parse().ok()?;
    if fps.is_finite() && (1.0..=240.0).contains(&fps) {
        Some((t.to_string(), fps))
    } else {
        None
    }
}

fn can_copy_audio_codec(codec: &str) -> bool {
    matches!(codec.to_ascii_lowercase().as_str(), "aac" | "mp3" | "alac" | "ac3" | "eac3")
}

fn probe_video(ffmpeg: &Path, video: &Path) -> Result<ProbeInfo> {
    let ffprobe = ffprobe_beside(ffmpeg);
    let out = hidden_command(&ffprobe)
        .args([
            "-v", "error",
            "-print_format", "json",
            "-show_streams",
            "-show_format",
        ])
        .arg(video)
        .output()
        .map_err(|e| candle_core::Error::Msg(format!("video_upscale: failed to run ffprobe ({}): {e}", ffprobe.display())))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        candle_core::bail!("video_upscale: ffprobe failed on {}: {}", video.display(), err.trim());
    }
    let doc = Json::parse(&out.stdout)
        .map_err(|e| candle_core::Error::Msg(format!("video_upscale: bad ffprobe JSON: {e}")))?;
    let streams = doc.get("streams").and_then(Json::as_array).ok_or_else(|| {
        candle_core::Error::Msg("video_upscale: ffprobe returned no streams".into())
    })?;
    let vs = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Json::as_str) == Some("video"))
        .ok_or_else(|| candle_core::Error::Msg("video_upscale: file has no video stream".into()))?;
    let width = vs.get("width").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
    let height = vs.get("height").and_then(Json::as_i64).unwrap_or(0).max(0) as usize;
    if width == 0 || height == 0 {
        candle_core::bail!("video_upscale: could not read video dimensions");
    }
    let (fps_str, fps) = vs
        .get("avg_frame_rate")
        .and_then(Json::as_str)
        .and_then(parse_fps_ratio)
        .or_else(|| vs.get("r_frame_rate").and_then(Json::as_str).and_then(parse_fps_ratio))
        .unwrap_or_else(|| ("24/1".into(), 24.0));
    let nb_frames = vs
        .get("nb_frames")
        .and_then(Json::as_str)
        .and_then(|s| s.trim().parse::<usize>().ok())
        .or_else(|| vs.get("nb_frames").and_then(Json::as_i64).map(|n| n.max(0) as usize))
        .unwrap_or(0);
    let dur = vs
        .get("duration")
        .and_then(Json::as_str)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .or_else(|| {
            doc.get("format")
                .and_then(|f| f.get("duration"))
                .and_then(Json::as_str)
                .and_then(|s| s.trim().parse::<f64>().ok())
        })
        .unwrap_or(0.0);
    let est_frames = if nb_frames > 0 {
        nb_frames
    } else if dur > 0.0 && dur.is_finite() {
        (dur * fps).round().max(1.0) as usize
    } else {
        1
    };
    let audio_codec = streams
        .iter()
        .find(|s| s.get("codec_type").and_then(Json::as_str) == Some("audio"))
        .and_then(|s| s.get("codec_name").and_then(Json::as_str))
        .map(str::to_string);
    Ok(ProbeInfo { width, height, fps_str, fps, est_frames, audio_codec })
}

fn read_frame_or_eof(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut read = 0;
    while read < buf.len() {
        match r.read(&mut buf[read..])? {
            0 if read == 0 => return Ok(false),
            0 => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("truncated raw video frame ({read} of {} bytes)", buf.len()),
                ));
            }
            n => read += n,
        }
    }
    Ok(true)
}

fn load_upscaler(r: &Request, report: &mut impl FnMut(Json)) -> Result<Upscaler> {
    #[cfg(feature = "webgpu")]
    if r.webgpu {
        match crate::picture::esrgan::webgpu::WgpuEsrgan::load(&r.model, r.device) {
            Ok(net) => return Ok(Upscaler::WebGpu(net)),
            Err(e) if r.webgpu_asked => return Err(e),
            Err(e) => {
                report(Json::obj([
                    ("stage", Json::str("webgpu_unavailable")),
                    ("error", Json::str(e.to_string())),
                ]));
            }
        }
    }
    #[cfg(not(feature = "webgpu"))]
    let _ = report;
    Ok(Upscaler::Cpu(Esrgan::load(&r.model, &Device::Cpu)?))
}

pub fn run(r: &Request, mut report: impl FnMut(Json)) -> Result<Json> {
    let started = Instant::now();
    if !r.video.is_file() {
        candle_core::bail!("video_upscale: {} does not exist", r.video.display());
    }
    if !r.model.is_file() {
        candle_core::bail!("video_upscale: Real-ESRGAN weights {} do not exist", r.model.display());
    }
    std::fs::create_dir_all(&r.output)?;

    let info = probe_video(&r.ffmpeg, &r.video)?;
    let src_pixels = (info.width as u64) * (info.height as u64);
    if src_pixels > MAX_VIDEO_UPSCALE_PIXELS {
        candle_core::bail!(
            "video_upscale: {}×{} exceeds the maximum input frame size (1920×1088)",
            info.width,
            info.height
        );
    }
    let scale = r.scale as usize;
    let out_w = (info.width * scale) & !1;
    let out_h = (info.height * scale) & !1;
    if out_w == 0 || out_h == 0 || out_w > MAX_VIDEO_OUTPUT_SIDE || out_h > MAX_VIDEO_OUTPUT_SIDE {
        candle_core::bail!(
            "video_upscale: output {}×{} exceeds the maximum side of {} px",
            out_w,
            out_h,
            MAX_VIDEO_OUTPUT_SIDE
        );
    }

    report(event("loading", 0, 1));
    let upscaler = load_upscaler(r, &mut report)?;
    let backend = upscaler.backend_name();
    report(event("loading", 1, 1));

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(candle_core::Error::wrap)?
        .as_nanos();
    let out_path = r.output.join(format!("upscale-x{scale}-{stamp}.mp4"));
    let preview_path = out_path.with_extension("png");
    let dec_log = out_path.with_extension("dec.ffmpeg.log");
    let enc_log = out_path.with_extension("enc.ffmpeg.log");

    let mut decoder = hidden_command(&r.ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(&r.video)
        .args(["-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(std::fs::File::create(&dec_log)?)
        .spawn()
        .map_err(|e| candle_core::Error::Msg(format!("video_upscale: failed to start ffmpeg decoder: {e}")))?;

    let mut enc_cmd = hidden_command(&r.ffmpeg);
    enc_cmd
        .args([
            "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", &format!("{out_w}x{out_h}"),
            "-r", &info.fps_str,
            "-i", "pipe:0",
        ]);
    if let Some(codec) = info.audio_codec.as_deref() {
        enc_cmd.arg("-i").arg(&r.video).args(["-map", "0:v:0", "-map", "1:a:0"]);
        if can_copy_audio_codec(codec) {
            enc_cmd.args(["-c:a", "copy"]);
        } else {
            enc_cmd.args(["-c:a", "aac", "-b:a", "192k"]);
        }
    } else {
        enc_cmd.args(["-map", "0:v:0", "-an"]);
    }
    let crf_str = r.crf.to_string();
    let mut encoder = match enc_cmd
        .args([
            "-c:v", "libx264", "-preset", "medium", "-crf", &crf_str,
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        ])
        .arg(&out_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(std::fs::File::create(&enc_log)?)
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            let _ = decoder.kill();
            let _ = decoder.wait();
            candle_core::bail!("video_upscale: failed to start ffmpeg encoder: {e}");
        }
    };

    let (w4, h4) = (info.width * SCALE, info.height * SCALE);
    let mid_frame = info.est_frames / 2;
    let mut frames_done = 0usize;
    let stream_res = (|| -> Result<()> {
        let mut dec_out = decoder
            .stdout
            .take()
            .ok_or_else(|| candle_core::Error::Msg("video_upscale: ffmpeg decoder stdout unavailable".into()))?;
        let mut enc_in = encoder
            .stdin
            .take()
            .ok_or_else(|| candle_core::Error::Msg("video_upscale: ffmpeg encoder stdin unavailable".into()))?;
        let mut src_buf = vec![0u8; info.width * info.height * 3];
        report(event("upscaling", 0, info.est_frames));
        while read_frame_or_eof(&mut dec_out, &mut src_buf)? {
            let up4 = upscaler.upscale_4x(&src_buf, info.width, info.height)?;
            let out_rgb: Vec<u8> = if scale == SCALE && out_w == w4 && out_h == h4 {
                up4
            } else {
                let img = RgbImage::from_raw(w4 as u32, h4 as u32, up4).ok_or_else(|| {
                    candle_core::Error::Msg("video_upscale: unexpected 4× buffer size".into())
                })?;
                image::imageops::resize(&img, out_w as u32, out_h as u32, FilterType::Lanczos3).into_raw()
            };
            if frames_done == 0 || frames_done == mid_frame {
                image::save_buffer(&preview_path, &out_rgb, out_w as u32, out_h as u32, image::ColorType::Rgb8)
                    .map_err(candle_core::Error::wrap)?;
            }
            enc_in.write_all(&out_rgb)?;
            frames_done += 1;
            report(event("upscaling", frames_done, info.est_frames.max(frames_done)));
        }
        drop(enc_in);
        Ok(())
    })();

    if let Err(e) = stream_res {
        let _ = decoder.kill();
        let _ = encoder.kill();
        let _ = decoder.wait();
        let _ = encoder.wait();
        let _ = std::fs::remove_file(&out_path);
        let _ = std::fs::remove_file(&preview_path);
        return Err(e);
    }

    let dec_status = decoder.wait()?;
    let enc_status = encoder.wait()?;
    if !dec_status.success() {
        let _ = std::fs::remove_file(&out_path);
        let msg = std::fs::read_to_string(&dec_log).unwrap_or_default();
        candle_core::bail!("video_upscale: ffmpeg decode failed: {}", msg.trim());
    }
    if !enc_status.success() {
        let _ = std::fs::remove_file(&out_path);
        let msg = std::fs::read_to_string(&enc_log).unwrap_or_default();
        candle_core::bail!("video_upscale: ffmpeg encode failed: {}", msg.trim());
    }
    if frames_done == 0 {
        let _ = std::fs::remove_file(&out_path);
        candle_core::bail!("video_upscale: input video contained zero decoded frames");
    }
    let _ = std::fs::remove_file(&dec_log);
    let _ = std::fs::remove_file(&enc_log);

    let seconds = started.elapsed().as_secs_f64();
    let result = Json::obj([
        ("model", Json::str("real-esrgan-x4plus")),
        ("path", Json::str(out_path.to_string_lossy())),
        ("preview", Json::str(preview_path.to_string_lossy())),
        ("width", Json::Int(out_w as i64)),
        ("height", Json::Int(out_h as i64)),
        ("source_width", Json::Int(info.width as i64)),
        ("source_height", Json::Int(info.height as i64)),
        ("scale", Json::Int(scale as i64)),
        ("frames", Json::Int(frames_done as i64)),
        ("fps", Json::Num(info.fps)),
        ("audio", Json::Bool(info.audio_codec.is_some())),
        ("crf", Json::Int(r.crf as i64)),
        ("seconds", Json::Num(seconds)),
        ("backend", Json::str(backend)),
    ]);
    let _ = std::fs::write(out_path.with_extension("json"), result.to_json());
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_parse_defaults_and_validation() {
        let j = Json::parse(br#"{"video":"a.mp4","model":"u.pth","output_dir":"out"}"#).unwrap();
        let r = Request::parse(&j).unwrap();
        assert_eq!(r.scale, 2);
        assert_eq!(r.crf, DEFAULT_CRF);
        assert_eq!(r.ffmpeg, PathBuf::from("ffmpeg"));

        let bad_scale = Json::parse(br#"{"video":"a.mp4","model":"u.pth","output_dir":"out","scale":3}"#).unwrap();
        assert!(Request::parse(&bad_scale).unwrap_err().contains("scale must be 2 or 4"));

        let bad_crf = Json::parse(br#"{"video":"a.mp4","model":"u.pth","output_dir":"out","crf":60}"#).unwrap();
        assert!(Request::parse(&bad_crf).unwrap_err().contains("crf must be"));
    }

    #[test]
    fn fps_ratio_and_audio_codec_helpers() {
        let (s, f) = parse_fps_ratio("24/1").unwrap();
        assert_eq!(s, "24/1");
        assert!((f - 24.0).abs() < 1e-6);
        let (_, ntsc) = parse_fps_ratio("30000/1001").unwrap();
        assert!((ntsc - 29.97002997).abs() < 1e-4);
        assert!(parse_fps_ratio("0/0").is_none());
        assert!(can_copy_audio_codec("aac"));
        assert!(!can_copy_audio_codec("opus"));
    }

    #[test]
    fn ffprobe_sibling_matches_ffmpeg_extension() {
        assert_eq!(ffprobe_beside(Path::new("ffmpeg.exe")), PathBuf::from("ffprobe.exe"));
        assert_eq!(ffprobe_beside(Path::new("ffmpeg")), PathBuf::from("ffprobe"));
    }
}
