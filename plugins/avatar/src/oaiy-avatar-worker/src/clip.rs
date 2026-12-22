//! Shared offline AV muxing. Both generators stream 12 RGB frames per inference step.
//! Keep the audio sample count tied to the native frame rate to avoid cumulative drift.

use crate::vidu_s3::{dac, load_audio_stereo_48k, CHUNK_VIDEO_FRAMES};
use candle_core::Result;
use oaiy_engine::json::Json;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) struct Clip<'a> {
    pub output: &'a Path,
    pub prefix: &'a str,
    pub seed: u64,
    pub ffmpeg: &'a Path,
    pub audio: Option<&'a str>,
    pub duration: f64,
    pub width: usize,
    pub height: usize,
    pub fps: usize,
}

impl Clip<'_> {
    pub fn encode(
        &self,
        mut render: impl FnMut(
            usize,
            usize,
            &[f32],
            &[f32],
            Option<(&[f32], &[f32])>,
        ) -> Result<Vec<Vec<u8>>>,
    ) -> Result<Json> {
        let chunk_samples = dac::AVATAR_AUDIO_RATE * CHUNK_VIDEO_FRAMES / self.fps;
        let (full_left, full_right) = if let Some(audio) = self.audio {
            load_audio_stereo_48k(audio)?
        } else {
            let total = (self.duration * dac::AVATAR_AUDIO_RATE as f64).round() as usize;
            (vec![0.0f32; total], vec![0.0f32; total])
        };
        let total_frames = (full_left.len() * self.fps)
            .div_ceil(dac::AVATAR_AUDIO_RATE)
            .max(1);
        let n_chunks = full_left.len().div_ceil(chunk_samples).max(1);
        let soundtrack_samples = full_left.len();
        let total_samples = n_chunks * chunk_samples;
        let mut left_padded = full_left;
        let mut right_padded = full_right;
        left_padded.resize(total_samples, 0.0);
        right_padded.resize(total_samples, 0.0);

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(candle_core::Error::wrap)?
            .as_nanos();
        let mp4_path = self
            .output
            .join(format!("{}-{stamp}-{}.mp4", self.prefix, self.seed));
        let preview_path = mp4_path.with_extension("png");
        let audio_path = mp4_path.with_extension("f32le");
        let log_path = mp4_path.with_extension("ffmpeg.log");

        // Write interleaved stereo 48 kHz f32le soundtrack for FFmpeg.
        let mut interleaved = Vec::with_capacity(soundtrack_samples * 8);
        for i in 0..soundtrack_samples {
            interleaved.extend_from_slice(&left_padded[i].to_le_bytes());
            interleaved.extend_from_slice(&right_padded[i].to_le_bytes());
        }
        std::fs::write(&audio_path, interleaved)?;

        let log_file = std::fs::File::create(&log_path)?;
        let mut encoder = Command::new(self.ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                &format!("{}x{}", self.width, self.height),
                "-r",
                &self.fps.to_string(),
                "-i",
                "pipe:0",
                "-f",
                "f32le",
                "-ar",
                &dac::AVATAR_AUDIO_RATE.to_string(),
                "-ac",
                "2",
                "-i",
            ])
            .arg(&audio_path)
            .args([
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                "-shortest",
            ])
            .arg(&mp4_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(log_file)
            .spawn()
            .map_err(|e| {
                let _ = std::fs::remove_file(&audio_path);
                candle_core::Error::Msg(format!(
                    "failed to start ffmpeg ({}): {e}",
                    self.ffmpeg.display()
                ))
            })?;

        let preview_idx = total_frames / 2;
        let mut written_frames = 0usize;
        let pipe_res = (|| -> Result<()> {
            let mut stdin = encoder
                .stdin
                .take()
                .ok_or_else(|| candle_core::Error::Msg("FFmpeg stdin unavailable".into()))?;
            for ci in 0..n_chunks {
                let s0 = ci * chunk_samples;
                let s1 = s0 + chunk_samples;
                let next = (ci + 1 < n_chunks).then(|| {
                    (
                        &left_padded[s1..s1 + chunk_samples],
                        &right_padded[s1..s1 + chunk_samples],
                    )
                });
                let frames = render(
                    ci,
                    n_chunks,
                    &left_padded[s0..s1],
                    &right_padded[s0..s1],
                    next,
                )?;
                for frame in frames.iter().take(total_frames - written_frames) {
                    if written_frames == preview_idx {
                        image::save_buffer(
                            &preview_path,
                            frame,
                            self.width as u32,
                            self.height as u32,
                            image::ColorType::Rgb8,
                        )
                        .map_err(candle_core::Error::wrap)?;
                    }
                    stdin.write_all(frame)?;
                    written_frames += 1;
                }
            }
            Ok(())
        })();
        if let Err(e) = pipe_res {
            let _ = encoder.kill();
            let _ = encoder.wait();
            let _ = std::fs::remove_file(&audio_path);
            return Err(e);
        }
        let status = encoder.wait()?;
        let _ = std::fs::remove_file(&audio_path);
        if !status.success() {
            candle_core::bail!("FFmpeg failed; see {}", log_path.display());
        }
        let _ = std::fs::remove_file(&log_path);

        Ok(Json::obj([
            ("path", Json::str(mp4_path.to_string_lossy().into_owned())),
            ("video", Json::str(mp4_path.to_string_lossy().into_owned())),
            (
                "preview",
                Json::str(preview_path.to_string_lossy().into_owned()),
            ),
            ("width", Json::Int(self.width as i64)),
            ("height", Json::Int(self.height as i64)),
            ("frames", Json::Int(written_frames as i64)),
            ("fps", Json::Int(self.fps as i64)),
            (
                "files",
                Json::Arr(vec![
                    Json::str(mp4_path.to_string_lossy()),
                    Json::str(preview_path.to_string_lossy()),
                ]),
            ),
        ]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires ffmpeg with libx264 and AAC"]
    fn both_frame_rates_use_wav_duration_and_return_muxed_clips() {
        let tmp = std::env::temp_dir().join(format!("oaiy-avatar-mux-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let audio = tmp.join("tone.wav");
        let status = Command::new("ffmpeg")
            .args([
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:duration=1:sample_rate=48000",
            ])
            .arg(&audio)
            .status()
            .unwrap();
        assert!(status.success());
        for fps in [24, 25] {
            let result = Clip {
                output: &tmp,
                prefix: "test-avatar",
                seed: 1,
                ffmpeg: Path::new("ffmpeg"),
                audio: audio.to_str(),
                duration: 5.0,
                width: 32,
                height: 32,
                fps,
            }
            .encode(|i, n, l, r, next| {
                assert_eq!(n, fps.div_ceil(CHUNK_VIDEO_FRAMES));
                assert_eq!(l.len(), 48_000 * CHUNK_VIDEO_FRAMES / fps);
                assert!(l.iter().any(|&v| v.abs() > 0.01));
                assert_eq!(l, r);
                assert_eq!(next.is_some(), i + 1 < n);
                Ok(vec![vec![i as u8; 32 * 32 * 3]; CHUNK_VIDEO_FRAMES])
            })
            .unwrap();
            assert_eq!(result.get("frames").unwrap().as_i64(), Some(fps as i64));
            let mp4 = Path::new(result.get("path").unwrap().as_str().unwrap());
            assert!(mp4.is_file() && mp4.with_extension("png").is_file());
            let status = Command::new("ffmpeg")
                .args(["-loglevel", "error", "-i"])
                .arg(mp4)
                .args(["-map", "0:a", "-map", "0:v", "-f", "null", "-"])
                .status()
                .unwrap();
            assert!(status.success());
        }
        std::fs::remove_dir_all(tmp).unwrap();
    }
}
