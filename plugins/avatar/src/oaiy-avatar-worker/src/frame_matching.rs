//! Choose real video frames for each pose before compressing the AVP4 pool.
//! Both video generators can lag or anticipate the conditioning audio. Use the
//! known phone to break close ties, never to force a visibly incompatible mouth.

use crate::vidu_s3::pack::{
    self, FrameAudioFeatures, MouthBox, GIF_FRAMES_PER_VISEME, VISEME_COUNT,
};

type Clips = [[usize; GIF_FRAMES_PER_VISEME]; VISEME_COUNT - 1];

/// A pose-relative crop. Keeping it fixed through the speech burst avoids
/// detector jitter causing a stationary lip to appear to move.
#[derive(Clone, Copy)]
struct Crop {
    x: f32,
    y: f32,
    side: f32,
}

#[derive(Debug, Default, Clone, Copy)]
struct Mouth {
    x: f32,
    y: f32,
    nose_x: f32,
    nose_y: f32,
    eyes: f32,
    width: f32,
    gap: f32,
    teeth: f32,
    dark: f32,
    projection: f32,
    eye_open: f32,
}

impl Crop {
    #[cfg(avatar_landmarks)]
    fn read(self, rgb: &[u8], w: usize, h: usize) -> Option<Mouth> {
        if rgb.len() != w * h * 3 || w < 16 || h < 16 {
            return None;
        }
        let scale = self.side / 256.;
        let axis = |origin: f32, len: usize| {
            (0..256)
                .map(|i| {
                    let s = (origin + (i as f32 + 0.5) * scale - 0.5).clamp(0., (len - 1) as f32);
                    (s as usize, (s as usize + 1).min(len - 1), s.fract())
                })
                .collect::<Vec<_>>()
        };
        let xs = axis(self.x, w);
        let mut input = Vec::with_capacity(256 * 256 * 3);
        for (y0, y1, dy) in axis(self.y, h) {
            for &(x0, x1, dx) in &xs {
                for c in 0..3 {
                    let sample = |x, y| rgb[(y * w + x) * 3 + c] as f32;
                    let line = |y| sample(x0, y) * (1. - dx) + sample(x1, y) * dx;
                    input.push((line(y0) * (1. - dy) + line(y1) * dy) / 255.);
                }
            }
        }
        let pts = crate::landmarks::predict(&input)?;
        let dist =
            |a: usize, b: usize| (pts[a][0] - pts[b][0]).hypot(pts[a][1] - pts[b][1]) * scale;
        let x = self.x + scale * (pts[13][0] + pts[14][0]) * 0.5;
        let y = self.y + scale * (pts[13][1] + pts[14][1]) * 0.5;
        let eyes = dist(33, 263);
        let width = dist(61, 291);
        let gap = dist(13, 14) * 0.6 + (dist(82, 87) + dist(312, 317)) * 0.2;
        if !(eyes >= 14.
            && (0.23..0.95).contains(&(width / eyes))
            && gap < width * 0.85
            && x > width * 0.5
            && x < w as f32 - width * 0.5
            && y > 0.
            && y < h as f32)
        {
            return None;
        }
        // Incisors are lighter and less saturated than the lip. Sample in
        // mouth coordinates so the signal also follows a slightly tilted head.
        let mut teeth = 0.0f32;
        let mut dark = 0.0f32;
        let span = (width * 0.25).ceil() as i32;
        let top = (self.y + pts[13][1] * scale - 0.045 * width).floor() as i32;
        let bottom = (self.y + pts[14][1] * scale + 0.025 * width).ceil() as i32;
        let slope = (pts[291][1] - pts[61][1]) * scale / width;
        for dx in -span..=span {
            let xx = (x + dx as f32).round().clamp(0., w as f32 - 1.) as usize;
            let offset = (slope * dx as f32).round() as i32;
            for yy in (top + offset).max(0)..(bottom + offset).min(h as i32) {
                let at = (yy as usize * w + xx) * 3;
                let [r, g, b] = [rgb[at] as f32, rgb[at + 1] as f32, rgb[at + 2] as f32];
                let brightness = (r + 2. * g + b) * 0.25;
                let saturation = r.max(g).max(b) - r.min(g).min(b);
                teeth += ((brightness - 108.) / 82.).clamp(0., 1.)
                    * ((78. - saturation) / 44.).clamp(0., 1.);
                dark += ((75. - brightness) / 50.).clamp(0., 1.);
            }
        }
        let area = (2 * span + 1) as f32 * width;
        let projection =
            ((pts[61][2] + pts[291][2]) - (pts[0][2] + pts[17][2])) * 0.5 * scale / eyes;
        Some(Mouth {
            x,
            y,
            // Use the base of the nose and both nostril wings. Unlike the
            // lip midpoint these do not follow a vowel's opening jaw.
            nose_x: self.x + scale * (pts[2][0] + pts[98][0] + pts[327][0]) / 3.,
            nose_y: self.y + scale * (pts[2][1] + pts[98][1] + pts[327][1]) / 3.,
            eyes,
            width,
            gap,
            teeth: teeth / area,
            dark: dark / area,
            projection,
            eye_open: (dist(159, 145) + dist(386, 374)) / eyes,
        })
    }

    #[cfg(not(avatar_landmarks))]
    fn read(self, _: &[u8], _: usize, _: usize) -> Option<Mouth> {
        None
    }
}

fn measure_pose(
    pose: &[u8],
    frames: &[Vec<u8>],
    w: usize,
    h: usize,
    mb: MouthBox,
) -> Option<(Mouth, Vec<Option<Mouth>>)> {
    // Probe a small number of scales on the anchor only. Recenter once from
    // the actual landmarks to handle closeups as well as smaller portraits.
    let initial = [1.0, 0.72, 1.28, 0.5].into_iter().find_map(|ratio| {
        let side = w.min(h) as f32 * ratio;
        Crop {
            x: mb.cx - 0.5 * side,
            y: mb.cy - 0.66 * side,
            side,
        }
        .read(pose, w, h)
    })?;
    let side = initial.eyes * 2.85;
    let crop = Crop {
        x: initial.x - 0.5 * side,
        y: initial.y - 0.66 * side,
        side,
    };
    let rest = crop.read(pose, w, h)?;
    let mut readings = vec![None; frames.len()];
    let n = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(8);
    let batch = frames.len().div_ceil(n).max(1);
    std::thread::scope(|scope| {
        for (src, dst) in frames.chunks(batch).zip(readings.chunks_mut(batch)) {
            scope.spawn(move || {
                for (frame, out) in src.iter().zip(dst) {
                    *out = crop.read(frame, w, h).filter(|m| {
                        (0.8..1.2).contains(&(m.eyes / rest.eyes))
                            && (m.x - rest.x).hypot(m.y - rest.y) < rest.eyes * 0.38
                    });
                }
            });
        }
    });
    Some((rest, readings))
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    index: usize,
    open: f32,
    width: f32,
    round: f32,
    teeth: f32,
    dark: f32,
    motion: f32,
}

// Gap relative to the speaker's open vowel, width relative to the resting
// mouth, rounding, upper tooth visibility, and preferred dark cavity area.
// FF needs a sliver of bright upper teeth against the lower lip, while SS
// shows a broader row of teeth. PP is handled as a separate closure below.
const TARGETS: [[f32; 5]; 10] = [
    [0.17, 0.99, 0.02, 0.32, 0.02], // F, V
    [0.32, 0.96, 0.06, 0.33, 0.10], // TH, DH, L
    [0.40, 0.98, 0.04, 0.34, 0.24], // T, D, N
    [0.30, 1.01, 0.02, 0.65, 0.06], // S, Z
    [0.43, 0.84, 0.42, 0.40, 0.15], // SH, CH
    [0.54, 1.04, 0.00, 0.80, 0.18], // IY
    [0.70, 0.98, 0.05, 0.52, 0.48], // EH
    [1.00, 0.97, 0.02, 0.32, 0.92], // AA
    [0.76, 0.76, 0.60, 0.06, 0.72], // OH
    [0.31, 0.70, 0.92, 0.02, 0.28], // OO
];

fn match_clips(
    rest: Mouth,
    observations: &[Option<Mouth>],
    labels: Option<&[u8]>,
) -> Option<Clips> {
    let usable: Vec<_> = observations
        .iter()
        .enumerate()
        .filter_map(|(i, m)| {
            let m = (*m)?;
            (m.eye_open >= rest.eye_open * 0.4).then_some((i, m))
        })
        .collect();
    if usable.len() < 12 || usable.len() * 2 < observations.len() {
        return None;
    }
    let high = |f: fn(Mouth) -> f32| {
        let mut v: Vec<_> = usable.iter().map(|(_, m)| f(*m)).collect();
        v.sort_by(f32::total_cmp);
        v[(v.len() - 1) * 97 / 100]
    };
    let max_gap = high(|m| m.gap / m.eyes);
    if max_gap < 0.035 {
        return None;
    }
    let white = high(|m| m.teeth).max(0.025);
    let shadow = high(|m| m.dark).max(0.05);
    let neutral = (rest.width / rest.eyes).max(high(|m| m.width / m.eyes) * 0.89);
    let shapes: Vec<_> = usable
        .iter()
        .map(|&(index, m)| {
            let width = (m.width / m.eyes) / neutral;
            let forward = ((m.projection - rest.projection) * 16.).clamp(0., 1.);
            Shape {
                index,
                width,
                open: (m.gap / m.eyes / max_gap).min(1.3),
                round: 0.75 * ((1. - width) / 0.28).clamp(0., 1.) + 0.25 * forward,
                teeth: (m.teeth / white).min(1.),
                dark: (m.dark / shadow).min(1.),
                motion: ((m.x - rest.x).abs()
                    + 0.3 * (m.y - rest.y).abs()
                    + (m.nose_x - rest.nose_x).hypot(m.nose_y - rest.nose_y))
                    / rest.eyes,
            }
        })
        .collect();
    // A closed pose is the ideal bilabial. For a smiling or open anchor,
    // find a genuine closure in the speech burst instead. The sentinel is
    // resolved to this pose's existing pool index by append_pose().
    let closed = if rest.gap / rest.eyes < 0.011 && rest.teeth < 0.012 {
        observations.len()
    } else {
        let loss = |s: &Shape| 8. * s.open + 2. * s.teeth + s.dark + s.round + s.motion;
        shapes
            .iter()
            .min_by(|a, b| loss(a).total_cmp(&loss(b)))?
            .index
    };
    let mut clips = [[closed; GIF_FRAMES_PER_VISEME]; VISEME_COUNT - 1];
    for (slot, target) in TARGETS.iter().enumerate() {
        let viseme = slot as u8 + 2;
        let [gap, width, round, teeth, dark] = *target;
        let loss = |s: &Shape, scale: f32| {
            let timed = labels.and_then(|v| v.get(s.index)) == Some(&viseme);
            let contact = if viseme == 2 {
                1.6 * (0.18 - s.teeth).max(0.) + 3. * (s.open - 0.32).max(0.) + 0.6 * s.dark
            } else if viseme == 10 {
                // A rounded mouth with a row of teeth can resemble SH. An
                // open OH should show the dark interior of the mouth.
                1.2 * s.teeth + (0.42 * scale - s.dark).max(0.)
            } else {
                0.
            };
            10. * (s.open - gap * scale).powi(2)
                + 14. * (s.width - width).powi(2)
                + 1.3 * (s.round - round).powi(2)
                + 0.58 * (s.teeth - teeth).powi(2)
                + 0.52 * (s.dark - dark * scale).powi(2)
                + 1.1 * s.motion
                + contact
                - if timed { 0.13 } else { 0. }
        };
        let best = |score: &dyn Fn(&Shape) -> f32| {
            shapes
                .iter()
                .min_by(|a, b| score(a).total_cmp(&score(b)))
                .copied()
        };
        // Break close ties in favour of a distinct articulation. Still
        // reuse the best frame when the alternative is a different sound.
        let peak = best(&|s| {
            let reused = clips[..slot + 1].iter().any(|c| c[2] == s.index);
            loss(s, 1.) + if reused { 0.16 } else { 0. }
        })?;
        let clip = &mut clips[slot + 1];
        clip[2] = peak.index;
        // Prefer neighbors from the same gesture for attack/release. A
        // conflicting neighboring syllable must not overwrite the peak.
        for dir in [-1isize, 1] {
            let mut prev = peak;
            for (step, scale) in [(1, 0.86), (2, 0.63)] {
                let next = best(&|s| {
                    let adjacent = prev.index.checked_add_signed(dir) == Some(s.index);
                    let continuity = if adjacent {
                        0.
                    } else if s.index == prev.index {
                        if step == 2 && prev.index == peak.index {
                            0.32
                        } else {
                            0.14
                        }
                    } else {
                        0.11
                    };
                    loss(s, scale)
                        + continuity
                        + 1.4 * (s.width - prev.width).abs()
                        + 0.8 * (s.open - prev.open).powi(2)
                        + 0.24 * (s.round - prev.round).abs()
                })?;
                clip[(2 + step * dir) as usize] = next.index;
                prev = next;
            }
        }
    }
    Some(clips)
}

/// Select, stabilize and deduplicate one pose for both engines. Only AVP4
/// indices and encoded images leave the worker. No face data is persisted.
pub(crate) fn append_pose(
    pose: &[u8],
    frames: &[Vec<u8>],
    audio: &[FrameAudioFeatures],
    size: (usize, usize),
    labels: Option<&[u8]>,
    anchor: u32,
    pool: &mut Vec<Vec<u8>>,
) -> (Vec<u32>, MouthBox, bool) {
    let (w, h) = size;
    let mut mb = pack::detect_mouth_box(pose, frames, audio, w, h);
    let matched = measure_pose(pose, frames, w, h, mb).and_then(|(rest, observations)| {
        let clips = match_clips(rest, &observations, labels)?;
        mb.cx = rest.x;
        mb.cy = rest.y;
        mb.rx = (rest.eyes * 0.44).max(rest.width * 0.72);
        mb.ry = rest.eyes * 0.36;
        Some((clips, rest, observations))
    });
    let clips = matched.as_ref().map(|m| m.0).unwrap_or_else(|| {
        pack::select_viseme_gif_clips_guided(pose, frames, audio, w, h, mb, labels)
    });
    let mut indices = vec![None; frames.len() + 1];
    indices[frames.len()] = Some(anchor);
    let slots = clips
        .iter()
        .flatten()
        .map(|&i| {
            *indices[i].get_or_insert_with(|| {
                let registration = matched.as_ref().and_then(|(_, rest, obs)| {
                    let face = obs[i]?;
                    Some(pack::NoseRegistration {
                        dx: (rest.nose_x - face.nose_x).round() as isize,
                        dy: (rest.nose_y - face.nose_y).round() as isize,
                        base_y: rest.nose_y,
                    })
                });
                let mut rgb =
                    pack::stabilize_full_frame_to_pose(pose, &frames[i], w, h, mb, registration);
                pack::clean_border_artifacts_to_head(&mut rgb, pose, w, h);
                pool.push(rgb);
                (pool.len() - 1) as u32
            })
        })
        .collect();
    (slots, mb, matched.is_some())
}

pub(crate) fn method(matched: usize, poses: usize) -> &'static str {
    if matched == 0 {
        "audiovisual"
    } else if matched == poses {
        "landmarks"
    } else {
        "mixed"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mouth(gap: f32, width: f32, teeth: f32, dark: f32) -> Mouth {
        Mouth {
            eyes: 100.,
            gap,
            width,
            teeth,
            dark,
            eye_open: 0.2,
            ..Default::default()
        }
    }

    #[test]
    fn visible_shapes_override_mistimed_phones_and_ignore_blinks() {
        let rest = mouth(0., 50., 0., 0.);
        let mut frames = vec![Some(rest); 20];
        for i in [1, 6, 11] {
            frames[i] = Some(mouth(2., 50., 0.032, 0.002));
            frames[i + 1] = Some(mouth(13., 49., 0.04, 0.1));
            frames[i + 2] = Some(mouth(4., 35., 0., 0.03));
            frames[i + 3] = Some(mouth(6., 52., 0.1, 0.02));
        }
        frames[0] = Some(Mouth {
            eye_open: 0.,
            ..mouth(13., 49., 0.04, 0.1)
        });
        let mut labels = [9; 20]; // almost all AA, including the closures
        labels[2] = 1; // conditioning says PP when the generated lips are open
        let clips = match_clips(rest, &frames, Some(&labels)).unwrap();
        assert_eq!(clips[0], [frames.len(); GIF_FRAMES_PER_VISEME]);
        let peak = |id: usize| frames[clips[id - 1][2]].unwrap();
        assert!(peak(2).teeth > 0.02 && peak(2).gap < 3.);
        assert_eq!(peak(9).gap, 13.);
        assert_eq!(peak(11).width, 35.);
        assert!(!clips.iter().flatten().any(|&idx| idx == 0));

        let smiling = mouth(6., 50., 0.03, 0.02);
        let clips = match_clips(smiling, &frames, None).unwrap();
        for idx in clips[0] {
            assert_eq!(frames[idx].unwrap().gap, 0.);
        }
    }

    #[test]
    fn sparse_or_static_faces_use_audiovisual_fallback() {
        let rest = mouth(0., 50., 0., 0.);
        assert!(match_clips(rest, &[None; 25], None).is_none());
        assert!(match_clips(rest, &[Some(rest); 32], None).is_none());
        let mut sparse = [None; 30];
        sparse[..12].fill(Some(mouth(10., 50., 0., 0.1)));
        assert!(match_clips(rest, &sparse, None).is_none());
        assert_eq!(method(0, 1), "audiovisual");
        assert_eq!(method(1, 2), "mixed");
        assert_eq!(method(2, 2), "landmarks");
    }
}
