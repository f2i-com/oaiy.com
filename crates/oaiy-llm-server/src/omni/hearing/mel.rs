//! The log-mel frames the encoder hears: Whisper's (a frame each 10 ms, a Hann window of 25), as the publisher's
//! feature extractor makes them, for a whole clip and for a live conversation a second at a time.
//!
//! A conversation's frames are those of its last 20 to 30 seconds taken whole (the publisher's `StreamingMelProcessorExact`
//! computes that window afresh each second). Only two things in it depend on more than a frame's own 25 ms: the loudest
//! value in the window, which sets the floor under every frame, and the window's edges, where the sound is mirrored. So
//! each frame's loudest value is kept, and a second costs its own frames.

use std::collections::VecDeque;
use std::ops::Range;

use rayon::prelude::*;

/// Samples a second, and from one frame to the next.
pub(super) const RATE: usize = 16_000;
pub(super) const HOP: usize = RATE / 100;
/// Frames a unit (one second) gives the encoder, besides [`EXTRA`] either side.
pub(super) const UNIT: usize = 100;
/// Frames beyond a unit's own that its convolutions read (the publisher's `cnn_redundancy_ms`, 20).
pub(super) const EXTRA: usize = 2;
/// The longest sound taken at once.
pub(super) const LONGEST: usize = 30 * RATE;
/// A conversation's first unit has 1,035 ms behind it, silence before what was said if that is shorter, and takes the
/// whole frames of them: its last frames see [`EXTRA`] past the unit and their windows' second halves.
const FIRST_HELD: usize = 1035 * RATE / 1000;
const FIRST: usize = FIRST_HELD / HOP * HOP;
/// A conversation's window drops its first 10 seconds as it reaches [`LONGEST`].
const SLIDE: usize = 10 * RATE;
/// Below 5 seconds of a conversation the floor is fixed (its loudest value is not yet the speaker's).
const SETTLED: usize = 5 * RATE;
/// log10 of the least energy counted, and how far under the loudest value the floor lies.
const LEAST: f32 = -10.0;
const RANGE: f32 = 8.0;

/// The file's mel filters with the transform they are over.
pub(super) struct Filters {
    pub(super) mels: usize,
    /// Each filter's first bin and its weights from there to its last.
    bands: Vec<(usize, Vec<f32>)>,
    /// Samples in a frame's window.
    window: usize,
    hann: Vec<f64>,
    /// The `window`-th roots of one, `e^(-2 pi i k / window)`.
    roots: Vec<(f64, f64)>,
}

impl Filters {
    /// `weights` `[mels, bins]`.
    pub(super) fn new(weights: &[f32], mels: usize, bins: usize) -> Result<Filters, String> {
        let window = bins.saturating_sub(1).saturating_mul(2);
        // (a unit's last frame has 20 ms of sound after its middle)
        if mels == 0 || window < 2 || window / 2 > EXTRA * HOP || mels.checked_mul(bins) != Some(weights.len()) || weights.iter().any(|w| !w.is_finite()) {
            return Err(format!("{} mel filter weights for {mels} bands of {bins} bins", weights.len()));
        }
        let turn = |k: usize| 2.0 * std::f64::consts::PI * k as f64 / window as f64;
        let bands = weights
            .chunks_exact(bins)
            .map(|row| {
                let first = row.iter().position(|&w| w != 0.0).unwrap_or(0);
                let end = row.iter().rposition(|&w| w != 0.0).map_or(first, |l| l + 1);
                (first, row[first..end].to_vec())
            })
            .collect();
        Ok(Filters {
            mels,
            bands,
            window,
            hann: (0..window).map(|k| 0.5 - 0.5 * turn(k).cos()).collect(),
            roots: (0..window).map(|k| (turn(k).cos(), -turn(k).sin())).collect(),
        })
    }

    /// The discrete Fourier transform of every `step`-th value of `x` from `start` into `out` (`tmp` as long, scratch):
    /// split by its length's smallest factor down to single values.
    fn transform(&self, x: &[f64], start: usize, step: usize, out: &mut [(f64, f64)], tmp: &mut [(f64, f64)]) {
        let n = out.len();
        if n == 1 {
            out[0] = (x[start], 0.0);
            return;
        }
        let p = (2..n).find(|p| n % p == 0).unwrap_or(n);
        let m = n / p;
        for q in 0..p {
            let part = q * m..(q + 1) * m;
            self.transform(x, start + q * step, step * p, &mut tmp[part.clone()], &mut out[part]);
        }
        for (k, o) in out.iter_mut().enumerate() {
            let mut sum = (0.0, 0.0);
            for q in 0..p {
                let (c, s) = self.roots[q * k * step % self.window];
                let (re, im) = tmp[q * m + k % m];
                sum.0 += re * c - im * s;
                sum.1 += re * s + im * c;
            }
            *o = sum;
        }
    }

    /// The base-10 logarithms of the mel energies of `frames` of a sound of `len` samples, `pcm` then silence, mirrored
    /// about its two ends: `[frames, mels]`.
    fn logs(&self, pcm: &[f32], len: usize, frames: Range<usize>) -> Vec<f32> {
        let mut out = vec![0f32; frames.len() * self.mels];
        let last = len as isize - 1;
        out.par_chunks_mut(self.mels).enumerate().for_each_init(
            || (vec![0f64; self.window], vec![(0f64, 0f64); self.window], vec![(0f64, 0f64); self.window]),
            |(x, spectrum, tmp), (r, row)| {
                let from = ((frames.start + r) * HOP) as isize - (self.window / 2) as isize;
                for (j, (v, h)) in x.iter_mut().zip(&self.hann).enumerate() {
                    let at = (from + j as isize).abs();
                    let at = if at > last { 2 * last - at } else { at };
                    let s = usize::try_from(at).ok().and_then(|i| pcm.get(i)).copied().unwrap_or(0.0);
                    *v = f64::from(s) * h;
                }
                self.transform(x, 0, 1, spectrum, tmp);
                for (o, (first, band)) in row.iter_mut().zip(&self.bands) {
                    let energy: f64 = band.iter().zip(&spectrum[*first..]).map(|(w, (re, im))| f64::from(*w) * (re * re + im * im)).sum();
                    *o = energy.max(1e-10).log10() as f32;
                }
            },
        );
        out
    }
}

/// Logarithms as the encoder takes them: none under `floor`, the range of speech about -1 to 1.
fn scaled(logs: &mut [f32], floor: f32) {
    for v in logs {
        *v = (v.max(floor) + 4.0) / 4.0;
    }
}

fn loudest(logs: &[f32]) -> f32 {
    logs.iter().copied().fold(LEAST, f32::max)
}

/// The frames of a clip of at most [`LONGEST`], `[samples / HOP rounded up, mels]`: the extractor's of the clip with
/// silence after it to 30 seconds.
pub(super) fn clip(filters: &Filters, pcm: &[f32]) -> Vec<f32> {
    let frames = pcm.len().div_ceil(HOP);
    // (the frames just after it still hear its end, and count for the loudest value)
    let heard = (frames + (filters.window / 2).div_ceil(HOP)).min(LONGEST / HOP);
    let mut logs = filters.logs(pcm, LONGEST, 0..heard);
    let floor = loudest(&logs) - RANGE;
    logs.truncate(frames * filters.mels);
    scaled(&mut logs, floor);
    logs
}

/// One unit's frames: [`UNIT`] and [`EXTRA`] after them, and before them in every unit but the first.
pub(super) struct Unit {
    /// `[frames, mels]`
    pub(super) mel: Vec<f32>,
    pub(super) first: bool,
}

/// A live conversation's sound, a unit at a time.
#[derive(Default)]
pub(super) struct Stream {
    /// Sound not yet in a unit.
    pending: Vec<f32>,
    /// The window (under [`LONGEST`]), and the loudest value of each of its frames.
    window: Vec<f32>,
    peaks: VecDeque<f32>,
    /// The window's frame the next unit starts at.
    next: usize,
    started: bool,
}

impl Stream {
    pub(super) fn push(&mut self, pcm: &[f32]) {
        // (a value that is not a number would be the loudest in the window, and in the encoder's memory, for half a
        // minute)
        self.pending.extend(pcm.iter().map(|s| if s.is_finite() { *s } else { 0.0 }));
    }

    /// The next unit, if there is sound enough for it.
    pub(super) fn unit(&mut self, filters: &Filters) -> Option<Unit> {
        let first = !self.started;
        if first && !self.pending.is_empty() && self.pending.len() < FIRST_HELD {
            let silence = FIRST_HELD - self.pending.len();
            self.pending.splice(0..0, std::iter::repeat_n(0.0, silence));
        }
        let taken = if first { FIRST } else { RATE };
        if self.pending.len() < taken {
            return None;
        }
        self.started = true;
        self.window.extend(self.pending.drain(..taken));
        if self.window.len() >= LONGEST {
            self.window.drain(..SLIDE);
            self.peaks.drain(..SLIDE / HOP);
            self.next -= SLIDE / HOP;
            // (the frames at its new start hear it mirrored)
            let edge = (filters.window / 2).div_ceil(HOP);
            for (f, logs) in filters.logs(&self.window, self.window.len(), 0..edge).chunks_exact(filters.mels).enumerate() {
                self.peaks[f] = loudest(logs);
            }
        }
        let frames = self.window.len() / HOP;
        // (the last frame hears the end mirrored: made again with the next unit)
        let from = if first { 0 } else { self.next - EXTRA };
        let mut mel = filters.logs(&self.window, self.window.len(), from..frames);
        self.peaks.truncate(from);
        self.peaks.extend(mel.chunks_exact(filters.mels).map(loudest));
        let floor = if self.window.len() < SETTLED { LEAST } else { self.peaks.iter().copied().fold(LEAST, f32::max) - RANGE };
        self.next += UNIT;
        mel.truncate((self.next + EXTRA - from) * filters.mels);
        scaled(&mut mel, floor);
        Some(Unit { mel, first })
    }

    /// Values held between units.
    #[cfg(test)]
    pub(super) fn held(&self) -> usize {
        self.pending.capacity() + self.window.capacity() + self.peaks.capacity()
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Triangles over the bins, enough for any test that needs filters and no model.
    pub(in crate::omni::hearing) fn triangles(mels: usize, bins: usize) -> Vec<f32> {
        let wide = bins as f32 / (mels + 1) as f32;
        (0..mels).flat_map(|m| (0..bins).map(move |b| (1.0 - (b as f32 / wide - (m + 1) as f32).abs()).max(0.0) * 0.02)).collect()
    }

    fn sound(n: usize) -> Vec<f32> {
        let mut seed = 1u32;
        (0..n)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let t = i as f32 / RATE as f32;
                (seed >> 16) as f32 / 65536.0 * 0.01 + (t * (900.0 + 300.0 * (t * 2.0).sin())).sin() * 0.3 * (t * 1.3).sin().abs()
            })
            .collect()
    }

    #[test]
    fn a_frame_is_its_windows_spectrum_through_the_filters() {
        let (mels, bins) = (80, 201);
        let weights = triangles(mels, bins);
        let f = Filters::new(&weights, mels, bins).unwrap();
        let pcm = sound(4000);
        let got = f.logs(&pcm, pcm.len(), 0..25);
        for frame in [0usize, 1, 12, 24] {
            let x: Vec<f64> = (0..400)
                .map(|j| {
                    let at = (frame as isize * 160 - 200 + j as isize).abs();
                    let at = if at > 3999 { 2 * 3999 - at } else { at };
                    f64::from(pcm[at as usize]) * (0.5 - 0.5 * (2.0 * std::f64::consts::PI * j as f64 / 400.0).cos())
                })
                .collect();
            for m in 0..mels {
                let mut energy = 0.0;
                for b in 0..bins {
                    let w = f64::from(weights[m * bins + b]);
                    if w != 0.0 {
                        let turn = |j: usize| 2.0 * std::f64::consts::PI * (b * j % 400) as f64 / 400.0;
                        let re: f64 = x.iter().enumerate().map(|(j, v)| v * turn(j).cos()).sum();
                        let im: f64 = x.iter().enumerate().map(|(j, v)| v * turn(j).sin()).sum();
                        energy += w * (re * re + im * im);
                    }
                }
                let want = energy.max(1e-10).log10() as f32;
                assert!((got[frame * mels + m] - want).abs() < 1e-5, "frame {frame}, band {m}: {} for {want}", got[frame * mels + m]);
            }
        }
    }

    #[test]
    fn a_conversations_units_are_its_windows_frames_whole_and_hold_no_more_as_it_goes_on() {
        let f = Filters::new(&triangles(80, 201), 80, 201).unwrap();
        let units = 47;
        let pcm = sound(units * RATE);
        let mut stream = Stream::default();
        // the reference's way: the window kept, and all of it computed at each unit
        let mut whole: Vec<f32> = vec![0.0; FIRST_HELD - RATE];
        whole.extend(&pcm);
        let (mut start, mut end) = (0, 0);
        for u in 0..units {
            stream.push(&pcm[u * RATE..(u + 1) * RATE]);
            let got = stream.unit(&f).expect("a unit");
            assert!(stream.unit(&f).is_none());
            end += if u == 0 { FIRST } else { RATE };
            if end - start >= LONGEST {
                start += SLIDE;
            }
            let window = &whole[start..end];
            let mut logs = f.logs(window, window.len(), 0..window.len() / HOP);
            let floor = if window.len() < SETTLED { LEAST } else { loudest(&logs) - RANGE };
            scaled(&mut logs, floor);
            let from = (u * UNIT).saturating_sub(EXTRA) - start / HOP;
            let to = u * UNIT + UNIT + EXTRA - start / HOP;
            assert_eq!(got.first, u == 0);
            assert!(got.mel == logs[from * 80..to * 80], "unit {u}");
        }
        assert!(stream.held() < 3 * LONGEST, "{} values held", stream.held());
    }

    #[test]
    fn filters_that_do_not_fit_are_refused() {
        assert!(Filters::new(&[0.0; 10], 80, 201).is_err());
        assert!(Filters::new(&[], 0, 0).is_err());
        assert!(Filters::new(&[0.0; 2], 2, 1).is_err());
        assert!(Filters::new(&vec![0.0; 4001], 1, 4001).is_err());
        assert!(Filters::new(&[f32::NAN; 201], 1, 201).is_err());
    }
}
