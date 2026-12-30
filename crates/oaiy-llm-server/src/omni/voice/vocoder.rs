//! The vocoder: a causal HiFT, whose network shapes a pitched source (nine harmonics of the pitch it hears in the mel
//! spectrogram, and breath) into the spectrum of 24 kHz sound. A turn's sound comes out as its rows come in: eight rows
//! behind them, the same samples however the rows are cut.

use std::f32::consts::TAU;

use rayon::prelude::*;

use super::layers::{add, map, sine_squared, Conv, File, Linear};

/// Samples a row of the spectrogram lasts.
pub(super) const ROW: usize = 480;
/// The spectrum's transform: its length, its step, and its bins (as many real parts, then as many imaginary).
const FFT: usize = 16;
const HOP: usize = 4;
const BINS: usize = FFT / 2 + 1;
/// Spectrum rows a spectrogram row lasts.
const FINE: usize = ROW / HOP;
pub(super) const HARMONICS: usize = 9;
/// What the network's three scales multiply the rows by, and the strides that bring the source's spectrum to each.
const RATES: [usize; 3] = [8, 5, 3];
const STRIDES: [usize; 3] = [15, 3, 1];
/// Rows the pitch waits for, and looks back over; rows the network waits for beyond them.
const PITCH_AHEAD: usize = 3;
const PITCH_BEHIND: usize = 8;
const AHEAD: usize = 5;
pub(super) const LAST_LEAK: f32 = 0.01;

/// `x + conv2(snake(conv1(snake(x))))`, three times over, the first convolution ever more spread.
pub(super) struct Residual {
    pub parts: Vec<Part>,
}

pub(super) struct Part {
    pub alpha1: Vec<f32>,
    pub conv1: Conv,
    pub spread: usize,
    pub alpha2: Vec<f32>,
    pub conv2: Conv,
}

pub(super) struct Scale {
    pub rate: usize,
    pub stride: usize,
    pub up: Conv,
    pub down: Conv,
    pub source: Residual,
    pub branches: Vec<Residual>,
}

pub(super) struct Vocoder {
    pub mels: usize,
    pitch: Vec<Conv>,
    pitch_out: Linear,
    mix: Vec<f32>,
    mix_bias: f32,
    /// How loud the harmonics are, how loud the breath under them, and the pitch from which a row has any.
    voice: f32,
    breath: f32,
    voiced_from: f32,
    pub leak: f32,
    limit: f32,
    pub enter: Conv,
    pub scales: Vec<Scale>,
    pub leave: Conv,
    /// Rows of the turn the network still hears in the next sample.
    behind: usize,
}

/// What a turn keeps between chunks, its rows counted from the turn's first.
#[derive(Clone, Default)]
pub(super) struct Memory {
    mel: Vec<f32>,
    mel_from: usize,
    source: Vec<f32>,
    source_from: usize,
    source_to: usize,
    spoken: usize,
    /// Each harmonic's place in its cycle.
    phase: [f64; HARMONICS],
}

#[cfg(test)]
impl Memory {
    pub fn size(&self) -> usize {
        self.mel.len() + self.source.len()
    }
}

/// A piece of a turn for the network: what it hears, and which of its rows are wanted.
pub(super) struct Window {
    /// `[rows, mels]` and `[spectrum rows, 2 BINS]`, from the same moment.
    pub mel: Vec<f32>,
    pub spectrum: Vec<f32>,
    pub last: bool,
    /// The spectrum rows the sound is made of, and the samples of it (from the window's first).
    pub wanted: std::ops::Range<usize>,
    pub samples: std::ops::Range<usize>,
}

/// Where each scale has to begin for its last rows to be right (rows of its own rate, from the window's first).
pub(super) struct Starts {
    pub mel: usize,
    pub scales: Vec<Start>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Start {
    pub source: usize,
    pub input: usize,
    pub output: usize,
}

impl Residual {
    fn load(file: &File, prefix: &str, channels: usize) -> Result<Self, String> {
        let parts = (0..3)
            .map(|i| {
                Ok(Part {
                    alpha1: file.values(&format!("{prefix}.activations1.{i}.alpha"), &[channels])?,
                    conv1: file.conv(&format!("{prefix}.convs1.{i}"), channels, channels)?,
                    spread: 2 * i + 1,
                    alpha2: file.values(&format!("{prefix}.activations2.{i}.alpha"), &[channels])?,
                    conv2: file.conv(&format!("{prefix}.convs2.{i}"), channels, channels)?,
                })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self { parts })
    }

    /// Rows before one that it is made from.
    fn behind(&self) -> usize {
        self.parts.iter().map(|p| (p.conv1.k - 1) * p.spread + p.conv2.k - 1).sum()
    }

    fn run(&self, mut x: Vec<f32>) -> Vec<f32> {
        for part in &self.parts {
            let mut h = x.clone();
            snake(&mut h, &part.alpha1);
            let mut h = part.conv1.causal(&h, part.spread);
            snake(&mut h, &part.alpha2);
            add(&mut x, &part.conv2.causal(&h, 1));
        }
        x
    }
}

fn snake(x: &mut [f32], alpha: &[f32]) {
    x.par_chunks_mut(alpha.len()).for_each(|row| {
        for (v, &a) in row.iter_mut().zip(alpha) {
            *v += sine_squared(a * *v) / (a + 1e-9);
        }
    });
}

fn leaky(x: &mut [f32], slope: f32) {
    map(x, |v| if v > 0.0 { v } else { slope * v });
}

impl Vocoder {
    pub fn load(file: &File) -> Result<Self, String> {
        let (wide, mels) = match file.shape("conv_pre.weight")?[..] {
            [c, m, _] if c > 0 && m > 0 => (c, m),
            ref other => return Err(format!("causal_hift.gguf: conv_pre is {other:?}")),
        };
        let mut channels = wide;
        let mut scales = Vec::new();
        for (i, (&rate, &stride)) in RATES.iter().zip(&STRIDES).enumerate() {
            let out = match file.shape(&format!("ups.{i}.weight"))?[..] {
                [c, _, _] if c > 0 => c,
                ref other => return Err(format!("causal_hift.gguf: ups.{i} is {other:?}")),
            };
            let down = file.conv(&format!("source_downs.{i}"), out, 2 * BINS)?;
            if down.k != if stride > 1 { 2 * stride } else { 1 } {
                return Err(format!("causal_hift.gguf: source_downs.{i} has {} taps for a stride of {stride}", down.k));
            }
            scales.push(Scale {
                rate,
                stride,
                up: file.conv(&format!("ups.{i}"), out, channels)?,
                down,
                source: Residual::load(file, &format!("source_resblocks.{i}"), out)?,
                branches: (3 * i..3 * i + 3).map(|j| Residual::load(file, &format!("resblocks.{j}"), out)).collect::<Result<_, _>>()?,
            });
            channels = out;
        }
        let heard = match file.shape("f0_predictor.condnet.0.weight")?[..] {
            [c, _, _] if c > 0 => c,
            ref other => return Err(format!("causal_hift.gguf: the pitch's first layer is {other:?}")),
        };
        let pitch: Vec<Conv> = (0..5)
            .map(|i| file.conv(&format!("f0_predictor.condnet.{}", 2 * i), heard, if i == 0 { mels } else { heard }))
            .collect::<Result<_, _>>()?;
        if pitch[0].k != PITCH_AHEAD + 1 || pitch[1..].iter().map(|c| c.k - 1).sum::<usize>() != PITCH_BEHIND {
            return Err("causal_hift.gguf: the pitch looks further than the voice waits".into());
        }
        let enter = file.conv("conv_pre", wide, mels)?;
        if enter.k != AHEAD {
            return Err(format!("causal_hift.gguf: conv_pre has {} taps, not {AHEAD}", enter.k));
        }
        let mut this = Self {
            mels,
            pitch,
            pitch_out: file.linear("f0_predictor.classifier", 1, heard)?,
            mix: file.values("m_source.l_linear.weight", &[1, HARMONICS])?,
            mix_bias: file.values("m_source.l_linear.bias", &[1])?[0],
            voice: file.number("causal_hift.nsf_alpha")?,
            breath: file.number("causal_hift.nsf_sigma")?,
            voiced_from: file.number("causal_hift.nsf_voiced_threshold")?,
            leak: file.number("causal_hift.lrelu_slope")?,
            limit: file.number("causal_hift.audio_limit")?.abs(),
            enter,
            scales,
            leave: file.conv("conv_post", 2 * BINS, channels)?,
            behind: 0,
        };
        // how far back the network hears, from its own kernels: asked of a moment far enough in
        let far = 1 << 16;
        let starts = this.starts(far * FINE - 1);
        let spectrum = starts.scales.iter().zip(&this.scales).map(|(s, scale)| s.source * scale.stride).min().unwrap_or(0);
        // (the first two rows of a window's spectrum are made with samples before the window)
        this.behind = far - starts.mel.min((spectrum - 2) / FINE);
        Ok(this)
    }

    /// The most rows a window has: those it looks back over, a chunk's, and those that waited for them.
    pub fn most_rows(&self) -> usize {
        self.behind + super::ROWS * (super::CHUNK + super::LOOKAHEAD) + AHEAD + PITCH_AHEAD
    }

    /// Without the network's weights: for the host's share where a device has the network.
    pub fn without_network(mut self) -> Self {
        let parts = |r: &mut Residual| r.parts.iter_mut().for_each(|p| (p.conv1.w, p.conv2.w) = (Vec::new(), Vec::new()));
        for scale in &mut self.scales {
            (scale.up.w, scale.down.w) = (Vec::new(), Vec::new());
            parts(&mut scale.source);
            scale.branches.iter_mut().for_each(parts);
        }
        (self.enter.w, self.leave.w) = (Vec::new(), Vec::new());
        self
    }

    /// Where the scales begin for the spectrum rows from `wanted` on.
    pub fn starts(&self, wanted: usize) -> Starts {
        let mut needed = wanted.saturating_sub(self.leave.k - 1);
        let mut scales = vec![Start::default(); self.scales.len()];
        for (i, (start, scale)) in scales.iter_mut().zip(&self.scales).enumerate().rev() {
            start.output = needed;
            let longest = scale.branches.iter().map(Residual::behind).max().unwrap_or(0);
            start.input = needed.saturating_sub(longest);
            // (the strided convolution's first row leans on the zeros before the spectrum)
            start.source = start.input.saturating_sub(scale.source.behind() + usize::from(scale.stride > 1));
            // (the last scale has one row more, put before the others: a reflection)
            needed = start.input.saturating_sub(scale.up.k - 1 + usize::from(i + 1 == self.scales.len())) / scale.rate;
        }
        Starts { mel: needed, scales }
    }

    /// The turn's next rows heard: what the network needs to say what can now be said, if anything can. `noise` gives
    /// the breath's values, from one of the turn's on.
    pub fn listen(&self, mel: &[f32], last: bool, noise: &dyn Fn(u64, usize) -> Vec<f32>, memory: &mut Memory) -> Option<Window> {
        let m = memory;
        m.mel.extend_from_slice(mel);
        let received = m.mel_from + m.mel.len() / self.mels;
        let source_to = m.source_to.max(received.saturating_sub(if last { 0 } else { PITCH_AHEAD }));
        if source_to > m.source_to {
            let from = m.source_to.saturating_sub(PITCH_BEHIND);
            let pitch = self.pitch(&m.mel[(from - m.mel_from) * self.mels..], last);
            let new = &pitch[m.source_to - from..];
            let breath = noise((m.source_to * ROW * HARMONICS) as u64, new.len() * ROW * HARMONICS);
            m.source.extend(self.source(new, &breath, &mut m.phase));
            m.source_to = source_to;
        }
        let spoken = m.spoken.max(source_to.saturating_sub(if last { 0 } else { AHEAD }));
        let window = (spoken > m.spoken).then(|| {
            let from = m.spoken.saturating_sub(self.behind);
            let rows = source_to - from;
            let mel = m.mel[(from - m.mel_from) * self.mels..][..rows * self.mels].to_vec();
            // (without the turn's end the network's first layer waits for four rows more)
            let spectrum = spectrum(&m.source[(from - m.source_from) * ROW..], (rows - if last { 0 } else { AHEAD - 1 }) * FINE + 1);
            let (first, end) = ((m.spoken - from) * FINE, (spoken - from) * FINE);
            let wanted = first.saturating_sub(1)..(end + 2).min(spectrum.len() / (2 * BINS));
            Window { mel, spectrum, last, wanted, samples: first * HOP..end * HOP }
        });
        m.spoken = spoken;
        // what nothing more needs goes: a turn keeps a second of itself however long it is
        let source_from = m.source_from.max(spoken.saturating_sub(self.behind));
        let mel_from = m.mel_from.max(source_from.min(source_to.saturating_sub(PITCH_BEHIND)));
        m.mel.drain(..(mel_from - m.mel_from) * self.mels);
        m.source.drain(..(source_from - m.source_from) * ROW);
        (m.mel_from, m.source_from) = (mel_from, source_from);
        window
    }

    /// The pitch of each row (Hz), those that wait for rows not yet there left out.
    pub fn pitch(&self, mel: &[f32], last: bool) -> Vec<f32> {
        let mut x = self.pitch[0].run(mel, 1, 1, 0, if last { PITCH_AHEAD } else { 0 });
        for conv in &self.pitch[1..] {
            map(&mut x, elu);
            x = conv.causal(&x, 1);
        }
        map(&mut x, elu);
        let mut pitch = self.pitch_out.run(&x);
        pitch.iter_mut().for_each(|p| *p = p.abs());
        pitch
    }

    /// The samples the network shapes: the harmonics, held for a row, and the breath.
    pub fn source(&self, pitch: &[f32], breath: &[f32], phase: &mut [f64; HARMONICS]) -> Vec<f32> {
        let mut out = Vec::with_capacity(pitch.len() * ROW);
        for (&pitch, breath) in pitch.iter().zip(breath.chunks_exact(ROW * HARMONICS)) {
            let voiced = pitch > self.voiced_from;
            let mut tone = self.mix_bias;
            for (h, phase) in phase.iter_mut().enumerate() {
                let cycle = (pitch as f64 * (h + 1) as f64 / super::RATE as f64).fract();
                *phase = (*phase + cycle * ROW as f64).fract();
                if voiced {
                    tone += self.mix[h] * self.voice * (std::f64::consts::TAU * *phase).sin() as f32;
                }
            }
            let loud = if voiced { self.breath } else { self.voice / 3.0 };
            out.extend(breath.chunks_exact(HARMONICS).map(|b| (tone + loud * b.iter().zip(&self.mix).map(|(b, w)| b * w).sum::<f32>()).tanh()));
        }
        out
    }

    /// The network on the CPU: [`Window::wanted`]'s rows of the sound's spectrum (`[rows, 2 BINS]`, logarithms of
    /// magnitudes, then what the angles are the sine of).
    pub fn network(&self, window: &Window) -> Vec<f32> {
        let starts = self.starts(window.wanted.start);
        let mut x = self.enter.run(&window.mel[starts.mel * self.mels..], 1, 1, 0, if window.last { AHEAD - 1 } else { 0 });
        let mut from = starts.mel;
        for (i, (scale, start)) in self.scales.iter().zip(&starts.scales).enumerate() {
            leaky(&mut x, self.leak);
            let c = scale.up.cout;
            let mut up: Vec<f32> = x.par_chunks_exact(scale.up.cin).flat_map_iter(|row| std::iter::repeat_n(row, scale.rate).flatten().copied()).collect();
            up = scale.up.causal(&up, 1);
            if i + 1 == self.scales.len() {
                let second = up.get(c..2 * c).unwrap_or(&up[..c]).to_vec();
                up.splice(..0, second);
            }
            up.drain(..(start.input - from * scale.rate) * c);
            let source = scale.down.run(&window.spectrum[start.source * scale.stride * 2 * BINS..], scale.stride, 1, scale.stride - 1, 0);
            add(&mut up, &scale.source.run(source)[(start.input - start.source) * c..]);
            let branches: Vec<Vec<f32>> = scale.branches.iter().map(|branch| branch.run(up.clone())).collect();
            let skip = (start.output - start.input) * c;
            x = branches[0][skip..].to_vec();
            branches[1..].iter().for_each(|b| add(&mut x, &b[skip..]));
            let share = 1.0 / branches.len() as f32;
            map(&mut x, |v| v * share);
            from = start.output;
        }
        leaky(&mut x, LAST_LEAK);
        let c = self.leave.cout;
        let out = self.leave.causal(&x, 1);
        out[(window.wanted.start - from) * c..(window.wanted.end - from) * c].to_vec()
    }

    /// The sound of the network's rows.
    pub fn sound(&self, window: &Window, rows: &[f32]) -> Vec<f32> {
        let turn = turns();
        let shape = hann();
        let frames: Vec<[f32; FFT]> = rows
            .par_chunks_exact(2 * BINS)
            .map(|row| {
                let mut bins = [(0.0f32, 0.0f32); BINS];
                for (k, bin) in bins.iter_mut().enumerate() {
                    let loud = row[k].exp().clamp(0.0, 100.0);
                    let (sin, cos) = row[BINS + k].sin().sin_cos();
                    *bin = (loud * cos, loud * sin);
                }
                std::array::from_fn(|n| {
                    let ends = bins[0].0 + if n % 2 == 0 { bins[BINS - 1].0 } else { -bins[BINS - 1].0 };
                    let middle: f32 = (1..BINS - 1).map(|k| bins[k].0 * turn[k * n % FFT].1 - bins[k].1 * turn[k * n % FFT].0).sum();
                    (ends + 2.0 * middle) / FFT as f32 * shape[n]
                })
            })
            .collect();
        // a sample is the sum of the transforms over it, less what their windows add up to (the turn's first and last
        // samples have fewer)
        window
            .samples
            .clone()
            .into_par_iter()
            .map(|sample| {
                let at = sample + FFT / 2;
                let (mut sum, mut weight) = (0.0f32, 0.0f32);
                for row in (at + 1).saturating_sub(FFT).div_ceil(HOP).max(window.wanted.start)..(at / HOP + 1).min(window.wanted.end) {
                    let n = at - row * HOP;
                    sum += frames[row - window.wanted.start][n];
                    weight += shape[n] * shape[n];
                }
                (sum / weight.max(1e-8)).clamp(-self.limit, self.limit)
            })
            .collect()
    }
}

fn elu(x: f32) -> f32 {
    if x > 0.0 { x } else { x.exp_m1() }
}

/// (sine, cosine) of each sixteenth of a turn.
fn turns() -> [(f32, f32); FFT] {
    std::array::from_fn(|i| (TAU * i as f32 / FFT as f32).sin_cos())
}

fn hann() -> [f32; FFT] {
    std::array::from_fn(|i| 0.5 - 0.5 * (TAU * i as f32 / FFT as f32).cos())
}

/// The source's spectrum, `rows` rows of it, the samples mirrored about the window's ends.
pub(super) fn spectrum(samples: &[f32], rows: usize) -> Vec<f32> {
    let (turn, shape) = (turns(), hann());
    let mut out = vec![0.0f32; rows * 2 * BINS];
    out.par_chunks_mut(2 * BINS).enumerate().for_each(|(row, out)| {
        let piece: [f32; FFT] = std::array::from_fn(|n| {
            let at = (row * HOP + n) as isize - (FFT / 2) as isize;
            let end = samples.len() as isize - 1;
            let at = if at < 0 { -at } else if at > end { 2 * end - at } else { at };
            samples.get(at as usize).copied().unwrap_or(0.0) * shape[n]
        });
        for k in 0..BINS {
            out[k] = (0..FFT).map(|n| piece[n] * turn[k * n % FFT].1).sum();
            out[BINS + k] = -(0..FFT).map(|n| piece[n] * turn[k * n % FFT].0).sum::<f32>();
        }
    });
    out
}
