//! The layers the voice's three networks are made of, read from their GGUF files and run on the CPU: matrices, 1-D
//! convolutions and layer norms over rows (`[time, channels]`).

use std::path::Path;

use ggml_quants::f32_dot::{dot_fast, dot_rows_fast};
use ggml_rs::tensor::f16_bits_to_f32;
use gguf::{GgmlType, GgufFile};
use rayon::prelude::*;

/// One of the voice's GGUF files. Every tensor is asked for with the shape the network needs, so a file that is not what
/// it should be is an error here and nowhere later.
pub(super) struct File {
    file: GgufFile,
    name: String,
    pub bytes: u64,
}

impl File {
    pub fn open(folder: &Path, name: &str) -> Result<Self, String> {
        let path = folder.join(name);
        let file = GgufFile::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let bytes = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?.len();
        Ok(Self { file, name: name.to_string(), bytes })
    }

    /// A tensor's shape, slowest dimension first.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>, String> {
        let info = self.file.tensor_by_name(name).ok_or_else(|| format!("{}: no tensor {name}", self.name))?;
        info.shape.iter().rev().map(|&d| usize::try_from(d).map_err(|_| format!("{}: {name} is too large", self.name))).collect()
    }

    /// A tensor's values; `shape` slowest dimension first.
    pub fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let info = self.file.tensor_by_name(name).ok_or_else(|| format!("{}: no tensor {name}", self.name))?;
        if !info.shape.iter().rev().map(|&d| d as u128).eq(shape.iter().map(|&d| d as u128)) {
            let got: Vec<u64> = info.shape.iter().rev().copied().collect();
            return Err(format!("{}: {name} is {got:?}, not {shape:?}", self.name));
        }
        let bytes = self.file.tensor_bytes(info).map_err(|e| format!("{}: {name}: {e}", self.name))?;
        let values: Vec<f32> = match info.dtype {
            GgmlType::F32 => bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            GgmlType::F16 => bytes.chunks_exact(2).map(|b| f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect(),
            other => return Err(format!("{}: {name} is held as {other:?}, which the voice does not read", self.name)),
        };
        if values.len() != shape.iter().product::<usize>() {
            return Err(format!("{}: {name} is cut short", self.name));
        }
        Ok(values)
    }

    /// A number of the file's metadata.
    pub fn number(&self, key: &str) -> Result<f32, String> {
        let value = self.file.get_f32(key).map_err(|e| format!("{}: {key}: {e}", self.name))?;
        if value.is_finite() { Ok(value) } else { Err(format!("{}: {key} is not a number", self.name)) }
    }

    /// `prefix.weight` and `prefix.bias`, whatever the matrix's shape.
    pub fn linear(&self, prefix: &str, n: usize, k: usize) -> Result<Linear, String> {
        Ok(Linear {
            w: self.values(&format!("{prefix}.weight"), &[n, k])?,
            b: self.values(&format!("{prefix}.bias"), &[n])?,
            n,
            k,
        })
    }

    /// `prefix.weight` alone.
    pub fn matrix(&self, prefix: &str, n: usize, k: usize) -> Result<Linear, String> {
        Ok(Linear { w: self.values(&format!("{prefix}.weight"), &[n, k])?, b: Vec::new(), n, k })
    }

    pub fn norm(&self, prefix: &str, n: usize, eps: f32) -> Result<Norm, String> {
        Ok(Norm { w: self.values(&format!("{prefix}.weight"), &[n])?, b: self.values(&format!("{prefix}.bias"), &[n])?, eps })
    }

    /// A convolution of `cin` channels to `cout`, its number of taps the file's.
    pub fn conv(&self, prefix: &str, cout: usize, cin: usize) -> Result<Conv, String> {
        let name = format!("{prefix}.weight");
        let k = match self.shape(&name)?[..] {
            // (64 taps: twice the longest there is, so a file cannot ask for a kernel no window holds)
            [_, _, k] if (1..=64).contains(&k) => k,
            ref other => return Err(format!("{}: {name} is {other:?}, not a convolution's", self.name)),
        };
        let file = self.values(&name, &[cout, cin, k])?;
        // each output's taps in turn, a tap's channels together: a window of rows is then one run of memory
        let mut w = vec![0.0f32; file.len()];
        w.par_chunks_mut(k * cin).zip(file.par_chunks(k * cin)).for_each(|(to, from)| {
            for c in 0..cin {
                for t in 0..k {
                    to[t * cin + c] = from[c * k + t];
                }
            }
        });
        Ok(Conv { w, b: self.values(&format!("{prefix}.bias"), &[cout])?, cout, cin, k })
    }
}

/// `y = W x + b` for rows of `k`; no `b`, no bias.
pub(super) struct Linear {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

impl Linear {
    pub fn run(&self, x: &[f32]) -> Vec<f32> {
        products(&self.w, &self.b, self.n, self.k, x.len() / self.k, |row| &x[row * self.k..(row + 1) * self.k])
    }
}

/// The piece of a matrix worked on at once (values): it stays in a core's own cache while the rows go by it. And the rows.
const TILE: usize = 1 << 16;
const TILE_ROWS: usize = 32;

/// `W x + b` (`W` `[n, k]`) for each of `rows` rows, `row(r)` the `r`th.
fn products<'a>(w: &[f32], b: &[f32], n: usize, k: usize, rows: usize, row: impl Fn(usize) -> &'a [f32] + Sync) -> Vec<f32> {
    let wide = (TILE / k).clamp(4, 64) / 4 * 4;
    let mut y = vec![0.0f32; rows * n];
    y.par_chunks_mut(TILE_ROWS * n).enumerate().for_each(|(at, y)| {
        let tiles: Vec<Vec<f32>> = w
            .par_chunks(wide * k)
            .map(|w| {
                let n_here = w.len() / k;
                let mut out = vec![0.0f32; y.len() / n * n_here];
                for (r, out) in out.chunks_exact_mut(n_here).enumerate() {
                    dot_rows_fast(w, row(at * TILE_ROWS + r), n_here, k, out);
                }
                out
            })
            .collect();
        for (r, y) in y.chunks_exact_mut(n).enumerate() {
            for (tile, to) in tiles.iter().zip(y.chunks_mut(wide)) {
                let len = to.len();
                to.copy_from_slice(&tile[r * len..(r + 1) * len]);
            }
            add(y, b);
        }
    });
    y
}

/// A 1-D convolution over rows of `cin`.
pub(super) struct Conv {
    /// `[cout, k, cin]`.
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub cout: usize,
    pub cin: usize,
    pub k: usize,
}

impl Conv {
    /// The weights as `[cout, cin, k]`, the file's order and the one a device's convolutions take.
    pub fn file_order(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.w.len()];
        out.par_chunks_mut(self.k * self.cin).zip(self.w.par_chunks(self.k * self.cin)).for_each(|(to, from)| {
            for c in 0..self.cin {
                for t in 0..self.k {
                    to[c * self.k + t] = from[t * self.cin + c];
                }
            }
        });
        out
    }

    /// Rows out of `rows` in, `left` and `right` rows of zeros about them.
    pub fn rows_out(&self, rows: usize, stride: usize, dilation: usize, left: usize, right: usize) -> usize {
        (rows + left + right).checked_sub((self.k - 1) * dilation + 1).map_or(0, |last| last / stride + 1)
    }

    /// The same number of rows out as in, each of what came before it (zeros before the first).
    pub fn causal(&self, x: &[f32], dilation: usize) -> Vec<f32> {
        self.run(x, 1, dilation, (self.k - 1) * dilation, 0)
    }

    pub fn run(&self, x: &[f32], stride: usize, dilation: usize, left: usize, right: usize) -> Vec<f32> {
        let (cin, rows) = (self.cin, x.len() / self.cin);
        let out = self.rows_out(rows, stride, dilation, left, right);
        // the rows a dilated window takes lie `dilation` apart: `dilation` copies, each of every `dilation`th row, so
        // that every window is one run of memory
        let padded = left + rows + right;
        let lanes: Vec<Vec<f32>> = (0..dilation)
            .into_par_iter()
            .map(|lane| {
                let mut held = vec![0.0f32; (padded + dilation - 1 - lane) / dilation * cin];
                for (i, to) in held.chunks_exact_mut(cin).enumerate() {
                    if let Some(from) = (lane + i * dilation).checked_sub(left).filter(|&r| r < rows) {
                        to.copy_from_slice(&x[from * cin..(from + 1) * cin]);
                    }
                }
                held
            })
            .collect();
        products(&self.w, &self.b, self.cout, self.k * cin, out, |t| {
            let start = t * stride;
            &lanes[start % dilation][start / dilation * cin..][..self.k * cin]
        })
    }
}

/// A layer norm with its own weight and bias.
pub(super) struct Norm {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub eps: f32,
}

impl Norm {
    /// Each row of `x` normed in place.
    pub fn run(&self, x: &mut [f32]) {
        x.par_chunks_mut(self.w.len()).for_each(|row| {
            standardise(row, self.eps);
            for ((v, w), b) in row.iter_mut().zip(&self.w).zip(&self.b) {
                *v = *v * w + b;
            }
        });
    }
}

/// A row less its mean, over its standard deviation.
pub(super) fn standardise(row: &mut [f32], eps: f32) {
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    row.iter_mut().for_each(|v| *v -= mean);
    let scale = 1.0 / (dot_fast(row, row) / n + eps).sqrt();
    row.iter_mut().for_each(|v| *v *= scale);
}

/// `a += b`, as far as `b` goes.
pub(super) fn add(a: &mut [f32], b: &[f32]) {
    a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
}

/// Every value through `f`, over the threads.
pub(super) fn map(x: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    x.par_chunks_mut(8192).for_each(|part| part.iter_mut().for_each(|v| *v = f(*v)));
}

/// `e^x`, to the last bit or two, in steps a compiler makes several at once of (the library's cannot be, and a second of
/// sound takes fifty million). Below -87 and past 88 as at them.
#[inline(always)]
pub(super) fn exp(x: f32) -> f32 {
    // Cephes' reduction and polynomial. (Added to 1.5 x 2^23, a number's whole part stands in the sum's lowest bits.)
    const WHOLE: f32 = 12_582_912.0;
    let x = x.clamp(-87.0, 88.0);
    let shifted = x * std::f32::consts::LOG2_E + WHOLE;
    let n = shifted - WHOLE;
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = 1.987_569_1e-4 * r + 1.398_199_9e-3;
    let p = p * r + 8.333_452e-3;
    let p = p * r + 4.166_579_6e-2;
    let p = p * r + 1.666_666_5e-1;
    let p = p * r + 5e-1;
    (p * r * r + r + 1.0) * f32::from_bits((shifted.to_bits() << 23).wrapping_add(0x3f80_0000))
}

/// `sin(x)²`, as [`exp`] is made: for angles of a few thousand turns at most.
#[inline(always)]
pub(super) fn sine_squared(x: f32) -> f32 {
    const WHOLE: f32 = 12_582_912.0;
    // half turns off, which the square does not see
    let n = (x * std::f32::consts::FRAC_1_PI + WHOLE) - WHOLE;
    let r = x - n * 3.140_625 - n * 9.676_535_9e-4;
    let q = r * r;
    let p = -2.505_210_8e-8 * q + 2.755_731_9e-6;
    let p = p * q - 1.984_127e-4;
    let p = p * q + 8.333_333e-3;
    let p = p * q - 1.666_666_7e-1;
    let s = p * q * r + r;
    s * s
}

pub(super) fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

/// Scores to weights that add up to one.
pub(super) fn softmax(row: &mut [f32]) {
    let top = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    row.iter_mut().for_each(|v| *v = exp(*v - top));
    let share = 1.0 / row.iter().sum::<f32>();
    row.iter_mut().for_each(|v| *v *= share);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_quick_functions_are_the_slow_ones() {
        for i in -40_000..40_000 {
            let x = i as f32 * 2.1e-3;
            let (got, want) = (exp(x), (x as f64).exp());
            assert!((got as f64 - want).abs() <= 3e-7 * want, "e^{x}: {got} against {want}");
            let (got, want) = (sine_squared(x), (x as f64).sin().powi(2));
            assert!((got as f64 - want).abs() < 4e-6, "sin({x})²: {got} against {want}");
        }
    }

    /// Any stride, spread and padding against the sum as it is written down.
    #[test]
    fn a_convolution_is_its_sum() {
        let value = |i: usize| ((i * 7919 + 13) % 101) as f32 / 50.0 - 1.0;
        let (cout, cin, k, rows) = (6, 5, 3, 40);
        let conv = Conv { w: (0..cout * k * cin).map(value).collect(), b: (0..cout).map(value).collect(), cout, cin, k };
        let x: Vec<f32> = (0..rows * cin).map(|i| value(i * 3 + 1)).collect();
        for (stride, spread, left, right) in [(1, 1, 2, 0), (1, 3, 6, 0), (1, 5, 0, 0), (2, 1, 1, 0), (3, 1, 2, 4)] {
            let got = conv.run(&x, stride, spread, left, right);
            let out = conv.rows_out(rows, stride, spread, left, right);
            assert_eq!(got.len(), out * cout);
            for t in 0..out {
                for o in 0..cout {
                    let mut want = conv.b[o];
                    for tap in 0..k {
                        if let Some(row) = (t * stride + tap * spread).checked_sub(left).filter(|&r| r < rows) {
                            want += (0..cin).map(|c| conv.w[(o * k + tap) * cin + c] * x[row * cin + c]).sum::<f32>();
                        }
                    }
                    assert!((got[t * cout + o] - want).abs() < 1e-5, "stride {stride}, spread {spread}, row {t}, output {o}");
                }
            }
        }
        let file = conv.file_order();
        assert_eq!(file[k], conv.w[1], "the second channel's first tap");
    }
}
