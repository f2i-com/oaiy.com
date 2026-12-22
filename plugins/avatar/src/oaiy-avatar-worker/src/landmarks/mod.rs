//! CPU face mesh for the bake step. Only evaluate the presence and landmark
//! heads of MediaPipe's 256x256 Face Mesh v2. No detector or video tracking
//! state is needed here, the caller supplies a fixed crop for each pose.
//!
//! The embedded file is the unmodified face_landmarks_detector.tflite member
//! of face_landmarker.task (float16/1). Keep a single shared copy of the
//! decoded filters. The 34 residual blocks use NHWC throughout.

use half::f16;
use std::sync::OnceLock;

const MODEL: &[u8] = include_bytes!("face_landmarks_detector.tflite");

// Read only the FlatBuffer fields of the fixed, trusted compile-time model.
// No external file, avatar input or pack data is parsed here.
#[derive(Clone, Copy)]
struct Table(usize);

fn u32_at(i: usize) -> usize {
    u32::from_le_bytes(MODEL[i..i + 4].try_into().unwrap()) as usize
}

fn u16_at(i: usize) -> usize {
    u16::from_le_bytes(MODEL[i..i + 2].try_into().unwrap()) as usize
}

impl Table {
    fn field(self, n: usize) -> Option<usize> {
        let v = (self.0 as isize - u32_at(self.0) as i32 as isize) as usize;
        let offset = 4 + 2 * n;
        if offset >= u16_at(v) {
            return None;
        }
        let index = u16_at(v + offset);
        (index != 0).then_some(self.0 + index)
    }

    fn index(self, field: usize) -> usize {
        self.field(field).map_or(0, u32_at)
    }

    fn vector(self, field: usize) -> (usize, usize) {
        let pos = self.field(field).unwrap();
        let vec = pos + u32_at(pos);
        (vec + 4, u32_at(vec))
    }

    fn tables(self, field: usize) -> Vec<Table> {
        let (start, len) = self.vector(field);
        (0..len)
            .map(|i| {
                let pos = start + 4 * i;
                Table(pos + u32_at(pos))
            })
            .collect()
    }
}

#[derive(Default)]
struct Conv {
    kernel: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
    slope: Vec<f32>,
}

fn load() -> Vec<Conv> {
    let model = Table(u32_at(0));
    let codes = model.tables(1);
    let graph = model.tables(2)[0];
    let tensors = graph.tables(0);
    let buffers = model.tables(4);
    let mut filters = vec![0; tensors.len()];
    let mut layers: Vec<Conv> = Vec::new();
    for op in graph.tables(3) {
        let code = codes[op.index(0)];
        let kind = code.field(0).map_or(0, |pos| MODEL[pos]);
        let inputs = op.vector(1).0;
        let output = u32_at(op.vector(2).0);
        let param = |slot: usize| {
            let tensor = tensors[filters[u32_at(inputs + 4 * slot)]];
            let (start, size) = buffers[tensor.index(2)].vector(0);
            let floats: Vec<_> = MODEL[start..start + size]
                .chunks_exact(2)
                .map(|pair| f16::from_le_bytes([pair[0], pair[1]]).to_f32())
                .collect();
            (floats, tensor)
        };
        match kind {
            6 => filters[output] = u32_at(inputs), // DEQUANTIZE
            3 | 4 if output != 471 => {
                // Skip the unused tongue-out head.
                let (mut weights, filter) = param(1);
                let kernel = u32_at(filter.vector(0).0 + 4);
                let bias = param(2).0;
                if kind == 3 {
                    // OHWI -> HWIO once so the inner loop is contiguous across
                    // output channels. Depthwise filters already use 1HWC.
                    let cols = weights.len() / bias.len();
                    let mut transposed = vec![0.0; weights.len()];
                    for (j, filter) in weights.chunks_exact(cols).enumerate() {
                        for (i, &weight) in filter.iter().enumerate() {
                            transposed[i * bias.len() + j] = weight;
                        }
                    }
                    weights = transposed;
                }
                layers.push(Conv {
                    kernel,
                    weights,
                    bias,
                    slope: Vec::new(),
                });
            }
            54 => layers.last_mut().unwrap().slope = param(1).0, // PReLU follows conv or residual add
            _ => {} // Fixed skip paths and heads are handled in forward().
        }
    }
    assert_eq!(layers.len(), 1 + 34 * 3 + 2);
    layers
}

// Fixed lane counts let LLVM vectorize multiply-adds without unsafe code.
fn accumulate<const N: usize>(out: &mut [f32], x: &[f32], weights: &[f32]) {
    let out = &mut out[..N];
    for (&v, row) in x.iter().zip(weights.chunks_exact(N)) {
        for j in 0..N {
            out[j] += row[j] * v;
        }
    }
}

fn conv<const N: usize>(x: &[f32], side: usize, layer: &Conv, dst: &mut Vec<f32>) {
    let c = x.len() / (side * side);
    let k = layer.kernel;
    let size = if k == 1 { side } else { side / 2 };
    dst.resize(size * size * N, 0.0);
    for (i, y) in dst.chunks_exact_mut(N).enumerate() {
        y.copy_from_slice(&layer.bias);
        if k == 1 {
            accumulate::<N>(y, &x[i * c..(i + 1) * c], &layer.weights);
        } else {
            // 2x2 stride 2, or 3x3 stride 2 with a zero border on bottom/right.
            let (r, col) = (i / size * 2, i % size * 2);
            for j in 0..k.min(side - r) {
                let start = ((r + j) * side + col) * c;
                let count = k.min(side - col) * c;
                accumulate::<N>(y, &x[start..start + count], &layer.weights[j * k * c * N..]);
            }
        }
    }
}

fn depthwise<const N: usize>(x: &[f32], side: usize, layer: &Conv, dst: &mut Vec<f32>) {
    dst.resize(x.len(), 0.0);
    for (i, y) in dst.chunks_exact_mut(N).enumerate() {
        y.copy_from_slice(&layer.bias);
        let (r, col) = (i / side, i % side);
        for dr in 0..3 {
            let row = (r + dr).wrapping_sub(1);
            if row >= side {
                continue;
            }
            for dc in 0..3 {
                let p = (col + dc).wrapping_sub(1);
                if p >= side {
                    continue;
                }
                let start = (row * side + p) * N;
                let w = (dr * 3 + dc) * N;
                let values = &x[start..start + N];
                let weights = &layer.weights[w..w + N];
                for j in 0..N {
                    y[j] += values[j] * weights[j];
                }
            }
        }
    }
}

fn activate(x: &mut [f32], slope: &[f32]) {
    for pixel in x.chunks_exact_mut(slope.len()) {
        for (v, s) in pixel.iter_mut().zip(slope) {
            *v = v.max(0.0) + v.min(0.0) * s;
        }
    }
}

fn residual(x: &[f32], y: &mut [f32], side: usize, down: bool) {
    if !down {
        for (v, prev) in y.iter_mut().zip(x) {
            *v += prev;
        }
        return;
    }
    // Strided blocks use a 2x2 max-pool skip. New channels are zero-padded.
    let c = x.len() / (side * side);
    let out = y.len() / (side * side / 4);
    for (i, pixel) in y.chunks_exact_mut(out).enumerate() {
        let p = (2 * (i / (side / 2)) * side + 2 * (i % (side / 2))) * c;
        for (j, v) in pixel[..c].iter_mut().enumerate() {
            let a = p + j;
            let b = a + side * c;
            *v += x[a].max(x[a + c]).max(x[b]).max(x[b + c]);
        }
    }
}

fn bottleneck<const MID: usize, const OUT: usize>(
    block: &[Conv],
    x: &[f32],
    side: usize,
    a: &mut Vec<f32>,
    b: &mut Vec<f32>,
) {
    let next = side / block[0].kernel;
    conv::<MID>(x, side, &block[0], a);
    activate(a, &block[0].slope);
    depthwise::<MID>(a, next, &block[1], b);
    conv::<OUT>(b, next, &block[2], a);
}

fn forward(input: &[f32]) -> (f32, Vec<f32>) {
    static LAYERS: OnceLock<Vec<Conv>> = OnceLock::new();
    let layers = LAYERS.get_or_init(load);
    let (mut x, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
    conv::<16>(input, 256, &layers[0], &mut x);
    activate(&mut x, &layers[0].slope);
    let mut side = 128;
    for block in layers[1..layers.len() - 2].chunks_exact(3) {
        let down = block[0].kernel == 2;
        match block[0].bias.len() {
            8 => bottleneck::<8, 16>(block, &x, side, &mut a, &mut b),
            16 => bottleneck::<16, 32>(block, &x, side, &mut a, &mut b),
            32 => bottleneck::<32, 64>(block, &x, side, &mut a, &mut b),
            64 => bottleneck::<64, 128>(block, &x, side, &mut a, &mut b),
            _ => unreachable!(),
        }
        residual(&x, &mut a, side, down);
        activate(&mut a, &block[2].slope);
        std::mem::swap(&mut x, &mut a);
        side /= block[0].kernel;
    }
    // Both heads consume the final 2x2 feature map as one flat vector.
    let head = |layer: &Conv| {
        let mut out = layer.bias.clone();
        for (&v, row) in x.iter().zip(layer.weights.chunks_exact(out.len())) {
            for (o, w) in out.iter_mut().zip(row) {
                *o += v * w;
            }
        }
        out
    };
    (head(&layers[layers.len() - 2])[0], head(layers.last().unwrap()))
}

/// Input is NHWC RGB in [0, 1]. Points are returned in 256-pixel crop space.
pub(crate) fn predict(input: &[f32]) -> Option<Vec<[f32; 3]>> {
    if input.len() != 256 * 256 * 3 || !input.iter().all(|v| v.is_finite()) {
        return None;
    }
    let (presence, xyz) = forward(input);
    if !presence.is_finite() || presence < 1.0 || !xyz.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some(xyz.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_or_empty_crops_do_not_produce_faces() {
        assert!(predict(&[]).is_none());
        assert!(predict(&vec![f32::NAN; 256 * 256 * 3]).is_none());
        assert!(predict(&vec![0.0; 256 * 256 * 3]).is_none());
    }

    #[test]
    fn reference_logits_and_raw_lip_landmarks() {
        // A nonuniform input exercises the filter layout, channels, strides
        // and residuals. Reference values from a separate PyTorch evaluation
        // of the published TFLite graph, before its presence gate.
        let input: Vec<_> = (0..256 * 256 * 3).map(|i| (i % 251) as f32 / 250.0).collect();
        let (score, xyz) = forward(&input);
        assert_eq!(xyz.len(), 478 * 3);
        assert!((score + 27.4206).abs() < 0.01, "presence {score}");
        for (index, expected) in [
            (13, [101.8026, 188.2870, -8.3855]),
            (14, [101.4103, 189.7737, -8.8308]),
            (61, [87.2315, 191.8120, 18.1057]),
            (291, [133.9835, 184.6151, -5.8060]),
        ] {
            for axis in 0..3 {
                assert!(
                    (xyz[3 * index + axis] - expected[axis]).abs() < 0.02,
                    "point {index}, axis {axis}"
                );
            }
        }
    }
}
