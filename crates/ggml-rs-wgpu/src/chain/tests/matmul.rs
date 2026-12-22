//! The matmuls against the host's: f32 and f16 matrices, the tensor cores' kernels and their splits, W4A8, NVFP4, a LoRA's merge.
use super::*;

/// A prompt's f32 matmul (64x64 tiles, `k` split where the tiles are few) gives the CPU's sums: shapes off the tiles'
/// edges, a long `k` over few outputs (Qwen3.8-Flash-Next's hyper-connections' and router's), a short one over many;
/// twice, the second from the pool's scratch as the first left it.
#[test]
fn a_prompts_f32_matmul_tiles_and_splits_as_the_cpu() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let mut r = rng(91);
    for (n, k, rows) in [(5usize, 37usize, 3usize), (70, 100, 65), (324, 10240, 70), (513, 2560, 129), (1030, 324, 64), (96, 5120, 4), (96, 5120, 2), (10, 64, 8)] {
        let w: Vec<f32> = (0..n * k).map(|_| r()).collect();
        let x: Vec<f32> = (0..rows * k).map(|_| r()).collect();
        let want: Vec<f32> = (0..rows).flat_map(|i| (0..n).map(|o| (0..k).map(|j| w[o * k + j] as f64 * x[i * k + j] as f64).sum::<f64>() as f32).collect::<Vec<_>>()).collect();
        let (wd, xd, yd) = (b.vec(n * k), b.vec(rows * k), b.vec(rows * n));
        DeviceChain::upload(&b, &wd, &w);
        DeviceChain::upload(&b, &xd, &x);
        for _ in 0..2 {
            let mut rec = b.begin();
            rec.keep_groups(false);
            rec.matmul_f32_rows(&wd, n, k, &xd, &yd, rows);
            rec.read(&yd);
            let got = rec.finish().pop().unwrap();
            let scale = (k as f32).sqrt();
            for (i, (g, e)) in got.iter().zip(&want).enumerate() {
                assert!((g - e).abs() <= 1e-4 * scale, "[{n}, {k}] of {rows} rows [{i}]: {g} against {e}");
            }
        }
    }
}

/// ComfyUI's W4A8 decoded on the device as the host decodes it: codes of a random codebook, FP8 group scales (a
/// subnormal among them), rows' scales; not rotated, and rotated in groups of 16 and 256.
#[test]
fn w4a8s_decode_is_the_hosts() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let mut r = rng(113);
    let e4m3 = |v: u8| -> f32 {
        let (e, m) = (((v >> 3) & 15) as i32, (v & 7) as f32);
        let x = if e == 0 { m / 8.0 * 2f32.powi(-6) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
        if v & 128 != 0 { -x } else { x }
    };
    for (rows, cols, rotation) in [(5usize, 48usize, 0usize), (3, 64, 16), (70, 512, 256)] {
        let codes: Vec<u8> = (0..rows * cols / 2).map(|_| ((r() + 1.0) * 127.9) as u8).collect();
        // (scales up to e4m3's 2^3 or so, a subnormal at the first)
        let rel: Vec<u8> = (0..rows * cols / 16).map(|i| if i == 0 { 3 } else { 0x30 + ((r() + 1.0) * 15.9) as u8 }).collect();
        let channel: Vec<f32> = (0..rows).map(|_| r() * 0.01).collect();
        let book: Vec<f32> = (0..16).map(|i| (i as f32 - 8.0) * (1.0 + 0.1 * r())).collect();
        // the host's: the values, then each group rotated
        let mut want: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let (row, col) = (i / cols, i % cols);
                let byte = codes[row * cols / 2 + col / 2];
                let code = if col % 2 == 0 { byte & 15 } else { byte >> 4 };
                (book[code as usize] * e4m3(rel[row * cols / 16 + col / 16])).round_ties_even().clamp(-127.0, 127.0) * channel[row]
            })
            .collect();
        if rotation > 0 {
            const H: [[f32; 4]; 4] = [[1., 1., 1., -1.], [1., 1., -1., 1.], [1., -1., 1., 1.], [-1., 1., 1., 1.]];
            let entry = |mut a: usize, mut c: usize| {
                let mut v = 1.0 / (rotation as f32).sqrt();
                while a != 0 || c != 0 {
                    v *= H[a % 4][c % 4];
                    a /= 4;
                    c /= 4;
                }
                v
            };
            for group in want.chunks_mut(rotation) {
                let x = group.to_vec();
                for (c, y) in group.iter_mut().enumerate() {
                    *y = (0..rotation).map(|a| x[a] * entry(a, c)).sum();
                }
            }
        }
        let words = |bytes: &[u8]| -> Vec<f32> { bytes.chunks(4).map(|c| { let mut w = [0u8; 4]; w[..c.len()].copy_from_slice(c); f32::from_bits(u32::from_le_bytes(w)) }).collect() };
        let (cw, rw) = (words(&codes), words(&rel));
        let (cd, rd, chd, bd, out) = (b.vec(cw.len()), b.vec(rw.len()), b.vec(rows), b.vec(16), b.vec(rows * cols / 2));
        DeviceChain::upload(&b, &cd, &cw);
        DeviceChain::upload(&b, &rd, &rw);
        DeviceChain::upload(&b, &chd, &channel);
        DeviceChain::upload(&b, &bd, &book);
        let mut rec = b.begin();
        rec.w4a8_f16(&cd, &rd, &chd, &bd, rows, cols, rotation, &out);
        rec.read(&out);
        let got: Vec<f32> = rec.finish().pop().unwrap().iter().flat_map(|w| [half::f16::from_bits(w.to_bits() as u16).to_f32(), half::f16::from_bits((w.to_bits() >> 16) as u16).to_f32()]).collect();
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-3 * w.abs() + 1e-6, "{rows}x{cols} rotated {rotation}: [{i}] {g} against {w}");
        }
    }
}

/// An NVFP4 matmul on the tensor cores as the host computes it: E2M1 pairs high nibble first, an E4M3 scale a block
/// of 16 (every byte but the NaNs), the tensor's own scale and a bias after the sums; rows of a tile and not.
#[test]
fn an_nvfp4_matmul_is_the_hosts() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let e2m1 = [0f64, 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.];
    let e4m3 = |v: u8| -> f64 {
        let (s, e, m) = (if v & 0x80 != 0 { -1.0 } else { 1.0 }, ((v >> 3) & 15) as i32, (v & 7) as f64);
        s * if e == 0 { m / 8.0 * 2f64.powi(-6) } else { (1.0 + m / 8.0) * 2f64.powi(e - 7) }
    };
    let mut seed = 0x1234_5678u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for (n, k, rows, global) in [(160usize, 256usize, 130usize, 0.0123f32), (64, 2048, 9, 3.5), (300, 128, 128, 1.0)] {
        let packed: Vec<u8> = (0..n * k / 2).map(|_| next() as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|_| loop { let v = (next() % 0x78) as u8 | ((next() & 1) as u8) << 7; if v & 0x7f != 0x7f { break v; } }).collect();
        let x: Vec<f32> = (0..rows * k).map(|_| half::f16::from_f32((next() % 2001) as f32 / 1000.0 - 1.0).to_f32()).collect();
        let bias: Vec<f32> = (0..n).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let Some((wd, sd)) = b.nvfp4_weights(&packed, &scales, global, n, k) else { return };
        let (xd, yd, bd) = (b.vec(x.len()), b.vec(rows * n), b.vec(n));
        DeviceChain::upload(&b, &xd, &x);
        DeviceChain::upload(&b, &bd, &bias);
        let mut rec = b.begin();
        rec.matmul_nvfp4_rows(&wd, &sd, &bd, n, k, &xd, &yd, rows);
        rec.read(&yd);
        let got = rec.finish().pop().unwrap();
        let weight = |o: usize, j: usize| -> f64 {
            let byte = packed[o * k / 2 + j / 2];
            let code = if j % 2 == 0 { byte >> 4 } else { byte & 15 };
            e2m1[code as usize] * e4m3(scales[o * k / 16 + j / 16]) * global as f64
        };
        for r in 0..rows {
            for o in 0..n {
                let want = bias[o] as f64 + (0..k).map(|j| weight(o, j) * x[r * k + j] as f64).sum::<f64>();
                let mag: f64 = (0..k).map(|j| (weight(o, j) * x[r * k + j] as f64).abs()).sum();
                let g = got[r * n + o] as f64;
                assert!((g - want).abs() <= 1e-5 * mag + 1e-5, "[{n}, {k}] of {rows} rows, row {r} output {o}: {g} against {want}");
            }
        }
    }
}

/// A LoRA's merge on the device: `B A` by the f16 matmul (`A` transposed its weight, `B`'s rows its tokens) added
/// into an f16 matrix, each sum rounded to f16, as the host's merge rounds it.
#[test]
fn a_lora_merges_into_an_f16_matrix_as_the_hosts() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let mut r = rng(71);
    let (n, k, rank) = (40usize, 96usize, 32usize);
    let w: Vec<f32> = (0..n * k).map(|_| half::f16::from_f32(r() * 0.1).to_f32()).collect();
    let a: Vec<f32> = (0..rank * k).map(|_| half::f16::from_f32(r() * 0.05).to_f32()).collect();
    let bm: Vec<f32> = (0..n * rank).map(|_| half::f16::from_f32(r() * 0.05).to_f32()).collect();
    let at: Vec<f32> = (0..k * rank).map(|i| a[(i % rank) * k + i / rank]).collect();
    let (Some(wd), Some(ad)) = (b.vec_f16(&w), b.vec_f16(&at)) else { return };
    let (bd, dd) = (b.vec(bm.len()), b.vec(n * k));
    DeviceChain::upload(&b, &bd, &bm);
    let mut rec = b.begin();
    rec.matmul_f16_rows(&ad, k, rank, &bd, &dd, n);
    rec.add_f16(&wd, &dd, n * k);
    rec.read(&wd);
    let words = rec.finish().pop().unwrap();
    for i in 0..n {
        for j in 0..k {
            let delta: f64 = (0..rank).map(|q| bm[i * rank + q] as f64 * a[q * k + j] as f64).sum();
            let want = half::f16::from_f64(w[i * k + j] as f64 + delta).to_f64();
            let word = words[(i * k + j) / 2].to_bits();
            let got = half::f16::from_bits(if (i * k + j) % 2 == 0 { word as u16 } else { (word >> 16) as u16 }).to_f64();
            assert!((got - want).abs() <= 2e-3 * want.abs() + 1e-4, "({i}, {j}): {got} against {want}");
        }
    }
}

/// A matrix of f16 values held as f16 (two to a word) multiplies as it does held as f32: a step's row and a prompt's
/// within rounding (the f16 kernel sums an output's products by its lanes; a prompt's on the tensor cores within
/// f16's: its tokens f16, its sums f16 a window); a check's few rows are each a step's bit for bit (summed the same
/// way whatever the rows); a matrix not all f16 values is not made.
#[test]
fn an_f16_matrix_multiplies_as_its_f32_one() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let mut r = rng(57);
    assert!(b.vec_f16(&[0.1, 0.5]).is_none(), "0.1 is no f16");
    for (n, k, rows) in [(324usize, 10240usize, 1usize), (513, 2560, 1), (1030, 324, 1), (70, 100, 1), (324, 10240, 70), (1030, 324, 65), (513, 2560, 300), (96, 2560, 512), (10240, 324, 130)] {
        let w: Vec<f32> = (0..n * k).map(|_| half::f16::from_f32(r()).to_f32()).collect();
        let x: Vec<f32> = (0..rows * k).map(|_| r()).collect();
        let (w32, xd, y32, y16) = (b.vec(n * k), b.vec(rows * k), b.vec(rows * n), b.vec(rows * n));
        DeviceChain::upload(&b, &w32, &w);
        DeviceChain::upload(&b, &xd, &x);
        let w16 = b.vec_f16(&w).expect("f16 values");
        let mut rec = b.begin();
        rec.matmul_f32_rows(&w32, n, k, &xd, &y32, rows);
        rec.matmul_f16_rows(&w16, n, k, &xd, &y16, rows);
        rec.read(&y32);
        rec.read(&y16);
        let mut got = rec.finish();
        let (h, f) = (got.pop().unwrap(), got.pop().unwrap());
        if rows == 1 {
            // a check of three rows, the step's row its last: that row's sums the step's own
            let x3: Vec<f32> = (0..2 * k).map(|_| r()).chain(x.iter().copied()).collect();
            let (x3d, y3) = (b.vec(3 * k), b.vec(3 * n));
            DeviceChain::upload(&b, &x3d, &x3);
            let mut rec = b.begin();
            rec.matmul_f16_rows(&w16, n, k, &x3d, &y3, 3);
            rec.read(&y3);
            let three = rec.finish().pop().unwrap();
            assert_eq!(three[2 * n..].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "[{n}, {k}]: a check's row is a step's");
        }
        if rows > 8 && b.gpu.coop16() {
            // on the tensor cores: the tokens rounded to f16, the sums f16 a window
            let rms = (f.iter().map(|e| (*e as f64).powi(2)).sum::<f64>() / f.len() as f64).sqrt();
            let err = (h.iter().zip(&f).map(|(a, e)| ((*a - *e) as f64).powi(2)).sum::<f64>() / f.len() as f64).sqrt();
            let worst = h.iter().zip(&f).map(|(a, e)| ((*a - *e) as f64).abs()).fold(0.0, f64::max);
            assert!(err < 2e-3 * rms && worst < 1.5e-2 * rms, "[{n}, {k}] of {rows} rows: RMS error {err:.3e}, the worst {worst:.3e}, of an RMS {rms:.3}");
        } else {
            let scale = (k as f32).sqrt();
            for (i, (a, e)) in h.iter().zip(&f).enumerate() {
                assert!((a - e).abs() <= 1e-4 * scale, "[{n}, {k}] of {rows} rows [{i}]: {a} against {e}");
            }
        }
    }
}

/// The tensor cores through WGSL's cooperative matrices (where the adapter has them): one subgroup's 16x16x16 f16
/// multiply into an f32 accumulator, the host's sums; the configurations the adapter reports, printed.
#[test]
fn a_cooperative_matrix_multiplies_as_the_host() {
    use ggml_rs::ChainRecorder;
    let b = match WgpuBackend::new(Some(1 << 30)) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("no adapter: {e}");
            return;
        }
    };
    eprintln!("cooperative matrices of {}, f16 {}", b.gpu.coop_tile(), b.gpu.device.features().contains(wgpu::Features::SHADER_F16));
    // (its probe is a 16 x 16 fragment's)
    if !b.gpu.coop16() {
        return;
    }
    const PROBE: &str = r#"
enable f16;
enable wgpu_cooperative_matrix;
@group(0) @binding(0) var<storage, read> a: array<f16>;
@group(0) @binding(1) var<storage, read> bm: array<f16>;
@group(0) @binding(6) var<storage, read_write> c: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(32)
fn main() {
    let ma = coopLoadT<coop_mat16x16<f16, A>>(&a[0], 16u);
    let mb = coopLoadT<coop_mat16x16<f16, B>>(&bm[0], 16u);
    var mc = coop_mat16x16<f32, C>();
    mc = coopMultiplyAdd(ma, mb, mc);
    coopStoreT(mc, &c[0], 16u);
}
"#;
    let a: Vec<f32> = (0..256).map(|i| ((i * 7 % 23) as f32 - 11.0) / 8.0).collect();
    let bv: Vec<f32> = (0..256).map(|i| ((i * 5 % 19) as f32 - 9.0) / 4.0).collect();
    let pack = |v: &[f32]| -> Vec<f32> { v.chunks_exact(2).map(|p| f32::from_bits(half::f16::from_f32(p[0]).to_bits() as u32 | (half::f16::from_f32(p[1]).to_bits() as u32) << 16)).collect() };
    let up = |v: &[f32]| {
        let x = b.vec(v.len());
        DeviceChain::upload(&b, &x, v);
        x
    };
    let (ad, bd, cd) = (up(&pack(&a)), up(&pack(&bv)), b.vec(256));
    let mut rec = Recorder::new(&b);
    let d = rec.gpu().dummy().clone();
    let drw = rec.gpu().dummy_rw().clone();
    rec.dispatch_wide("test-coop", PROBE, [buffer(&ad), buffer(&bd), &d, &d, &d, &d, buffer(&cd), &drw], &[0], (1, 1, 1));
    rec.read(&cd);
    let got = Box::new(rec).finish().pop().unwrap();
    for i in 0..16 {
        for j in 0..16 {
            let want: f32 = (0..16).map(|k| a[i * 16 + k] * bv[k * 16 + j]).sum();
            assert!((got[i * 16 + j] - want).abs() < 1e-3, "c[{i}, {j}]: {} against {want}", got[i * 16 + j]);
        }
    }
}

/// IQ4_XS's kernel for a step's row and a check's few gives the generic f32 kernel's sums (the same weights and the
/// same f32 products, added in another order): every count of rows it takes, weight rows off a workgroup's eight, a
/// width of one lane's turn and of three, every six-bit scale and every nibble among the blocks.
#[test]
fn iq4_xs_against_a_few_rows_is_the_generic_kernels() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    for (n, k) in [(37usize, 512usize), (64, 2560)] {
        let mut next = rng(n as u32 + k as u32);
        let mut raw = vec![0u8; n * (k / 256) * 136];
        for v in raw.iter_mut() {
            *v = ((next() + 1.0) * 127.9) as u8;
        }
        for blk in raw.chunks_exact_mut(136) {
            let d = half::f16::from_f32(0.001 + (blk[9] as f32) * 1e-5).to_bits().to_le_bytes();
            (blk[0], blk[1]) = (d[0], d[1]);
        }
        let w = ggml_rs::Backend::to_device_quant(&b, ggml_rs::QuantizedTensor::from_bytes_cpu(raw, vec![n, k], GgmlType::IQ4_XS));
        for m in 1..=crate::quant::shaders::IQ4_FEW_MAX {
            let (x, y, yf) = (b.vec(m * k), b.vec(m * n), b.vec(m * n));
            DeviceChain::upload(&b, &x, &(0..m * k).map(|_| next()).collect::<Vec<_>>());
            let mut rec = Recorder::new(&b);
            rec.matmul_rows_f32(&w, &x, &y, m);
            rec.read(&y);
            let want = Box::new(rec).finish().pop().unwrap();
            let mut rec = Recorder::new(&b);
            assert!(rec.matmul_rows_iq4_xs(&w, &x, &yf, m), "IQ4_XS [{n}, {k}] of {m} rows");
            rec.read(&yf);
            let got = Box::new(rec).finish().pop().unwrap();
            let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let worst = got.iter().zip(&want).map(|(a, e)| (a - e).abs()).fold(0.0f32, f32::max);
            assert!(scale > 0.0 && worst <= scale * 2e-5, "IQ4_XS [{n}, {k}] of {m} rows: {worst} off of a largest {scale}");
        }
    }
}

/// IQ4_XS's kernel from int8 activations (a check of drafts' rows) gives the f32 one's sums within the rounding of a
/// row's values to int8 (each 32 by its own scale): every count of rows, weight rows off a workgroup's eight, a width
/// of one lane's turn and of three; and exactly what the weights give against rows that are int8 already (every value
/// a whole number up to 127: the int8 kernel's sums are then the f32 kernel's but for the order they are added in).
#[test]
fn iq4_xs_from_int8_rows_is_the_f32_kernels() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    for (n, k) in [(37usize, 512usize), (64, 2560)] {
        let mut next = rng(n as u32 + 3 * k as u32);
        let mut raw = vec![0u8; n * (k / 256) * 136];
        for v in raw.iter_mut() {
            *v = ((next() + 1.0) * 127.9) as u8;
        }
        for blk in raw.chunks_exact_mut(136) {
            let d = half::f16::from_f32(0.001 + (blk[9] as f32) * 1e-5).to_bits().to_le_bytes();
            (blk[0], blk[1]) = (d[0], d[1]);
        }
        let w = ggml_rs::Backend::to_device_quant(&b, ggml_rs::QuantizedTensor::from_bytes_cpu(raw, vec![n, k], GgmlType::IQ4_XS));
        for m in 1..=crate::quant::shaders::IQ4_FEW_MAX {
            for whole in [false, true] {
                let (x, y, yq) = (b.vec(m * k), b.vec(m * n), b.vec(m * n));
                // (whole: each 32 has a 127 or a -127, so its scale is one and its values are their own int8)
                let xs: Vec<f32> = (0..m * k).map(|i| if !whole { next() } else if i % 32 == 5 { if next() > 0.0 { 127.0 } else { -127.0 } } else { (next() * 127.0).round() }).collect();
                DeviceChain::upload(&b, &x, &xs);
                let mut rec = Recorder::new(&b);
                assert!(rec.matmul_rows_iq4_xs(&w, &x, &y, m));
                rec.read(&y);
                let want = Box::new(rec).finish().pop().unwrap();
                let mut rec = Recorder::new(&b);
                assert!(rec.matmul_rows_iq4_xs_q8(&w, &x, &yq, m), "IQ4_XS [{n}, {k}] of {m} rows from int8");
                rec.read(&yq);
                let got = Box::new(rec).finish().pop().unwrap();
                let dot: f64 = got.iter().zip(&want).map(|(a, e)| *a as f64 * *e as f64).sum();
                let norm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
                let cos = dot / (norm(&got) * norm(&want));
                let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                let worst = got.iter().zip(&want).map(|(a, e)| (a - e).abs()).fold(0.0f32, f32::max);
                if whole {
                    assert!(scale > 0.0 && worst <= scale * 2e-5, "IQ4_XS [{n}, {k}] of {m} whole rows: {worst} off of a largest {scale}");
                } else {
                    assert!(cos > 0.9999, "IQ4_XS [{n}, {k}] of {m} rows from int8: cosine {cos}");
                }
            }
        }
    }
}

/// The K-quants' and Q4_0's int8 kernels for a step's row (along k by a whole workgroup) and a few rows (a check of
/// drafts) give the f32 kernel's sums within the rounding of the rows to int8, 1 to 8 rows, over rows off a
/// workgroup's 4 and Qwen3.5 9B's widths (a row's tasks for a workgroup's 2 to 8 subgroups, and past its 256 lanes);
/// and Q6_K's of 5 to 8 rows, 8 a workgroup, each row's the 4 rows' kernel's to the bit (a row's sums made alike in
/// both).
#[test]
fn a_few_rows_from_int8_are_the_f32_kernels() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    if !b.gpu.int8_rows() {
        return;
    }
    for (dtype, bytes, scales, block) in [(GgmlType::Q3_K, 110usize, &[108usize][..], 256usize), (GgmlType::Q4_K, 144, &[0, 2][..], 256), (GgmlType::Q5_K, 176, &[0, 2][..], 256), (GgmlType::Q6_K, 210, &[208][..], 256), (GgmlType::Q4_0, 18, &[0][..], 32)] {
        for (n, k) in [(301usize, 2048usize), (4096, 4096), (1024, 4096), (4096, 12288), (24576, 4096)] {
            let mut next = rng(n as u32 + bytes as u32);
            let mut raw = vec![0u8; n * (k / block) * bytes];
            for v in raw.iter_mut() {
                *v = ((next() + 1.0) * 100.0) as u8;
            }
            for blk in raw.chunks_exact_mut(bytes) {
                for &at in scales {
                    let d = half::f16::from_f32(0.01 + (blk[(at + 4) % bytes] as f32) * 1e-4).to_bits().to_le_bytes();
                    blk[at] = d[0];
                    blk[at + 1] = d[1];
                }
            }
            let w = ggml_rs::Backend::to_device_quant(&b, ggml_rs::QuantizedTensor::from_bytes_cpu(raw, vec![n, k], dtype));
            let xs: Vec<f32> = (0..8 * k).map(|_| next()).collect();
            let x = b.vec(8 * k);
            DeviceChain::upload(&b, &x, &xs);
            let mut four = Vec::new();
            for m in [1usize, 2, 4, 5, 8] {
                let (y, yq) = (b.vec(m * n), b.vec(m * n));
                let mut rec = Recorder::new(&b);
                rec.matmul_rows_f32(&w, &x, &y, m);
                rec.read(&y);
                let want = Box::new(rec).finish().pop().unwrap();
                let mut rec = Recorder::new(&b);
                assert!(rec.matmul_rows_q8(&w, &x, &yq, m), "{dtype:?} of {m} rows from int8");
                rec.read(&yq);
                let got = Box::new(rec).finish().pop().unwrap();
                for r in 0..m {
                    let (g, e) = (&got[r * n..(r + 1) * n], &want[r * n..(r + 1) * n]);
                    let dot: f64 = g.iter().zip(e).map(|(a, e)| *a as f64 * *e as f64).sum();
                    let norm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
                    let cos = dot / (norm(g) * norm(e));
                    assert!(cos > 0.9999, "{dtype:?} [{n}, {k}] row {r} of {m} from int8: cosine {cos}");
                }
                if m == 4 {
                    four = got;
                } else if m == 8 {
                    assert!(four.iter().zip(&got[..4 * n]).all(|(a, b)| a.to_bits() == b.to_bits()), "{dtype:?}: 8 rows' first 4 the 4 rows'");
                }
            }
        }
    }
}

/// A step's row and a few rows from int8 activations are the product of the rows as the device rounded them, within
/// f32's rounding (the CPU's product of the device's int8 values times their scales): the K-quants', Q4_0's and Q8_0's
/// kernels (a step's row along k by a workgroup), over Qwen3.5 9B's widths, the rows with a model's outliers (one value
/// in 997 30 to 60 times the rest) as well as without. And the device rounds them as llama.cpp's q8_1 does: each 32 by
/// its largest over 127, to the nearest, its scale within a few ulps of the host's (the device's division is not
/// rounded exactly), so a value a step from the host's only within 1e-4 of halfway. (Against the host's own rounding
/// a few rows' products were 1e-4 of the largest off: a value or two a step apart.)
#[test]
fn int8_rows_are_the_product_of_the_rows_as_the_device_rounds_them() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    if !b.gpu.int8_rows() {
        return;
    }
    let cpu = ggml_rs::CpuBackend::new();
    for (dtype, bytes, scales, block) in [(GgmlType::Q3_K, 110usize, &[108usize][..], 256usize), (GgmlType::Q4_K, 144, &[0, 2][..], 256), (GgmlType::Q5_K, 176, &[0, 2][..], 256), (GgmlType::Q6_K, 210, &[208][..], 256), (GgmlType::Q4_0, 18, &[0][..], 32), (GgmlType::Q8_0, 34, &[0][..], 32)] {
        b.gpu.decode_int8.lock().unwrap().insert(dtype, true);
        for (n, k) in [(301usize, 2048usize), (4096, 4096), (32, 4096), (4096, 12288)] {
            let mut next = rng(n as u32 + bytes as u32 + 7);
            let mut raw = vec![0u8; n * (k / block) * bytes];
            for v in raw.iter_mut() {
                *v = ((next() + 1.0) * 100.0) as u8;
            }
            for blk in raw.chunks_exact_mut(bytes) {
                for &at in scales {
                    let d = half::f16::from_f32(0.01 + (blk[(at + 4) % bytes] as f32) * 1e-4).to_bits().to_le_bytes();
                    blk[at] = d[0];
                    blk[at + 1] = d[1];
                }
            }
            let host = ggml_rs::QuantizedTensor::from_bytes_cpu(raw.clone(), vec![n, k], dtype);
            let w = ggml_rs::Backend::to_device_quant(&b, ggml_rs::QuantizedTensor::from_bytes_cpu(raw, vec![n, k], dtype));
            for outliers in [false, true] {
                let mut xs: Vec<f32> = (0..4 * k).map(|_| next()).collect();
                if outliers {
                    for i in (0..xs.len()).step_by(997) {
                        xs[i] *= 30.0 + 30.0 * next().abs();
                    }
                }
                let x = b.vec(4 * k);
                DeviceChain::upload(&b, &x, &xs);
                let what = |m: usize| format!("{dtype:?} [{n}, {k}] of {m} rows{}", if outliers { " with outliers" } else { "" });
                // (Q8_0's a step's row alone: a few rows' by f32)
                for &m in if dtype == GgmlType::Q8_0 { &[1usize][..] } else { &[1, 4][..] } {
                    let yq = b.vec(m * n);
                    let mut rec = Recorder::new(&b);
                    assert!(rec.matmul_rows_q8(&w, &x, &yq, m), "{} from int8", what(m));
                    rec.read(&yq);
                    let xq = rec.q8.iter().find(|(xb, ..)| xb == buffer(&x)).expect("the rows' int8").3.clone();
                    rec.read(&xq);
                    let mut r = Box::new(rec).finish();
                    let (words, got) = (r.pop().unwrap(), r.pop().unwrap());
                    // the rows as the device rounded them (a value's byte, its 32's scale), against the host's rounding
                    let (_, xs_at) = crate::quant::shaders::q8_len(m, k);
                    let code = |i: usize| (words[i / 4].to_bits() >> (8 * (i % 4))) as u8 as i8;
                    let scale = |i: usize| words[(xs_at + i / 32) * 4];
                    for i in 0..m * k {
                        let d = xs[i / 32 * 32..i / 32 * 32 + 32].iter().fold(0f32, |a, v| a.max(v.abs())) / 127.0;
                        assert!((scale(i) - d).abs() <= d * 1e-6, "{}: [{i}]'s scale {} where {d}", what(m), scale(i));
                        let t = xs[i] / d;
                        let want = t.round_ties_even().clamp(-127.0, 127.0) as i8;
                        let halfway = ((t.abs().fract() - 0.5).abs()) < 1e-4;
                        assert!(code(i) == want || (halfway && (code(i) as i32 - want as i32).abs() == 1), "{}: [{i}] {} rounded to {} where {want}", what(m), xs[i], code(i));
                    }
                    let device: Vec<f32> = (0..m * k).map(|i| code(i) as f32 * scale(i)).collect();
                    let want = ggml_rs::Backend::linear_q(&cpu, &ggml_rs::Tensor::from_vec(device, vec![m, k]), &host).data().to_vec();
                    let top = want.iter().fold(0f32, |a, v| a.max(v.abs()));
                    let worst = got.iter().zip(&want).map(|(a, e)| (a - e).abs()).fold(0f32, f32::max);
                    assert!(worst <= top * 2e-5, "{} from int8: {worst} off of a largest {top}", what(m));
                }
            }
        }
        b.gpu.decode_int8.lock().unwrap().remove(&dtype);
    }
}

/// A step's norm with its int8 rows made in the same pass ([`ChainRecorder::rmsnorm`] where the device takes int8
/// rows) is the CPU's norm, and an int8 matmul from those rows is the one from the norm's output quantized on its own
/// ([`crate::quant::shaders::QUANT_Q8_LANES`]), to the bit: rows 7,168, 2,048 and 4,128 long (off a workgroup's 32
/// blocks).
#[test]
fn a_steps_norm_with_its_int8_rows_is_the_norm_then_their_own_pass() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    if !b.gpu.int8_rows() || !b.gpu.subgroups32() {
        return;
    }
    let cpu = ggml_rs::CpuBackend::new();
    for k in [7168usize, 2048, 4128] {
        let n = 96usize;
        let mut next = rng(k as u32 + 3);
        let mut raw = vec![0u8; n * (k / 32) * 34];
        for v in raw.iter_mut() {
            *v = ((next() + 1.0) * 127.9) as u8;
        }
        for blk in raw.chunks_exact_mut(34) {
            let d = half::f16::from_f32(0.001 + (blk[9] as f32) * 1e-5).to_bits().to_le_bytes();
            (blk[0], blk[1]) = (d[0], d[1]);
        }
        let w8 = ggml_rs::Backend::to_device_quant(&b, ggml_rs::QuantizedTensor::from_bytes_cpu(raw, vec![n, k], GgmlType::Q8_0));
        let xv: Vec<f32> = (0..k).map(|_| next() * 2.0).collect();
        let nw: Vec<f32> = (0..k).map(|_| next() * 0.5 + 1.0).collect();
        let want = ggml_rs::Backend::rmsnorm(&cpu, &ggml_rs::Tensor::from_vec(xv.clone(), vec![1, k]), &ggml_rs::Tensor::from_vec(nw.clone(), vec![k]), 1e-5);
        let (x, nwd, out, y, y2) = (b.vec(k), b.vec(k), b.vec(k), b.vec(n), b.vec(n));
        DeviceChain::upload(&b, &x, &xv);
        DeviceChain::upload(&b, &nwd, &nw);
        let mut rec = Recorder::new(&b);
        rec.rmsnorm(&x, &nwd, &out, 1e-5);
        assert!(rec.q8.iter().any(|(xb, m, kk, _, _)| xb == buffer(&out) && *m == 1 && *kk == k), "{k}: the norm's int8 rows kept for its matmuls");
        assert!(rec.matmul_rows_q8(&w8, &out, &y, 1));
        // (the same rows quantized again from the norm's output by their own pass)
        rec.q8.clear();
        assert!(rec.matmul_rows_q8(&w8, &out, &y2, 1));
        rec.read(&out);
        rec.read(&y);
        rec.read(&y2);
        let r = Box::new(rec).finish();
        let top = want.data().iter().fold(0f32, |m, v| m.max(v.abs()));
        let worst = r[0].iter().zip(want.data()).fold(0f32, |m, (a, e)| m.max((a - e).abs()));
        assert!(worst <= 1e-5 * top, "{k}: the norm {worst} off of {top}");
        assert!(r[1].iter().zip(&r[2]).all(|(p, q)| p.to_bits() == q.to_bits()), "{k}: the matmul from the norm's int8 rows, the one from their own pass's");
    }
}

/// A step's projection added into a residual stream by the matmul's own store ([`ChainRecorder::matmul_add`], the
/// k-split int8 kernel's) is the matmul's then the add's, to the bit: Q4_K and Q6_K, their step's rows taken from
/// int8 as decided.
#[test]
fn a_matmul_added_where_it_is_stored_is_the_matmul_then_the_add() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    if !b.gpu.int8_rows() || !b.gpu.subgroups32() {
        return;
    }
    for (dtype, bytes, scales) in [(GgmlType::Q4_K, 144usize, &[0usize, 2][..]), (GgmlType::Q6_K, 210, &[208][..])] {
        b.gpu.decode_int8.lock().unwrap().insert(dtype, true);
        let (n, k) = (301usize, 2048usize);
        let mut next = rng(n as u32 + bytes as u32 + 1);
        let mut raw = vec![0u8; n * (k / 256) * bytes];
        for v in raw.iter_mut() {
            *v = ((next() + 1.0) * 100.0) as u8;
        }
        for blk in raw.chunks_exact_mut(bytes) {
            for &at in scales {
                let d = half::f16::from_f32(0.01 + (blk[(at + 4) % bytes] as f32) * 1e-4).to_bits().to_le_bytes();
                blk[at] = d[0];
                blk[at + 1] = d[1];
            }
        }
        let w = ggml_rs::Backend::to_device_quant(&b, ggml_rs::QuantizedTensor::from_bytes_cpu(raw, vec![n, k], dtype));
        let (x, a, c, t, u) = (b.vec(k), b.vec(n), b.vec(n), b.vec(n), b.vec(n));
        let acc: Vec<f32> = (0..n).map(|_| next() * 3.0).collect();
        DeviceChain::upload(&b, &x, &(0..k).map(|_| next()).collect::<Vec<_>>());
        DeviceChain::upload(&b, &a, &acc);
        DeviceChain::upload(&b, &c, &acc);
        let mut rec = Recorder::new(&b);
        rec.matmul_add(&w, &x, &a, &t);
        rec.matmul(&w, &x, &u);
        rec.add(&c, &u);
        rec.read(&a);
        rec.read(&c);
        let r = Box::new(rec).finish();
        assert!(r[0] != acc, "{dtype:?}: something added");
        assert!(r[0].iter().zip(&r[1]).all(|(p, q)| p.to_bits() == q.to_bits()), "{dtype:?}: added where stored, the matmul's then the add's");
    }
}

/// The tensor-core matmuls (where the device has them) give their f32 tiled kernels' sums within f16's rounding:
/// Q3_K, Q4_K, Q5_K, Q6_K and Q8_0, a tile's worth of tokens and a tile and a bit (the edge), rows off the tile.
#[test]
fn the_tensor_core_matmuls_are_the_f32_ones() {
    let Ok(b) = WgpuBackend::new(Some(2 << 30)) else { return };
    // (Metal's 8 x 8 kernels as well as the 16 x 16 ones)
    if b.gpu.coop_tile() == 0 {
        return;
    }
    // the f16 scales' places in each type's block (d, and dmin where it has one)
    for (dtype, bytes, scales) in [(GgmlType::Q3_K, 110usize, &[108usize][..]), (GgmlType::Q4_K, 144, &[0, 2][..]), (GgmlType::Q5_K, 176, &[0, 2][..]), (GgmlType::Q6_K, 210, &[208][..]), (GgmlType::Q8_0, 34, &[0][..])] {
        for k in [512usize, 2048] {
        let n = 200usize;
        let mut next = rng(n as u32 + bytes as u32 + k as u32);
        let mut raw = vec![0u8; n * (k / if dtype == GgmlType::Q8_0 { 32 } else { 256 }) * bytes];
        for v in raw.iter_mut() {
            *v = ((next() + 1.0) * 100.0) as u8;
        }
        for blk in raw.chunks_exact_mut(bytes) {
            for &at in scales {
                let d = half::f16::from_f32(0.01 + (blk[(at + 4) % bytes] as f32) * 1e-4).to_bits().to_le_bytes();
                blk[at] = d[0];
                blk[at + 1] = d[1];
            }
        }
        let w = ggml_rs::Backend::to_device_quant(&b, ggml_rs::QuantizedTensor::from_bytes_cpu(raw, vec![n, k], dtype));
        for m in [128usize, 150] {
            let (x, y, yc) = (b.vec(m * k), b.vec(m * n), b.vec(m * n));
            DeviceChain::upload(&b, &x, &(0..m * k).map(|_| next()).collect::<Vec<_>>());
            // the f32 tiled kernel's sums (the int8 and tensor-core paths bypassed)
            let mut rec = Recorder::new(&b);
            rec.matmul_rows_f32(&w, &x, &y, m);
            rec.read(&y);
            let want = Box::new(rec).finish().pop().unwrap();
            let mut rec = Recorder::new(&b);
            assert!(rec.matmul_rows_coop(&w, &x, &yc, m), "{dtype:?} on the tensor cores");
            rec.read(&yc);
            let got = Box::new(rec).finish().pop().unwrap();
            let dot: f64 = got.iter().zip(&want).map(|(a, e)| *a as f64 * *e as f64).sum();
            let norm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (norm(&got) * norm(&want));
            assert!(cos > 0.99999, "{dtype:?} [{n}, {k}] of {m}: cosine {cos}");
        }
        }
    }
}

/// The GPU's count of its units (SMs) is some (`--nocapture` shows it), and a matmul's split along k is the one its
/// waves of a workgroup a unit are fullest at for what the splits' sums cost: Qwen3.8 27B's matmuls of 512 tokens
/// on an RTX 5090's 170 SMs (as [`measure_coop_splits`] finds them), and none empty.
#[test]
fn a_tensor_core_matmul_is_split_to_fill_the_gpu() {
    use crate::quant::shaders::coop_splits;
    // its FFN's gate and up (1088 tiles, k 5120 in 160 steps), down (160 tiles, k 17408), a delta net's gate (192),
    // attention's q (384), k and v (32 each), output (160, k 6144)
    assert_eq!(coop_splits(1088, 170, 160), 1);
    assert_eq!(coop_splits(160, 170, 544), 1);
    assert_eq!(coop_splits(192, 170, 160), 3);
    assert_eq!(coop_splits(384, 170, 160), 2);
    assert_eq!(coop_splits(32, 170, 160), 5);
    assert_eq!(coop_splits(160, 170, 192), 1);
    // splits of 8 steps or more
    assert_eq!(coop_splits(1, 170, 32), 4);
    assert_eq!(coop_splits(1, 170, 18), 2);
    assert_eq!(coop_splits(1, 170, 15), 1);
    assert_eq!(coop_splits(1, 1, 160), 1);
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    if b.gpu.coop_tile() != 0 {
        let units = b.gpu.coop_units();
        eprintln!("{units} units (SMs)");
        assert!(units >= 1);
    }
}

/// A few rows of an f16 matrix (a check of drafts) give each row's one-row sums bit for bit: long rows (the
/// hyper-connections' down matrices, the router) and short ones (their up matrices), 2 to 8 rows.
#[test]
fn a_few_rows_of_an_f16_matrix_are_each_row_alone() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let mut r = rng(61);
    for (n, k) in [(324usize, 10240usize), (513, 2560), (10240, 324), (70, 100)] {
        let w: Vec<f32> = (0..n * k).map(|_| half::f16::from_f32(r()).to_f32()).collect();
        let w16 = b.vec_f16(&w).expect("f16 values");
        for rows in 2..=8usize {
            let x: Vec<f32> = (0..rows * k).map(|_| r()).collect();
            let (xd, yd) = (b.vec(rows * k), b.vec(rows * n));
            DeviceChain::upload(&b, &xd, &x);
            let mut rec = b.begin();
            rec.matmul_f16_rows(&w16, n, k, &xd, &yd, rows);
            rec.read(&yd);
            let got = rec.finish().pop().unwrap();
            let mut want = Vec::new();
            for row in x.chunks_exact(k) {
                let (x1, y1) = (b.vec(k), b.vec(n));
                DeviceChain::upload(&b, &x1, row);
                let mut rec = b.begin();
                rec.matmul_f16_rows(&w16, n, k, &x1, &y1, 1);
                rec.read(&y1);
                want.extend(rec.finish().pop().unwrap());
            }
            assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "[{n}, {k}] of {rows} rows");
        }
    }
}

/// A BF16 matrix from its bytes gives what the same values as f16 give, bit for bit (the same kernels, the weights
/// widened by a shift where two f16 were unpacked): a step's row and a check's few (the lanes' kernel) and a prompt's
/// rows (the tiled one, split along k and not). A few rows of a width that is not the lanes' kernel's take the tiled
/// kernel as BF16 and the narrow one as f16, another order of sums: close there.
#[test]
fn bf16_matmuls_are_the_f16_ones() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let mut next = rng(61);
    for (n, k, rows) in [(24usize, 64usize, 1usize), (24, 64, 5), (40, 2560, 8), (300, 1024, 40), (70, 38, 3), (70, 38, 100)] {
        // values BF16 holds (an f32's upper sixteen bits), which f16 holds too at this size
        let values: Vec<f32> = (0..n * k).map(|_| f32::from_bits((0.05 * next()).to_bits() & 0xffff_0000)).collect();
        let bytes: Vec<u8> = values.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let (w16, wb) = (DeviceChain::vec_f16(&b, &values).expect("f16 values"), b.vec_of_bytes(&bytes));
        let x: Vec<f32> = (0..rows * k).map(|_| next()).collect();
        let (xd, y16, yb) = (b.vec(rows * k), b.vec(rows * n), b.vec(rows * n));
        DeviceChain::upload(&b, &xd, &x);
        let mut rec = b.begin();
        rec.matmul_f16_rows_f32(&w16, n, k, &xd, &y16, rows);
        rec.matmul_bf16_rows_f32(&wb, n, k, &xd, &yb, rows);
        rec.read(&y16);
        rec.read(&yb);
        let got = rec.finish();
        assert!(got[0].iter().any(|v| *v != 0.0), "values to compare");
        if rows > 8 || k % 4 == 0 {
            assert_eq!(got[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), got[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "[{n}, {k}] of {rows} rows");
        } else {
            close(&got[1], &got[0], "a few rows of a narrow BF16 matrix");
        }
    }
}

/// Rows quantized to int8 by a subgroup's lanes together ([`crate::quant::shaders::QUANT_Q8_LANES`], where subgroups are 32
/// lanes) are a thread a block's ([`crate::quant::shaders::QUANT_Q8`]) bit for bit: their words, scales and halves' sums, rows
/// of 4,096 and 12,288 and a few of 96 (a last subgroup part full), a block of zeros and channels a hundred times the
/// rest among them.
#[test]
fn rows_quantized_by_lanes_are_a_thread_a_blocks() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    if !b.gpu.subgroups32() {
        return;
    }
    let mut next = rng(29);
    for (m, k) in [(1usize, 4096usize), (1, 12288), (3, 96), (5, 4096)] {
        let mut x: Vec<f32> = (0..m * k).map(|i| next() * if i % 997 == 3 { 100.0 } else { 1.0 }).collect();
        x[32..64].fill(0.0);
        let xv = b.vec(m * k);
        DeviceChain::upload(&b, &xv, &x);
        let (len, xs_at) = crate::quant::shaders::q8_len(m, k);
        let blocks = (m * k / 32) as u32;
        let mut got = Vec::new();
        for (name, src, groups) in [("test-q8-thread", crate::quant::shaders::QUANT_Q8, blocks.div_ceil(256)), ("test-q8-lanes", crate::quant::shaders::QUANT_Q8_LANES, (blocks * 8).div_ceil(256))] {
            let out = b.vec(len);
            DeviceChain::upload(&b, &out, &vec![f32::from_bits(0xdead_beef); len]);
            let pipeline = b.gpu.named_pipeline(name, || src.to_string());
            let mut rec = Recorder::new(&b);
            let d = rec.gpu().dummy().clone();
            rec.dispatch_kept(&pipeline, &d, buffer(&xv), buffer(&out), &[k as u32, m as u32, xs_at as u32], (groups, 1, 1));
            rec.read(&out);
            got.push(Box::new(rec).finish().pop().unwrap().iter().map(|v| v.to_bits()).collect::<Vec<u32>>());
        }
        assert_eq!(got[1], got[0], "{m} rows of {k}: the lanes' words are the thread's");
    }
}

/// Q8_0's one-row kernel from int8 activations (where a step's row takes it) gives the f32 one's sums within the
/// rounding of the row's values to int8, and exactly against a row that is int8 already (every value a whole number up
/// to 127: the sums then the f32 kernel's but for their order): Qwen3.5 9B's delta nets' [64, 4096], a matrix of rows
/// off a workgroup's 4, and a row of one lane's turn.
#[test]
fn q8_0_from_an_int8_row_is_the_f32_kernels() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    if !b.gpu.int8_rows() {
        return;
    }
    for (n, k) in [(64usize, 4096usize), (37, 2048), (5, 1024)] {
        let mut next = rng(n as u32 + 7 * k as u32);
        let mut raw = vec![0u8; n * (k / 32) * 34];
        for v in raw.iter_mut() {
            *v = ((next() + 1.0) * 127.9) as u8;
        }
        for blk in raw.chunks_exact_mut(34) {
            let d = half::f16::from_f32(0.001 + (blk[9] as f32) * 1e-5).to_bits().to_le_bytes();
            (blk[0], blk[1]) = (d[0], d[1]);
        }
        let w = ggml_rs::Backend::to_device_quant(&b, ggml_rs::QuantizedTensor::from_bytes_cpu(raw, vec![n, k], GgmlType::Q8_0));
        // (a few rows' kernel too: 2 to 16 rows against the f32 kernel's, past a workgroup's 8)
        for m in [2usize, 3, 8, 9, 13, 16] {
            let (x, y, yq) = (b.vec(m * k), b.vec(m * n), b.vec(m * n));
            let xs: Vec<f32> = (0..m * k).map(|_| next()).collect();
            DeviceChain::upload(&b, &x, &xs);
            let mut rec = Recorder::new(&b);
            rec.matmul_rows_f32(&w, &x, &y, m);
            rec.read(&y);
            let want = Box::new(rec).finish().pop().unwrap();
            let mut rec = Recorder::new(&b);
            assert!(rec.matmul_rows_q8(&w, &x, &yq, m), "Q8_0 [{n}, {k}] of {m} rows from int8");
            rec.read(&yq);
            let got = Box::new(rec).finish().pop().unwrap();
            for r in 0..m {
                let (g, e) = (&got[r * n..(r + 1) * n], &want[r * n..(r + 1) * n]);
                let dot: f64 = g.iter().zip(e).map(|(a, e)| *a as f64 * *e as f64).sum();
                let norm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
                let cos = dot / (norm(g) * norm(e));
                assert!(cos > 0.9999, "Q8_0 [{n}, {k}] row {r} of {m} from int8: cosine {cos}");
            }
        }
        for whole in [false, true] {
            let (x, y, yq) = (b.vec(k), b.vec(n), b.vec(n));
            let xs: Vec<f32> = (0..k).map(|i| if !whole { next() } else if i % 32 == 5 { if next() > 0.0 { 127.0 } else { -127.0 } } else { (next() * 127.0).round() }).collect();
            DeviceChain::upload(&b, &x, &xs);
            let mut rec = Recorder::new(&b);
            rec.matmul_rows_f32(&w, &x, &y, 1);
            rec.read(&y);
            let want = Box::new(rec).finish().pop().unwrap();
            let mut rec = Recorder::new(&b);
            assert!(rec.matmul_rows_q8(&w, &x, &yq, 1), "Q8_0 [{n}, {k}] from int8");
            rec.read(&yq);
            let got = Box::new(rec).finish().pop().unwrap();
            let dot: f64 = got.iter().zip(&want).map(|(a, e)| *a as f64 * *e as f64).sum();
            let norm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (norm(&got) * norm(&want));
            let scale = want.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let worst = got.iter().zip(&want).map(|(a, e)| (a - e).abs()).fold(0.0f32, f32::max);
            if whole {
                assert!(scale > 0.0 && worst <= scale * 2e-5, "Q8_0 [{n}, {k}] of a whole row: {worst} off of a largest {scale}");
            } else {
                assert!(cos > 0.9999, "Q8_0 [{n}, {k}] from int8: cosine {cos}");
            }
        }
    }
}

/// A weight past the budget gives the card's own result ([`crate::quant::stream`]): from its file (its bytes written into
/// the slots before each matmul, the default) and from the host's memory (read there for a step's rows, copied into
/// the slots for a prompt's), for a step's row, a few rows and a prompt's, Q3_K's blocks padded on the card among
/// the types.
#[test]
fn a_weight_past_the_budget_is_the_cards() {
    let Ok(card) = WgpuBackend::new(Some(1 << 30)) else { return };
    let Ok(small) = WgpuBackend::new(Some(1)) else { return };
    // (each type's scale fields small and finite, the rest of its bytes any)
    for (dtype, n, k, block, scales) in [
        (GgmlType::Q4_K, 300usize, 512usize, 144usize, &[0usize, 2][..]),
        (GgmlType::Q3_K, 70, 256, 110, &[108][..]),
        (GgmlType::Q6_K, 64, 768, 210, &[208][..]),
        (GgmlType::Q8_0, 100, 128, 34, &[0][..]),
    ] {
        let elems = if dtype == GgmlType::Q8_0 { 32 } else { 256 };
        let mut next = rng(n as u32 * 7 + k as u32);
        let mut raw: Vec<u8> = (0..n * (k / elems) * block).map(|_| ((next() + 1.0) * 127.9) as u8).collect();
        for blk in raw.chunks_exact_mut(block) {
            for &at in scales {
                let d = half::f16::from_f32(0.002 + (blk[(at + 5) % block] as f32) * 1e-5).to_bits().to_le_bytes();
                (blk[at], blk[at + 1]) = (d[0], d[1]);
            }
        }
        let host = || ggml_rs::QuantizedTensor::from_bytes_cpu(raw.clone(), vec![n, k], dtype);
        let on_card = ggml_rs::Backend::to_device_quant(&card, host());
        let from_file = ggml_rs::Backend::to_device_quant(&small, host());
        assert!(card.holds(&on_card) && small.holds(&from_file), "{dtype:?}: both held");
        let q = from_file.device_storage().and_then(|s| s.as_any().downcast_ref::<WgpuQuant>()).expect("a streamed weight");
        assert!(q.file.is_some() && small.filed() >= q.nbytes as u64 && small.usage().0 == 0, "{dtype:?}: past the budget, in its file");
        let bytes = crate::quant::stream::card_bytes(&host(), crate::quant::shaders::padded_block(dtype)).into_owned();
        let row_bytes = bytes.len() / n;
        let pinned = small.pin_to_host(&bytes, row_bytes, dtype, &[n, k]);
        for m in [1usize, 3, 40] {
            let xs: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let run = |b: &WgpuBackend, w: &ggml_rs::QuantizedTensor| {
                let (x, y) = (b.vec(m * k), b.vec(m * n));
                DeviceChain::upload(b, &x, &xs);
                let mut rec = Recorder::new(b);
                ChainRecorder::matmul_rows(&mut rec, w, &x, &y, m);
                rec.read(&y);
                Box::new(rec).finish().pop().unwrap()
            };
            // The same in a held recording, as Flash-Next's next card's layers are recorded: an op before the matmul
            // reads an input written once the recording is made, which the weight's write from its file must not
            // send ahead of it.
            let held = |b: &WgpuBackend, w: &ggml_rs::QuantizedTensor| {
                let (x_in, x, y) = (b.vec(m * k), b.vec(m * k), b.vec(m * n));
                DeviceChain::upload(b, &x_in, &vec![0.0; m * k]);
                let mut rec = Recorder::new(b);
                ChainRecorder::hold(&mut rec);
                ChainRecorder::copy(&mut rec, &x_in, 0, &x, 0, m * k);
                ChainRecorder::matmul_rows(&mut rec, w, &x, &y, m);
                DeviceChain::upload(b, &x_in, &xs);
                rec.read(&y);
                Box::new(rec).finish().pop().unwrap()
            };
            let want = run(&card, &on_card);
            let mut got = vec![("file", run(&small, &from_file)), ("file, held", held(&small, &from_file))];
            if let Some(p) = &pinned {
                got.push(("host", run(&small, p)));
            }
            for (tier, g) in got {
                let dot: f64 = g.iter().zip(&want).map(|(a, e)| *a as f64 * *e as f64).sum();
                let norm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
                let cos = dot / (norm(&g) * norm(&want));
                assert!(g.iter().all(|v| v.is_finite()) && cos > 0.9999, "{dtype:?} [{n}, {k}], {m} rows, from the {tier}: cosine {cos}");
            }
        }
    }
}

/// Q8_0 weights of a prompt's rows on the tensor cores give the f32 kernel's sums: Qwen Image 2.1's widths (3,072 in,
/// 3,072 and 12,288 out) at rows that split the matmul along `k` and rows that do not.
#[test]
fn q8_0_on_the_tensor_cores_is_the_f32_kernels() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    if !b.gpu.coop16() {
        return;
    }
    for (n, k) in [(3072usize, 3072usize), (12288, 3072)] {
        let mut next = rng((n + k) as u32);
        let xs32: Vec<f32> = (0..n * k).map(|_| next() * 0.05).collect();
        let mut raw = vec![0u8; n * k / 32 * 34];
        ggml_quants::q8_0::quantize(&xs32, &mut raw);
        let w = ggml_rs::Backend::to_device_quant(&b, ggml_rs::QuantizedTensor::from_bytes_cpu(raw, vec![n, k], GgmlType::Q8_0));
        for m in [1usize, 2, 9, 14, 17, 24, 25, 768, 790, 3072, 4096, 4120] {
            let xs: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let (x, y, yf) = (b.vec(m * k), b.vec(m * n), b.vec(m * n));
            DeviceChain::upload(&b, &x, &xs);
            let mut rec = Recorder::new(&b);
            ChainRecorder::matmul_rows(&mut rec, &w, &x, &y, m);
            rec.matmul_rows_f32(&w, &x, &yf, m);
            rec.read(&y);
            rec.read(&yf);
            let r = Box::new(rec).finish();
            let (got, want) = (&r[0], &r[1]);
            let dot: f64 = got.iter().zip(want).map(|(a, e)| *a as f64 * *e as f64).sum();
            let norm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (norm(got) * norm(want));
            eprintln!("Q8_0 [{n}, {k}] by {m} rows: cosine {cos:.6}");
            assert!(got.iter().all(|v| v.is_finite()) && cos > 0.9999, "Q8_0 [{n}, {k}] by {m} rows: cosine {cos}");
        }
    }
}

/// An f16 matrix of few outputs (a LoRA's down factor: 128 of them over 3,072) by a prompt's rows on the tensor cores
/// gives the exact kernel's sums, at rows few enough that the matmul is split along `k` and many enough that it is
/// not; and its up factor (3,072 or 12,288 outputs over 128).
#[test]
fn a_lora_factors_f16_matmul_is_the_exact_kernels() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    if !b.gpu.coop16() {
        return;
    }
    for (n, k) in [(128usize, 3072usize), (3072, 128), (12288, 128)] {
        let mut next = rng((n * 3 + k) as u32);
        let w: Vec<f32> = (0..n * k).map(|_| half::f16::from_f32(next() * 0.05).to_f32()).collect();
        let w16 = b.vec_f16(&w).expect("f16 values");
        for m in (1usize..=40).chain([300, 768, 1024, 3072, 4096]) {
            let xs: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let (x, y, yf) = (b.vec(m * k), b.vec(m * n), b.vec(m * n));
            DeviceChain::upload(&b, &x, &xs);
            let mut rec = Recorder::new(&b);
            ChainRecorder::matmul_f16_rows(&mut rec, &w16, n, k, &x, &y, m);
            ChainRecorder::matmul_f16_rows_f32(&mut rec, &w16, n, k, &x, &yf, m);
            rec.read(&y);
            rec.read(&yf);
            let r = Box::new(rec).finish();
            let (got, want) = (&r[0], &r[1]);
            let dot: f64 = got.iter().zip(want).map(|(a, e)| *a as f64 * *e as f64).sum();
            let norm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (norm(got) * norm(want));
            eprintln!("f16 [{n}, {k}] by {m} rows: cosine {cos:.6}");
            assert!(got.iter().all(|v| v.is_finite()) && cos > 0.9999, "f16 [{n}, {k}] by {m} rows: cosine {cos}");
        }
    }
}

/// A few rows with a few channels far larger than the rest (a text encoder's states, as Qwen Image's prefix takes
/// them): what the few rows' kernels give against the f32 kernel's, Q8_0 and Q4_K.
#[test]
#[ignore = "a measurement: prints the cosines"]
fn measure_few_rows_with_large_channels() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let (n, k) = (3072usize, 3072usize);
    let mut next = rng(77);
    let xs32: Vec<f32> = (0..n * k).map(|_| next() * 0.05).collect();
    let mut q8 = vec![0u8; n * k / 32 * 34];
    ggml_quants::q8_0::quantize(&xs32, &mut q8);
    let wq8 = ggml_rs::Backend::to_device_quant(&b, ggml_rs::QuantizedTensor::from_bytes_cpu(q8, vec![n, k], GgmlType::Q8_0));
    for m in [14usize, 30] {
        let xs: Vec<f32> = (0..m * k).map(|i| next() * if i % k % 997 == 5 { 300.0 } else { 3.0 }).collect();
        let (x, y, yf) = (b.vec(m * k), b.vec(m * n), b.vec(m * n));
        DeviceChain::upload(&b, &x, &xs);
        let mut rec = Recorder::new(&b);
        ChainRecorder::matmul_rows(&mut rec, &wq8, &x, &y, m);
        rec.matmul_rows_f32(&wq8, &x, &yf, m);
        rec.read(&y);
        rec.read(&yf);
        let r = Box::new(rec).finish();
        let (got, want) = (&r[0], &r[1]);
        let dot: f64 = got.iter().zip(want).map(|(a, e)| *a as f64 * *e as f64).sum();
        let norm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
        eprintln!("Q8_0 by {m} rows with large channels: cosine {:.6}, finite {}", dot / (norm(got) * norm(want)), got.iter().all(|v| v.is_finite()));
    }
}

/// Q8_0 weights at Qwen Image 2.1's widths (4,096 and 12,288) give the host's sums (dequantized, in f64) for a text
/// prefix's few rows and a picture's many, whichever kernel takes them.
#[test]
fn q8_0_at_a_pictures_widths_is_the_hosts() {
    let Ok(b) = WgpuBackend::new(Some(2 << 30)) else { return };
    for (n, k) in [(4096usize, 4096usize), (12288, 4096), (4096, 12288)] {
        let mut next = rng((n * 7 + k) as u32);
        let w32: Vec<f32> = (0..n * k).map(|_| next() * 0.05).collect();
        let mut raw = vec![0u8; n * k / 32 * 34];
        ggml_quants::q8_0::quantize(&w32, &mut raw);
        let mut deq = vec![0f32; n * k];
        ggml_quants::dequantize(GgmlType::Q8_0, &raw, &mut deq).unwrap();
        let w = ggml_rs::Backend::to_device_quant(&b, ggml_rs::QuantizedTensor::from_bytes_cpu(raw, vec![n, k], GgmlType::Q8_0));
        for m in [1usize, 5, 14, 24, 25, 40, 300] {
            let xs: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let (x, y) = (b.vec(m * k), b.vec(m * n));
            DeviceChain::upload(&b, &x, &xs);
            let mut rec = Recorder::new(&b);
            ChainRecorder::matmul_rows(&mut rec, &w, &x, &y, m);
            rec.read(&y);
            let got = Box::new(rec).finish().pop().unwrap();
            // a few of the outputs against the host's
            let mut worst = 0f64;
            let mut scale = 0f64;
            for r in [0, m / 2, m - 1] {
                for o in [0, 1, n / 3, n - 1] {
                    let want: f64 = (0..k).map(|i| deq[o * k + i] as f64 * xs[r * k + i] as f64).sum();
                    worst = worst.max((got[r * n + o] as f64 - want).abs());
                    scale = scale.max(want.abs());
                }
            }
            eprintln!("Q8_0 [{n}, {k}] by {m} rows: worst {worst:.4} of {scale:.3}");
            assert!(worst <= 2e-2 * scale.max(1.0), "Q8_0 [{n}, {k}] by {m} rows: {worst} off of {scale}");
        }
    }
}

/// A prompt's EXL3 rows recorded after scratch the device wrote and let go of are the rows recorded alone: the tables
/// the host writes as it records (the rows' order, their jobs) take none of that scratch, whose writes, recorded before
/// them, would run after the host's and over them (a vision tower's wide attention let go of its heads' sums, and
/// Qwen3.8-Flash-Next read every picture as noise). On the tensor cores and off them, a last lone row and none.
#[test]
fn a_prompts_exl3_tables_are_not_written_over_by_scratch_let_go_of() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let (k, n, tw) = (512usize, 384usize, 48usize);
    let mut s = 91u32;
    let mut next = || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s
    };
    let words = (0..k / 16 * n / 16 * (tw / 2)).map(|_| next()).collect();
    let mut sign = |len: usize, mag: f32| (0..len).map(|_| if next() & 1 == 0 { mag } else { -mag }).collect::<Vec<f32>>();
    let data = ggml_rs::exl3::Exl3Data { suh: sign(k, 0.25), svh: sign(n, 0.125), words, tile_words: tw, input_map: (0..k as u32).collect(), output_map: (0..n as u32).collect() };
    let w = b.exl3(data).unwrap();
    assert!(b.holds_exl3(w.as_ref()), "the adapter holds it");
    let zeros = b.vec(4096);
    DeviceChain::upload(&b, &zeros, &[0f32; 4096]);
    for rows in [70usize, 129] {
        let xs: Vec<f32> = (0..rows * k).map(|i| ((i * 37 % 101) as f32 - 50.0) / 31.0).collect();
        let (x, y) = (b.vec(rows * k), b.vec(rows * n));
        DeviceChain::upload(&b, &x, &xs);
        let run = |dirty: bool| {
            let mut rec = Recorder::new(&b);
            if dirty {
                // a scratch of each size these rows' tables take (256 bytes to 16 KiB), zeroed by the device, let go of
                for len in (6..=12).map(|p| 1usize << p) {
                    let v = rec.scratch(len);
                    rec.copy(&zeros, 0, &v, 0, len);
                    rec.done_with(&v);
                }
            }
            rec.exl3_rows(w.as_ref(), &x, &y, rows);
            rec.read(&y);
            Box::new(rec).finish().pop().unwrap()
        };
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<u32>>();
        assert_eq!(bits(run(true)), bits(run(false)), "{rows} rows");
    }
}

/// Regression test for Bug 10: `q8_buf` must never pin pooled scratch buffers in `Gpu::q8_kept`,
/// `wrote()` must only recycle `is_scratch` entries into `spare` (even if `keep_groups` toggles),
/// and `Gpu::let_go()` must clear `Gpu::q8_kept`.
#[test]
fn q8_kept_never_pins_scratch_or_recycles_persistent_and_clears_on_let_go() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    b.gpu.let_go();
    let kept_len = || b.gpu.q8_kept.lock().unwrap_or_else(|p| p.into_inner()).len();
    assert_eq!(kept_len(), 0);

    let persistent = b.vec(256);
    let mut rec = Recorder::new(&b);
    assert!(rec.keeps());

    // 1. Pooled scratch source must NEVER enter `Gpu::q8_kept` even when `rec.keeps()` is true.
    let scratch_src = rec.scratch(256);
    let (xq_scratch, is_scratch) = rec.q8_buf(buffer(&scratch_src), 1, 256, 72);
    assert!(is_scratch, "pooled scratch source must allocate q8 from scratch, not q8_kept");
    assert_eq!(kept_len(), 0, "pooled scratch source must not be pinned in Gpu::q8_kept");
    rec.q8.push((buffer(&scratch_src).clone(), 1, 256, xq_scratch, is_scratch));

    // 2. Persistent source uses `Gpu::q8_kept` (`is_scratch == false`).
    let (xq_kept, is_scratch_kept) = rec.q8_buf(buffer(&persistent), 1, 256, 72);
    assert!(!is_scratch_kept, "persistent source under keep_groups(true) should use q8_kept");
    assert_eq!(kept_len(), 1);
    rec.q8.push((buffer(&persistent).clone(), 1, 256, xq_kept, is_scratch_kept));

    // 3. Toggling `keep_groups(false)` mid-recording must NOT cause `wrote()` to recycle `xq_kept`
    //    into `rec.spare`, while `wrote()` on `scratch_src` MUST recycle `xq_scratch`.
    rec.keep_groups(false);
    let spare_before = rec.spare.len();
    rec.wrote(buffer(&persistent));
    assert_eq!(rec.spare.len(), spare_before, "persistent q8_kept buffer must never be recycled into spare");
    rec.wrote(buffer(&scratch_src));
    assert_eq!(rec.spare.len(), spare_before + 1, "scratch q8 buffer should be recycled into spare");

    // 4. `Gpu::let_go()` must clear `Gpu::q8_kept`.
    b.gpu.let_go();
    assert_eq!(kept_len(), 0, "Gpu::let_go() must clear q8_kept to avoid VRAM leak");
}

/// On-device `quantize_f16_to_q8_0` packs 64-value pairs into standard 34-byte Q8_0 blocks matching
/// `ggml_quants::q8_0::quantize` byte-for-byte across positive, negative, zero, and small-scale blocks,
/// and multiplies identically via `matmul_rows`.
#[test]
fn quantize_f16_to_q8_0_matches_host_bytes_and_matmul() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let mut r = rng(211);
    let (rows, cols) = (5usize, 256usize);
    let mut vals = vec![0.0f32; rows * cols];
    for i in 0..vals.len() {
        let block = i / 32;
        let raw = match block % 5 {
            0 => 0.0,               // all-zero block
            1 => r() * 1e-4,        // tiny-scale block
            2 => (i % 32) as f32 * 0.5 - 8.0, // exact half-step edges
            _ => r() * 3.5,
        };
        vals[i] = half::f16::from_f32(raw).to_f32();
    }
    let Some(f16_dev) = b.vec_f16(&vals) else { return };
    let Some(q_gpu) = b.quantize_f16_to_q8_0(&f16_dev, rows, cols) else { return };
    assert!(b.holds(&q_gpu));

    let got_bytes = q_gpu.device_storage().expect("device storage").copy_to_host();
    let mut want_bytes = vec![0u8; rows * (cols / 32) * 34];
    ggml_quants::q8_0::quantize(&vals, &mut want_bytes);
    assert_eq!(got_bytes.len(), want_bytes.len());
    // Allow at most 1-ULP tie-break difference on exact half-integers due to reciprocal f32 rounding.
    let mut exact_mismatches = 0usize;
    for blk in 0..(rows * cols / 32) {
        let base = blk * 34;
        assert_eq!(&got_bytes[base..base + 2], &want_bytes[base..base + 2], "scale mismatch in block {blk}");
        for j in 2..34 {
            let g = got_bytes[base + j] as i8;
            let w = want_bytes[base + j] as i8;
            assert!((g as i32 - w as i32).abs() <= 1, "block {blk}[{}]: got {g}, want {w}", j - 2);
            if g != w {
                exact_mismatches += 1;
            }
        }
    }
    assert!(exact_mismatches <= 4, "unexpectedly many rounding tie diffs: {exact_mismatches}");

    let x: Vec<f32> = (0..3 * cols).map(|_| r()).collect();
    let (xd, yg, yh) = (b.vec(x.len()), b.vec(3 * rows), b.vec(3 * rows));
    DeviceChain::upload(&b, &xd, &x);
    let q_host = ggml_rs::Backend::to_device_quant(&b, QuantizedTensor::from_bytes_cpu(want_bytes, vec![rows, cols], GgmlType::Q8_0));
    let mut rec = b.begin();
    rec.matmul_rows(&q_gpu, &xd, &yg, 3);
    rec.matmul_rows(&q_host, &xd, &yh, 3);
    rec.read(&yg);
    rec.read(&yh);
    let mut outs = rec.finish();
    let (oh, og) = (outs.pop().unwrap(), outs.pop().unwrap());
    for (i, (a, e)) in og.iter().zip(&oh).enumerate() {
        assert!((a - e).abs() <= 0.15, "matmul mismatch at {i}: {a} vs {e}");
    }
}

/// `add_f16_at` updates only the requested packed f16 word slice, leaving neighboring rows untouched.
#[test]
fn add_f16_at_updates_only_target_slice() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let (rows, cols) = (6usize, 16usize);
    let w: Vec<f32> = (0..rows * cols).map(|i| half::f16::from_f32((i as f32) * 0.25 - 4.0).to_f32()).collect();
    let delta: Vec<f32> = (0..2 * cols).map(|i| (i as f32) * 0.125 - 1.0).collect();
    let Some(wd) = b.vec_f16(&w) else { return };
    let dd = b.vec(delta.len());
    DeviceChain::upload(&b, &dd, &delta);
    let word_off = 2 * (cols / 2);
    let mut rec = b.begin();
    rec.add_f16_at(&wd, word_off, &dd, delta.len());
    rec.read(&wd);
    let words = rec.finish().pop().unwrap();
    for r in 0..rows {
        for c in 0..cols {
            let idx = r * cols + c;
            let word = words[idx / 2].to_bits();
            let got = half::f16::from_bits(if idx % 2 == 0 { word as u16 } else { (word >> 16) as u16 }).to_f32();
            let want = if (2..4).contains(&r) {
                half::f16::from_f32(w[idx] + delta[(r - 2) * cols + c]).to_f32()
            } else {
                w[idx]
            };
            assert_eq!(got.to_bits(), want.to_bits(), "({r}, {c}): {got} vs {want}");
        }
    }
}

/// `reflect_pad_2d_rows` and `crop_stride_2d_rows` match CPU reference indexing exactly in HWC layout.
#[test]
fn reflect_pad_and_crop_stride_2d_rows_match_cpu() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let (h, w, c) = (5usize, 6usize, 4usize);
    let (pl, pr, pt, pb) = (1usize, 2usize, 1usize, 2usize);
    let (ph, pw) = (h + pt + pb, w + pl + pr);
    let src: Vec<f32> = (0..h * w * c).map(|i| (i as f32) * 0.5 + 1.0).collect();
    let xd = b.vec(src.len());
    let pd = b.vec(ph * pw * c);
    let (off_y, off_x, stride, oh, ow) = (1usize, 1usize, 2usize, 3usize, 4usize);
    let cd = b.vec(oh * ow * c);
    DeviceChain::upload(&b, &xd, &src);
    let mut rec = b.begin();
    rec.reflect_pad_2d_rows(&xd, &pd, h, w, c, pl, pr, pt, pb);
    rec.crop_stride_2d_rows(&pd, &cd, ph, pw, c, off_y, off_x, stride, oh, ow);
    rec.read(&pd);
    rec.read(&cd);
    let mut outs = rec.finish();
    let got_crop = outs.pop().unwrap();
    let got_pad = outs.pop().unwrap();

    let reflect = |mut x: isize, len: usize| -> usize {
        let last = (len - 1) as isize;
        while x < 0 || x > last {
            if x < 0 { x = -x; }
            if x > last { x = 2 * last - x; }
        }
        x as usize
    };
    let mut want_pad = vec![0.0f32; ph * pw * c];
    for y in 0..ph {
        let sy = reflect(y as isize - pt as isize, h);
        for x in 0..pw {
            let sx = reflect(x as isize - pl as isize, w);
            for ch in 0..c {
                want_pad[(y * pw + x) * c + ch] = src[(sy * w + sx) * c + ch];
            }
        }
    }
    assert_eq!(got_pad, want_pad);

    let mut want_crop = vec![0.0f32; oh * ow * c];
    for y in 0..oh {
        let sy = off_y + y * stride;
        for x in 0..ow {
            let sx = off_x + x * stride;
            for ch in 0..c {
                want_crop[(y * ow + x) * c + ch] = want_pad[(sy * pw + sx) * c + ch];
            }
        }
    }
    assert_eq!(got_crop, want_crop);
}

/// Shared-memory grid-stride `F16_RANGE_MAX` + early-exit 4-wide `UNSCALE_ROWS` handle both normal
/// ranges (`range[1] == 1.0`, zero writes to `y`) and extreme outliers (`> 150,000`, spanning multiple
/// grid-stride iterations beyond `2048 * 256` elements) for `matmul_f16_rows_ranged` and `matmul_rows_ranged`.
#[test]
fn ranged_matmuls_handle_normal_and_huge_strided_outliers() {
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let mut r = rng(307);
    let (n, k, rows) = (17usize, 256usize, 2400usize); // 614,400 elements > 2048 * 256 grid stride
    let w: Vec<f32> = (0..n * k).map(|_| half::f16::from_f32(r() * 0.25).to_f32()).collect();
    let Some(w16) = b.vec_f16(&w) else { return };
    let mut q8_bytes = vec![0u8; n * (k / 32) * 34];
    ggml_quants::q8_0::quantize(&w, &mut q8_bytes);
    let wq8 = ggml_rs::Backend::to_device_quant(&b, QuantizedTensor::from_bytes_cpu(q8_bytes, vec![n, k], GgmlType::Q8_0));

    for outlier in [0.0f32, -180_000.0f32] {
        let mut x: Vec<f32> = (0..rows * k).map(|_| r() * 2.0).collect();
        if outlier != 0.0 {
            // Place the outlier deep in the tail so grid-stride reduction must visit it.
            x[rows * k - 3] = outlier;
        }
        let (xd, y16, yq8) = (b.vec(x.len()), b.vec(rows * n), b.vec(rows * n));
        DeviceChain::upload(&b, &xd, &x);
        let mut rec = b.begin();
        rec.keep_groups(false);
        rec.matmul_f16_rows_ranged(&w16, n, k, &xd, &y16, rows);
        rec.matmul_rows_ranged(&wq8, &xd, &yq8, rows);
        rec.read_range(&y16, 0, n);
        rec.read_range(&y16, (rows - 1) * n, n);
        rec.read_range(&yq8, (rows - 1) * n, n);
        let outs = rec.finish();
        for (row_idx, got, tol_rel) in [(0usize, &outs[0], 5e-3f64), (rows - 1, &outs[1], 5e-3), (rows - 1, &outs[2], 3e-2)] {
            for o in 0..n {
                let want: f64 = (0..k).map(|j| w[o * k + j] as f64 * x[row_idx * k + j] as f64).sum();
                let mag: f64 = (0..k).map(|j| (w[o * k + j] as f64 * x[row_idx * k + j] as f64).abs()).sum();
                let g = got[o] as f64;
                assert!(g.is_finite(), "outlier={outlier} row={row_idx} o={o}: non-finite {g}");
                assert!((g - want).abs() <= tol_rel * mag + 0.25, "outlier={outlier} row={row_idx} o={o}: got {g}, want {want}");
            }
        }
    }
}

/// Verifies:
/// 1. Subgroup-shared `unpack4x8unorm`+`fma` `Q4_0` tensor-core matmul (`coop_tiled_q4_0_sg`)
///    matches reference `f32` `Q4_0` matmul across exact-tile, edge-tile, and `k = 4096` shapes.
/// 2. Fused `x16` producers (`norm_mod_x16_rows`, `silu_mul_split_x16_rows`,
///    `attention_rows_full_halved_q16_x16`) + `matmul_rows_x16` match unfused chains bit-for-bit.
/// 3. Batched LightVAE ops (`conv2d_batched_rows`, `shuffle_up_add_rows_batched`,
///    `deinterleave_time2_rows`) match per-frame loops with zero cross-frame bleed.
#[test]
fn q4_0_coop_sg_fused_x16_and_batched_vae_ops_match_reference() {
    let Ok(b) = WgpuBackend::new(Some(2 << 30)) else { return };
    if !b.gpu.coop16() || !b.gpu.subgroups32() {
        return;
    }
    let make_q4_0 = |n: usize, k: usize, seed: u32| -> QuantizedTensor {
        let mut next = rng(seed);
        let blocks = n * (k / 32);
        let mut raw = vec![0u8; blocks * 18];
        for blk in raw.chunks_exact_mut(18) {
            let d = half::f16::from_f32(0.015 + next().abs() * 0.03).to_bits().to_le_bytes();
            blk[0] = d[0];
            blk[1] = d[1];
            for byte in &mut blk[2..18] {
                *byte = ((next() + 1.0) * 127.5).clamp(0.0, 255.0) as u8;
            }
        }
        ggml_rs::Backend::to_device_quant(&b, QuantizedTensor::from_bytes_cpu(raw, vec![n, k], GgmlType::Q4_0))
    };

    // 1. Q4_0 coop_sg vs F32 reference
    for (n, k, m) in [(256usize, 512usize, 128usize), (170, 512, 135), (128, 4096, 140)] {
        let mut next = rng((n * 13 + k * 7 + m * 3) as u32);
        let w = make_q4_0(n, k, (n * 17 + k) as u32);
        let xs: Vec<f32> = (0..m * k).map(|_| next()).collect();
        let (x, y_ref, y_sg) = (b.vec(m * k), b.vec(m * n), b.vec(m * n));
        DeviceChain::upload(&b, &x, &xs);

        let mut rec = Recorder::new(&b);
        rec.matmul_rows_f32(&w, &x, &y_ref, m);
        rec.read(&y_ref);
        let want = Box::new(rec).finish().pop().unwrap();

        let mut rec = Recorder::new(&b);
        assert!(rec.matmul_rows_coop(&w, &x, &y_sg, m));
        rec.read(&y_sg);
        let got = Box::new(rec).finish().pop().unwrap();

        let rms = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
        let dot: f64 = got.iter().zip(&want).map(|(a, e)| *a as f64 * *e as f64).sum();
        let norm = |v: &[f32]| v.iter().map(|a| (*a as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (norm(&got) * norm(&want));
        let rel_rms = (got.iter().zip(&want).map(|(a, e)| ((*a - *e) as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt() / rms;
        assert!(got.iter().all(|v| v.is_finite()) && cos > 0.9999 && rel_rms < 5e-3, "Q4_0 [{n},{k}]x{m}: cos={cos} rel_rms={rel_rms}");
    }

    // 2. Fused norm_mod_x16 + matmul_rows_x16 AND silu_mul_split_x16 + matmul_rows_x16
    for (rows, n, k) in [(25usize, 256usize, 512usize), (135, 256, 512)] {
        let mut next = rng((rows * 29 + k) as u32);
        let w = make_q4_0(n, k, 901 + rows as u32);
        let xv: Vec<f32> = (0..rows * k).map(|_| next()).collect();
        let mods_v: Vec<f32> = (0..2 * k).map(|_| next() * 0.25).collect();
        let (x, mods) = (b.vec(xv.len()), b.vec(mods_v.len()));
        DeviceChain::upload(&b, &x, &xv);
        DeviceChain::upload(&b, &mods, &mods_v);

        let x_norm = b.vec(rows * k);
        let x16 = b.vec(b.x16_tiled_words(rows, k));
        let (y_ref, y_fused) = (b.vec(rows * n), b.vec(rows * n));
        let mut rec = b.begin();
        rec.norm_mod_rows(&x, &x_norm, rows, k, &mods, 0, Some(k), ggml_rs::RowNorm::Rms, 1e-6);
        rec.matmul_rows(&w, &x_norm, &y_ref, rows);
        assert!(rec.norm_mod_x16_rows(&x, &x16, rows, k, &mods, 0, Some(k), ggml_rs::RowNorm::Rms, 1e-6));
        assert!(rec.matmul_rows_x16(&w, &x16, &y_fused, rows));
        rec.read(&y_ref);
        rec.read(&y_fused);
        let out = rec.finish();
        assert_eq!(out[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), out[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "norm_mod_x16 + matmul_rows_x16 mismatch for rows={rows}");

        // SwiGLU x16
        let fused_v: Vec<f32> = (0..rows * 2 * k).map(|_| next()).collect();
        let fused = b.vec(fused_v.len());
        DeviceChain::upload(&b, &fused, &fused_v);
        let act = b.vec(rows * k);
        let mut rec = b.begin();
        rec.silu_mul_split_rows(&fused, &act, rows);
        rec.matmul_rows(&w, &act, &y_ref, rows);
        assert!(rec.silu_mul_split_x16_rows(&fused, &x16, rows, k));
        assert!(rec.matmul_rows_x16(&w, &x16, &y_fused, rows));
        rec.read(&y_ref);
        rec.read(&y_fused);
        let out = rec.finish();
        assert_eq!(out[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), out[1].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "silu_mul_split_x16 + matmul_rows_x16 mismatch for rows={rows}");
    }

    // 3. Fused attention_rows_full_halved_q16_x16 + matmul_rows_x16 vs unfused
    for rows in [25usize, 70usize, 140usize] {
        let (heads, hd, kv_len) = (4usize, 128usize, 200usize);
        let h = heads * hd; // 512
        let mut next = rng(400 + rows as u32);
        let w = make_q4_0(256, h, 450 + rows as u32);
        let rp = rows.div_ceil(64) * 64;
        let kp = kv_len.div_ceil(128) * 128;
        let pack_h = |vals: &[f32]| -> Vec<f32> {
            vals.chunks_exact(2)
                .map(|p| f32::from_bits(half::f16::from_f32(p[0]).to_bits() as u32 | ((half::f16::from_f32(p[1]).to_bits() as u32) << 16)))
                .collect()
        };
        let mut qv = vec![0.0f32; rp * h];
        for v in &mut qv[..rows * h] { *v = next() * 0.5; }
        let mut kvv = vec![0.0f32; kp * 2 * h];
        for v in &mut kvv[..kv_len * 2 * h] { *v = next() * 0.5; }
        let q16 = b.vec(rp * h / 2);
        let kv16 = b.vec(kp * h);
        DeviceChain::upload(&b, &q16, &pack_h(&qv));
        DeviceChain::upload(&b, &kv16, &pack_h(&kvv));
        let att_ref = b.vec(rp * h);
        let att_scratch = b.vec(rp * h);
        let x16_words = b.x16_tiled_words(rows, h);
        let out_x16 = b.vec(x16_words);
        DeviceChain::upload(&b, &out_x16, &vec![0.0f32; x16_words]);
        let (y_ref, y_fused) = (b.vec(rows * 256), b.vec(rows * 256));
        let scale = 1.0 / (hd as f32).sqrt();
        let mut rec = b.begin();
        assert!(rec.attention_rows_full_halved_q16(&q16, &kv16, &att_ref, rows, heads, heads, hd, kv_len, scale));
        rec.matmul_rows(&w, &att_ref, &y_ref, rows);
        assert!(rec.attention_rows_full_halved_q16_x16(&q16, &kv16, &att_scratch, &out_x16, rows, heads, heads, hd, kv_len, scale));
        assert!(rec.matmul_rows_x16(&w, &out_x16, &y_fused, rows));
        rec.read(&y_ref);
        rec.read(&y_fused);
        let out = rec.finish();
        let max_diff = out[0].iter().zip(&out[1]).map(|(a, e)| (a - e).abs()).fold(0.0f32, f32::max);
        assert!(max_diff <= 1e-5, "attention_x16 + matmul_x16 rows={rows}: max_diff={max_diff}");
    }

    // 4. Batched LightVAE ops: conv2d_batched_rows, shuffle_up_add_rows_batched, deinterleave_time2_rows
    {
        let mut next = rng(777);
        let (frames, h, wd, cin, cout) = (3usize, 6usize, 8usize, 32usize, 32usize);
        let wv: Vec<f32> = (0..cout * cin * 9).map(|_| next() * 0.2).collect();
        let bv: Vec<f32> = (0..cout).map(|_| next() * 0.1).collect();
        let cw = b.conv_weights(&wv, cout, cin, 3).unwrap();
        let cb = b.vec(cout);
        DeviceChain::upload(&b, &cb, &bv);
        let xv: Vec<f32> = (0..frames * h * wd * cin).map(|_| next()).collect();
        let xd = b.vec(xv.len());
        DeviceChain::upload(&b, &xd, &xv);
        let y_batch = b.vec(frames * h * wd * cout);
        let y_loop = b.vec(frames * h * wd * cout);
        let f_in = b.vec(h * wd * cin);
        let f_out = b.vec(h * wd * cout);
        let mut rec = b.begin();
        rec.conv2d_batched_rows(&cw, &cb, cout, cin, 3, &xd, frames, h, wd, &y_batch);
        for fi in 0..frames {
            rec.copy(&xd, fi * h * wd * cin, &f_in, 0, h * wd * cin);
            rec.conv_rows(&cw, &cb, cout, cin, 3, &f_in, h, wd, &f_out);
            rec.copy(&f_out, 0, &y_loop, fi * h * wd * cout, h * wd * cout);
        }
        rec.read(&y_batch);
        rec.read(&y_loop);
        let out = rec.finish();
        let max_diff = out[0].iter().zip(&out[1]).map(|(a, e)| (a - e).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "conv2d_batched_rows max_diff={max_diff}");

        // shuffle_up_add_rows_batched (ft = 2)
        let (sh_cin, sh_cout, ft) = (64usize, 32usize, 2usize);
        let sxv: Vec<f32> = (0..frames * h * wd * sh_cin).map(|_| next()).collect();
        let init_y: Vec<f32> = (0..frames * ft * 4 * h * wd * sh_cout).map(|_| next()).collect();
        let sx = b.vec(sxv.len());
        let sy_batch = b.vec(init_y.len());
        let sy_loop = b.vec(init_y.len());
        DeviceChain::upload(&b, &sx, &sxv);
        DeviceChain::upload(&b, &sy_batch, &init_y);
        DeviceChain::upload(&b, &sy_loop, &init_y);
        let bf = b.vec(h * wd * sh_cin);
        let df = b.vec(4 * h * wd * sh_cout);
        let mut rec = b.begin();
        rec.shuffle_up_add_rows_batched(&sx, &sy_batch, frames, h, wd, sh_cin, sh_cout, ft);
        for fi in 0..frames {
            rec.copy(&sx, fi * h * wd * sh_cin, &bf, 0, h * wd * sh_cin);
            for slot in 0..ft {
                let di = fi * ft + slot;
                rec.copy(&sy_loop, di * 4 * h * wd * sh_cout, &df, 0, 4 * h * wd * sh_cout);
                rec.shuffle_up_add_rows_slot(&bf, &df, h, wd, sh_cin, sh_cout, ft, slot);
                rec.copy(&df, 0, &sy_loop, di * 4 * h * wd * sh_cout, 4 * h * wd * sh_cout);
            }
        }
        rec.read(&sy_batch);
        rec.read(&sy_loop);
        let out = rec.finish();
        assert_eq!(out[0], out[1], "shuffle_up_add_rows_batched mismatch");

        // deinterleave_time2_rows
        let (dt_rows, dt_c) = (h * wd, 48usize);
        let dv: Vec<f32> = (0..frames * dt_rows * 2 * dt_c).map(|_| next()).collect();
        let dx = b.vec(dv.len());
        let dy = b.vec(dv.len());
        DeviceChain::upload(&b, &dx, &dv);
        let mut rec = b.begin();
        rec.deinterleave_time2_rows(&dx, &dy, frames, dt_rows, dt_c);
        rec.read(&dy);
        let got = rec.finish().pop().unwrap();
        let mut want = vec![0.0f32; dv.len()];
        for fi in 0..frames {
            for r in 0..dt_rows {
                for ch in 0..dt_c {
                    want[((2 * fi) * dt_rows + r) * dt_c + ch] = dv[(fi * dt_rows + r) * 2 * dt_c + ch];
                    want[((2 * fi + 1) * dt_rows + r) * dt_c + ch] = dv[(fi * dt_rows + r) * 2 * dt_c + dt_c + ch];
                }
            }
        }
        assert_eq!(got, want, "deinterleave_time2_rows mismatch");
    }
}
