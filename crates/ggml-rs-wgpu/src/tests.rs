use super::*;

/// Byte offsets of each type's f16 scale fields inside a block.
fn scale_offsets(dtype: GgmlType) -> &'static [usize] {
    match dtype {
        GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4_K | GgmlType::Q5_K => &[0, 2],
        GgmlType::Q2_K => &[80, 82],
        GgmlType::Q3_K => &[108],
        GgmlType::Q6_K => &[208],
        _ => &[0],
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// Random blocks with finite, modest f16 scales.
fn random_weights(dtype: GgmlType, rows: usize, k: usize, rng: &mut Rng) -> Vec<u8> {
    // ggml's blocks (the GPU's may be padded)
    let (elems, bytes) = (dtype.block_size() as u32, dtype.type_size() as u32);
    let blocks = rows * k / elems as usize;
    let mut out = vec![0u8; blocks * bytes as usize];
    for b in out.iter_mut() {
        *b = rng.next() as u8;
    }
    for blk in 0..blocks {
        // (IQ1_M has no scale field: its f16 is the top nibbles of its last four u16s)
        if dtype == GgmlType::IQ1_M {
            let bits = half::f16::from_f32(0.002 + 0.02 * rng.unit()).to_bits();
            for i in 0..4 {
                let at = blk * bytes as usize + 48 + 2 * i + 1;
                out[at] = (out[at] & 0x0f) | ((((bits >> (4 * i)) & 15) as u8) << 4);
            }
            continue;
        }
        for &off in scale_offsets(dtype) {
            let scale = half::f16::from_f32(0.002 + 0.02 * rng.unit()).to_bits().to_le_bytes();
            let at = blk * bytes as usize + off;
            out[at..at + 2].copy_from_slice(&scale);
        }
    }
    out
}

fn reference(dtype: GgmlType, w: &[u8], rows: usize, k: usize, x: &[f32], m: usize) -> (Vec<f32>, Vec<f32>) {
    let mut dense = vec![0f32; rows * k];
    ggml_quants::dequantize(dtype, w, &mut dense).unwrap();
    let mut y = vec![0f32; m * rows];
    let mut mag = vec![0f32; m * rows];
    for mi in 0..m {
        for r in 0..rows {
            let (mut s, mut a) = (0f64, 0f64);
            for i in 0..k {
                let p = dense[r * k + i] as f64 * x[mi * k + i] as f64;
                s += p;
                a += p.abs();
            }
            y[mi * rows + r] = s as f32;
            mag[mi * rows + r] = a as f32;
        }
    }
    (y, mag)
}

fn backend() -> Option<WgpuBackend> {
    match WgpuBackend::new(Some(4 * GIB)) {
        Ok(b) => Some(b),
        Err(e) => {
            eprintln!("skipping WebGPU tests: {e}");
            None
        }
    }
}

// (the grid types, IQ2_XXS to IQ1_M, are off the GPU until their tables are a buffer's: `shaders::layout`)
const TYPES: [GgmlType; 13] = [
    GgmlType::Q2_0, GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::Q8_0, GgmlType::IQ4_NL,
    GgmlType::Q2_K, GgmlType::Q3_K, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::IQ4_XS,
];

#[test]
fn every_quant_type_matches_the_cpu_dequantization() {
    let Some(b) = backend() else { return };
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (rows, k) = (70, 512);
    for dtype in TYPES {
        let w = random_weights(dtype, rows, k, &mut rng);
        let qt = b.to_device_quant(QuantizedTensor::from_bytes_cpu(w.clone(), vec![rows, k], dtype));
        assert!(qt.is_device(), "{dtype:?} was not uploaded");
        // 1 and 5 tokens take the one-row kernel, 9 and 70 the tiled one (70: a second tile of tokens, part empty).
        for m in [1, 5, 9, 70] {
            let x: Vec<f32> = (0..m * k).map(|_| rng.unit() * 2.0 - 1.0).collect();
            let y = b.linear_q(&Tensor::from_vec(x.clone(), vec![m, k]), &qt);
            assert_eq!(y.shape(), &[m, rows]);
            let (want, mag) = reference(dtype, &w, rows, k, &x, m);
            for i in 0..m * rows {
                let err = (y.data()[i] - want[i]).abs();
                assert!(err <= 1e-4 * mag[i] + 1e-5, "{dtype:?} m={m} out {i}: gpu {} vs cpu {} (|terms| {})", y.data()[i], want[i], mag[i]);
            }
        }
        // Read-back returns the uploaded bytes unchanged.
        assert_eq!(qt.to_host().bytes(), &w[..], "{dtype:?} round trip");
    }
}

/// What a quantized projection costs: a 4096 x 4096 weight against 1 to 512 tokens, each call a submit and a read
/// back (its time with the round trip in it), for the common GGUF types.
#[test]
#[ignore = "a timing; run with --nocapture"]
fn measure_quantized_projections() {
    let Some(b) = backend() else { return };
    let mut rng = Rng(11);
    let (rows, k) = (4096, 4096);
    for dtype in [GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::Q8_0] {
        let w = random_weights(dtype, rows, k, &mut rng);
        let bytes = w.len();
        let qt = b.to_device_quant(QuantizedTensor::from_bytes_cpu(w, vec![rows, k], dtype));
        for m in [1usize, 8, 64, 512] {
            let x = Tensor::from_vec((0..m * k).map(|_| rng.unit() * 2.0 - 1.0).collect(), vec![m, k]);
            b.linear_q(&x, &qt);
            let calls = if m >= 64 { 5 } else { 20 };
            let t = std::time::Instant::now();
            for _ in 0..calls {
                b.linear_q(&x, &qt);
            }
            let secs = t.elapsed().as_secs_f64() / calls as f64;
            eprintln!(
                "{dtype:?} [{rows}, {k}] ({:.1} MB) x {m} tokens: {:.3} ms a call, {:.0} GFLOP/s, {:.0} GB/s of weights",
                bytes as f64 / 1e6,
                secs * 1e3,
                2.0 * (m * rows * k) as f64 / secs / 1e9,
                bytes as f64 / secs / 1e9
            );
        }
    }
}

/// A weight past the budget stays in its file, held as the card's ([`crate::quant::stream`]: a chain writes it to the card
/// as it is used), the budget untouched; op by op the CPU multiplies it, as before.
#[test]
fn weights_beyond_the_budget_stay_in_their_file_and_still_compute() {
    let Ok(b) = WgpuBackend::new(Some(0)) else { return };
    let mut rng = Rng(7);
    let (rows, k) = (8, 256);
    let w = random_weights(GgmlType::Q4_K, rows, k, &mut rng);
    let qt = b.try_to_device_quant(QuantizedTensor::from_bytes_cpu(w.clone(), vec![rows, k], GgmlType::Q4_K), 0);
    assert!(qt.is_device() && b.filed() == (rows * 144) as u64);
    assert_eq!(b.usage().0, 0);
    let x: Vec<f32> = (0..k).map(|_| rng.unit()).collect();
    let y = b.linear_q(&Tensor::from_vec(x.clone(), vec![1, k]), &qt);
    let (want, mag) = reference(GgmlType::Q4_K, &w, rows, k, &x, 1);
    for i in 0..rows {
        assert!((y.data()[i] - want[i]).abs() <= 1e-4 * mag[i] + 1e-5);
    }
}

#[test]
fn usage_is_returned_when_weights_are_dropped() {
    let Some(b) = backend() else { return };
    let w = random_weights(GgmlType::Q8_0, 4, 64, &mut Rng(3));
    let qt = b.to_device_quant(QuantizedTensor::from_bytes_cpu(w, vec![4, 64], GgmlType::Q8_0));
    assert_eq!(b.usage().0, 4 * 2 * 34);
    drop(qt);
    assert_eq!(b.usage().0, 0);
}

#[test]
fn a_discrete_cards_default_budget_leaves_room() {
    use super::discrete_budget;
    const G: u64 = 1 << 30;
    assert_eq!(discrete_budget(32 * G), 28 * G);
    assert_eq!(discrete_budget(8 * G), 4 * G);
    assert_eq!(discrete_budget(6 * G), 3 * G);
    assert_eq!(discrete_budget(0), 0);
}

/// The Metal text of a kernel declares a temporary for each operand of a packed dot product, named after the operand:
/// a kernel that uses one operand in several of them was refused by Apple's compiler ("redefinition of ..."). On
/// Metal each goes through a function of its own. This holds what that rewriting must keep: the kernel is still one
/// naga takes, no dot product is left outside its function, and a kernel with none is not touched.
#[test]
fn a_kernels_packed_dot_products_go_through_a_function_of_their_own_for_metal() {
    use wgpu::naga;
    let valid = |text: &str| {
        let module = naga::front::wgsl::parse_str(text).unwrap_or_else(|e| panic!("WGSL: {}", e.emit_to_string(text)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap_or_else(|e| panic!("validation: {e:?}"));
        module
    };
    let calls = |text: &str, name: &str| text.matches(&format!("{name}(")).count();
    let mut seen = 0;
    for dtype in [GgmlType::Q4_0, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::Q8_0] {
        for (mr, subgroups) in [1u32, 2, 4].into_iter().flat_map(|mr| [(mr, false), (mr, true)]) {
            let Some(kernel) = crate::quant::shaders::rb_kernel_q8(dtype, crate::quant::shaders::rb_rows_q8(dtype, mr), mr, subgroups) else { continue };
            let before = calls(&kernel, "dot4I8Packed");
            assert!(before > 0, "{dtype:?} for {mr} tokens has no packed dot product: the test looks at the wrong kernel");
            let wrapped = packed_dots_wrapped(kernel.clone());
            assert_eq!(calls(&wrapped, "dot4I8Packed"), 1, "{dtype:?}, {mr}: one use is left, the function's own");
            assert_eq!(calls(&wrapped, "oaiy_dot4_i8"), before + 1, "{dtype:?}, {mr}: every use and the function's heading");
            let (was, is) = (valid(&kernel), valid(&wrapped));
            assert_eq!(is.functions.len(), was.functions.len() + 1, "{dtype:?}, {mr}: one function more");
            assert_eq!(workgroup_bytes(&wrapped), workgroup_bytes(&kernel), "{dtype:?}, {mr}: the workgroup's memory is as it was");
            seen += 1;
        }
    }
    assert!(seen >= 6, "only {seen} multi-token kernels were made");
    // The unsigned one, in a kernel of the same shape as the EXL3 ones' use of it.
    let unsigned = "@compute @workgroup_size(1) fn main() { let hx = 0x01020304u; let a = dot4U8Packed(hx, 0x01010101u); let b = dot4U8Packed(hx, 0x02020202u); _ = a + b; }".to_string();
    let wrapped = packed_dots_wrapped(unsigned);
    assert_eq!((calls(&wrapped, "dot4U8Packed"), calls(&wrapped, "oaiy_dot4_u8")), (1, 3));
    valid(&wrapped);
    // A kernel with neither is the text it was.
    let plain = "@compute @workgroup_size(1) fn main() { }".to_string();
    assert_eq!(packed_dots_wrapped(plain.clone()), plain);
}

/// A write of one component of a vector in the workgroup's memory, a thread each, races (WGSL lets it write the whole
/// vector, and Metal's compiler does: a Mac's tiles came out three quarters zeros). `lane_writes` finds one however it
/// is written, and the crate's tests ask it of every kernel they make; the prompt's kernels a test may not make (Q3_K's
/// int8 one) are asked here.
#[test]
fn no_kernel_writes_a_component_of_a_workgroup_vector() {
    let kernel = |body: &str| format!("@group(0) @binding(0) var<storage, read_write> out: array<f32>;\n{body}");
    for racing in [
        "var<workgroup> s: array<vec4<f32>, 64>;\n@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) t: u32) { s[t / 4u][t % 4u] = 1.0; workgroupBarrier(); out[t] = s[t / 4u].x; }",
        "var<workgroup> s: array<vec4<f32>, 64>;\n@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) t: u32) { if (t % 4u == 1u) { s[t / 4u].y = 1.0; } workgroupBarrier(); out[t] = s[0].y; }",
        "var<workgroup> s: array<array<vec2<u32>, 8>, 2>;\nfn put(i: u32) { s[i % 2u][i / 2u][i % 2u] += 1u; }\n@compute @workgroup_size(32) fn main(@builtin(local_invocation_index) t: u32) { put(t); workgroupBarrier(); out[t] = f32(s[0][0].x); }",
    ] {
        assert_eq!(lane_writes(&kernel(racing)), vec!["s".to_string()], "{racing}");
    }
    for apart in [
        // a whole vector a thread; scalars read four at a time; a thread's own vector's components
        "var<workgroup> s: array<vec4<f32>, 64>;\n@compute @workgroup_size(64) fn main(@builtin(local_invocation_index) t: u32) { s[t] = vec4<f32>(1.0); workgroupBarrier(); out[t] = s[t].x; }",
        "var<workgroup> s: array<f32, 256>;\n@compute @workgroup_size(256) fn main(@builtin(local_invocation_index) t: u32) { s[t] = 1.0; workgroupBarrier(); let b = t / 4u * 4u; out[t] = dot(vec4<f32>(s[b], s[b + 1u], s[b + 2u], s[b + 3u]), vec4<f32>(1.0)); }",
        "@compute @workgroup_size(64) fn main(@builtin(local_invocation_index) t: u32) { var v = vec4<f32>(0.0); v[t % 4u] = 1.0; out[t] = v.x; }",
    ] {
        assert!(lane_writes(&kernel(apart)).is_empty(), "{apart}");
    }
    let mut asked = 0;
    for dtype in [GgmlType::Q2_0, GgmlType::Q4_0, GgmlType::Q3_K, GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::Q8_0] {
        for kernel in [crate::quant::shaders::source_many(dtype), crate::quant::shaders::tiled_q8(dtype)].into_iter().flatten() {
            assert!(wgpu::naga::front::wgsl::parse_str(&kernel).is_ok(), "{dtype:?}'s prompt kernel parses");
            assert_eq!(lane_writes(&kernel), Vec::<String>::new(), "{dtype:?}'s prompt kernel");
            asked += 1;
        }
    }
    assert!(asked >= 8, "only {asked} prompt kernels were asked");
}

#[test]
fn fused_stream_apply_rmsnorm_and_q8_chain_kernels_match_reference() {
    use ggml_rs::chain::DeltaNet;
    let Some(b) = backend() else { return };
    let c = b.chain().expect("WebGPU exposes a DeviceChain");
    let mut rng = Rng(0x4242_1337_ABCD_EF01);
    let eps = 1e-6f32;

    // 1. `stream_apply_rmsnorm` parity with unfused `stream_apply` + `rmsnorm_streams` (rows=1 & rows=4, plus aliasing fallback).
    let (streams, d) = (4usize, 256usize);
    for rows in [1usize, 4] {
        let x0: Vec<f32> = (0..rows * streams * d).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let y0: Vec<f32> = (0..rows * d).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let post0: Vec<f32> = (0..rows * streams).map(|_| rng.unit() * 1.5 - 0.5).collect();
        let w0: Vec<f32> = (0..streams * d).map(|_| 0.5 + rng.unit()).collect();

        let (xf, xu, y, post, w, out_f, out_u) = (
            c.vec(x0.len()), c.vec(x0.len()), c.vec(y0.len()), c.vec(post0.len()), c.vec(w0.len()), c.vec(x0.len()), c.vec(x0.len()),
        );
        c.upload(&xf, &x0);
        c.upload(&xu, &x0);
        c.upload(&y, &y0);
        c.upload(&post, &post0);
        c.upload(&w, &w0);

        let mut rec = c.begin();
        rec.stream_apply_rmsnorm(&xf, &y, &post, &w, &out_f, rows, streams, d, eps);
        rec.stream_apply(&xu, &y, &post, rows, streams, d);
        rec.rmsnorm_streams(&xu, &w, &out_u, rows, streams, eps);
        rec.read(&xf);
        rec.read(&xu);
        rec.read(&out_f);
        rec.read(&out_u);
        let res = rec.finish();
        for i in 0..x0.len() {
            assert!((res[0][i] - res[1][i]).abs() < 1e-5, "rows={rows} x[{i}]: {} vs {}", res[0][i], res[1][i]);
            assert!((res[2][i] - res[3][i]).abs() < 1e-4, "rows={rows} out[{i}]: {} vs {}", res[2][i], res[3][i]);
        }
        // Aliasing fallback (`y == out`) must take the unfused path cleanly without conflicting storage usages.
        let (xa, yo) = (c.vec(x0.len()), c.vec(x0.len()));
        c.upload(&xa, &x0);
        let mut y_pad = vec![0f32; x0.len()];
        y_pad[..y0.len()].copy_from_slice(&y0);
        c.upload(&yo, &y_pad);
        let mut rec_a = c.begin();
        rec_a.stream_apply_rmsnorm(&xa, &yo, &post, &w, &yo, rows, streams, d, eps);
        rec_a.read(&yo);
        let got_a = rec_a.finish().pop().unwrap();
        for i in 0..x0.len() {
            assert!((got_a[i] - res[3][i]).abs() < 1e-4, "rows={rows} aliased out[{i}]: {} vs {}", got_a[i], res[3][i]);
        }
    }

    // 2. `mul_sigmoid` (+ cached Q8 via `MUL_SIGMOID_Q8_LANES`) followed by Q8_0 matmul matches CPU reference.
    {
        let (out_dim, k) = (64usize, 512usize);
        let w_bytes = random_weights(GgmlType::Q8_0, out_dim, k, &mut rng);
        let qt = b.to_device_quant(QuantizedTensor::from_bytes_cpu(w_bytes.clone(), vec![out_dim, k], GgmlType::Q8_0));
        let x0: Vec<f32> = (0..k).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let g0: Vec<f32> = (0..k).map(|_| rng.unit() * 4.0 - 2.0).collect();
        let (xv, gv, mid, yv) = (c.vec(k), c.vec(k), c.vec(k), c.vec(out_dim));
        c.upload(&xv, &x0);
        c.upload(&gv, &g0);
        let mut rec = c.begin();
        rec.keep_groups(true);
        rec.mul_sigmoid(&xv, &gv, &mid, k);
        rec.matmul_rows(&qt, &mid, &yv, 1);
        rec.read(&mid);
        rec.read(&yv);
        let got = rec.finish();
        let want_mid: Vec<f32> = x0.iter().zip(&g0).map(|(&x, &g)| x / (1.0 + (-g).exp())).collect();
        for i in 0..k {
            assert!((got[0][i] - want_mid[i]).abs() < 1e-5, "mul_sigmoid[{i}]: {} vs {}", got[0][i], want_mid[i]);
        }
        let (want_y, mag_y) = reference(GgmlType::Q8_0, &w_bytes, out_dim, k, &want_mid, 1);
        for i in 0..out_dim {
            let err = (got[1][i] - want_y[i]).abs();
            assert!(err <= 2e-2 * mag_y[i] + 1e-3, "mul_sigmoid->q8 matmul[{i}]: {} vs {} (mag {})", got[1][i], want_y[i], mag_y[i]);
        }
    }

    // 3. `delta_net` (`v_dim=128`, `DELTA_NET_NORM_SG_128_Q8`) rows=1 and rows=4 followed by Q8_0 matmul matches CPU reference of `out`.
    let (v_heads, k_heads, k_dim, v_dim) = (4usize, 2usize, 128usize, 128usize);
    let width = v_heads * v_dim;
    let conv_dim = 2 * k_heads * k_dim + width;
    let out_dim = 64usize;
    let w_bytes = random_weights(GgmlType::Q8_0, out_dim, width, &mut rng);
    let qt = b.to_device_quant(QuantizedTensor::from_bytes_cpu(w_bytes.clone(), vec![out_dim, width], GgmlType::Q8_0));
    for (rows, sigmoid_gate) in [(1usize, true), (4, true), (2, false)] {
        let conv0: Vec<f32> = (0..rows * conv_dim).map(|_| (rng.unit() * 2.0 - 1.0) * 0.5).collect();
        let z0: Vec<f32> = (0..rows * width).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let ba0: Vec<f32> = (0..rows * 2 * v_heads).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let ssm_a0: Vec<f32> = (0..v_heads).map(|_| -(0.2 + rng.unit())).collect();
        let dt0: Vec<f32> = (0..v_heads).map(|_| rng.unit() - 0.5).collect();
        let norm0: Vec<f32> = (0..v_dim).map(|_| 0.5 + rng.unit()).collect();
        let state0: Vec<f32> = (0..v_heads * k_dim * v_dim).map(|_| (rng.unit() * 2.0 - 1.0) * 0.05).collect();

        let (conv, z, ba, ssm_a, dt, norm, state, out, yv) = (
            c.vec(conv0.len()), c.vec(z0.len()), c.vec(ba0.len()), c.vec(ssm_a0.len()),
            c.vec(dt0.len()), c.vec(norm0.len()), c.vec(state0.len()), c.vec(rows * width), c.vec(rows * out_dim),
        );
        c.upload(&conv, &conv0);
        c.upload(&z, &z0);
        c.upload(&ba, &ba0);
        c.upload(&ssm_a, &ssm_a0);
        c.upload(&dt, &dt0);
        c.upload(&norm, &norm0);
        c.upload(&state, &state0);
        let mut rec = c.begin();
        rec.keep_groups(true);
        rec.delta_net(&conv, &z, &ba, &ssm_a, &dt, &norm, &state, &out, DeltaNet {
            rows, v_heads, k_heads, k_dim, v_dim, scale_q: 1.0 / (k_dim as f32).sqrt(), eps, sigmoid_gate,
        });
        rec.matmul_rows(&qt, &out, &yv, rows);
        rec.read(&out);
        rec.read(&yv);
        let got = rec.finish();
        assert!(got[0].iter().all(|v| v.is_finite()), "delta_net non-finite rows={rows} sig={sigmoid_gate}");
        let (want_y, mag_y) = reference(GgmlType::Q8_0, &w_bytes, out_dim, width, &got[0], rows);
        for i in 0..rows * out_dim {
            let err = (got[1][i] - want_y[i]).abs();
            assert!(err <= 2e-2 * mag_y[i] + 1e-3, "delta_net->q8 rows={rows} sig={sigmoid_gate} [{i}]: {} vs {} (mag {})", got[1][i], want_y[i], mag_y[i]);
        }
    }
}

#[test]
fn qsa_long_context_kernels_match_reference() {
    let Some(b) = backend() else { return };
    let c = b.chain().expect("WebGPU exposes a DeviceChain");
    let mut rng = Rng(0x715A_9001_CAFE_BEEF);
    let (ratio, d, rot, eps) = (4usize, 128usize, 64usize, 1e-6f32);

    // 1. Incremental `qsa_pool_norm_rope` (`0..17` then `17..64`) matches unfused `qsa_pool` + `rmsnorm_rows` + `rope_partial_rows`.
    let blocks = 64usize;
    let raw0: Vec<f32> = (0..blocks * ratio * d).map(|_| rng.unit() * 2.0 - 1.0).collect();
    let w0: Vec<f32> = (0..d).map(|_| 0.5 + rng.unit()).collect();
    let table0: Vec<f32> = (0..blocks)
        .flat_map(|blk| {
            let pos = (blk * ratio) as f32;
            (0..rot / 2).flat_map(move |k| {
                let (sn, cs) = (pos * 10_000_000.0f32.powf(-2.0 * k as f32 / rot as f32)).sin_cos();
                [sn, cs]
            })
        })
        .collect();
    let (raw, w, tbl, out_fused, tmp_pool, out_ref) = (
        c.vec(raw0.len()), c.vec(d), c.vec(table0.len()), c.vec(blocks * d), c.vec(blocks * d), c.vec(blocks * d),
    );
    c.upload(&raw, &raw0);
    c.upload(&w, &w0);
    c.upload(&tbl, &table0);
    let mut rec = c.begin();
    rec.qsa_pool_norm_rope(&raw, &w, &tbl, &out_fused, 0, 17, ratio, d, rot, eps);
    rec.qsa_pool_norm_rope(&raw, &w, &tbl, &out_fused, 17, blocks, ratio, d, rot, eps);
    rec.qsa_pool(&raw, &tmp_pool, blocks, ratio, d);
    rec.rmsnorm_rows(&tmp_pool, &w, &out_ref, blocks, eps);
    rec.rope_partial_rows(&out_ref, blocks, 1, d, rot, &tbl);
    rec.read(&out_fused);
    rec.read(&out_ref);
    let res = rec.finish();
    for i in 0..blocks * d {
        assert!((res[0][i] - res[1][i]).abs() < 1e-4, "qsa_pool_norm_rope[{i}]: {} vs {}", res[0][i], res[1][i]);
    }

    // 2. Subgroup-coalesced `qsa_scores` (both rtile=1 and rtile=4) matches CPU reference.
    let (heads, nb, scale) = (4usize, 300usize, 1.0 / (d as f32).sqrt());
    let pooled0: Vec<f32> = (0..nb * d).map(|_| rng.unit() * 2.0 - 1.0).collect();
    let pv = c.vec(pooled0.len());
    c.upload(&pv, &pooled0);
    for (rows, first) in [(1usize, 1199usize), (3, 1190), (4, 1180), (11, 1150)] {
        let q0: Vec<f32> = (0..rows * heads * d).map(|_| rng.unit() * 2.0 - 1.0).collect();
        let (qv, sv) = (c.vec(q0.len()), c.vec(rows * nb));
        c.upload(&qv, &q0);
        let mut r = c.begin();
        r.qsa_scores(&qv, &pv, &sv, rows, heads, d, nb, first, ratio, scale);
        r.read(&sv);
        let got = r.finish().pop().unwrap();
        for row in 0..rows {
            let vis = (first + row + 1) / ratio;
            for j in 0..nb {
                let g = got[row * nb + j];
                if j >= vis {
                    assert!(g.is_infinite() && g.is_sign_negative(), "rows={rows} r={row} j={j} expected -inf got {g}");
                } else {
                    let mut sum = 0.0f64;
                    for h in 0..heads {
                        let mut dot = 0.0f64;
                        for k in 0..d {
                            dot += q0[(row * heads + h) * d + k] as f64 * pooled0[j * d + k] as f64;
                        }
                        if dot > 0.0 {
                            sum += dot;
                        }
                    }
                    let want = (sum * scale as f64) as f32;
                    assert!((g - want).abs() < 2e-3, "qsa_scores rows={rows} r={row} j={j}: {g} vs {want}");
                }
            }
        }
    }

    // 3. `QSA_SELECT_RADIX` (`nb > 1024` and `nb > 4096`) matches exact CPU top-k ascending with ties broken by lower index.
    for (nb_sel, keep, first) in [(1500usize, 512usize, 5999usize), (5000usize, 512usize, 19999usize), (1500usize, 512usize, 400usize)] {
        let rows = 3usize;
        let mut sc = vec![0.0f32; rows * nb_sel];
        for row in 0..rows {
            for j in 0..nb_sel {
                sc[row * nb_sel + j] = if j % 17 == 0 {
                    0.42 // dense exact ties across the boundary
                } else if j % 29 == 0 {
                    -(rng.unit() * 5.0)
                } else if j % 53 == 0 {
                    f32::NEG_INFINITY
                } else {
                    rng.unit() * 4.0 - 1.0
                };
            }
        }
        let (sv, lv) = (c.vec(sc.len()), c.vec(rows * keep));
        c.upload(&sv, &sc);
        let mut r = c.begin();
        r.qsa_select(&sv, &lv, rows, nb_sel, first, ratio, keep);
        r.read(&lv);
        let got_f = r.finish().pop().unwrap();
        let got: Vec<u32> = got_f.into_iter().map(f32::to_bits).collect();
        for row in 0..rows {
            let vis = ((first + row + 1) / ratio).min(nb_sel);
            let count = vis.min(keep);
            let key_of = |f: f32| {
                let u = f.to_bits();
                if (u >> 31) == 1 { !u } else { u | 0x8000_0000 }
            };
            let mut order: Vec<usize> = (0..vis).collect();
            order.sort_by(|&a, &b| key_of(sc[row * nb_sel + b]).cmp(&key_of(sc[row * nb_sel + a])).then(a.cmp(&b)));
            order.truncate(count);
            order.sort_unstable();
            let want: Vec<u32> = order.into_iter().map(|v| v as u32).collect();
            assert_eq!(&got[row * keep..row * keep + count], &want[..], "qsa_select nb={nb_sel} first={first} row={row}");
        }
    }

    // 4. `qsa_attention` coop path (with compact coop output buffer) matches `qsa_attention_f32`.
    let (rows, n_h, n_kv, hd, first, keep) = (32usize, 16usize, 2usize, 256usize, 1024usize, 16usize);
    let kv_len = first + rows;
    let q_att: Vec<f32> = (0..rows * n_h * hd).map(|_| (rng.unit() * 2.0 - 1.0) * 0.2).collect();
    let kv_att: Vec<f32> = (0..kv_len * 2 * n_kv * hd).map(|_| (rng.unit() * 2.0 - 1.0) * 0.2).collect();
    // Pick blocks only in the very first tile (0..15) and very last tile, leaving middle 128-key tiles masked out.
    let mut list_u32 = vec![0u32; rows * keep];
    for row in 0..rows {
        let base = row * keep;
        for j in 0..8 { list_u32[base + j] = j as u32; }
        for j in 8..16 { list_u32[base + j] = (224 + j) as u32; }
    }
    let list_f32: Vec<f32> = list_u32.into_iter().map(f32::from_bits).collect();
    let out_len_coop = c.qsa_attention_out_len(rows, n_h, hd, keep, ratio);
    let out_len_f32 = rows * n_h * hd + rows * n_h * (keep * ratio + ratio).div_ceil(256) * (hd + 2);
    let (qv, kvv, lv, oc, of) = (c.vec(q_att.len()), c.vec(kv_att.len()), c.vec(list_f32.len()), c.vec(out_len_coop), c.vec(out_len_f32));
    c.upload(&qv, &q_att);
    c.upload(&kvv, &kv_att);
    c.upload(&lv, &list_f32);
    let att_scale = 1.0 / (hd as f32).sqrt();
    let mut r1 = c.begin();
    r1.qsa_attention(&qv, &kvv, &lv, &oc, rows, n_h, n_kv, hd, first, ratio, keep, att_scale);
    r1.read_range(&oc, 0, rows * n_h * hd);
    let got_coop = r1.finish().pop().unwrap();
    let mut r2 = crate::chain::Recorder::new(&b);
    r2.qsa_attention_f32(&qv, &kvv, &lv, &of, rows, n_h, n_kv, hd, first, ratio, keep, att_scale);
    use ggml_rs::ChainRecorder;
    r2.read_range(&of, 0, rows * n_h * hd);
    let got_f32 = Box::new(r2).finish().pop().unwrap();
    for i in 0..rows * n_h * hd {
        assert!((got_coop[i] - got_f32[i]).abs() < 1e-2, "qsa_attention coop skip[{i}]: {} vs {}", got_coop[i], got_f32[i]);
    }
}

#[test]
fn matmul_rows_ranged_q8_handles_large_activations_without_f16_overflow() {
    let Ok(b) = crate::WgpuBackend::new(None) else { return };
    use ggml_rs::{Backend, DeviceChain, QuantizedTensor};
    let (m, n, k) = (64usize, 128usize, 512usize);
    // All weights +1.0 encoded as Q8_0 (scale f16 = 1.0/127.0, quants = 127) -> dot product per row is ~512 * 10000 = 5.12e6,
    // which overflows f16 partial-sum accumulators (`coop_tiled`) even after scaling x down to 16,384,
    // while f32-accumulating `coop_tiled_split` produces the exact finite result.
    let blocks = n * (k / 32);
    let mut bytes = Vec::with_capacity(blocks * 34);
    let d_bits = half::f16::from_f32(1.0 / 127.0).to_le_bytes();
    for _ in 0..blocks {
        bytes.extend_from_slice(&d_bits);
        bytes.extend_from_slice(&[127u8; 32]);
    }
    let w = b.to_device_quant(QuantizedTensor::from_bytes_cpu(bytes, vec![n, k], ggml_quants::GgmlType::Q8_0));
    let x_host = vec![10_000.0f32; m * k];
    let x = b.vec(x_host.len());
    let y = b.vec(m * n);
    DeviceChain::upload(&b, &x, &x_host);
    let mut rec = b.begin();
    rec.matmul_rows_ranged(&w, &x, &y, m);
    rec.read(&y);
    let got = rec.finish().pop().unwrap();
    let expected = (k as f32) * 10_000.0;
    for (i, &v) in got.iter().enumerate() {
        assert!(v.is_finite(), "non-finite ranged matmul output at {i}: {v}");
        assert!((v - expected).abs() / expected < 2e-2, "mismatch at {i}: {v} vs {expected}");
    }
}
