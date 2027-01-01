//! SIMD-accelerated F32 dot product and 4-row batched matrix-vector product.
//!
//! Uses runtime CPU feature detection (`AVX-512F + FMA` -> `AVX2 + FMA` -> portable 8-lane)
//! so binaries built without `-C target-cpu=native` still get full 16-wide / 8-wide FMA throughput
//! on dense F32 layers (routers, controllers, relative bias tables, attention Q·K dots).

use std::sync::OnceLock;

#[derive(Clone, Copy)]
enum SimdLevel {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Portable,
}

#[inline]
fn simd_level() -> SimdLevel {
    static LEVEL: OnceLock<SimdLevel> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            // (every CPU with AVX-512 but the first has the other two; with them the compiler uses all 32 registers)
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512vl")
            {
                return SimdLevel::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return SimdLevel::Avx2;
            }
        }
        SimdLevel::Portable
    })
}

/// Fused SIMD dot product of two equal-length `f32` slices.
#[inline]
pub fn dot_fast(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "f32_dot::dot_fast: length mismatch");
    match simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => {
            // SAFETY: avx512f, dq and vl verified by simd_level(), lengths asserted equal above.
            unsafe { avx512::dot(a, b) }
        }
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => {
            // SAFETY: avx2 + fma verified by simd_level(), lengths asserted equal above.
            unsafe { avx2::dot(a, b) }
        }
        SimdLevel::Portable => dot_portable(a, b),
    }
}

/// Fused SIMD matrix-vector product `out[r] = dot(w[r], x)` for `[n_rows, k]` row-major `w`.
///
/// Batches 4 output rows per `x` load on AVX-512 (2 rows on AVX2) to maximize FMA utilization.
#[inline]
pub fn dot_rows_fast(w: &[f32], x: &[f32], n_rows: usize, k: usize, out: &mut [f32]) {
    assert_eq!(n_rows.checked_mul(k), Some(w.len()), "f32_dot::dot_rows_fast: w length mismatch");
    assert_eq!(x.len(), k, "f32_dot::dot_rows_fast: x length mismatch");
    assert_eq!(out.len(), n_rows, "f32_dot::dot_rows_fast: out length mismatch");
    match simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => {
            // SAFETY: avx512f, dq and vl verified by simd_level(), all dimensions asserted above.
            unsafe { avx512::dot_rows(w, x, n_rows, k, out) }
        }
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => {
            // SAFETY: avx2 + fma verified by simd_level(), all dimensions asserted above.
            unsafe { avx2::dot_rows(w, x, n_rows, k, out) }
        }
        SimdLevel::Portable => dot_rows_portable(w, x, n_rows, k, out),
    }
}

/// `out[r * m + v] = dot(w[r], x[v])` for `n` rows `w` and `m` vectors `x`, each of `k`: what [`dot_rows_fast`] gives of
/// each vector, to the bit, several vectors to a pass over the rows. (A core adds more products at once than one
/// vector's sums keep it busy with, and the rows are read once for four vectors.)
pub fn dot_tile_fast(w: &[f32], x: &[f32], n: usize, m: usize, k: usize, out: &mut [f32]) {
    assert_eq!(n.checked_mul(k), Some(w.len()), "f32_dot::dot_tile_fast: w length mismatch");
    assert_eq!(m.checked_mul(k), Some(x.len()), "f32_dot::dot_tile_fast: x length mismatch");
    assert_eq!(n.checked_mul(m), Some(out.len()), "f32_dot::dot_tile_fast: out length mismatch");
    if m == 1 {
        return dot_rows_fast(w, x, n, k, out);
    }
    // the rows `dot_rows_fast` sums as a group, and with four vectors each
    let rows = match simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => 4,
        _ => 2,
    };
    let (whole_rows, whole_vectors) = (n / rows * rows, m / 4 * 4);
    let mut sums = [0.0f32; 16];
    for v in (0..whole_vectors).step_by(4) {
        for r in (0..whole_rows).step_by(rows) {
            let (wr, xv) = (&w[r * k..(r + rows) * k], &x[v * k..(v + 4) * k]);
            match simd_level() {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: avx512f, dq and vl verified by simd_level(), `wr` and `xv` are four rows of `k` each.
                SimdLevel::Avx512 => unsafe { avx512::tile(wr, xv, k, &mut sums) },
                #[cfg(target_arch = "x86_64")]
                // SAFETY: avx2 + fma verified by simd_level(), `wr` is two rows of `k` and `xv` four.
                SimdLevel::Avx2 => unsafe { avx2::tile(wr, xv, k, &mut sums) },
                SimdLevel::Portable => tile_portable(wr, xv, k, &mut sums),
            }
            for i in 0..rows {
                out[(r + i) * m + v..(r + i) * m + v + 4].copy_from_slice(&sums[i * 4..i * 4 + 4]);
            }
        }
    }
    // what is left of the vectors, and of the rows
    let mut one = [0.0f32; 4];
    for v in 0..m {
        let (xv, from) = (&x[v * k..(v + 1) * k], if v < whole_vectors { whole_rows } else { 0 });
        for r in (from..n).step_by(rows) {
            let h = rows.min(n - r);
            dot_rows_fast(&w[r * k..(r + h) * k], xv, h, k, &mut one[..h]);
            for i in 0..h {
                out[(r + i) * m + v] = one[i];
            }
        }
    }
}

/// Weighted accumulate `dst[i] += weight * src[i]` using SIMD.
#[inline]
pub fn axpy_fast(dst: &mut [f32], src: &[f32], weight: f32) {
    assert_eq!(dst.len(), src.len(), "f32_dot::axpy_fast: length mismatch");
    match simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => {
            // SAFETY: avx512f, dq and vl verified by simd_level(), lengths asserted equal above.
            unsafe { avx512::axpy(dst, src, weight) }
        }
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => {
            // SAFETY: avx2 + fma verified by simd_level(), lengths asserted equal above.
            unsafe { avx2::axpy(dst, src, weight) }
        }
        SimdLevel::Portable => {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += weight * s;
            }
        }
    }
}

fn dot_portable(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let chunks = n / 8;
    let mut acc = [0.0f32; 8];
    for c in 0..chunks {
        let base = c * 8;
        let aa = &a[base..base + 8];
        let bb = &b[base..base + 8];
        for j in 0..8 {
            acc[j] = madd(aa[j], bb[j], acc[j]);
        }
    }
    let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for i in chunks * 8..n {
        sum += a[i] * b[i];
    }
    sum
}

/// Two rows with four vectors, each sum as [`dot_portable`] makes it.
fn tile_portable(w: &[f32], x: &[f32], k: usize, sums: &mut [f32; 16]) {
    let (w0, w1) = w.split_at(k);
    let (x0, x1, x2, x3) = (&x[..k], &x[k..2 * k], &x[2 * k..3 * k], &x[3 * k..4 * k]);
    let mut acc = [[0.0f32; 8]; 8];
    let whole = k / 8 * 8;
    for at in (0..whole).step_by(8) {
        let eight = |s: &[f32]| -> [f32; 8] { s[at..at + 8].try_into().unwrap() };
        let (a, b) = (eight(w0), eight(w1));
        for (i, xv) in [eight(x0), eight(x1), eight(x2), eight(x3)].iter().enumerate() {
            for j in 0..8 {
                acc[i][j] = madd(a[j], xv[j], acc[i][j]);
            }
            for j in 0..8 {
                acc[4 + i][j] = madd(b[j], xv[j], acc[4 + i][j]);
            }
        }
    }
    for (i, acc) in acc.iter().enumerate() {
        let (wr, xv) = (if i < 4 { w0 } else { w1 }, [x0, x1, x2, x3][i % 4]);
        let mut sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        for l in whole..k {
            sum += wr[l] * xv[l];
        }
        sums[i] = sum;
    }
}

/// `a * b + c`: one instruction on every 64-bit ARM, two elsewhere (an x86 build for any CPU would call a function).
#[inline(always)]
fn madd(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_arch = "aarch64") { a.mul_add(b, c) } else { c + a * b }
}

fn dot_rows_portable(w: &[f32], x: &[f32], n_rows: usize, k: usize, out: &mut [f32]) {
    for r in 0..n_rows {
        out[r] = dot_portable(&w[r * k..(r + 1) * k], x);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum512(v: __m512) -> f32 {
        let lo = _mm512_castps512_ps256(v);
        let hi = _mm512_extractf32x8_ps(v, 1);
        let sum256 = _mm256_add_ps(lo, hi);
        let lo128 = _mm256_castps256_ps128(sum256);
        let hi128 = _mm256_extractf128_ps(sum256, 1);
        let sum128 = _mm_add_ps(lo128, hi128);
        let shuf = _mm_movehdup_ps(sum128);
        let sums = _mm_add_ps(sum128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    /// # Safety
    /// Caller must guarantee `avx512f`, `avx512dq`, `avx512vl` and `a.len() == b.len()`.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i + 64 <= n {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i + 16)), _mm512_loadu_ps(bp.add(i + 16)), a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i + 32)), _mm512_loadu_ps(bp.add(i + 32)), a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i + 48)), _mm512_loadu_ps(bp.add(i + 48)), a3);
            i += 64;
        }
        while i + 16 <= n {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), a0);
            i += 16;
        }
        let mut sum = hsum512(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }

    /// # Safety
    /// Caller must guarantee `avx512f`, `avx512dq`, `avx512vl` and valid slice dimensions.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn dot_rows(w: &[f32], x: &[f32], n_rows: usize, k: usize, out: &mut [f32]) {
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        let mut r = 0usize;
        while r + 4 <= n_rows {
            let p0 = wp.add(r * k);
            let p1 = p0.add(k);
            let p2 = p1.add(k);
            let p3 = p2.add(k);
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 16 <= k {
                let xv = _mm512_loadu_ps(xp.add(i));
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(p0.add(i)), xv, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(p1.add(i)), xv, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(p2.add(i)), xv, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(p3.add(i)), xv, a3);
                i += 16;
            }
            let mut s0 = hsum512(a0);
            let mut s1 = hsum512(a1);
            let mut s2 = hsum512(a2);
            let mut s3 = hsum512(a3);
            while i < k {
                let xv = *xp.add(i);
                s0 += *p0.add(i) * xv;
                s1 += *p1.add(i) * xv;
                s2 += *p2.add(i) * xv;
                s3 += *p3.add(i) * xv;
                i += 1;
            }
            out[r] = s0;
            out[r + 1] = s1;
            out[r + 2] = s2;
            out[r + 3] = s3;
            r += 4;
        }
        while r < n_rows {
            out[r] = dot(&w[r * k..(r + 1) * k], x);
            r += 1;
        }
    }

    /// Four rows with four vectors, each of the 16 sums as [`dot_rows`] makes it.
    ///
    /// # Safety
    /// Caller must guarantee `avx512f`, `avx512dq`, `avx512vl`, and `w` and `x` of `4 * k` each.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn tile(w: &[f32], x: &[f32], k: usize, sums: &mut [f32; 16]) {
        let (wp, xp) = (w.as_ptr(), x.as_ptr());
        // (each sum a variable of its own: in an array they stayed in memory, at half the speed)
        let z = _mm512_setzero_ps();
        let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
        let (mut b0, mut b1, mut b2, mut b3) = (z, z, z, z);
        let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
        let (mut d0, mut d1, mut d2, mut d3) = (z, z, z, z);
        let (w1, w2, w3) = (wp.add(k), wp.add(2 * k), wp.add(3 * k));
        let (x1, x2, x3) = (xp.add(k), xp.add(2 * k), xp.add(3 * k));
        let mut i = 0usize;
        while i + 16 <= k {
            let (p, q, r, s) = (_mm512_loadu_ps(xp.add(i)), _mm512_loadu_ps(x1.add(i)), _mm512_loadu_ps(x2.add(i)), _mm512_loadu_ps(x3.add(i)));
            let w = _mm512_loadu_ps(wp.add(i));
            a0 = _mm512_fmadd_ps(w, p, a0);
            a1 = _mm512_fmadd_ps(w, q, a1);
            a2 = _mm512_fmadd_ps(w, r, a2);
            a3 = _mm512_fmadd_ps(w, s, a3);
            let w = _mm512_loadu_ps(w1.add(i));
            b0 = _mm512_fmadd_ps(w, p, b0);
            b1 = _mm512_fmadd_ps(w, q, b1);
            b2 = _mm512_fmadd_ps(w, r, b2);
            b3 = _mm512_fmadd_ps(w, s, b3);
            let w = _mm512_loadu_ps(w2.add(i));
            c0 = _mm512_fmadd_ps(w, p, c0);
            c1 = _mm512_fmadd_ps(w, q, c1);
            c2 = _mm512_fmadd_ps(w, r, c2);
            c3 = _mm512_fmadd_ps(w, s, c3);
            let w = _mm512_loadu_ps(w3.add(i));
            d0 = _mm512_fmadd_ps(w, p, d0);
            d1 = _mm512_fmadd_ps(w, q, d1);
            d2 = _mm512_fmadd_ps(w, r, d2);
            d3 = _mm512_fmadd_ps(w, s, d3);
            i += 16;
        }
        let acc = [a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3];
        for (j, s) in sums.iter_mut().enumerate() {
            *s = hsum512(acc[j]);
            for l in i..k {
                *s += *wp.add(j / 4 * k + l) * *xp.add(j % 4 * k + l);
            }
        }
    }

    /// # Safety
    /// Caller must guarantee `avx512f`, `avx512dq`, `avx512vl` and `dst.len() == src.len()`.
    #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
    pub unsafe fn axpy(dst: &mut [f32], src: &[f32], weight: f32) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let vw = _mm512_set1_ps(weight);
        let mut i = 0usize;
        while i + 16 <= n {
            let d = _mm512_loadu_ps(dp.add(i));
            let s = _mm512_loadu_ps(sp.add(i));
            _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(s, vw, d));
            i += 16;
        }
        while i < n {
            *dp.add(i) += *sp.add(i) * weight;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s);
        let sums = _mm_add_ps(s, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }

    /// # Safety
    /// Caller must guarantee `avx2`, `fma`, and `a.len() == b.len()`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut a2 = _mm256_setzero_ps();
        let mut a3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 16)), _mm256_loadu_ps(bp.add(i + 16)), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 24)), _mm256_loadu_ps(bp.add(i + 24)), a3);
            i += 32;
        }
        while i + 8 <= n {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), a0);
            i += 8;
        }
        let mut sum = hsum256(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        while i < n {
            sum += *ap.add(i) * *bp.add(i);
            i += 1;
        }
        sum
    }

    /// # Safety
    /// Caller must guarantee `avx2`, `fma`, and valid slice dimensions.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_rows(w: &[f32], x: &[f32], n_rows: usize, k: usize, out: &mut [f32]) {
        let wp = w.as_ptr();
        let xp = x.as_ptr();
        let mut r = 0usize;
        while r + 2 <= n_rows {
            let p0 = wp.add(r * k);
            let p1 = p0.add(k);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut i = 0usize;
            while i + 8 <= k {
                let xv = _mm256_loadu_ps(xp.add(i));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0.add(i)), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i)), xv, a1);
                i += 8;
            }
            let mut s0 = hsum256(a0);
            let mut s1 = hsum256(a1);
            while i < k {
                let xv = *xp.add(i);
                s0 += *p0.add(i) * xv;
                s1 += *p1.add(i) * xv;
                i += 1;
            }
            out[r] = s0;
            out[r + 1] = s1;
            r += 2;
        }
        if r < n_rows {
            out[r] = dot(&w[r * k..(r + 1) * k], x);
        }
    }

    /// Two rows with four vectors, each of the 8 sums as [`dot_rows`] makes it.
    ///
    /// # Safety
    /// Caller must guarantee `avx2`, `fma`, `w` of `2 * k` and `x` of `4 * k`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn tile(w: &[f32], x: &[f32], k: usize, sums: &mut [f32; 16]) {
        let (wp, xp) = (w.as_ptr(), x.as_ptr());
        let mut acc = [_mm256_setzero_ps(); 8];
        let mut i = 0usize;
        while i + 8 <= k {
            let (w0, w1) = (_mm256_loadu_ps(wp.add(i)), _mm256_loadu_ps(wp.add(k + i)));
            for v in 0..4 {
                let xv = _mm256_loadu_ps(xp.add(v * k + i));
                acc[v] = _mm256_fmadd_ps(w0, xv, acc[v]);
                acc[4 + v] = _mm256_fmadd_ps(w1, xv, acc[4 + v]);
            }
            i += 8;
        }
        for (j, a) in acc.iter().enumerate() {
            sums[j] = hsum256(*a);
            for l in i..k {
                sums[j] += *wp.add(j / 4 * k + l) * *xp.add(j % 4 * k + l);
            }
        }
    }

    /// # Safety
    /// Caller must guarantee `avx2`, `fma`, and `dst.len() == src.len()`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy(dst: &mut [f32], src: &[f32], weight: f32) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let vw = _mm256_set1_ps(weight);
        let mut i = 0usize;
        while i + 8 <= n {
            let d = _mm256_loadu_ps(dp.add(i));
            let s = _mm256_loadu_ps(sp.add(i));
            _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(s, vw, d));
            i += 8;
        }
        while i < n {
            *dp.add(i) += *sp.add(i) * weight;
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_dot_and_axpy_match_reference() {
        for &(n_rows, k) in &[(1, 16), (3, 19), (5, 64), (7, 131), (17, 2304)] {
            let w: Vec<f32> = (0..n_rows * k)
                .map(|i: usize| ((i.wrapping_mul(37) % 101) as f32 - 50.0) * 0.03)
                .collect();
            let x: Vec<f32> = (0..k)
                .map(|i: usize| ((i.wrapping_mul(53) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let mut got = vec![0.0f32; n_rows];
            dot_rows_fast(&w, &x, n_rows, k, &mut got);
            for r in 0..n_rows {
                let want = w[r * k..(r + 1) * k]
                    .iter()
                    .zip(&x)
                    .map(|(a, b)| (*a as f64) * (*b as f64))
                    .sum::<f64>() as f32;
                let single = dot_fast(&w[r * k..(r + 1) * k], &x);
                let tol = want.abs() * 1e-4 + 1e-4;
                assert!((got[r] - want).abs() <= tol, "rows r={r}: {} vs {want}", got[r]);
                assert!((single - want).abs() <= tol, "single r={r}: {single} vs {want}");
            }
            let mut dst = x.clone();
            axpy_fast(&mut dst, &w[..k], 0.75);
            for i in 0..k {
                let want = x[i] + 0.75 * w[i];
                assert!((dst[i] - want).abs() < 1e-5);
            }
        }
    }

    #[test]
    #[should_panic(expected = "w length mismatch")]
    fn dot_rows_fast_rejects_overflowing_dims() {
        let x = [0.0f32; 2];
        dot_rows_fast(&[], &x, 1usize << (usize::BITS - 1), 2, &mut []);
    }

    /// Several vectors at once give each vector's sums to the bit, whatever is left over of the rows, the vectors and the
    /// row's length; the kernels for narrower CPUs too, on one that has wider.
    #[test]
    fn a_tile_is_its_vectors_one_by_one() {
        let mut s = 0x9E37_79B9u32;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            s as f32 / u32::MAX as f32 - 0.5
        };
        for (n, m, k) in [(1, 2, 16), (4, 4, 64), (7, 9, 77), (8, 5, 256), (13, 4, 31), (16, 64, 128)] {
            let w: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let x: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let (mut tile, mut one) = (vec![0.0f32; n * m], vec![0.0f32; n]);
            dot_tile_fast(&w, &x, n, m, k, &mut tile);
            for v in 0..m {
                dot_rows_fast(&w, &x[v * k..(v + 1) * k], n, k, &mut one);
                assert!((0..n).all(|r| tile[r * m + v].to_bits() == one[r].to_bits()), "{n} rows, {m} vectors of {k}, vector {v}");
            }
            if n >= 2 && m >= 4 {
                let mut sums = [0.0f32; 16];
                tile_portable(&w[..2 * k], &x[..4 * k], k, &mut sums);
                assert!((0..8).all(|i| sums[i].to_bits() == dot_portable(&w[i / 4 * k..][..k], &x[i % 4 * k..][..k]).to_bits()), "portable, {k}");
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    let mut two = [0.0f32; 2];
                    // SAFETY: the CPU has both, and the slices are two rows and four vectors of `k`.
                    unsafe { avx2::tile(&w[..2 * k], &x[..4 * k], k, &mut sums) };
                    for v in 0..4 {
                        // SAFETY: as above, one vector of `k`.
                        unsafe { avx2::dot_rows(&w[..2 * k], &x[v * k..(v + 1) * k], 2, k, &mut two) };
                        assert!((0..2).all(|r| sums[r * 4 + v].to_bits() == two[r].to_bits()), "avx2, {k}, vector {v}");
                    }
                }
            }
        }
    }
}
