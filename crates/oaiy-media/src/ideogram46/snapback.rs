//! Pure-Rust implementation of Ideogram 4.6's `diff_snapback` post-processor
//! (matching `diffusers/pipelines/ideogram4_6/snapback.py`).
//!
//! Restores pixels of an edited image that did not meaningfully change relative to the
//! reference image, with Gaussian-smoothed L1 change detection, exact Euclidean distance
//! transform feathering, smoothstep blending, and CIE L*a*b* border-ring shade matching.

use image::{imageops::FilterType, DynamicImage, RgbImage};

pub const CHANGE_THRESHOLD: f32 = 15.0;
pub const BLUR: f32 = 8.0;
pub const FEATHER: f32 = 60.0;

#[derive(Clone, Copy, Debug)]
pub struct SnapbackParams {
    pub change_thr: f32,
    pub blur: f32,
    pub feather: f32,
    pub shade_match: bool,
}

impl Default for SnapbackParams {
    fn default() -> Self {
        Self {
            change_thr: CHANGE_THRESHOLD,
            blur: BLUR,
            feather: FEATHER,
            shade_match: true,
        }
    }
}

/// Restore pixels of `output` that did not change relative to `reference`.
pub fn diff_snapback(output: &RgbImage, reference: &RgbImage, params: SnapbackParams) -> RgbImage {
    let (w, h) = (output.width() as usize, output.height() as usize);
    if w == 0 || h == 0 {
        return output.clone();
    }
    let ref_resized;
    let ref_img: &RgbImage = if reference.width() as usize == w && reference.height() as usize == h {
        reference
    } else {
        ref_resized = DynamicImage::ImageRgb8(reference.clone())
            .resize_exact(w as u32, h as u32, FilterType::Lanczos3)
            .to_rgb8();
        &ref_resized
    };

    let n = w * h;
    let out_raw = output.as_raw();
    let ref_raw = ref_img.as_raw();

    // Mean absolute RGB difference per pixel (0..255 scale).
    let mut diff = vec![0.0f32; n];
    for i in 0..n {
        let dr = (out_raw[i * 3] as f32 - ref_raw[i * 3] as f32).abs();
        let dg = (out_raw[i * 3 + 1] as f32 - ref_raw[i * 3 + 1] as f32).abs();
        let db = (out_raw[i * 3 + 2] as f32 - ref_raw[i * 3 + 2] as f32).abs();
        diff[i] = (dr + dg + db) * (1.0 / 3.0);
    }

    if params.blur > 0.0 {
        diff = gaussian_blur_2d(&diff, w, h, params.blur);
    }

    let mut core = vec![false; n];
    let mut any_core = false;
    for i in 0..n {
        if diff[i] >= params.change_thr {
            core[i] = true;
            any_core = true;
        }
    }

    if !any_core {
        // Nothing changed above threshold: restore reference exactly.
        return ref_img.clone();
    }

    let dist = if params.feather > 0.0 || params.shade_match {
        euclidean_distance_transform(&core, w, h)
    } else {
        Vec::new()
    };

    let mut alpha = vec![0.0f32; n];
    if params.feather > 0.0 {
        let inv_f = 1.0 / params.feather;
        for i in 0..n {
            let a = (1.0 - dist[i] * inv_f).clamp(0.0, 1.0);
            alpha[i] = a * a * (3.0 - 2.0 * a);
        }
    } else {
        for i in 0..n {
            alpha[i] = if core[i] { 1.0 } else { 0.0 };
        }
    }

    // Optional CIE L*a*b* shade matching computed over the elliptical ring of radius `round(feather)`
    // immediately surrounding the changed `core` region.
    let mut out_rgb: Vec<f32> = out_raw.iter().map(|&v| v as f32).collect();
    if params.shade_match {
        let ring_r = params.feather.round().max(1.0);
        let mut ring_count = 0usize;
        let mut sum_dl = 0.0f64;
        let mut sum_da = 0.0f64;
        let mut sum_db = 0.0f64;
        for i in 0..n {
            if !core[i] && dist[i] <= ring_r {
                let (ol, oa, ob) = srgb_u8_to_lab(out_raw[i * 3], out_raw[i * 3 + 1], out_raw[i * 3 + 2]);
                let (rl, ra, rb) = srgb_u8_to_lab(ref_raw[i * 3], ref_raw[i * 3 + 1], ref_raw[i * 3 + 2]);
                sum_dl += (rl - ol) as f64;
                sum_da += (ra - oa) as f64;
                sum_db += (rb - ob) as f64;
                ring_count += 1;
            }
        }
        if ring_count > 50 {
            let dl = (sum_dl / ring_count as f64) as f32;
            let da = (sum_da / ring_count as f64) as f32;
            let db = (sum_db / ring_count as f64) as f32;
            for i in 0..n {
                let (l, a, b) = srgb_u8_to_lab(out_raw[i * 3], out_raw[i * 3 + 1], out_raw[i * 3 + 2]);
                let (r, g, bl) = lab_to_srgb_u8(l + dl, a + da, b + db);
                out_rgb[i * 3] = r as f32;
                out_rgb[i * 3 + 1] = g as f32;
                out_rgb[i * 3 + 2] = bl as f32;
            }
        }
    }

    let mut res = vec![0u8; n * 3];
    for i in 0..n {
        let a = alpha[i];
        let inv = 1.0 - a;
        for c in 0..3 {
            let v = ref_raw[i * 3 + c] as f32 * inv + out_rgb[i * 3 + c] * a;
            res[i * 3 + c] = v.clamp(0.0, 255.0) as u8;
        }
    }
    RgbImage::from_raw(w as u32, h as u32, res).expect("snapback RGB buffer size matches dimensions")
}

/// Reflect-101 border indexing matching OpenCV's default `BORDER_REFLECT_101`.
#[inline]
fn reflect_101(mut i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let last = (len - 1) as isize;
    while i < 0 || i > last {
        if i < 0 {
            i = -i;
        }
        if i > last {
            i = 2 * last - i;
        }
    }
    i as usize
}

fn gaussian_kernel_1d(sigma: f32) -> Vec<f32> {
    let radius = (sigma * 3.0).round().max(1.0) as isize;
    let size = (2 * radius + 1) as usize;
    let mut k = vec![0.0f32; size];
    let denom = 2.0 * sigma * sigma;
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let v = (-(i as f32 * i as f32) / denom).exp();
        k[(i + radius) as usize] = v;
        sum += v;
    }
    let inv = 1.0 / sum;
    for v in &mut k {
        *v *= inv;
    }
    k
}

fn gaussian_blur_2d(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let k = gaussian_kernel_1d(sigma);
    let radius = (k.len() / 2) as isize;
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kw) in k.iter().enumerate() {
                let sx = reflect_101(x as isize + ki as isize - radius, w);
                acc += src[row + sx] * kw;
            }
            tmp[row + x] = acc;
        }
    }
    let mut dst = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kw) in k.iter().enumerate() {
                let sy = reflect_101(y as isize + ki as isize - radius, h);
                acc += tmp[sy * w + x] * kw;
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

/// 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher, O(n)).
fn edt_1d(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let fq = f[q];
        if fq.is_infinite() {
            continue;
        }
        loop {
            let vk = v[k];
            let fvk = f[vk];
            let s = if fvk.is_infinite() {
                f32::NEG_INFINITY
            } else {
                ((fq + (q * q) as f32) - (fvk + (vk * vk) as f32)) / (2.0 * (q as f32 - vk as f32))
            };
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    let mut k_idx = 0usize;
    for q in 0..n {
        while z[k_idx + 1] < q as f32 {
            k_idx += 1;
        }
        let vk = v[k_idx];
        let diff = q as f32 - vk as f32;
        d[q] = diff * diff + f[vk];
    }
}

/// Exact 2D Euclidean distance transform: for each pixel, distance in pixels to the nearest
/// `core[i] == true` pixel (`0.0` inside `core`).
pub(crate) fn euclidean_distance_transform(core: &[bool], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let inf = 1e20f32;
    let mut g = vec![inf; n];
    let max_side = w.max(h);
    let mut f = vec![0.0f32; max_side];
    let mut d = vec![0.0f32; max_side];
    let mut v = vec![0usize; max_side];
    let mut z = vec![0.0f32; max_side + 1];

    // Pass 1: columns.
    for x in 0..w {
        for y in 0..h {
            f[y] = if core[y * w + x] { 0.0 } else { inf };
        }
        edt_1d(&f[..h], &mut d[..h], &mut v[..h], &mut z[..=h]);
        for y in 0..h {
            g[y * w + x] = d[y];
        }
    }

    // Pass 2: rows + sqrt.
    let mut out = vec![0.0f32; n];
    for y in 0..h {
        let row = y * w;
        f[..w].copy_from_slice(&g[row..row + w]);
        edt_1d(&f[..w], &mut d[..w], &mut v[..w], &mut z[..=w]);
        for x in 0..w {
            out[row + x] = d[x].max(0.0).sqrt();
        }
    }
    out
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn lab_f(t: f32) -> f32 {
    const DELTA3: f32 = 0.008856451679035631; // (6/29)^3
    if t > DELTA3 {
        t.cbrt()
    } else {
        7.787037 * t + (16.0 / 116.0)
    }
}

#[inline]
fn lab_f_inv(t: f32) -> f32 {
    const DELTA: f32 = 6.0 / 29.0;
    if t > DELTA {
        t * t * t
    } else {
        3.0 * DELTA * DELTA * (t - 4.0 / 29.0)
    }
}

/// Convert sRGB `[0..255]` to CIE L*a*b* (D65 white point, matching OpenCV `COLOR_RGB2LAB` on float RGB).
fn srgb_u8_to_lab(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let rl = srgb_to_linear(r as f32 / 255.0);
    let gl = srgb_to_linear(g as f32 / 255.0);
    let bl = srgb_to_linear(b as f32 / 255.0);
    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.950456;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.088754;
    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

/// Convert CIE L*a*b* (D65) back to sRGB `[0..255]`.
fn lab_to_srgb_u8(l: f32, a: f32, b: f32) -> (u8, u8, u8) {
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;
    let x = 0.950456 * lab_f_inv(fx);
    let y = lab_f_inv(fy);
    let z = 1.088754 * lab_f_inv(fz);
    let rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let gl = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    let to_u8 = |v: f32| (linear_to_srgb(v).clamp(0.0, 1.0) * 255.0).round() as u8;
    (to_u8(rl), to_u8(gl), to_u8(bl))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgb;

    #[test]
    fn edt_matches_exact_euclidean_distance() {
        let (w, h) = (9usize, 7usize);
        let mut core = vec![false; w * h];
        core[2 * w + 3] = true;
        core[5 * w + 7] = true;
        let dist = euclidean_distance_transform(&core, w, h);
        for y in 0..h {
            for x in 0..w {
                let d1 = (((y as f32 - 2.0).powi(2)) + ((x as f32 - 3.0).powi(2))).sqrt();
                let d2 = (((y as f32 - 5.0).powi(2)) + ((x as f32 - 7.0).powi(2))).sqrt();
                let want = d1.min(d2);
                assert!((dist[y * w + x] - want).abs() < 1e-4, "({x},{y}): {} vs {want}", dist[y * w + x]);
            }
        }
    }

    #[test]
    fn lab_round_trips_srgb() {
        for &(r, g, b) in &[(0, 0, 0), (255, 255, 255), (220, 40, 60), (30, 180, 90), (45, 95, 210), (128, 128, 128)] {
            let (l, a, bv) = srgb_u8_to_lab(r, g, b);
            let (rr, gg, bb) = lab_to_srgb_u8(l, a, bv);
            assert!((rr as i32 - r as i32).abs() <= 1 && (gg as i32 - g as i32).abs() <= 1 && (bb as i32 - b as i32).abs() <= 1);
        }
    }

    #[test]
    fn snapback_restores_unchanged_background_and_preserves_edited_patch() {
        let mut reference = RgbImage::from_pixel(160, 160, Rgb([40, 80, 140]));
        for y in 0..160u32 {
            for x in 0..160u32 {
                reference.put_pixel(x, y, Rgb([(40 + x % 30) as u8, (80 + y % 30) as u8, 140]));
            }
        }
        // Slight noise everywhere (+3) + strong edit in a 40x40 center patch.
        let mut edited = reference.clone();
        for p in edited.pixels_mut() {
            p.0[0] = p.0[0].saturating_add(3);
        }
        for y in 60..100u32 {
            for x in 60..100u32 {
                edited.put_pixel(x, y, Rgb([245, 220, 30]));
            }
        }
        let snapped = diff_snapback(&edited, &reference, SnapbackParams { feather: 12.0, blur: 3.0, ..Default::default() });
        // Far corner (outside blur + feather) must snap back exactly to reference!
        assert_eq!(snapped.get_pixel(5, 5), reference.get_pixel(5, 5));
        // Center of edited patch must stay close to the bright yellow edit!
        let center = snapped.get_pixel(80, 80);
        assert!(center.0[0] > 220 && center.0[1] > 200 && center.0[2] < 60, "center={center:?}");
    }
}
