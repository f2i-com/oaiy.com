//! [`dequantize`](crate::dequantize) with the widest vectors the CPU has, chosen when it runs.
//!
//! The binaries are built for any x86-64, whose vectors are SSE2's: the loops of the common formats, made again for
//! AVX2 and for AVX-512, unpack a row several times faster. They are the same loops (each format's own `dequantize`,
//! inlined into a function the compiler may use those instructions in), so they give the same bits. Elsewhere (ARM's
//! NEON is in every 64-bit build already) this is `dequantize`.

use crate::{GgmlType, Result};

/// The formats made again for wider vectors; the others go the ordinary way.
#[inline(always)]
fn common(dtype: GgmlType, src: &[u8], dst: &mut [f32]) -> bool {
    match dtype {
        GgmlType::Q4_K => crate::q4_k::dequantize(src, dst),
        GgmlType::Q5_K => crate::q5_k::dequantize(src, dst),
        GgmlType::Q6_K => crate::q6_k::dequantize(src, dst),
        GgmlType::Q8_0 => crate::q8_0::dequantize(src, dst),
        GgmlType::Q4_0 => crate::q4_0::dequantize(src, dst),
        GgmlType::BF16 => crate::dequant_bf16(src, dst),
        _ => return false,
    }
    true
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::*;

    /// # Safety
    /// The CPU has AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn avx2(dtype: GgmlType, src: &[u8], dst: &mut [f32]) -> bool {
        common(dtype, src, dst)
    }

    /// # Safety
    /// The CPU has AVX-512 F, BW, DQ and VL.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    pub unsafe fn avx512(dtype: GgmlType, src: &[u8], dst: &mut [f32]) -> bool {
        common(dtype, src, dst)
    }

    /// 512, 256 or 0: the vectors used here.
    pub fn width() -> u32 {
        static WIDTH: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *WIDTH.get_or_init(|| {
            use std::arch::is_x86_feature_detected as has;
            if has!("avx512f") && has!("avx512bw") && has!("avx512dq") && has!("avx512vl") {
                512
            } else if has!("avx2") {
                256
            } else {
                0
            }
        })
    }
}

/// [`crate::dequantize`], faster where the CPU allows it. The same values to the bit, and the same errors.
pub fn dequantize_fast(dtype: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    {
        let whole = dst.len() % dtype.block_size() == 0 && src.len() == dst.len() / dtype.block_size() * dtype.type_size();
        let done = whole
            && match wide::width() {
                // SAFETY: `width` is 512 only where the CPU has each of the features `avx512` is made for.
                512 => unsafe { wide::avx512(dtype, src, dst) },
                // SAFETY: and 256 only where it has AVX2.
                256 => unsafe { wide::avx2(dtype, src, dst) },
                _ => false,
            };
        if done {
            return Ok(());
        }
    }
    crate::dequantize(dtype, src, dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wide_loops_give_the_same_bits_and_the_same_errors() {
        let mut s = 0x1234_5678u32;
        for dtype in [GgmlType::Q4_K, GgmlType::Q5_K, GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::BF16, GgmlType::Q3_K] {
            let n = 1024;
            let bytes: Vec<u8> = (0..n / dtype.block_size() * dtype.type_size())
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    s as u8
                })
                .collect();
            let (mut plain, mut fast) = (vec![0.0f32; n], vec![1.0f32; n]);
            crate::dequantize(dtype, &bytes, &mut plain).unwrap();
            dequantize_fast(dtype, &bytes, &mut fast).unwrap();
            // (random bytes hold NaN scales too: the values compare by their bits, any NaN with any NaN)
            assert!(plain.iter().zip(&fast).all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())), "{dtype:?}");
            assert!(dequantize_fast(dtype, &bytes[1..], &mut fast).is_err(), "{dtype:?}: a short row");
        }
    }
}
