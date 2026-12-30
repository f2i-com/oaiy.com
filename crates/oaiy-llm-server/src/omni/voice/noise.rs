//! The voice's two noises: the flow's starting points (normal) and the breath in the vocoder's source (even). Each value
//! is a function of the turn's seed and its place in the turn, so a turn's sound does not depend on how its tokens were
//! cut into chunks, and a turn keeps no state for it.

/// Which noise a stream of values is.
#[derive(Clone, Copy)]
pub(super) enum Stream {
    Flow = 0,
    Breath = 1,
}

/// SplitMix64's `at`th output from a state made of the seed.
fn bits(seed: u64, stream: Stream, at: u64) -> u64 {
    let start = seed.wrapping_mul(2).wrapping_add(stream as u64).wrapping_mul(0xD134_2543_DE82_EF95);
    let z = start.wrapping_add(at.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `len` values from `[0, 1)`, from the turn's `from`th.
pub(super) fn even(seed: u64, stream: Stream, from: u64, len: usize) -> Vec<f32> {
    (0..len as u64).map(|i| (bits(seed, stream, from + i) >> 40) as f32 / (1u32 << 24) as f32).collect()
}

/// `len` values of a standard normal, from the turn's `from`th (both even: they are made in pairs).
pub(super) fn normal(seed: u64, stream: Stream, from: u64, len: usize) -> Vec<f32> {
    let unit = |at| ((bits(seed, stream, at) >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
    let mut out = Vec::with_capacity(len + 1);
    for pair in 0..(len as u64).div_ceil(2) {
        let radius = (-2.0 * unit(from + 2 * pair).ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * unit(from + 2 * pair + 1)).sin_cos();
        out.push((radius * cos) as f32);
        out.push((radius * sin) as f32);
    }
    out.truncate(len);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_noise_is_what_it_says_and_does_not_depend_on_the_cut() {
        let all = normal(21, Stream::Flow, 0, 40_000);
        let mean = all.iter().sum::<f32>() / all.len() as f32;
        let power = all.iter().map(|v| v * v).sum::<f32>() / all.len() as f32;
        assert!(mean.abs() < 0.02 && (power - 1.0).abs() < 0.03, "{mean} {power}");
        assert_eq!(all[160..480], normal(21, Stream::Flow, 160, 320)[..]);
        let breath = even(21, Stream::Breath, 0, 40_000);
        assert!(breath.iter().all(|v| (0.0..1.0).contains(v)));
        assert!((breath.iter().sum::<f32>() / breath.len() as f32 - 0.5).abs() < 0.01);
        assert_eq!(breath[7..99], even(21, Stream::Breath, 7, 92)[..]);
        assert_ne!(all[..8], normal(22, Stream::Flow, 0, 8)[..]);
    }
}
