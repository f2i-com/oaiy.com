//! FlowMatch Euler with the resolution-dependent exponential time shift.

/// Qwen-Image-2.1-Turbo's own schedule (the distilled checkpoint, not an adapter): its 8 steps at CFG 1, as its
/// release samples them (stable-diffusion.cpp's `--sigmas` in AtomicChat's GGUF release).
pub const DISTILLED: [f64; 9] = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0];

/// The distilled checkpoint's sigmas for `steps` (8, the steps it was distilled to).
pub fn distilled(steps: usize) -> Result<Vec<f64>, String> {
    if steps != 8 {
        return Err("Qwen-Image-2.1-Turbo is distilled to 8 steps".into());
    }
    Ok(DISTILLED.to_vec())
}

/// Turbo steps run before disabling the adapter for Viggle's 9-step hybrid mode (7 turbo + 2 base refinement steps).
pub const HYBRID_TURBO_STEPS: usize = 7;

/// Whether a turbo-adapter run uses Viggle's 9-step hybrid refinement schedule (first 7 steps with the turbo adapter,
/// then prefix KV re-extracted and final 2 steps with the base transformer at CFG 1).
pub const fn is_hybrid_turbo(steps: usize, turbo: bool) -> bool {
    turbo && steps == 9
}

pub fn sigmas(steps: usize, tokens: usize, turbo: bool) -> Result<Vec<f64>, String> {
    let raw = if turbo {
        match steps {
            4 => vec![1., 0.75, 0.5, 0.25],
            5 => vec![1., 0.875, 0.75, 0.5, 0.25],
            6 => vec![1., 0.9375, 0.875, 0.75, 0.5, 0.25],
            7 => vec![1., 0.9583, 0.9167, 0.875, 0.75, 0.5, 0.25],
            9 => vec![1., 0.9583, 0.9167, 0.875, 0.75, 0.5, 0.25, 1. / 6., 1. / 12.],
            _ => return Err("Viggle turbo supports 4, 5, 6, 7, or 9 steps".into()),
        }
    } else {
        if !(2..=100).contains(&steps) {
            return Err("base steps must be between 2 and 100".into());
        }
        (0..steps).map(|i| 1. - i as f64 / steps as f64).collect()
    };
    let mu = 0.5 + (tokens as f64 - 256.) * (0.9 - 0.5) / (8192. - 256.);
    let shift = mu.exp();
    let mut sigmas: Vec<_> = raw
        .into_iter()
        .map(|s| shift / (shift + 1. / s - 1.))
        .collect();
    if !turbo {
        let scale = (1. - sigmas[sigmas.len() - 1]) / (1. - 0.02);
        for s in &mut sigmas {
            *s = 1. - (1. - *s) / scale;
        }
    }
    sigmas.push(0.);
    Ok(sigmas)
}

#[test]
fn turbo_preserves_trained_nodes() {
    let four = sigmas(4, 4096, true).unwrap();
    let five = sigmas(5, 4096, true).unwrap();
    let six = sigmas(6, 4096, true).unwrap();
    let seven = sigmas(7, 4096, true).unwrap();
    let nine = sigmas(9, 4096, true).unwrap();
    assert_eq!(four[0], 1.);
    assert_eq!(five[0], 1.);
    assert_eq!(six[0], 1.);
    assert_eq!(seven[0], 1.);
    assert_eq!(nine[0], 1.);
    assert_eq!(&four[1..], &five[2..]);
    assert_eq!(&four[1..], &six[3..]);
    assert_eq!(&four[1..], &seven[4..]);
    assert_eq!(&seven[..7], &nine[..7]);
    assert_eq!(nine.len(), 10);
    assert_eq!(nine[9], 0.);
    for s in [&four, &five, &six, &seven, &nine] {
        assert!(s.windows(2).all(|w| w[0] > w[1]));
    }
    assert!(is_hybrid_turbo(9, true));
    assert!(!is_hybrid_turbo(6, true));
    assert!(!is_hybrid_turbo(9, false));
    assert!(sigmas(8, 4096, true).is_err());
    assert!(sigmas(3, 4096, true).is_err());
}
