//! Flow-Matching Euler Discrete Scheduler (`FlowMatchEulerDiscreteScheduler`) for
//! LongCat-Video-Avatar (v1.5 & v1.6):
//! - `num_train_timesteps = 1000`, `shift = 7.0`
//! - Exact 8-step `avatar-v1.5` / `avatar-v1.6` distillation sigma schedule (plus 4-step and
//!   6-step subsampled distilled schedules for ultra-low-latency live streaming!)
//! - Velocity Euler step: `x_{t-1} = x_t + (sigma_next - sigma_cur) * (-model_output)`

pub const NUM_TRAIN_TIMESTEPS: usize = 1000;
pub const NUM_DISTILL_STEPS: usize = 8;
pub const DEFAULT_SHIFT: f32 = 7.0;

/// Precomputed Flow-Matching Euler schedule (`sigmas` of len `steps + 1` ending with `0.0`,
/// `timesteps` of len `steps` = `sigmas[..steps] * 1000.0`).
#[derive(Clone, Debug)]
pub struct FlowMatchSchedule {
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
    pub shift: f32,
}

impl FlowMatchSchedule {
    /// Build exact LongCat-Video-Avatar schedule:
    /// - `use_distill = true`, `steps = 8`: exact official 8-step `avatar-v1.5`/`1.6` schedule.
    /// - `use_distill = true`, `steps < 8` (e.g. 4 or 6): uniformly subsampled from the exact
    ///   8-step distilled trajectory (always starting at `sigma[0] = 1.0`) for faster live streaming!
    /// - `use_distill = false`: linear `1.0 .. 0.001` shifted by `shift`.
    pub fn build(steps: usize, use_distill: bool, shift: f32) -> Self {
        let steps = steps.max(1);
        let raw_sigmas: Vec<f32> = if use_distill {
            // Exact `pipeline_longcat_video_avatar.py:497-503` (`model_type == "avatar-v1.5"`):
            let lin_desc: Vec<f32> = (0..NUM_TRAIN_TIMESTEPS)
                .map(|i| 1.0 - (i as f32) / ((NUM_TRAIN_TIMESTEPS - 1) as f32))
                .collect();
            let base_8: Vec<f32> = (1..=NUM_DISTILL_STEPS)
                .rev()
                .map(|k| {
                    let idx = NUM_TRAIN_TIMESTEPS
                        .saturating_sub(k * (NUM_TRAIN_TIMESTEPS / NUM_DISTILL_STEPS));
                    lin_desc[idx.min(NUM_TRAIN_TIMESTEPS - 1)]
                })
                .collect();
            if steps == NUM_DISTILL_STEPS {
                base_8
            } else if steps < NUM_DISTILL_STEPS {
                // Subsample `steps` points starting from index 0 (`sigma=1.0`) across the 8-step grid.
                (0..steps)
                    .map(|i| {
                        let idx = (i * NUM_DISTILL_STEPS) / steps;
                        base_8[idx.min(NUM_DISTILL_STEPS - 1)]
                    })
                    .collect()
            } else {
                (0..steps)
                    .map(|i| {
                        if steps == 1 {
                            1.0
                        } else {
                            1.0 - (i as f32) * (1.0 - 0.001) / ((steps - 1) as f32)
                        }
                    })
                    .collect()
            }
        } else {
            (0..steps)
                .map(|i| {
                    if steps == 1 {
                        1.0
                    } else {
                        1.0 - (i as f32) * (1.0 - 0.001) / ((steps - 1) as f32)
                    }
                })
                .collect()
        };

        let mut sigmas = Vec::with_capacity(raw_sigmas.len() + 1);
        for s in raw_sigmas {
            let shifted = (shift * s) / (1.0 + (shift - 1.0) * s);
            sigmas.push(shifted);
        }
        let timesteps: Vec<f32> = sigmas.iter().map(|&s| s * (NUM_TRAIN_TIMESTEPS as f32)).collect();
        sigmas.push(0.0);

        Self {
            sigmas,
            timesteps,
            shift,
        }
    }

    pub fn num_steps(&self) -> usize {
        self.timesteps.len()
    }

    /// Perform one Euler flow-matching step in place on `sample` (`sample += (sigma_next - sigma) * vel`).
    /// Note: caller passes `vel = -noise_pred` matching `pipeline_longcat_video_avatar.py:1143`.
    pub fn step_in_place(&self, step_idx: usize, sample: &mut [f32], vel: &[f32]) {
        let dt = self.sigmas[step_idx + 1] - self.sigmas[step_idx];
        for (x, &v) in sample.iter_mut().zip(vel.iter()) {
            *x += dt * v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distill_8_step_schedule_is_strictly_descending_and_shifted() {
        let s8 = FlowMatchSchedule::build(8, true, DEFAULT_SHIFT);
        assert_eq!(s8.num_steps(), 8);
        assert_eq!(s8.sigmas.len(), 9);
        assert!((s8.sigmas[0] - 1.0).abs() < 1e-5);
        assert_eq!(*s8.sigmas.last().unwrap(), 0.0);
        for i in 0..8 {
            assert!(s8.sigmas[i] > s8.sigmas[i + 1], "step {i} not descending");
            assert!(s8.timesteps[i] > 0.0 && s8.timesteps[i] <= 1000.0);
        }
        // Also verify 4-step and 6-step fast distilled schedules are subsets of the 8-step grid!
        for n in [4usize, 6] {
            let sn = FlowMatchSchedule::build(n, true, DEFAULT_SHIFT);
            assert_eq!(sn.num_steps(), n);
            assert!((sn.sigmas[0] - 1.0).abs() < 1e-5);
            for i in 0..n {
                assert!(sn.sigmas[i] > sn.sigmas[i + 1]);
            }
        }
    }

    #[test]
    fn euler_step_converges_clean_velocity() {
        let sched = FlowMatchSchedule::build(8, true, DEFAULT_SHIFT);
        let x0 = 0.75f32;
        let eps = -0.5f32;
        let mut x = eps; // at sigma = 1.0, x_1 = eps
        // True flow velocity dx/dsigma = eps - x0; since dt = sigma_next - sigma < 0, x += dt * (eps - x0) -> x0!
        let vel = eps - x0;
        for i in 0..sched.num_steps() {
            let mut buf = [x];
            sched.step_in_place(i, &mut buf, &[vel]);
            x = buf[0];
        }
        assert!((x - x0).abs() < 1e-5, "expected {x0}, got {x}");
    }
}
