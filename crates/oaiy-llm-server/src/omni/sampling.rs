//! How a live conversation picks its tokens: among the ones the protocol allows, the likeliest, or a draw as the
//! publisher makes it (its repetition penalty, temperature, top-k, top-p).

use super::protocol::Allowed;
use super::tokens::Tokens;
use crate::engines::job::splitmix;

/// How spoken words are drawn. `temperature` 0: the likeliest word each time, the publisher's own choice for a
/// conversation with tools.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drawn {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last: usize,
}

impl Default for Drawn {
    fn default() -> Drawn {
        Drawn { temperature: 0.0, top_k: 100, top_p: 0.8, repeat_penalty: 1.05, repeat_last: 512 }
    }
}

/// How likely the model is to speak rather than go on listening: the two weighed against each other alone, as its
/// training weighed them.
pub fn speaks(logits: &[f32], t: &Tokens) -> f32 {
    let (listen, speak) = (logits[t.listen as usize], logits[t.speak as usize]);
    1.0 / (1.0 + (listen - speak).exp())
}

/// The likeliest token, whatever it is.
pub fn likeliest_of_all(logits: &[f32]) -> u32 {
    logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |best, (i, &l)| if l > best.1 { (i, l) } else { best }).0 as u32
}

/// The likeliest of `allowed`'s tokens.
pub fn likeliest(logits: &[f32], allowed: Allowed, t: &Tokens) -> u32 {
    let mut best = (f32::NEG_INFINITY, None);
    let mut try_one = |id: u32| {
        let v = logits[id as usize];
        if v > best.0 || best.1.is_none() {
            best = (v, Some(id));
        }
    };
    if allowed.words() {
        (0..t.words).for_each(&mut try_one);
    }
    allowed.marks(t).for_each(&mut try_one);
    best.1.unwrap_or(t.slot_eos)
}

/// One of `allowed`'s tokens, as `how` draws it; `said`: the words said so far.
pub fn pick(logits: &[f32], allowed: Allowed, t: &Tokens, how: &Drawn, said: &[u32], seed: &mut u64) -> u32 {
    if how.temperature <= 0.0 {
        return likeliest(logits, allowed, t);
    }
    let recent = &said[said.len().saturating_sub(how.repeat_last)..];
    let penalized = |id: u32| {
        let v = logits[id as usize];
        if how.repeat_penalty == 1.0 || !recent.contains(&id) {
            v
        } else if v > 0.0 {
            v / how.repeat_penalty
        } else {
            v * how.repeat_penalty
        }
    };
    let marks = allowed.marks(t).map(|id| (penalized(id) / how.temperature, id));
    let mut of: Vec<(f32, u32)> = if allowed.words() {
        // (the penalty only where a word was said lately: the rest of a quarter of a million go by as they are)
        let mut of: Vec<(f32, u32)> = (0..t.words).map(|id| (logits[id as usize] / how.temperature, id)).collect();
        for &id in recent.iter().filter(|&&id| id < t.words) {
            of[id as usize].0 = penalized(id) / how.temperature;
        }
        of.extend(marks);
        of
    } else {
        marks.collect()
    };
    let by = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0);
    if how.top_k > 0 && how.top_k < of.len() {
        of.select_nth_unstable_by(how.top_k - 1, by);
        of.truncate(how.top_k);
    }
    of.sort_unstable_by(by);
    let mut scores: Vec<f32> = of.iter().map(|s| s.0).collect();
    if how.top_p > 0.0 && how.top_p < 1.0 {
        let top = scores.first().copied().unwrap_or(0.0);
        let sum: f32 = scores.iter().map(|s| (s - top).exp()).sum();
        // the ones it takes to get past top_p, the one that gets there with them
        let (mut so_far, mut kept) = (0.0, 0);
        while kept < scores.len() && so_far <= how.top_p {
            so_far += (scores[kept] - top).exp() / sum;
            kept += 1;
        }
        scores.truncate(kept.max(1));
    }
    of[draw(&scores, seed)].1
}

/// An index of `logits`, drawn by their softmax.
pub fn draw(logits: &[f32], seed: &mut u64) -> usize {
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weight = |v: f32| ((v - top) as f64).exp();
    let total: f64 = logits.iter().map(|&v| weight(v)).sum();
    let mut left = (splitmix(seed) >> 11) as f64 / (1u64 << 53) as f64 * total;
    let mut last = 0;
    for (i, &v) in logits.iter().enumerate() {
        let w = weight(v);
        if w > 0.0 {
            last = i;
            left -= w;
            if left < 0.0 {
                break;
            }
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::super::protocol::{Slots, Sym};
    use super::super::tokens::tiny;
    use super::*;

    #[test]
    fn a_draw_follows_the_softmax_and_leaves_out_what_is_masked() {
        let mut seed = 7;
        let logits = [0.0f32, f32::NEG_INFINITY, (3.0f32).ln(), -100.0];
        let mut seen = [0usize; 4];
        for _ in 0..20_000 {
            seen[draw(&logits, &mut seed)] += 1;
        }
        assert_eq!((seen[1], seen[3]), (0, 0));
        let share = seen[2] as f64 / 20_000.0;
        assert!((share - 0.75).abs() < 0.02, "{share}");
    }

    #[test]
    fn a_pick_is_one_the_protocol_allows_whatever_the_model_would_rather() {
        let (_, t) = tiny();
        let mut logits = vec![0.0f32; t.audio_bos as usize + 1];
        logits[t.unit as usize] = 50.0;
        logits[t.listen as usize] = 40.0;
        logits[65] = 3.0;
        logits[66] = 2.9;
        let mut slots = Slots::new(false);
        slots.begin_spoken();
        slots.spoke(Sym::Speak);
        assert_eq!(likeliest(&logits, slots.spoken(), &t), 65);
        let how = Drawn { temperature: 0.7, top_k: 2, ..Drawn::default() };
        let mut seed = 3;
        for _ in 0..200 {
            assert!([65, 66].contains(&pick(&logits, slots.spoken(), &t, &how, &[], &mut seed)));
        }
        // a word said lately is the less likely
        let how = Drawn { temperature: 0.01, repeat_penalty: 1.5, ..how };
        assert_eq!(pick(&logits, slots.spoken(), &t, &how, &[65], &mut seed), 66);
    }

    #[test]
    fn listening_and_speaking_are_weighed_against_each_other_alone() {
        let (_, t) = tiny();
        let mut logits = vec![99.0f32; t.audio_bos as usize + 1];
        logits[t.listen as usize] = 1.0;
        logits[t.speak as usize] = 1.0;
        assert_eq!(speaks(&logits, &t), 0.5);
        logits[t.speak as usize] = -30.0;
        assert!(speaks(&logits, &t) < 1e-6);
    }
}
