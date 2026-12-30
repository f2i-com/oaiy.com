use super::*;

/// The publisher's file, in the folder `OAIY_MINICPMO` names; the tests that need it are passed over without it.
fn file() -> Option<std::path::PathBuf> {
    let dir = std::env::var_os("OAIY_MINICPMO")?;
    std::fs::read_dir(Path::new(&dir).join("tts")).ok()?.flatten().map(|e| e.path()).find(|p| p.to_string_lossy().contains("-tts-"))
}

const TEXT_EOS: u32 = 248101;
const AUDIO_BOS: u32 = 248100;

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

/// States of no meaning, of the size the language model's are.
fn words(n: usize, width: usize) -> Vec<(u32, Vec<f32>)> {
    let mut seed = 11u64;
    (0..n).map(|i| (1000 + 37 * i as u32, (0..width).map(|_| (crate::engines::job::splitmix(&mut seed) % 2000) as f32 / 1000.0 - 1.0).collect())).collect()
}

#[test]
fn a_draw_leaves_out_the_end_where_it_may_not_come_yet() {
    let mut seed = 5;
    for _ in 0..50 {
        let mut logits = vec![0.0f32, 1.0, 60.0];
        assert_ne!(draw(&mut logits, &[], Some(2), &mut seed), 2);
    }
    // a token repeated in the unit loses to one near it
    let mut logits = vec![10.0f32 * TEMPERATURE * 100.0, 9.8 * TEMPERATURE * 100.0];
    assert_eq!(draw(&mut logits, &[0], None, &mut seed), 1);
}

#[test]
fn a_file_that_is_none_is_refused() {
    let at = std::env::temp_dir().join(format!("oaiy-talker-{}.gguf", std::process::id()));
    std::fs::write(&at, b"GGUF not really").unwrap();
    let said = Talker::load(&at, Arc::new(CpuBackend::new()), TEXT_EOS, AUDIO_BOS).err();
    let _ = std::fs::remove_file(&at);
    assert!(said.is_some_and(|s| s.contains("oaiy-talker")));
}

/// A turn over units on the CPU: a first, a middle one that is a whole second, a last one that ends it, and the next
/// turn is the first again with the same draws.
#[test]
fn a_turn_is_spoken_a_second_at_a_time() {
    let Some(path) = file() else { return };
    let talker = Talker::load(&path, Arc::new(CpuBackend::new()), TEXT_EOS, AUDIO_BOS).unwrap();
    assert!(!talker.on_device());
    let mut turn = talker.talk(1);
    let first = talker.say(&mut turn, &words(4, talker.hidden()), false, UNIT_CODES).unwrap();
    assert!(first.len() <= UNIT_CODES);
    assert_eq!(turn.at, 5 + first.len());
    let middle = talker.say(&mut turn, &words(3, talker.hidden()), false, UNIT_CODES).unwrap();
    assert_eq!(middle.len(), UNIT_CODES);
    talker.say(&mut turn, &words(1, talker.hidden()), true, UNIT_CODES).unwrap();
    assert_eq!(turn.at, 0);
    let mut again = talker.talk(1);
    assert_eq!(talker.say(&mut again, &words(4, talker.hidden()), false, UNIT_CODES).unwrap(), first);
    assert!(talker.say(&mut again, &[(u32::MAX, vec![0.0; talker.hidden()])], false, UNIT_CODES).is_err());
    assert!(talker.say(&mut again, &[(5, vec![0.0; 3])], false, UNIT_CODES).is_err());
}

/// The layers on the device give the CPU's logits, for a unit's words, for the steps after them and once the cache has
/// grown.
#[cfg(feature = "webgpu")]
#[test]
fn the_device_gives_the_cpus_logits() {
    let Some(path) = file() else { return };
    let Ok(gpu) = ggml_rs_wgpu::WgpuBackend::new(None) else { return };
    let host = Talker::load(&path, Arc::new(CpuBackend::new()), TEXT_EOS, AUDIO_BOS).unwrap();
    let device = Talker::load(&path, Arc::new(gpu), TEXT_EOS, AUDIO_BOS).unwrap();
    assert!(device.on_device());
    let d = host.cfg.embedding_dim;
    let (mut a, mut b) = (host.talk(1), device.talk(1));
    let mut rows = Vec::new();
    for (id, state) in words(12, host.hidden()) {
        rows.extend(host.word(id).unwrap().iter().zip(host.meant(&state).unwrap()).map(|(x, y)| x + y));
    }
    let mut check = |rows: &[f32], what: &str| {
        let (x, y) = (host.run(&mut a, rows, rows.len() / d).unwrap(), device.run(&mut b, rows, rows.len() / d).unwrap());
        let cos = cosine(&x, &y);
        println!("{what}: cosine {cos:.7}");
        assert!(cos > 0.9999, "{what}: cosine {cos}");
    };
    check(&rows, "a unit's words");
    for code in [5usize, 900, 4218] {
        check(&host.codes[code * d..(code + 1) * d], "a step");
    }
    check(&rows[..3 * d], "a few words");
    // past the rows the cache is first made for
    let long: Vec<f32> = rows.iter().copied().cycle().take(500 * d).collect();
    check(&long, "a long run");
    check(&host.codes[..d], "a step after the cache grew");
}

/// The publisher's own decoder (its Llama in transformers, with these weights) gives the same logits: the words' rows
/// made as it makes them, then two audio tokens after them.
#[test]
fn the_logits_are_the_publishers() {
    let Some(path) = file() else { return };
    let talker = Talker::load(&path, Arc::new(CpuBackend::new()), TEXT_EOS, AUDIO_BOS).unwrap();
    let state = |i: usize| (0..talker.hidden()).map(|j| ((j as f64 * 0.37 + i as f64).sin() * 0.8) as f32).collect::<Vec<f32>>();
    let mut rows = Vec::new();
    for (i, id) in [1000u32, 5000, 9419, 248143].into_iter().enumerate() {
        rows.extend(talker.word(id).unwrap().iter().zip(talker.meant(&state(i)).unwrap()).map(|(a, b)| a + b));
    }
    rows.extend(talker.word(TEXT_EOS).unwrap());
    rows.extend(talker.word(AUDIO_BOS).unwrap());
    let mut turn = talker.talk(1);
    let d = talker.cfg.embedding_dim;
    let mut check = |rows: &[f32], meant: [(usize, f32); 4]| {
        let x = talker.run(&mut turn, rows, rows.len() / d).unwrap();
        for (i, v) in meant {
            assert!((x[i] - v).abs() < 0.01, "token {i}: {} where the publisher's is {v}", x[i]);
        }
        assert_eq!((0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])), Some(meant[0].0));
    };
    check(&rows, [(2059, 7.7909), (1978, 7.5784), (0, -1.1426), (6561, -4.9045)]);
    check(&talker.codes[4218 * d..4219 * d], [(5802, 8.5443), (5829, 8.1527), (0, -1.0572), (6561, -0.4111)]);
    check(&talker.codes[17 * d..18 * d], [(2195, 7.4274), (2924, 7.3675), (0, -1.9507), (6561, 2.0097)]);
}
