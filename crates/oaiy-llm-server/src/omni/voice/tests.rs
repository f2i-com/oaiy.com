//! The voice against the publisher's program, given the same noise. What needs the model takes its folder from
//! `OAIY_MINICPMO` and is left out without it.

use std::path::PathBuf;
use std::time::Instant;

use ggml_rs::CpuBackend;

use super::*;

fn folder() -> Option<PathBuf> {
    std::env::var_os("OAIY_MINICPMO").map(|f| PathBuf::from(f).join("token2wav-gguf"))
}

fn on_the_cpu() -> Option<Voice> {
    folder().map(|folder| Voice::load(&folder, Arc::new(CpuBackend::new()), None).unwrap())
}

/// The publisher's program's own numbers for two turns, and the turns' plans: too large for the repository, so only where
/// `OAIY_MINICPMO_VOICE_REF` names a folder of them. (`out-*`: its program built with GELU as a formula. As published it
/// looks GELU up in a table of half floats, which moves the mel by 4e-5, and the wave of a long turn, whose pitch is a sum
/// over all of it, by as much as any other change in its last digits: 0.2.)
fn reference() -> Option<PathBuf> {
    std::env::var_os("OAIY_MINICPMO_VOICE_REF").map(PathBuf::from)
}

fn values(path: PathBuf) -> Vec<f32> {
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// The root mean square of the difference over that of the reference.
fn apart(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let square = |v: f64| v * v;
    let (off, all) = got.iter().zip(want).fold((0.0, 0.0), |(o, a), (&g, &w)| (o + square(g as f64 - w as f64), a + square(w as f64)));
    (off / all.max(1e-30)).sqrt()
}

fn turned(channels_first: &[f32], channels: usize) -> Vec<f32> {
    let rows = channels_first.len() / channels;
    (0..rows * channels).map(|i| channels_first[i % channels * rows + i / channels]).collect()
}

fn numbers(line: &str) -> Vec<u32> {
    line.split_whitespace().map(|n| n.parse().unwrap()).collect()
}

/// The first words of a turn, and samples the publisher's program (as published) made of them.
const WORDS: [u32; 12] = [1493, 4299, 4218, 2049, 528, 2752, 4850, 4569, 4575, 6372, 2127, 4068];
const HEARD: [f32; 24] = [
    0.000223, 0.000400, -0.000237, -0.000884, -0.000609, -0.000649, -0.000884, -0.000879, -0.001194, -0.001209, -0.001224, -0.001298,
    -0.001166, -0.000658, -0.000042, 0.001978, 0.011258, 0.009922, 0.009414, 0.007357, 0.011553, 0.000251, 0.053461, -0.146449,
];

fn first_words_are_the_publishers(voice: &Voice, within: f32) {
    let sound = voice.turn().push(voice, &WORDS, true).unwrap();
    assert_eq!(sound.len(), 7680);
    let far = HEARD.iter().zip(sound[3200..].iter().step_by(187)).map(|(want, got)| (want - got).abs()).fold(0.0, f32::max);
    println!("the first words: {far:.1e} off at most");
    assert!(far < within, "{far}");
}

#[test]
fn the_first_words_are_the_publishers() {
    let Some(voice) = on_the_cpu() else { return };
    first_words_are_the_publishers(&voice, 2.4e-4);
}

/// (A server hands both from thread to thread.)
#[test]
fn a_voice_and_its_turns_go_between_threads() {
    fn goes<T: Send + Sync>() {}
    goes::<Voice>();
    goes::<Speaking>();
}

#[test]
fn what_cannot_be_spoken_is_an_error() {
    let empty = std::env::temp_dir().join(format!("oaiy-no-voice-{}", std::process::id()));
    std::fs::create_dir_all(&empty).unwrap();
    let missing = Voice::load(&empty, Arc::new(CpuBackend::new()), None).err();
    for name in ["encoder", "flow_extra", "flow_matching", "causal_hift", "prompt_cache"] {
        std::fs::write(empty.join(format!("{name}.gguf")), b"GGUF\x03\0\0\0 and no more").unwrap();
    }
    let broken = Voice::load(&empty, Arc::new(CpuBackend::new()), None).err();
    std::fs::remove_dir_all(&empty).unwrap();
    assert!(missing.is_some() && broken.is_some());
    let Some(voice) = on_the_cpu() else { return };
    let mut speaking = voice.turn();
    assert!(speaking.push(&voice, &[4218, voice.vocabulary() as u32], false).is_err());
    assert!(speaking.push(&voice, &[u32::MAX], true).is_err());
    // the turn is as it was: none of those tokens was taken
    assert_eq!(speaking.waiting.len(), SILENT_START);
    let shortest = speaking.end(&voice).unwrap();
    assert_eq!(shortest.len(), SHORTEST * ROWS * vocoder::ROW);
    assert!(speaking.push(&voice, &[4218], false).is_err() && speaking.end(&voice).is_err());
}

/// A voice as its recording gives it, against the caches the publisher's converter writes for it from the same noise: a
/// folder `OAIY_MINICPMO_MADE` names has the voice (`voice`), the noise (`noise.f32`) and the converter's
/// `prompt_cache.gguf`.
#[test]
fn a_voice_is_heard_as_the_publishers_converter_hears_it() {
    let (Some(folder), Some(made)) = (folder(), std::env::var_os("OAIY_MINICPMO_MADE").map(PathBuf::from)) else { return };
    let voice = Made::read(&std::fs::read(made.join("voice")).unwrap()).unwrap();
    let open = |folder: &Path, name: &str| File::open(folder, name).unwrap();
    let (extra, matching, conformer) = (open(&folder, "flow_extra.gguf"), open(&folder, "flow_matching.gguf"), open(&folder, "encoder.gguf"));
    let prompt = open(&made, "prompt_cache.gguf");
    let (steps, speaker) = flow::Flow::published_voice(&matching, &prompt).unwrap();
    assert!(apart(&voice.speaker, &speaker) < 1e-6);
    let tokens = encoder::Encoder::published_tokens(&prompt).unwrap();
    let load = |reach| encoder::Encoder::load(&conformer, &extra, reach, voice.mels()).unwrap();
    let hearing = load(Reach::hearing(tokens));
    let from = Instant::now();
    let mut heard = hearing.deaf();
    let lead = hearing.run(&[&voice.tokens[..], &voice.tokens[..LOOKAHEAD]].concat(), false, &mut heard);
    let mut flow = flow::Flow::load(&matching, &extra, steps, &voice.speaker).unwrap();
    let kept = flow.hear(&lead, &voice.mel, values(made.join("noise.f32")));
    println!("{tokens} tokens heard in {:.1} s", from.elapsed().as_secs_f64());
    let want = load(Reach::speaking(tokens)).published(&prompt).unwrap();
    let all = |past: &[encoder::Past]| past.iter().flat_map(|p| p.keys.iter().chain(&p.values)).flatten().copied().collect::<Vec<f32>>();
    let rows = |past: &flow::Memory| past.iter().flat_map(|p| p.into1.iter().chain(&p.into2)).flatten().copied().collect::<Vec<f32>>();
    let mut far = vec![apart(&heard.look, &want.look), apart(&heard.up, &want.up), apart(&all(&heard.slow), &all(&want.slow)), apart(&all(&heard.fast), &all(&want.fast))];
    let (keys, across) = (std::mem::take(&mut flow.prompt.keys), std::mem::take(&mut flow.prompt.values));
    let published = flow.published(&prompt).unwrap();
    far.extend([apart(&rows(&kept), &rows(&published)), apart(&keys, &flow.prompt.keys), apart(&across, &flow.prompt.values)]);
    println!("the encoder's rows, keys and values {:.1e} {:.1e} {:.1e} {:.1e}, the flow's {:.1e} {:.1e} {:.1e}", far[0], far[1], far[2], far[3], far[4], far[5], far[6]);
    assert!(far.iter().all(|&f| f < 1e-3), "{far:?}");
}

/// A turn keeps as much after seven seconds as after five.
#[test]
fn a_long_turn_does_not_grow() {
    let Some(voice) = on_the_cpu() else { return };
    let mut speaking = voice.turn();
    let mut sizes = Vec::new();
    for _ in 0..7 {
        speaking.push(&voice, &[&WORDS[..], &WORDS[..], &[4218]].concat(), false).unwrap();
        let Turn::Cpu { encoder, flow } = &speaking.networks else { panic!("on a device") };
        sizes.push([encoder.size(), flow.iter().map(flow::Past::size).sum(), speaking.vocoder.size(), speaking.waiting.len()]);
    }
    assert_eq!(sizes[4], sizes[6], "{sizes:?}");
}

#[test]
fn each_stage_is_the_publishers() {
    let (Some(voice), Some(reference)) = (on_the_cpu(), reference()) else { return };
    let Networks::Cpu { encoder, flow, start } = &voice.networks else { panic!("on a device") };
    let plan = std::fs::read_to_string(reference.join("turn/plan.txt")).unwrap();
    let out = reference.join("out-turn-exact");
    let speaker = apart(&flow.speaker, &values(out.join("spk80.f32")));
    println!("the speaker {speaker:.1e}");
    assert!(speaker < 1e-5);
    let (mut heard, mut kept) = start.clone();
    let mut at = 0;
    for (i, line) in plan.lines().skip(1).enumerate() {
        let line = numbers(line);
        let (last, tokens) = (line[0] == 1, &line[2..]);
        let lead = encoder.run(tokens, last, &mut heard);
        let noise = noise::normal(SEED, Stream::Flow, at, lead.len());
        assert!(apart(&noise, &turned(&values(reference.join(format!("turn/flow_{i}.f32"))), flow.mels)) < 1e-6);
        at += lead.len() as u64;
        let step = flow.step(0, &noise, &lead, &mut kept.clone());
        let mel = flow.run(&lead, noise, &mut kept);
        let file = |name: &str| values(out.join(format!("{name}_{i}.f32")));
        let far = [apart(&lead, &file("mu")), apart(&step, &file("step")), apart(&mel, &turned(&file("mel"), flow.mels))];
        println!("chunk {i}: the encoder's rows {:.1e}, one step {:.1e}, the mel {:.1e}", far[0], far[1], far[2]);
        assert!(far.iter().all(|&f| f < 1e-5), "chunk {i}: {far:?}");
    }
    // the vocoder's own stages, given the publisher's mel
    let mels = voice.vocoder.mels;
    let (want_pitch, want_source) = (values(out.join("f0.f32")), values(out.join("source.f32")));
    let mel = &turned(&values(out.join("whole_mel.f32")), mels)[..want_pitch.len() * mels];
    let breath = |from: u64, len: usize| noise::even(SEED, Stream::Breath, from, len);
    let pitch = voice.vocoder.pitch(mel, true);
    let source = voice.vocoder.source(&pitch, &breath(0, pitch.len() * vocoder::ROW * vocoder::HARMONICS), &mut [0.0; vocoder::HARMONICS]);
    let window = voice.vocoder.listen(mel, true, &breath, &mut Default::default()).unwrap();
    let wave = voice.vocoder.sound(&window, &voice.vocoder.network(&window));
    let far = [apart(&pitch, &want_pitch), apart(&source, &want_source), apart(&wave, &values(out.join("whole_wave.f32")))];
    println!("the pitch {:.1e}, the source {:.1e}, the wave of the same mel {:.1e}", far[0], far[1], far[2]);
    assert!(far.iter().all(|&f| f < 1e-3), "{far:?}");
    // the whole turn's spectrograms of its program as published, chunk by chunk, to its sound
    let out = reference.join("out-turn");
    let (mut said, mut sound, mut want) = (vocoder::Memory::default(), Vec::new(), Vec::new());
    let chunks = plan.lines().count() - 1;
    for i in 0..chunks {
        let mut mel = turned(&values(out.join(format!("mel_{i}.f32"))), mels);
        if i == 0 {
            flatten(&mut mel, mels);
        }
        let window = voice.vocoder.listen(&mel, i + 1 == chunks, &breath, &mut said).unwrap();
        sound.extend(voice.vocoder.sound(&window, &voice.vocoder.network(&window)));
        want.extend(values(out.join(format!("wave_{i}.f32"))));
    }
    dip(&mut sound, 0);
    let far = apart(&sound, &want);
    println!("the sound of its spectrograms, chunk by chunk: {far:.1e}");
    assert!(far < 1e-2);
}

/// A turn pushed unit by unit: its sound, and how far it is from the publisher's.
fn a_turn(voice: &Voice, name: &str) -> (Vec<f32>, f64) {
    let reference = reference().unwrap();
    let units = std::fs::read_to_string(reference.join(name).join("units.txt")).unwrap();
    let from = Instant::now();
    let mut speaking = voice.turn();
    let mut sound = Vec::new();
    for unit in units.lines().map(numbers) {
        sound.extend(speaking.push(voice, &unit[1..], unit[0] == 1).unwrap());
    }
    sound.extend(speaking.end(voice).unwrap());
    let (spent, long) = (from.elapsed().as_secs_f64(), sound.len() as f64 / RATE as f64);
    let out = reference.join(format!("out-{name}-exact"));
    let want: Vec<f32> = (0..).map_while(|i| Some(out.join(format!("wave_{i}.f32"))).filter(|p| p.exists())).flat_map(values).collect();
    let far = apart(&sound, &want);
    println!("{name}: {long:.2} s of sound in {spent:.2} s ({:.2} s a second), {far:.1e} from the publisher's", spent / long);
    (sound, far)
}

#[test]
fn whole_turns_are_the_publishers() {
    let (Some(voice), Some(reference)) = (on_the_cpu(), reference()) else { return };
    for name in ["turn", "short"] {
        let (sound, far) = a_turn(&voice, name);
        std::fs::write(reference.join(format!("{name}-cpu.f32")), sound.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        assert!(far < 1e-2, "{name}: {far}");
    }
}

/// The voice on the GPU `OAIY_WEBGPU_ADAPTER` names (Windows' software adapter: "basic"); none, no such test.
#[cfg(feature = "webgpu")]
fn on_a_device() -> Option<Voice> {
    std::env::var("OAIY_WEBGPU_ADAPTER").ok().filter(|name| !name.trim().is_empty())?;
    let folder = folder()?;
    let voice = Voice::load(&folder, Arc::new(ggml_rs_wgpu::WgpuBackend::new(Some(4 << 30)).unwrap()), None).unwrap();
    assert!(voice.on_device());
    Some(voice)
}

/// A turn on a device beside the same on the CPU, a chunk of so many tokens after another, the last one its end: each
/// chunk's spectrogram, and the sound the device's vocoder and the CPU's make of one spectrogram.
#[cfg(feature = "webgpu")]
fn a_devices_chunks_are_the_cpus(there: &Voice, here: &Voice, counts: &[usize]) {
    let (Networks::Device(device), Networks::Cpu { encoder, flow, start }) = (&there.networks, &here.networks) else { panic!("a voice where it should not be") };
    let (mut memory, (mut heard, mut kept), mut said) = (device.turn(), start.clone(), vocoder::Memory::default());
    let mut at = 0;
    for (i, &count) in counts.iter().enumerate() {
        let last = i + 1 == counts.len();
        let tokens: Vec<u32> = WORDS.iter().cycle().skip(at % 7).take(count).copied().collect();
        let rows = ROWS * (count - if last { 0 } else { LOOKAHEAD });
        let noise = noise::normal(SEED, Stream::Flow, (at * flow.mels) as u64, rows * flow.mels);
        at += rows;
        let from = Instant::now();
        let mel = device.mel(&tokens, last, &noise, &mut memory).unwrap();
        let spent = from.elapsed().as_secs_f64();
        let want = flow.run(&encoder.run(&tokens, last, &mut heard), noise, &mut kept);
        let far = apart(&mel, &want);
        let breath = |from: u64, len: usize| noise::even(SEED, Stream::Breath, from, len);
        let Some(window) = here.vocoder.listen(&want, last, &breath, &mut said) else { continue };
        let from = Instant::now();
        let spectrum = device.network(&there.vocoder, &window).unwrap();
        let spent = [spent, from.elapsed().as_secs_f64()];
        let sound = [spectrum, here.vocoder.network(&window)].map(|rows| here.vocoder.sound(&window, &rows));
        let wave = apart(&sound[0], &sound[1]);
        println!("{rows} rows: the mel {far:.1e} in {:.1} s, the wave of the same mel {wave:.1e} in {:.1} s", spent[0], spent[1]);
        assert!(far < 1e-3 && wave < 1e-2, "{rows} rows: {far} {wave}");
    }
}

/// (Two minutes on the software adapter, most of it making the kernels.)
#[cfg(feature = "webgpu")]
#[test]
fn a_device_speaks_as_the_cpu() {
    let (Some(there), Some(here)) = (on_a_device(), on_the_cpu()) else { return };
    let (Networks::Device(device), Networks::Cpu { encoder, flow, start }) = (&there.networks, &here.networks) else { panic!("a voice where it should not be") };
    let noise = noise::normal(SEED, Stream::Flow, 0, ROWS * (WORDS.len() - LOOKAHEAD) * flow.mels);
    let (lead, step) = device.first_step(&WORDS, &noise);
    let (mut heard, mut kept) = start.clone();
    let want = encoder.run(&WORDS, false, &mut heard);
    let far = [apart(&lead, &want), apart(&step, &flow.step(0, &noise, &want, &mut kept))];
    println!("the encoder's rows {:.1e}, one step {:.1e}", far[0], far[1]);
    assert!(far.iter().all(|&f| f < 1e-3), "{far:?}");
    first_words_are_the_publishers(&there, 1e-3);
    // two turns at once, the second in a memory made for it: the same rows; and one memory kept of the two
    let (mut one, mut other) = (device.turn(), device.turn());
    let [one_mel, other_mel] = [&mut one, &mut other].map(|memory| device.mel(&WORDS, false, &noise, memory).unwrap());
    assert!(apart(&other_mel, &one_mel) < 1e-6);
    drop((one, other, device.turn()));
    assert_eq!(device.spare(), 1);
    a_devices_chunks_are_the_cpus(&there, &here, &[10, 8, 12]);
}

/// A turn long enough to let go of its oldest rows, in chunks as a talker's come. (Five minutes on the software adapter.)
#[cfg(feature = "webgpu")]
#[test]
#[ignore = "minutes long where there is no GPU"]
fn a_device_speaks_a_long_turn_as_the_cpu() {
    let (Some(there), Some(here)) = (on_a_device(), on_the_cpu()) else { return };
    a_devices_chunks_are_the_cpus(&there, &here, &[12, 28, 28, 28, 9, 28, 24]);
}
