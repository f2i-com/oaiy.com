//! The hearing on a small made-up model (no files), and on the publisher's where `OAIY_MINICPMO` names the folder of its
//! GGUFs. The device's checks run where `OAIY_WEBGPU_ADAPTER` names an adapter, and on no other.

use std::collections::BTreeMap;
use std::path::PathBuf;

use ggml_rs::CpuBackend;
use gguf::{Array, GgmlType, TensorInfo, Value};

use super::encoder::EPS;
use super::mel::RATE;
use super::*;

struct Noise(u32);

impl Noise {
    /// -1 to 1.
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 16) as f32 / 32768.0 - 1.0
    }
}

/// Something with a voice's ups and downs, the same everywhere: whole numbers over 32768.
fn sound(n: usize) -> Vec<f32> {
    let mut noise = Noise(7);
    let (mut a, mut b) = (0i64, 0i64);
    (0..n)
        .map(|i| {
            // two sawtooths, one's pitch wandering, under a slow swell and a little noise
            a = (a + 9 + (i as i64 / 4000 % 7) * 4) % 1000;
            b = (b + 61) % 1000;
            let swell = ((i as i64 / 16) % 2000 - 1000).abs();
            let v = ((a - 500) * 12 + (b - 500) * 5) * swell / 1000 + (noise.next() * 128.0) as i64;
            v as f32 / 32768.0
        })
        .collect()
}

/// A model of the file's kind small enough to run anywhere, in a file gone when this is.
struct Small(PathBuf);

impl Drop for Small {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

const D: usize = 128;
const OUT: usize = 96;

impl Small {
    fn new(name: &str, change: impl FnOnce(&mut BTreeMap<String, Value>, &mut Vec<(TensorInfo, Vec<u8>)>)) -> Small {
        let mut noise = Noise(3);
        let mut tensors: Vec<(TensorInfo, Vec<u8>)> = Vec::new();
        // (shapes as ggml has them, the fastest first; a matrix's values about 1 over its inputs' root)
        let mut put = |name: String, shape: &[usize], scale: f32, half: bool| {
            let n: usize = shape.iter().product();
            let values = (0..n).map(|_| noise.next() * scale);
            let bytes: Vec<u8> = if half { values.flat_map(|v| half::f16::from_f32(v).to_le_bytes()).collect() } else { values.flat_map(f32::to_le_bytes).collect() };
            let dtype = if half { GgmlType::F16 } else { GgmlType::F32 };
            tensors.push((TensorInfo { name, shape: shape.iter().map(|&d| d as u64).collect(), dtype, offset: 0 }, bytes));
        };
        let root = |k: usize| 1.5 / (k as f32).sqrt();
        put("encoder.conv1.weight".into(), &[3, 80, D], root(240), true);
        put("encoder.conv1.bias".into(), &[1, D], 0.1, false);
        put("encoder.conv2.weight".into(), &[3, D, D], root(3 * D), true);
        put("encoder.conv2.bias".into(), &[1, D], 0.1, false);
        put("encoder.positional_embedding".into(), &[D, 1500], 0.5, false);
        let mut norms = vec!["encoder.ln_post".to_string()];
        let mut layers = vec![("audio_projector.linear1".to_string(), D, OUT, true), ("audio_projector.linear2".to_string(), OUT, OUT, true)];
        for i in 0..2 {
            let of = |p: &str| format!("encoder.blocks.{i}.{p}");
            norms.extend([of("attn_ln"), of("mlp_ln")]);
            layers.extend([(of("attn.query"), D, D, true), (of("attn.key"), D, D, false), (of("attn.value"), D, D, true), (of("attn.out"), D, D, true)]);
            layers.extend([(of("mlp.0"), D, 2 * D, true), (of("mlp.2"), 2 * D, D, true)]);
        }
        for n in norms {
            put(format!("{n}.weight"), &[D], 1.0, false);
            put(format!("{n}.bias"), &[D], 0.2, false);
        }
        for (l, k, n, bias) in layers {
            put(format!("{l}.weight"), &[k, n], root(k), true);
            if bias {
                put(format!("{l}.bias"), &[n], 0.1, false);
            }
        }
        let number = |v: usize| Value::U32(v as u32);
        let mut meta: BTreeMap<String, Value> = [
            ("d_model", number(D)),
            ("encoder_attention_heads", number(2)),
            ("encoder_ffn_dim", number(2 * D)),
            ("encoder_layers", number(2)),
            ("audio_pool_step", number(5)),
            ("n_mel", number(80)),
            ("n_fft", number(201)),
            ("filters", Value::Array(Array::F32(mel::tests::triangles(80, 201)))),
        ]
        .map(|(k, v)| (k.to_string(), v))
        .into();
        change(&mut meta, &mut tensors);
        let path = std::env::temp_dir().join(format!("oaiy-hearing-{name}-{}.gguf", std::process::id()));
        std::fs::write(&path, gguf::reader::write_to_vec(&meta, &tensors, 32).unwrap()).unwrap();
        Small(path)
    }

    fn load(&self) -> Result<Hearing, String> {
        Hearing::load(&self.0, Arc::new(CpuBackend::new()))
    }
}

/// The adapter `OAIY_WEBGPU_ADAPTER` names: None where it names none (no test here takes another).
#[cfg(feature = "webgpu")]
fn device() -> Option<Arc<dyn Backend>> {
    let named = std::env::var("OAIY_WEBGPU_ADAPTER").is_ok_and(|a| !a.trim().is_empty());
    named.then(|| Arc::new(ggml_rs_wgpu::WgpuBackend::new(Some(2 << 30)).expect("the adapter OAIY_WEBGPU_ADAPTER names")) as Arc<dyn Backend>)
}

/// The least cosine of `got`'s rows of `n` with `want`'s, and the largest difference.
fn against(got: &[f32], want: &[f32], n: usize) -> (f64, f32) {
    assert_eq!(got.len(), want.len());
    let least = got.chunks_exact(n).zip(want.chunks_exact(n)).map(|(a, b)| {
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>();
        dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
    });
    let most = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    (least.fold(1.0, |m, c| if c < m || c.is_nan() { c } else { m }), most.fold(0.0, f32::max))
}

#[test]
fn a_clip_in_stretches_is_the_clip_under_the_publishers_mask() {
    let small = Small::new("mask", |_, _| {});
    let h = small.load().unwrap();
    // two pieces, the second's last second cut short and padded to the first's length
    let pcm = sound(LONGEST + 13 * RATE + 4321);
    let got = h.clip(&pcm).unwrap();
    assert_eq!(got.len(), (300 + 132) * OUT);
    // the encoder's own layers over the whole batch of rows, with the mask as `get_audio_embedding` makes it
    let e = &h.encoder;
    let mut want = Vec::new();
    for piece in pcm.chunks(LONGEST) {
        let mut mel = mel::clip(&h.filters, piece);
        let frames = mel.len() / 80;
        mel.resize(3000 * 80, 0.0);
        let states = masked(e, &mel, 1500, |q, k| k < (q / 50 + 1) * 50 && k < frames);
        h.pool(&e.project(&states[..convolved(frames) * D]), &mut want);
    }
    let (cosine, off) = against(&got, &want, OUT);
    assert!(cosine > 0.999_999 && off < 1e-4, "{cosine}, {off}");
}

/// The encoder done plainly, a query's keys those `sees` names.
fn masked(e: &Encoder, mel: &[f32], rows: usize, sees: impl Fn(usize, usize) -> bool) -> Vec<f32> {
    let through = |l: &encoder::Linear, x: &[f32]| {
        let w = l.dense();
        let mut y = Vec::with_capacity(x.len() / l.k * l.n);
        for x in x.chunks_exact(l.k) {
            for o in 0..l.n {
                y.push(ggml_quants::f32_dot::dot_fast(&w[o * l.k..(o + 1) * l.k], x) + l.b.as_ref().map_or(0.0, |b| b[o]));
            }
        }
        y
    };
    let gelu = |x: Vec<f32>| -> Vec<f32> { x.iter().map(|&v| 0.5 * v * (1.0 + crate::dsv41::vision::erf(f64::from(v) / 2f64.sqrt()) as f32)).collect() };
    let around = |x: &[f32], c: usize, stride: usize| -> Vec<f32> {
        let steps = x.len() / c;
        (0..steps.div_ceil(stride))
            .flat_map(|r| (0..c).flat_map(move |ch| (0..3).map(move |t| (r * stride + t, ch))))
            .map(|(s, ch)| if s == 0 || s > steps { 0.0 } else { x[(s - 1) * c + ch] })
            .collect()
    };
    let norm = |n: &encoder::Norm, x: &[f32]| -> Vec<f32> {
        x.chunks_exact(D)
            .flat_map(|x| {
                let mean = x.iter().sum::<f32>() / D as f32;
                let over = (x.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / D as f32 + EPS).sqrt();
                x.iter().zip(n.w.iter().zip(&n.b)).map(move |(v, (w, b))| (v - mean) / over * w + b).collect::<Vec<_>>()
            })
            .collect()
    };
    let add = |x: &mut Vec<f32>, y: &[f32]| x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
    let c = gelu(through(&e.conv1, &around(mel, 80, 1)));
    let mut x = gelu(through(&e.conv2, &around(&c, D, 2)));
    assert_eq!(x.len(), rows * D);
    add(&mut x, &e.embed[..rows * D]);
    let hd = D / e.heads;
    for b in &e.blocks {
        let n = norm(&b.norm1, &x);
        let (q, k, v) = (through(&b.q, &n), through(&b.k, &n), through(&b.v, &n));
        let mut att = vec![0f32; rows * D];
        for r in 0..rows {
            for h in 0..e.heads {
                let at = |r: usize| r * D + h * hd..r * D + (h + 1) * hd;
                let s: Vec<(usize, f32)> = (0..rows).filter(|&t| sees(r, t)).map(|t| (t, ggml_quants::f32_dot::dot_fast(&q[at(r)], &k[at(t)]) / (hd as f32).sqrt())).collect();
                let most = s.iter().map(|s| s.1).fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = s.iter().map(|s| (s.1 - most).exp()).sum();
                for (t, s) in s {
                    let w = (s - most).exp() / sum;
                    att[at(r)].iter_mut().zip(&v[at(t)]).for_each(|(o, v)| *o += w * v);
                }
            }
        }
        add(&mut x, &through(&b.o, &att));
        let f = gelu(through(&b.fc1, &norm(&b.norm2, &x)));
        add(&mut x, &through(&b.fc2, &f));
    }
    norm(&e.post, &x)
}

#[test]
fn a_conversation_is_the_same_however_its_sound_is_cut() {
    let small = Small::new("cut", |_, _| {});
    let h = small.load().unwrap();
    let units = 33;
    let pcm = sound(units * RATE);
    let mut l = h.listen();
    let whole: Vec<f32> = pcm.chunks(RATE).flat_map(|u| {
        let rows = l.unit(&h, u).unwrap();
        assert_eq!(rows.len(), 10 * OUT);
        rows
    }).collect();
    assert_eq!(whole.len(), units * 10 * OUT);
    // (the positions ran out after 29)
    assert_eq!(l.memory.rows(), (units - 29) * ROWS);
    // the first second by itself (what a shorter one has before it is silence), then in pieces of every length
    let mut l = h.listen();
    let mut cut = l.unit(&h, &pcm[..RATE]).unwrap();
    let (mut at, mut size) = (RATE, 1);
    while at < pcm.len() {
        let to = (at + size).min(pcm.len());
        let rows = l.unit(&h, &pcm[at..to]).unwrap();
        assert_eq!(rows.len() % (10 * OUT), 0);
        cut.extend(rows);
        at = to;
        size = (size * 3 + 160) % 50_021;
    }
    assert!(cut == whole);
    // nothing said is no unit; a word is one at once
    let mut l = h.listen();
    assert!(l.unit(&h, &[]).unwrap().is_empty());
    assert_eq!(l.unit(&h, &pcm[..320]).unwrap().len(), 10 * OUT);
    assert!(l.unit(&h, &pcm[..320]).unwrap().is_empty());
    // a value that is no number is not heard for the half minute after
    let mut l = h.listen();
    let mut bad = pcm[..RATE].to_vec();
    bad[77] = f32::NAN;
    assert!(l.unit(&h, &bad).unwrap().iter().all(|v| v.is_finite()));
    // and one hearing's conversation is not another's
    let other = small.load().unwrap();
    assert!(l.unit(&other, &pcm[..RATE]).is_err());
}

#[test]
fn short_clips() {
    let small = Small::new("short", |_, _| {});
    let h = small.load().unwrap();
    for (samples, rows) in [(0, 0), (1, 0), (1279, 0), (1281, 1), (1600, 1), (16_000, 10), (24_100, 15), (LONGEST, 300), (LONGEST + 1, 300)] {
        assert_eq!(h.clip(&sound(samples)).unwrap().len(), rows * OUT, "{samples} samples");
    }
}

#[test]
fn a_file_that_is_not_the_model_is_an_error() {
    type Change = fn(&mut BTreeMap<String, Value>, &mut Vec<(TensorInfo, Vec<u8>)>);
    let changes: [(&str, Change); 9] = [
        ("no-heads", |m, _| drop(m.insert("encoder_attention_heads".into(), Value::U32(0)))),
        ("odd-heads", |m, _| drop(m.insert("encoder_attention_heads".into(), Value::U32(7)))),
        ("layers", |m, _| drop(m.insert("encoder_layers".into(), Value::U32(3)))),
        ("width", |m, _| drop(m.insert("d_model".into(), Value::U64(u64::MAX)))),
        ("mels", |m, _| drop(m.insert("n_mel".into(), Value::U32(40)))),
        ("filters", |m, _| drop(m.insert("filters".into(), Value::Array(Array::F32(vec![0.0; 7]))))),
        ("kind", |m, _| drop(m.insert("filters".into(), Value::Array(Array::U32(vec![0; 16080]))))),
        ("lost", |_, t| t.retain(|t| t.0.name != "encoder.blocks.1.attn.out.bias")),
        ("turned", |_, t| t.iter_mut().filter(|t| t.0.name == "audio_projector.linear1.weight").for_each(|t| t.0.shape.reverse())),
    ];
    for (name, change) in changes {
        assert!(Small::new(name, change).load().is_err(), "{name}");
    }
    let nowhere = std::env::temp_dir().join("oaiy-hearing-nowhere.gguf");
    assert!(Hearing::load(&nowhere, Arc::new(CpuBackend::new())).is_err());
}

#[cfg(feature = "webgpu")]
#[test]
fn the_device_hears_what_the_cpu_does() {
    let Some(gpu) = device() else { return };
    let small = Small::new("device", |_, _| {});
    let (cpu, gpu) = (small.load().unwrap(), Hearing::load(&small.0, gpu).unwrap());
    assert!(gpu.on_device() && !cpu.on_device());
    // past the positions' end, two conversations at once
    let pcm = sound(31 * RATE);
    let (mut a, mut b, mut c) = (cpu.listen(), gpu.listen(), gpu.listen());
    for (i, u) in pcm.chunks(RATE).enumerate() {
        let want = a.unit(&cpu, u).unwrap();
        let (cosine, off) = against(&b.unit(&gpu, u).unwrap(), &want, OUT);
        assert!(cosine > 0.9999, "unit {i}: {cosine}, {off}");
        if i % 9 == 0 {
            c.unit(&gpu, &pcm[..RATE]).unwrap();
        }
    }
    // a conversation that is over leaves its memory to the next (two were held at once)
    drop((b, c));
    for _ in 0..3 {
        let mut l = gpu.listen();
        assert_eq!(l.memory.rows(), 0);
        let (cosine, off) = against(&l.unit(&gpu, &pcm[..RATE]).unwrap(), &cpu.listen().unit(&cpu, &pcm[..RATE]).unwrap(), OUT);
        assert!(cosine > 0.9999, "after another conversation: {cosine}, {off}");
    }
    assert_eq!(gpu.device.as_ref().unwrap().idle(), 2);
    for samples in [1_700, 5 * RATE + 777, LONGEST + 2 * RATE + 777] {
        let (cosine, off) = against(&gpu.clip(&pcm[..samples.min(pcm.len())]).unwrap(), &cpu.clip(&pcm[..samples.min(pcm.len())]).unwrap(), OUT);
        assert!(cosine > 0.9999, "a clip of {samples}: {cosine}, {off}");
    }
}

/// The publisher's audio GGUF, where `OAIY_MINICPMO` names their folder.
fn published() -> Option<PathBuf> {
    Some(PathBuf::from(std::env::var_os("OAIY_MINICPMO")?).join("audio").join("MiniCPM-o-5_5-audio-F16.gguf"))
}

/// A stage of the publisher's own code's, dumped as raw f32 in the folder `OAIY_MINICPMO_HEARD` names.
fn dumped(name: &str) -> Option<Vec<f32>> {
    let bytes = std::fs::read(PathBuf::from(std::env::var_os("OAIY_MINICPMO_HEARD")?).join(format!("{name}.f32"))).expect("a dumped stage");
    Some(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// The publisher's Python on [`sound`]: a clip's last and first rows, a conversation's third second's last and its first
/// (every 256th value).
#[test]
fn the_published_model_gives_its_pythons_rows() {
    let Some(path) = published() else { return };
    let h = Hearing::load(&path, Arc::new(CpuBackend::new())).unwrap();
    let n = h.width();
    let near = |rows: &[f32], row: usize, want: [f32; 8]| {
        for (got, want) in rows[row * n..].iter().step_by(256).zip(want) {
            assert!((got - want).abs() < 5e-5, "row {row}: {got} for {want}");
        }
    };
    let clip = h.clip(&sound(RATE + 9000)).unwrap();
    assert_eq!(clip.len(), 15 * n);
    near(&clip, 14, [-0.0198, 0.0443, 0.00629, 0.04347, -0.05228, -0.02519, -0.00565, 0.00548]);
    near(&clip, 0, [-0.09031, 0.07671, -0.00894, 0.04757, -0.11164, -0.0359, -0.01505, -0.0114]);
    let mut l = h.listen();
    let live: Vec<f32> = sound(3 * RATE).chunks(RATE).flat_map(|u| l.unit(&h, u).unwrap()).collect();
    assert_eq!(live.len(), 30 * n);
    near(&live, 29, [-0.05594, 0.00396, 0.03543, 0.03619, -0.01592, -0.00172, -0.05005, -0.01194]);
    near(&live, 0, [-0.07464, 0.02768, 0.1101, -0.05249, -0.08076, -0.14808, -0.07515, 0.20007]);
}

/// Each stage of the CPU's against the publisher's Python: the conversation's frames, states and rows, and the clips'.
#[test]
fn the_published_model_on_the_cpu_against_its_python() {
    let (Some(path), Some(pcm)) = (published(), dumped("stream.pcm")) else { return };
    let h = Hearing::load(&path, Arc::new(CpuBackend::new())).unwrap();
    let (mels, d, n) = (h.filters.mels, h.encoder.width, h.width());
    let (mut stream, mut memory) = (Stream::default(), h.encoder.memory(h.encoder.positions));
    let (mut mel, mut states) = (Vec::new(), Vec::new());
    for u in pcm.chunks_exact(RATE) {
        stream.push(u);
        let unit = stream.unit(&h.filters).unwrap();
        if memory.rows + convolved(unit.mel.len() / mels) >= h.encoder.positions {
            memory.clear();
        }
        let s = Stretch { mel: &unit.mel, lead: if unit.first { 0 } else { EXTRA / 2 }, rows: ROWS };
        states.extend(h.encoder.states(&s, &mut memory).unwrap());
        mel.extend(unit.mel);
    }
    let report = |what: &str, got: &[f32], want: &str, n: usize| {
        let (cosine, off) = against(got, &dumped(want).unwrap(), n);
        println!("{what}: {} rows, least cosine {cosine:.9}, largest difference {off:.6}", got.len() / n);
        cosine
    };
    assert!(report("a conversation's frames", &mel, "stream.mel", mels) > 0.99999);
    assert!(report("a conversation's states", &states, "stream.enc", d) > 0.99999);
    let mut l = h.listen();
    let begun = std::time::Instant::now();
    let rows: Vec<f32> = pcm.chunks_exact(RATE).flat_map(|u| l.unit(&h, u).unwrap()).collect();
    println!("a unit on the CPU: {:.1} ms", begun.elapsed().as_secs_f64() * 1e3 / (pcm.len() / RATE) as f64);
    assert!(report("a conversation's rows", &rows, "stream.rows", n) > 0.99999);
    for clip in ["voice", "short", "long"] {
        let begun = std::time::Instant::now();
        let rows = h.clip(&dumped(&format!("{clip}.pcm")).unwrap()).unwrap();
        println!("clip {clip} on the CPU: {:.0} ms", begun.elapsed().as_secs_f64() * 1e3);
        assert!(report(&format!("clip {clip}'s rows"), &rows, &format!("{clip}.rows"), n) > 0.99999);
    }
}

/// The device's rows against the publisher's Python: as many of the conversation's units as `OAIY_MINICPMO_UNITS` says
/// (all of them), and the clips.
/// (Its cache is in halves: on an RTX 5090 the median row is at 0.9999999 and one of the 650 at 0.99966, where the
/// publisher's C++ and Python are 0.9963 from each other at their worst.)
#[cfg(feature = "webgpu")]
#[test]
fn the_published_model_on_the_device_against_its_python() {
    let (Some(path), Some(pcm), Some(gpu)) = (published(), dumped("stream.pcm"), device()) else { return };
    println!("on {}", gpu.name());
    let h = Hearing::load(&path, gpu).unwrap();
    assert!(h.on_device());
    let n = h.width();
    let units = std::env::var("OAIY_MINICPMO_UNITS").ok().and_then(|u| u.parse().ok()).unwrap_or(usize::MAX).min(pcm.len() / RATE);
    let want = dumped("stream.rows").unwrap();
    let mut l = h.listen();
    let (mut rows, mut took) = (Vec::new(), Vec::new());
    for u in pcm.chunks_exact(RATE).take(units) {
        let begun = std::time::Instant::now();
        rows.extend(l.unit(&h, u).unwrap());
        took.push(format!("{:.1}", begun.elapsed().as_secs_f64() * 1e3));
    }
    let (cosine, off) = against(&rows, &want[..rows.len()], n);
    println!("a unit's ms: {}\na conversation's rows: {units} units, least cosine {cosine:.9}, largest difference {off:.6}", took.join(" "));
    assert!(cosine > 0.9995);
    for clip in ["voice", "short", "long"] {
        let rows = h.clip(&dumped(&format!("{clip}.pcm")).unwrap()).unwrap();
        let (cosine, off) = against(&rows, &dumped(&format!("{clip}.rows")).unwrap(), n);
        println!("clip {clip}: least cosine {cosine:.9}, largest difference {off:.6}");
        assert!(cosine > 0.9995);
    }
}
