//! A GGUF's experts in slots on a GPU, for a model that routes and combines its experts itself (DeepSeek-V4.1's GGUF
//! quantizations), as [`crate::exl3::Exl3Slots`] holds an EXL3 checkpoint's: each slot an expert's three matrices, put
//! in from its record (each matrix the GGUF's blocks, [`QuantLayout`]) whenever the model wants it there, its rows laid
//! out as [`QuantMoe`]'s kernels read them ([`Kind::pack_row`]); a call's jobs (a slot and some rows each) through those
//! kernels: gate and up, the model's SwiGLU between ([`SWIGLU_BF16`]), then down. Each job's output is its own (`[rows,
//! hidden]`, unweighted): the model weights and sums them in its own order. No shared expert (the model runs its own).

use super::*;
use crate::exl3::SlotsBegun;
use std::sync::atomic::AtomicUsize;

/// Where an expert's record holds one of its matrices: its blocks' first byte, their type, and its shape (`n` rows of
/// `k` weights, a row's blocks after another's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantProj {
    pub at: usize,
    pub dtype: GgmlType,
    pub k: usize,
    pub n: usize,
}

/// An expert's record: its bytes, and where its gate's, up's and down's blocks are in it.
#[derive(Clone, Copy, Debug)]
pub struct QuantLayout {
    pub bytes: usize,
    pub proj: [QuantProj; 3],
}

/// One-row jobs a call's kept vectors take ([`QuantSlots::begin_many`]): a decode step's experts in one set of slots,
/// most of a layer's six. A call of more goes through the recording's scratch.
const STEP_JOBS: usize = 8;

/// A scratch pool can have this many displaced records on their way back to RAM. Each uses one
/// of the device's pooled read-back buffers, typically 16 MiB for a DeepSeek K-quant expert.
const MAX_RETURNS: usize = 4;

/// Held by both the map callback and the consumer. Dropping a queued consumer before it runs
/// releases the reservation as soon as the device has finished with the buffer.
struct ReturnPermit(Arc<AtomicUsize>);

impl Drop for ReturnPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Each pair's SwiGLU as DeepSeek-V4.1's routed experts make it, as the down projection reads it: the gate's and up's
/// sums rounded to bf16, the up clamped to `[-limit, limit]` and the gate to `limit` at most (`limit` 0: neither),
/// `silu(gate) * up` rounded to bf16. `p[0]`: ff, pairs, the limit's bits. The pairs' sums as the gate and up pass
/// leaves them: pair `j`'s gate row `2 j`, its up row `2 j + 1`.
const SWIGLU_BF16: &str = r#"
@group(0) @binding(0) var<storage, read> y: array<f32>;
@group(0) @binding(6) var<storage, read_write> act: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

fn bf16(v: f32) -> f32 {
    let b = bitcast<u32>(v);
    return bitcast<f32>((b + 0x7fffu + ((b >> 16u) & 1u)) & 0xffff0000u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    let ff = p[0].x;
    if (i >= p[0].y * ff) { return; }
    let pair = i / ff;
    let c = i % ff;
    var g = bf16(y[2u * pair * ff + c]);
    var u = bf16(y[(2u * pair + 1u) * ff + c]);
    let limit = bitcast<f32>(p[0].z);
    if (limit > 0.0) {
        u = clamp(u, -limit, limit);
        g = min(g, limit);
    }
    act[i] = bf16((g / (1.0 + exp(-g))) * u);
}
"#;

/// A step's persistent vectors. The down pass reads the slot IDs from the gate and up jobs.
struct StepScratch {
    x: DeviceVec,
    jgu: DeviceVec,
    out_gu: DeviceVec,
    act: DeviceVec,
    out_d: DeviceVec,
    /// One recording per job count, keyed by the clamp's bits. The slot buffers and shape are
    /// fixed for this pool, and the input rows and slot IDs are uploaded again on every replay.
    recipes: [Option<(u32, Vec<crate::Dispatch>)>; STEP_JOBS],
}

/// Experts of one shape and pair of types (their gate's and up's, their down's) in slots on one GPU
/// ([`WgpuBackend::quant_slots`]).
pub struct QuantSlots {
    b: WgpuBackend,
    /// Slot `s`'s gate matrix `2 s` of `gu`, its up `2 s + 1`; its down matrix `s` of `down`.
    gu: Group,
    down: Group,
    slots: usize,
    hidden: usize,
    ff: usize,
    /// Bytes counted against the weight budget while these live.
    nbytes: u64,
    /// Whether the host writes the matrices' words in place ([`WgpuBackend::quant_slots_mapped`]).
    mapped: bool,
    /// A step's vectors (jobs of one row each, up to [`STEP_JOBS`]), made at its first call and kept with their bind
    /// groups for every call after; held by the call that uses them.
    step: Mutex<Option<StepScratch>>,
    /// Pending read-backs of records displaced by copies out of this pool.
    returning: Arc<AtomicUsize>,
}

impl std::fmt::Debug for QuantSlots {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "QuantSlots({} slots of {}x{} experts in {} and {})", self.slots, self.hidden, self.ff, self.gu.kind.tag(), self.down.kind.tag())
    }
}

impl Drop for QuantSlots {
    fn drop(&mut self) {
        self.b.used.fetch_sub(self.nbytes, Ordering::Relaxed);
    }
}

/// The words a slot's matrices take, `hidden -> ff` experts of `types` (their gate's and up's, their down's): a gate's
/// (or up's) and a down's; None for a type the kernels do not decode or rows not whole blocks of it.
fn matrix_words(hidden: usize, ff: usize, types: [GgmlType; 2]) -> Option<([Kind; 2], [usize; 2])> {
    let (kg, kd) = (Kind::of(types[0])?, Kind::of(types[1])?);
    (kg.fits(hidden) && kd.fits(ff)).then(|| ([kg, kd], [kg.row_words(hidden) * ff, kd.row_words(ff) * hidden]))
}

impl WgpuBackend {
    /// Up to `slots` slots for `hidden -> ff` experts of `types` (their gate's and up's type, their down's), as many as
    /// a binding holds (a group's matrices are one buffer) and the weight budget has room for; None if not one, or
    /// where the kernels do not decode the types.
    pub fn quant_slots(&self, slots: usize, hidden: usize, ff: usize, types: [GgmlType; 2]) -> Option<QuantSlots> {
        self.quant_slots_with(slots, hidden, ff, types, false)
    }

    /// [`Self::quant_slots`] whose matrices' words the host writes in place ([`QuantSlots::put_many`]): buffers in the
    /// card's memory it maps for writing (through its BAR, where the device has mappable storage buffers; else as
    /// [`Self::quant_slots`]'s), for slots that take records as passes ask for them.
    pub fn quant_slots_mapped(&self, slots: usize, hidden: usize, ff: usize, types: [GgmlType; 2]) -> Option<QuantSlots> {
        let can = self.gpu.device.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        self.quant_slots_with(slots, hidden, ff, types, can)
    }

    /// The bytes a slot of [`Self::quant_slots`]' takes on a card; None where it makes none.
    pub fn quant_slot_bytes(hidden: usize, ff: usize, types: [GgmlType; 2]) -> Option<u64> {
        matrix_words(hidden, ff, types).map(|(_, [g, d])| ((2 * g + d) * 4) as u64)
    }

    fn quant_slots_with(&self, slots: usize, hidden: usize, ff: usize, types: [GgmlType; 2], mapped: bool) -> Option<QuantSlots> {
        let ([kg, kd], [gw, dw]) = matrix_words(hidden, ff, types)?;
        let per = ((2 * gw + dw) * 4) as u64;
        let limit = chunk_limit(&self.gpu.limits);
        let by_binding = (limit / (2 * gw * 4) as u64).min(limit / (dw * 4) as u64) as usize;
        let free = self.budget.saturating_sub(self.used.load(Ordering::Relaxed));
        let n = slots.min(by_binding).min((free / per) as usize);
        // (a write of the host's lands on a word's edge: a slot's matrices whole words, and two of them for a mapping's
        // offset, a multiple of eight bytes)
        if n == 0 || gw % 2 != 0 || dw % 2 != 0 {
            return None;
        }
        let nbytes = n as u64 * per;
        self.used.fetch_add(nbytes, Ordering::Relaxed);
        let group = |matrices: usize, kind: Kind, k: usize, rows: usize, mwords: usize| -> Group {
            let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
            let words = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("oaiy-quant-slots"),
                size: (matrices * mwords * 4) as u64,
                usage: if mapped { usage | wgpu::BufferUsages::MAP_WRITE } else { usage },
                mapped_at_creation: false,
            });
            let table = kind.table().map(|t| {
                let bytes: &[u8] = bytemuck::cast_slice(&t);
                self.gpu.upload_rows(bytes, bytes.len(), 1).remove(0).0
            });
            Group { words, kind, k, n: rows, rw: kind.row_words(k), mwords, table, cold: None, mats: matrices / n }
        };
        let gu = group(2 * n, kg, hidden, ff, gw);
        let down = group(n, kd, ff, hidden, dw);
        Some(QuantSlots { b: self.clone(), gu, down, slots: n, hidden, ff, nbytes, mapped, step: Mutex::new(None), returning: Arc::new(AtomicUsize::new(0)) })
    }
}

/// A mapped write is divided at page boundaries. Copy each worker's share directly from the records,
/// splitting only at matrix boundaries since the projections need not be adjacent in a record.
fn copy_matrices(mbytes: usize, projs: &[QuantProj], records: &[&[u8]], from: usize, part: &mut [u8]) {
    let mut at = 0;
    while at < part.len() {
        let (matrix, offset) = ((from + at) / mbytes, (from + at) % mbytes);
        let record = records[matrix / projs.len()];
        let start = projs[matrix % projs.len()].at + offset;
        let take = (mbytes - offset).min(part.len() - at);
        part[at..at + take].copy_from_slice(&record[start..start + take]);
        at += take;
    }
}

#[test]
fn deepseek_slot_copies_cross_record_and_matrix_boundaries() {
    let p = QuantProj { at: 13, dtype: GgmlType::Q2_K, k: 5120, n: 3 };
    let matrix = p.n * row_bytes_of(&p);
    // Reverse the projections and leave a gap to catch any assumption of adjacent matrices.
    let projs = [QuantProj { at: p.at + matrix + 19, ..p }, p];
    let len = projs[0].at + matrix + 32;
    let data: Vec<u8> = (0..3 * len).map(|i| (i % 251) as u8).collect();
    let records: Vec<_> = data.chunks_exact(len).collect();
    let mut expected = Vec::new();
    for record in &records {
        for proj in projs {
            expected.extend_from_slice(&record[proj.at..proj.at + matrix]);
        }
    }
    for chunk in [4096, matrix, 3 * matrix + 1] {
        let mut packed = vec![0; expected.len()];
        for (i, part) in packed.chunks_mut(chunk).enumerate() {
            copy_matrices(matrix, &projs, &records, i * chunk, part);
        }
        assert_eq!(packed, expected);
    }
}

/// The bytes of slots' matrices from byte `from` of a group's (`g`, `projs.len()` matrices a slot, the first of them slot
/// `first`'s) into `part`: each row the record's blocks as the kernels read them ([`Kind::pack_row`]), from `records[j]`
/// (slot `first + j`'s) at `projs[m]` (its matrix `m` of the slot's).
fn pack_part(g: &Group, projs: &[QuantProj], records: &[&[u8]], from: usize, part: &mut [u8]) {
    let (row_bytes, mbytes) = (g.rw * 4, g.mwords * 4);
    if g.kind.verbatim() {
        return copy_matrices(mbytes, projs, records, from, part);
    }
    let mut row = vec![0u32; g.rw];
    let mut at = 0;
    while at < part.len() {
        let byte = from + at;
        let (matrix, o) = (byte / mbytes, byte % mbytes);
        let (j, m) = (matrix / projs.len(), matrix % projs.len());
        let (r, ro) = (o / row_bytes, o % row_bytes);
        let p = &projs[m];
        let src = row_bytes_of(p);
        g.kind.pack_row(&records[j][p.at + r * src..p.at + (r + 1) * src], g.k, &mut row);
        let take = (row_bytes - ro).min(part.len() - at);
        let bytes: &[u8] = bytemuck::cast_slice(&row);
        part[at..at + take].copy_from_slice(&bytes[ro..ro + take]);
        at += take;
    }
}

/// What a record's put takes: its rows packed on the host's threads into memory of its own, and the same bytes written
/// into a card's mapped memory with nothing to pack, at DeepSeek-V4.1's shape.
#[cfg(test)]
#[test]
#[ignore = "a timing; run with --nocapture"]
fn measure_a_records_packing_and_write() {
    let Ok(b) = WgpuBackend::new(Some(4 << 30)) else { return };
    let (hidden, ff) = (5120usize, 2304usize);
    for types in [
        [GgmlType::Q2_K, GgmlType::Q2_K],
        [GgmlType::Q3_K, GgmlType::Q2_K],
        [GgmlType::IQ1_M, GgmlType::IQ1_M],
        [GgmlType::IQ2_XXS, GgmlType::IQ2_XS],
    ] {
        let gb = ff * hidden / 256 * types[0].type_size();
        let db = hidden * ff / 256 * types[1].type_size();
        let layout = QuantLayout {
            bytes: 2 * gb + db,
            proj: [QuantProj { at: 0, dtype: types[0], k: hidden, n: ff }, QuantProj { at: gb, dtype: types[0], k: hidden, n: ff }, QuantProj { at: 2 * gb, dtype: types[1], k: ff, n: hidden }],
        };
        let record: Vec<u8> = (0..layout.bytes).map(|i| (i * 131 % 251) as u8).collect();
        let slots = b.quant_slots_mapped(8, hidden, ff, types).expect("room for eight slots");
        let gw = slots.gu.mwords * 4;
        let mut packed = vec![0u8; 2 * gw];
        let reps = 20;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            pack_part(&slots.gu, &layout.proj[..2], &[&record[..]], 0, &mut packed);
        }
        let one = t.elapsed().as_secs_f64() / reps as f64;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            packed.par_chunks_mut(gw / 8).enumerate().for_each(|(i, part)| pack_part(&slots.gu, &layout.proj[..2], &[&record[..]], i * (gw / 8), part));
        }
        let many = t.elapsed().as_secs_f64() / reps as f64;
        let copy = |from: usize, part: &mut [u8]| part.copy_from_slice(&packed[from..from + part.len()]);
        let t = std::time::Instant::now();
        for _ in 0..reps {
            b.gpu.write_mapped(&[(&slots.gu.words, 0, 2 * gw, &copy as &(dyn Fn(usize, &mut [u8]) + Sync))]);
        }
        let write = t.elapsed().as_secs_f64() / reps as f64;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            slots.put(0, &record, &layout);
        }
        let put = t.elapsed().as_secs_f64() / reps as f64;
        eprintln!(
            "{types:?}: a record's gate and up ({:.1} MB) packed in {:.2} ms on one thread, {:.2} ms on eight; written mapped with nothing to pack {:.2} ms ({:.1} GB/s); a whole put {:.2} ms",
            (2 * gw) as f64 / 1e6,
            one * 1e3,
            many * 1e3,
            write * 1e3,
            (2 * gw) as f64 / write / 1e9,
            put * 1e3
        );
    }
}

/// A matrix's row's bytes in its record.
fn row_bytes_of(p: &QuantProj) -> usize {
    row_bytes(p.dtype, p.k)
}

/// Undo the layout of the three matrices in a slot. Q3_K is padded to 112 bytes on the device,
/// with a 110-byte payload in each block. The other supported types are already in GGUF order.
fn unpack_return(layout: &QuantLayout, mut packed: &[u8], out: &mut [u8]) -> bool {
    if out.len() < layout.bytes {
        return false;
    }
    for p in &layout.proj {
        let bytes = p.n * row_bytes_of(p);
        let dst = &mut out[p.at..p.at + bytes];
        if p.dtype == GgmlType::Q3_K {
            let (src, rest) = packed.split_at(bytes / 110 * 112);
            for (block, raw) in src.chunks_exact(112).zip(dst.chunks_exact_mut(110)) {
                raw.copy_from_slice(&block[..110]);
            }
            packed = rest;
        } else {
            let (src, rest) = packed.split_at(bytes);
            dst.copy_from_slice(src);
            packed = rest;
        }
    }
    true
}

#[test]
fn deepseek_slot_returns_remove_only_q3_padding() {
    let p = |at, dtype| QuantProj { at, dtype, k: 512, n: 1 };
    let layout = QuantLayout { bytes: 728, proj: [p(0, GgmlType::Q3_K), p(220, GgmlType::Q3_K), p(440, GgmlType::Q4_K)] };
    let src: Vec<_> = (0..layout.bytes).map(|i| (i % 251) as u8).collect();
    let mut packed = Vec::new();
    for block in src[..440].chunks_exact(110) {
        packed.extend_from_slice(block);
        packed.extend([0xfe, 0xff]);
    }
    packed.extend_from_slice(&src[440..]);
    let mut out = vec![0; layout.bytes + 1];
    assert!(!unpack_return(&layout, &packed, &mut out[..layout.bytes - 1]));
    assert!(unpack_return(&layout, &packed, &mut out));
    assert_eq!(out[..layout.bytes], src);
    assert_eq!(out[layout.bytes], 0);
}

/// Several overwrites of the same slot before the first read-back is consumed. The callbacks
/// must return the old bytes independently, even when consumed out of order on another thread.
#[cfg(target_endian = "little")]
#[test]
fn deepseek_slot_returns_are_bounded_and_capture_before_replacement() {
    use GgmlType::{Q2_K, Q3_K, Q4_K};
    let Ok(b) = WgpuBackend::new(Some(1 << 30)) else { return };
    let (h, f) = (512, 256);
    for [gu, down] in [[Q2_K, Q2_K], [Q2_K, Q3_K], [Q2_K, Q4_K], [Q3_K, Q2_K], [Q3_K, Q3_K]] {
        let (g, d) = (row_bytes(gu, h) * f, row_bytes(down, f) * h);
        let layout = QuantLayout {
            bytes: 2 * g + d,
            proj: [QuantProj { at: 0, dtype: gu, k: h, n: f }, QuantProj { at: g, dtype: gu, k: h, n: f }, QuantProj { at: 2 * g, dtype: down, k: f, n: h }],
        };
        let count = MAX_RETURNS + 2;
        let records: Vec<u8> = (0..count * layout.bytes).map(|i| (i % 251) as u8).collect();
        let rows: Vec<_> = records.chunks_exact(layout.bytes).collect();
        let scratch = b.quant_slots_mapped(count, h, f, [gu, down]).unwrap();
        let held = b.quant_slots(2, h, f, [gu, down]).unwrap();
        scratch.put_many(0, &rows, &layout);
        scratch.copy_slot_marked(0, &held, 1, &[]);
        let table = b.vec_of_bytes(&[0; 8]);
        let mut returns = Vec::new();
        for i in 1..=MAX_RETURNS {
            returns.push(scratch.copy_slot_returning(i, &held, 1, &[(&table, 0, i as u32)], &layout).unwrap());
        }
        // A full queue must still copy the new expert and mark its table.
        assert!(scratch.copy_slot_returning(count - 1, &held, 1, &[(&table, 1, 123)], &layout).is_none());
        let marks = b.gpu.read(table.inner.downcast_ref::<wgpu::Buffer>().unwrap(), 8);
        assert_eq!(marks, [(MAX_RETURNS as u32).to_le_bytes(), 123u32.to_le_bytes()].concat());
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut record = vec![0; layout.bytes];
                for (i, finish) in returns.into_iter().enumerate().rev() {
                    assert!(finish(&mut record));
                    assert_eq!(record, rows[i]);
                }
            });
        });
        let mut record = vec![0; layout.bytes];
        let finish = scratch.copy_slot_returning(0, &held, 1, &[], &layout).unwrap();
        assert!(finish(&mut record));
        assert_eq!(record, rows[count - 1]);
        let incomplete = QuantLayout { bytes: layout.bytes + 1, ..layout };
        assert!(scratch.copy_slot_returning(1, &held, 1, &[], &incomplete).is_none());
        let finish = scratch.copy_slot_returning(0, &held, 1, &[], &layout).unwrap();
        assert!(finish(&mut record));
        assert_eq!(record, rows[1]);
        let short = scratch.copy_slot_returning(1, &held, 1, &[], &layout).unwrap();
        assert!(!short(&mut record[..layout.bytes - 1]));
        drop(scratch.copy_slot_returning(0, &held, 1, &[], &layout).unwrap());
        b.gpu.wait(None);
        assert_eq!(scratch.returning.load(Ordering::Relaxed), 0);
    }
}

#[cfg(test)]
fn example_slots() -> Option<QuantSlots> {
    use GgmlType::{Q2_K, Q3_K};
    let b = WgpuBackend::new(Some(1 << 30)).ok()?;
    let (h, f) = (512, 256);
    let g = row_bytes(Q2_K, h) * f;
    let layout = QuantLayout {
        bytes: 2 * g + row_bytes(Q3_K, f) * h,
        proj: [QuantProj { at: 0, dtype: Q2_K, k: h, n: f }, QuantProj { at: g, dtype: Q2_K, k: h, n: f }, QuantProj { at: 2 * g, dtype: Q3_K, k: f, n: h }],
    };
    let slots = b.quant_slots(4, h, f, [Q2_K, Q3_K]).unwrap();
    let mut bytes: Vec<u8> = (0..4 * layout.bytes).map(|i| (i % 251) as u8).collect();
    for record in bytes.chunks_exact_mut(layout.bytes) {
        for block in record[..2 * g].chunks_exact_mut(84) {
            block[80..].copy_from_slice(&[0, 0x20, 0, 0x20]);
        }
        for block in record[2 * g..].chunks_exact_mut(110) {
            block[108..].copy_from_slice(&[0, 0x20]);
        }
    }
    slots.put_many(0, &bytes.chunks_exact(layout.bytes).collect::<Vec<_>>(), &layout);
    Some(slots)
}

/// Reuse a single input across calls of different shapes. Include a repeated
/// slot, out-of-order and repeated source rows, and both decode recording paths.
#[test]
fn deepseek_indexed_prompt_matches_gathered_expert_rows() {
    let Some(slots) = example_slots() else { return };
    let h = slots.hidden;
    let tokens = 69;
    let mut x: Vec<_> = (0..tokens * h).map(|i| ((i % 113) as f32 - 50.0) / 64.0).collect();
    assert!(slots.prompt_input(&x[1..]).is_none());
    if slots.prompt_cap() <= FEW_MAX {
        assert!(slots.prompt_input(&x).is_none());
        return;
    }
    let input = slots.prompt_input(&x).expect("a bf16 prompt");
    for sizes in [&[1, 2, 0, 1][..], &[32, 1, 17, 33, 3], &[1; 12], &[1, 517, 2, 1]] {
        let ids: Vec<Vec<usize>> = sizes.iter().enumerate().map(|(j, &n)| (0..n).map(|i| (17 * i + j + 3) % tokens).collect()).collect();
        let gathered: Vec<Vec<f32>> = ids.iter().map(|rows| rows.iter().flat_map(|&i| x[i * h..(i + 1) * h].iter().copied()).collect()).collect();
        let jobs: Vec<_> = gathered.iter().enumerate().map(|(j, row)| (j % 4, row.as_slice())).collect();
        let sparse: Vec<_> = jobs.iter().map(|&(slot, row)| (slot, if row.len() == h { row } else { &[] })).collect();
        let weights: Vec<_> = (0..*sizes.iter().max().unwrap()).map(|i| (i % 13) as f32 / 11.0 - 0.25).collect();
        let ws = [sizes.iter().map(|&n| &weights[..n]).collect()];
        let indices = [ids.iter().map(Vec::as_slice).collect()];
        let got = QuantSlots::begin_many_indexed(&[(&slots, &sparse)], 1.5, &ws, &input, &indices).finish().pop().unwrap();
        let call = QuantSlots::begin_many_indexed(&[(&slots, &sparse)], 1.5, &ws, &input, &indices);
        let packed = QuantSlots::finish_indexed_packed(call).pop().unwrap();
        assert_eq!(packed.len(), sizes.len());
        for (words, values) in packed.iter().zip(&got) {
            assert_eq!(2 * words.len(), values.len());
            assert!(words.iter().zip(values.chunks_exact(2)).all(|(word, pair)| {
                word.to_bits() << 16 == pair[0].to_bits() && word.to_bits() & 0xffff_0000 == pair[1].to_bits()
            }));
        }
        let want = QuantSlots::begin_many_weighted(&[(&slots, &jobs)], 1.5, &ws).finish().pop().unwrap();
        assert_eq!(got.len(), sizes.len());
        for ((y, reference), &n) in got.iter().zip(&want).zip(sizes) {
            assert_eq!(y.len(), n * h);
            assert_eq!(y.len(), reference.len());
            assert!(y.iter().zip(reference).all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
    }
    x[h + 23] = f32::from_bits(0x3f80_0001);
    assert!(slots.prompt_input(&x).is_none());
}

/// Exercise interleaved one-row and multi-row jobs, including both sides of
/// the per-expert readback threshold, with arbitrary f32 routing weights.
#[test]
fn deepseek_weighted_readback_is_the_hosts_bf16_product() {
    let Some(slots) = example_slots() else { return };
    let h = slots.hidden;
    // One packed row is 1 KiB. Cross the 8 MiB threshold in the
    // multi-row group so both shared and individual mappings run.
    for count in [37, 4210, 8220] {
        let x: Vec<_> = (0..count * h).map(|i| ((i % 37) as f32 - 15.0) / 32.0).collect();
        let jobs = [(1, &x[..h]), (2, &x[h..17 * h]), (0, &x[17 * h..18 * h]), (3, &x[18 * h..])];
        let weights: Vec<_> = (0..count).map(|i| (i % 17) as f32 / 13.0 - 0.25).collect();
        let parts = [(&slots, &jobs[..])];
        let w = [vec![&weights[..1], &weights[1..17], &weights[17..18], &weights[18..]]];
        let call = QuantSlots::begin_many_weighted(&parts, 1.5, &w);
        assert!(call.weighted());
        let got = call.finish().pop().unwrap();
        let raw = QuantSlots::forward_many(&parts, 1.5).pop().unwrap();
        assert_eq!(got.len(), jobs.len());
        for ((job, y), ws) in got.iter().zip(raw).zip(&w[0]) {
            assert_eq!(job.len(), ws.len() * h);
            assert_eq!(y.len(), job.len());
            assert!(job.iter().zip(y).enumerate().all(|(i, (v, sum))| {
                let b = (sum * ws[i / h]).to_bits();
                let expected = b.wrapping_add(0x7fff + ((b >> 16) & 1)) & 0xffff_0000;
                v.is_finite() && v.to_bits() == expected
            }));
        }
    }
}

/// The generic recording has separate down jobs. Use it as a bitwise reference while a
/// step varies its dispatch count and clamp, reorders slots and shares or changes its input.
#[test]
fn deepseek_slot_step_replays_with_new_inputs_and_slots() {
    let Some(slots) = example_slots() else { return };
    let h = slots.hidden;
    let x: Vec<f32> = (0..4 * h).map(|i| (i % 37) as f32 / 37.0 - 0.25).collect();
    let rows: Vec<_> = x.chunks_exact(h).collect();
    let shared = [(3, rows[1]), (0, rows[1]), (2, rows[1])];
    let distinct = [(1, rows[3]), (2, rows[0]), (3, rows[2])];
    let single = [(2, rows[0])];
    let mut unclamped = None;
    for (jobs, limit) in [(&shared[..], 0.0), (&single[..], 1.5), (&distinct[..], 0.0), (&shared[..], 0.125), (&distinct[..], 0.125), (&shared[..], 0.0)] {
        let reference = {
            // A busy step uses the generic scratch and the original two job lists.
            let _busy = slots.step.lock().unwrap();
            slots.forward(jobs, limit)
        };
        let got = slots.forward(jobs, limit);
        assert_eq!(got.len(), jobs.len());
        for (actual, expected) in got.iter().zip(&reference) {
            assert_eq!(actual.len(), h);
            assert!(actual.iter().zip(expected).all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
        if unclamped.is_none() {
            unclamped = Some(got);
        } else if limit == 0.125 && jobs[0].0 == 3 {
            assert_ne!(unclamped.as_ref(), Some(&got), "the test clamp must change the result");
        }
    }
}

/// One group's jobs (`jobs`, `count` of them) on `x`'s rows into `y`'s (job `j`'s row `j`), as [`QuantMoe`]'s pass
/// runs a layer the card holds whole; `skip`: a job whose matrix is `u32::MAX` skipped, its row left as it was.
#[allow(clippy::too_many_arguments)]
pub(super) fn pass(rec: &mut crate::chain::Recorder<'_>, g: &Group, x: &DeviceVec, jobs: &DeviceVec, count: usize, order: Order<'_>, y: &DeviceVec, slots: usize, skip: bool) {
    pass_with_input(rec, g, x, jobs, count, order, y, slots, skip, false);
}

#[allow(clippy::too_many_arguments)]
fn pass_with_input(rec: &mut crate::chain::Recorder<'_>, g: &Group, x: &DeviceVec, jobs: &DeviceVec, count: usize, order: Order<'_>, y: &DeviceVec, slots: usize, skip: bool, bf16_input: bool) {
    let d = rec.gpu().dummy().clone();
    let drw = rec.gpu().dummy_rw().clone();
    let buf = |v: &DeviceVec| v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector").clone();
    let (xb, jb, yb) = (buf(x), buf(jobs), buf(y));
    let ntiles = (g.n / 16) as u32;
    let (ob, blocks, rows, identity) = match order {
        Order::Jobs => (d.clone(), count, 1, 1),
        Order::DownFromGu => (d.clone(), count, 1, 2),
        Order::Blocks(o, blocks, rows) => (buf(o), blocks, rows, 0),
        Order::At(..) => unreachable!("a slots' pass orders its blocks from the first"),
    };
    let coop = rows > FEW_MAX;
    let lanes = few_lanes(g.kind, g.k);
    let (name, source) = kernel_with_input(g.kind, coop, rows, g.k, 0, false, lanes, skip, rec.gpu().subgroups32(), bf16_input);
    for first in (0..blocks).step_by(65535) {
        let these = 65535.min(blocks - first) as u32;
        let words = [g.n as u32, g.k as u32, g.rw as u32, identity, g.mwords as u32, first as u32, 0, slots as u32];
        let groups = (g.n as u32).div_ceil((256 / lanes) as u32);
        let grid = if coop { (ntiles.div_ceil(8), 1, these) } else { (groups.min(65535), groups.div_ceil(65535), these) };
        rec.dispatch_wide(name, source, [&g.words, &xb, &jb, &ob, g.table.as_ref().unwrap_or(&d), &d, &yb, &drw], &words, grid);
    }
    rec.weigh(2.0 * count as f64 * (g.n * g.k) as f64);
}

/// A range of the prompt's input rows in job order. Queue staging pieces and worker
/// boundaries can fall inside a row, and one worker can span several experts.
fn copy_inputs(jobs: &[(usize, &[f32])], mut from: usize, mut dst: &mut [u8]) {
    for &(_, x) in jobs {
        let bytes: &[u8] = bytemuck::cast_slice(x);
        if from >= bytes.len() {
            from -= bytes.len();
            continue;
        }
        let n = dst.len().min(bytes.len() - from);
        dst[..n].copy_from_slice(&bytes[from..from + n]);
        dst = &mut dst[n..];
        if dst.is_empty() {
            return;
        }
        from = 0;
    }
    assert!(dst.is_empty(), "quant slots: short input for a prompt");
}

/// Write the high halves of f32 inputs to a worker's share of the upload. Check the
/// omitted bits during the copy so arbitrary f32 inputs can use the original path.
fn pack_bf16_inputs(jobs: &[(usize, &[f32])], from: usize, mut dst: &mut [u8]) -> bool {
    debug_assert_eq!((from | dst.len()) % 2, 0);
    let mut start = from / 2;
    let mut bits = 0;
    for &(_, x) in jobs {
        if start >= x.len() {
            start -= x.len();
            continue;
        }
        let n = (dst.len() / 2).min(x.len() - start);
        let (part, rest) = dst.split_at_mut(n * 2);
        for (&v, out) in x[start..start + n].iter().zip(part.chunks_exact_mut(2)) {
            let b = v.to_bits();
            bits |= b;
            out.copy_from_slice(&((b >> 16) as u16).to_le_bytes());
        }
        dst = rest;
        if dst.is_empty() {
            break;
        }
        start = 0;
    }
    dst.is_empty() && bits & 0xffff == 0
}

/// Keep the upload out of the recorder's scratch pool: several overlapping
/// recordings on this GPU may still be using it. Retain its owner and width so
/// a job cannot accidentally bind a different card's or layer's input.
struct PromptInput {
    gpu: Arc<crate::Gpu>,
    hidden: usize,
    packed: DeviceVec,
}

fn write_packed(gpu: &crate::Gpu, x: &DeviceVec, jobs: &[(usize, &[f32])]) -> bool {
    let buffer = x.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector");
    let exact = std::sync::atomic::AtomicBool::new(true);
    let uploaded = gpu.write_with(buffer, 0, x.len * 4, &|at, dst| {
        if !pack_bf16_inputs(jobs, at, dst) {
            exact.store(false, Ordering::Relaxed);
        }
    });
    uploaded && exact.into_inner()
}

/// DeepSeek's prompt router sends bf16 values in f32 vectors. Keep half the transfer
/// and storage only if every bit is recoverable. A quick sample avoids a speculative
/// upload for callers that supply full precision rows.
pub(crate) fn packed_inputs(rec: &mut crate::chain::Recorder<'_>, jobs: &[(usize, &[f32])], len: usize) -> Option<DeviceVec> {
    if len < 256 << 10 || len % 2 != 0 || jobs.iter().any(|(_, x)| x.first().is_some_and(|v| v.to_bits() & 0xffff != 0)) {
        return None;
    }
    let x = rec.scratch(len / 2);
    if write_packed(rec.gpu(), &x, jobs) {
        Some(x)
    } else {
        rec.done_with(&x);
        None
    }
}

/// Gather large inputs directly into the write's staging memory. If the queue has
/// outstanding work on its feed or offers no staging view, use the normal ordered upload.
fn upload_inputs(b: &WgpuBackend, x: &DeviceVec, jobs: &[(usize, &[f32])]) {
    let bytes = x.len * 4;
    if bytes >= 128 << 10 {
        let buf = x.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector");
        if b.gpu.write_with(buf, 0, bytes, &|at, dst| copy_inputs(jobs, at, dst)) {
            return;
        }
    }
    if let [(_, input)] = jobs {
        DeviceChain::upload(b, x, input);
    } else {
        let mut xs = Vec::with_capacity(x.len);
        for &(_, input) in jobs {
            xs.extend_from_slice(input);
        }
        DeviceChain::upload(b, x, &xs);
    }
}

#[test]
fn deepseek_slot_prompt_bf16_requires_all_bits_to_round_trip() {
    // Every bf16 pattern, including both zeroes and NaN payloads. Split one job
    // inside a worker's range and one exactly on its boundary.
    let mut xs: Vec<_> = (0..65536u32).map(|i| f32::from_bits(i << 16)).collect();
    let jobs = [(1, &xs[..1854]), (0, &xs[1854..4096]), (2, &xs[4096..])];
    let mut packed = vec![0u8; xs.len() * 2];
    for (i, part) in packed.chunks_mut(4096).enumerate() {
        assert!(pack_bf16_inputs(&jobs, i * 4096, part));
    }
    for (pair, x) in packed.chunks_exact(2).zip(&xs) {
        assert_eq!(u32::from(u16::from_le_bytes([pair[0], pair[1]])) << 16, x.to_bits());
    }
    for bit in 0..16 {
        xs[65535] = f32::from_bits(0x3f80_0000 | (1 << bit));
        assert!(!pack_bf16_inputs(&[(0, &xs)], 0, &mut packed));
    }
}

#[test]
fn deepseek_slot_prompt_inputs_cross_job_and_worker_boundaries() {
    let xs: Vec<_> = (0..32789u32).map(|i| f32::from_bits(i.wrapping_mul(2654435761))).collect();
    let jobs = [(4, &xs[17000..]), (0, &xs[..0]), (2, &xs[..300]), (4, &xs[300..17000])];
    let flat: Vec<f32> = jobs.iter().flat_map(|&(_, input)| input.iter().copied()).collect();
    let expected: &[u8] = bytemuck::cast_slice(&flat);
    for size in [113, 4096, 15789 * 4, expected.len()] {
        let mut got = vec![0u8; expected.len()];
        for (i, dst) in got.chunks_mut(size).enumerate() {
            copy_inputs(&jobs, i * size, dst);
        }
        assert_eq!(got, expected);
    }
}

/// As `many_order` for both passes, sorting the jobs once instead of sorting every row twice.
/// Count padded tiles per slot, including repeated jobs for a slot. A 32-row tile decodes
/// the weights once for two independent 16-row products, but a sparse second half still
/// costs a full product. Use it when at least a quarter of the weight decodes go away.
fn prompt_orders(jobs: impl Iterator<Item = (usize, usize)>, max_block: usize) -> (usize, Vec<u32>, Vec<u32>) {
    let mut start = 0usize;
    let mut runs: Vec<_> = jobs.map(|(slot, rows)| {
        let range = start..start + rows;
        start += rows;
        (slot, range)
    }).collect();
    runs.sort_by_key(|r| r.0);
    let slots = || runs.chunk_by(|a, b| a.0 == b.0);
    let mut block = max_block;
    if max_block == 32 {
        let (mut small, mut large) = (0usize, 0usize);
        for same in slots() {
            let n = same.iter().map(|r| r.1.len()).sum::<usize>();
            small += n.div_ceil(16);
            large += n.div_ceil(32);
        }
        if 4 * large > 3 * small {
            block = 16;
        }
    }
    let mut down = Vec::with_capacity(start + runs.len() * (block - 1));
    let mut gu = Vec::with_capacity(2 * down.capacity());
    for same in slots() {
        let at = down.len();
        for (_, rows) in same {
            down.extend(rows.clone().map(|i| i as u32));
        }
        let end = down.len();
        down.resize(end.next_multiple_of(block), u32::MAX);
        for mat in [0, 1] {
            gu.extend(down[at..end].iter().map(|&r| 2 * r + mat));
            gu.resize(gu.len().next_multiple_of(block), u32::MAX);
        }
    }
    (block, gu, down)
}

#[test]
fn deepseek_slot_prompt_orders_count_tiles_after_grouping() {
    for (jobs, wide) in [
        (vec![(2, 2), (0, 16), (3, 3)], 16),
        (vec![(2, 17), (0, 4), (3, 3), (1, 6)], 16),
        (vec![(2, 17), (0, 4), (3, 3)], 32),
        (vec![(2, 80), (0, 4), (3, 3), (1, 6)], 32),
        (vec![(2, 9), (0, 2), (2, 9)], 32),
        (vec![(0, 64), (1, 95), (2, 32)], 32),
    ] {
        for cap in [FEW_MAX, 16, 32] {
            let (block, gu, down) = prompt_orders(jobs.iter().copied(), cap);
            assert_eq!(block, cap.min(wide), "{jobs:?}");
            let (mut jgu, mut jd) = (Vec::new(), Vec::new());
            for &(slot, count) in &jobs {
                let s = slot as u32;
                for _ in 0..count {
                    let r = (jd.len() / 2) as u32;
                    jgu.extend([2 * s, r, 2 * s + 1, r]);
                    jd.extend([s, r]);
                }
            }
            assert_eq!(gu, many_order(&jgu, block));
            assert_eq!(down, many_order(&jd, block));
        }
    }
}

impl QuantSlots {
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// The bytes these take on the GPU.
    pub fn nbytes(&self) -> u64 {
        self.nbytes
    }

    /// Whether an expert laid out as `layout` lays it out goes into these slots (its shapes and types theirs).
    pub fn fits(&self, layout: &QuantLayout) -> bool {
        let [g, u, d] = &layout.proj;
        let kind = |p: &QuantProj| Kind::of(p.dtype);
        (g.k, g.n, u.k, u.n, d.k, d.n) == (self.hidden, self.ff, self.hidden, self.ff, self.ff, self.hidden)
            && kind(g) == Some(self.gu.kind)
            && kind(u) == Some(self.gu.kind)
            && kind(d) == Some(self.down.kind)
            && layout.proj.iter().all(|p| p.at + p.n * row_bytes_of(p) <= layout.bytes)
    }

    /// Slot `slot`'s expert made `record`'s (as `layout` lays it out, which [`Self::fits`]): its matrices' rows written
    /// where the groups keep that slot's, there for every call after.
    pub fn put(&self, slot: usize, record: &[u8], layout: &QuantLayout) {
        self.put_many(slot, &[record], layout);
    }

    /// Slots `first..` made `records`' experts (each as `layout` lays it out). Mapped slots ([`WgpuBackend::
    /// quant_slots_mapped`]) take the gate's and up's rows of them all and the down's written in place by the host's
    /// threads, at once; others, the rows packed here and written by the queue. Nothing may be running on these slots.
    pub fn put_many(&self, first: usize, records: &[&[u8]], layout: &QuantLayout) {
        self.put_many_with_workers(first, records, layout, 16);
    }

    /// As [`Self::put_many`], limiting the workers filling a mapped upload. A smaller
    /// upload can leave more host bandwidth for a simultaneous larger one.
    pub fn put_many_with_workers(&self, first: usize, records: &[&[u8]], layout: &QuantLayout, workers: usize) {
        let n = records.len();
        assert!(first + n <= self.slots && self.fits(layout), "quant slots: slots {first}..{} of {}, or an expert of another shape", first + n, self.slots);
        assert!(records.iter().all(|r| r.len() >= layout.bytes), "quant slots: a record shorter than its layout");
        if n == 0 {
            return;
        }
        let [pg, pu, pd] = layout.proj;
        let (gw, dw) = (self.gu.mwords * 4, self.down.mwords * 4);
        let gu_fill = |from: usize, part: &mut [u8]| pack_part(&self.gu, &[pg, pu], records, from, part);
        let d_fill = |from: usize, part: &mut [u8]| pack_part(&self.down, &[pd], records, from, part);
        let gpu = &self.b.gpu;
        if self.mapped {
            gpu.write_mapped_with_workers(&[
                (&self.gu.words, (2 * first * gw) as u64, 2 * n * gw, &gu_fill as &(dyn Fn(usize, &mut [u8]) + Sync)),
                (&self.down.words, (first * dw) as u64, n * dw, &d_fill),
            ], workers);
            return;
        }
        let write = |g: &Group, proj: &[QuantProj], fill: &(dyn Fn(usize, &mut [u8]) + Sync)| {
            let matrix = g.mwords * 4;
            let bytes = proj.len() * matrix;
            let offset = (first * bytes) as u64;
            // A single expert's contiguous matrices can go straight to the queue. For a large batch
            // fill the queue's staging memory in place when available, avoiding a second full copy.
            if n == 1 && g.kind.verbatim() && proj.windows(2).all(|p| p[0].at + matrix == p[1].at) {
                let start = proj[0].at;
                gpu.write(&g.words, offset, &records[0][start..start + bytes]);
                return;
            }
            if n * bytes >= 8 << 20 && gpu.write_with(&g.words, offset, n * bytes, fill) {
                return;
            }
            let mut packed = vec![0u8; n * bytes];
            packed.par_chunks_mut(matrix).enumerate().for_each(|(i, part)| fill(i * matrix, part));
            gpu.write(&g.words, offset, &packed);
        };
        write(&self.gu, &[pg, pu], &gu_fill);
        write(&self.down, &[pd], &d_fill);
        // (the writes sent, and their staging let go)
        gpu.queue().submit([]);
        gpu.wait(None);
    }

    /// `to`'s slot `at` made what slot `from` of these holds (both sets on one GPU, of one shape and types): its
    /// matrices' words copied by the GPU, in its turn after the work submitted before it, and `marks` (`(table, value's
    /// place, value)` each) written in the same submission, as [`crate::exl3::Exl3Slots::copy_slot_marked`] copies.
    pub fn copy_slot_marked(&self, from: usize, to: &QuantSlots, at: usize, marks: &[(&DeviceVec, usize, u32)]) {
        self.copy_slot(from, to, at, marks, None);
    }

    /// As [`Self::copy_slot_marked`], also saving the old destination before overwriting it. The
    /// returned function waits for this submission only and writes the displaced expert's original
    /// GGUF record into the caller's buffer. It can run on a background thread. On unsupported
    /// layouts or a full read-back queue the copy still runs and returns None. A failed map or a
    /// short output returns false, so the caller can fetch the record from the file instead.
    pub fn copy_slot_returning(&self, from: usize, to: &QuantSlots, at: usize, marks: &[(&DeviceVec, usize, u32)], old: &QuantLayout) -> Option<Box<dyn FnOnce(&mut [u8]) -> bool + Send>> {
        use std::time::Duration;
        let gpu = &self.b.gpu;
        let bytes = ((2 * to.gu.mwords + to.down.mwords) * 4) as u64;
        let size = bytes.next_power_of_two();
        // Only a compact record can be reconstructed byte for byte. The GPU never saw any gaps.
        let supported = cfg!(target_endian = "little")
            && size <= gpu.limits.max_buffer_size
            && old.proj.iter().all(|p| matches!(p.dtype, GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::Q4_K))
            && to.fits(old)
            && old.proj.iter().enumerate().all(|(i, p)| p.at + p.n * row_bytes_of(p) == old.proj.get(i + 1).map_or(old.bytes, |next| next.at))
            && old.proj[0].at == 0;
        if !supported || self.returning.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| (n < MAX_RETURNS).then_some(n + 1)).is_err() {
            self.copy_slot_marked(from, to, at, marks);
            return None;
        }
        let permit = Arc::new(ReturnPermit(Arc::clone(&self.returning)));
        let mapping = Arc::clone(&permit);
        let staging = gpu.staging(size);
        let index = self.copy_slot(from, to, at, marks, Some(&staging));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..bytes).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r.is_ok());
            drop(mapping);
        });
        let (gpu, layout) = (Arc::clone(gpu), *old);
        Some(Box::new(move |out| {
            let _permit = permit;
            let mapped = match rx.try_recv() {
                Ok(ok) => ok,
                Err(_) => {
                    let wait = wgpu::PollType::Wait { submission_index: Some(index), timeout: Some(Duration::from_secs(5)) };
                    // Another thread polling the device may have taken the callback but not run it yet.
                    gpu.device.poll(wait).is_ok() && rx.recv_timeout(Duration::from_secs(1)).unwrap_or(false)
                }
            };
            if !mapped {
                return false;
            }
            let ok = match staging.slice(..bytes).get_mapped_range() {
                Ok(view) => unpack_return(&layout, &view, out),
                Err(_) => false,
            };
            staging.unmap();
            gpu.unstage(vec![(size, staging)]);
            ok
        }))
    }

    fn copy_slot(&self, from: usize, to: &QuantSlots, at: usize, marks: &[(&DeviceVec, usize, u32)], save: Option<&wgpu::Buffer>) -> wgpu::SubmissionIndex {
        assert!(Arc::ptr_eq(&self.b.gpu, &to.b.gpu) && from < self.slots && at < to.slots, "quant slots: a copy between GPUs, or past the slots");
        assert!((self.hidden, self.ff, self.gu.kind, self.down.kind) == (to.hidden, to.ff, to.gu.kind, to.down.kind), "quant slots: a copy between experts of other shapes");
        let gpu = &self.b.gpu;
        let buf = |v: &DeviceVec| v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU vector").clone();
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("oaiy-quant-slot-copy") });
        if let Some(staging) = save {
            let (gu, down) = ((2 * to.gu.mwords * 4) as u64, (to.down.mwords * 4) as u64);
            enc.copy_buffer_to_buffer(&to.gu.words, at as u64 * gu, staging, 0, gu);
            enc.copy_buffer_to_buffer(&to.down.words, at as u64 * down, staging, gu, down);
        }
        for (a, b, per) in [(&self.gu, &to.gu, 2usize), (&self.down, &to.down, 1)] {
            let words = (per * a.mwords * 4) as u64;
            enc.copy_buffer_to_buffer(&a.words, from as u64 * words, &b.words, at as u64 * words, words);
        }
        let _one = self.b.serial.lock().unwrap_or_else(|p| p.into_inner());
        for (table, place, value) in marks {
            assert!(*place < table.len, "quant slots: a mark past its table");
            gpu.queue().write_buffer(&buf(table), (*place * 4) as u64, &value.to_le_bytes());
        }
        gpu.queue().submit([enc.finish()])
    }

    /// `jobs`' experts (each a slot and its rows, `[rows, hidden]`), in one recording: gate and up, the SwiGLU clamped
    /// at `limit` (0: none), then down. Each job's output, `[rows, hidden]`, unweighted. A job of one row runs as a
    /// decode step's (a workgroup some rows of the matrix), more rows as a prompt's (each expert's rows in blocks, a
    /// row's weights decoded once a block).
    pub fn forward(&self, jobs: &[(usize, &[f32])], limit: f32) -> Vec<Vec<f32>> {
        Self::forward_many(&[(self, jobs)], limit).pop().expect("one set of slots, one set of outputs")
    }

    /// [`Self::forward`] of several sets of slots on one GPU, in one recording and one read back.
    pub fn forward_many(parts: &[(&QuantSlots, &[(usize, &[f32])])], limit: f32) -> Vec<Vec<Vec<f32>>> {
        Self::begin_many(parts, limit).finish()
    }

    /// [`Self::forward_many`] begun: recorded and submitted, its outputs left for [`SlotsBegun::finish`]. A job of one
    /// row is recorded as a decode step's and a job of more as a prompt's whatever it is called with (a set's jobs of
    /// each kind recorded apart), so its output is the same bits whichever jobs share its call.
    pub fn begin_many<'a>(parts: &[(&'a QuantSlots, &[(usize, &[f32])])], limit: f32) -> SlotsBegun<'a> {
        Self::begin_parts(parts, limit, None, None)
    }

    /// Like [`Self::begin_many`], applying one routing weight per row and rounding
    /// the product to bf16 before readback. Weights follow the sets and jobs in
    /// `parts`. The host still adds the experts in its original order.
    pub fn begin_many_weighted<'a>(parts: &[(&'a QuantSlots, &[(usize, &[f32])])], limit: f32, weights: &[Vec<&[f32]>]) -> SlotsBegun<'a> {
        assert_eq!(parts.len(), weights.len());
        for ((s, jobs), rows) in parts.iter().zip(weights) {
            assert_eq!(s.hidden % 2, 0);
            assert_eq!(jobs.len(), rows.len());
            assert!(jobs.iter().zip(rows).all(|((_, x), w)| x.len() == w.len() * s.hidden));
        }
        Self::begin_parts(parts, limit, Some(weights), None)
    }

    // A 32-row cooperative kernel needs 23,808 bytes of workgroup memory.
    fn prompt_cap(&self) -> usize {
        if !coop_on(&self.b.gpu) || std::env::var_os("OAIY_QUANT_MOE_NO_COOP").is_some() {
            FEW_MAX
        } else if self.b.gpu.limits.max_compute_workgroup_storage_size >= 23_808 {
            32
        } else {
            16
        }
    }

    /// Upload a layer's original prompt rows once for all its expert calls
    /// on this card. The vector is an opaque handle for [`Self::begin_many_indexed`].
    /// None if the card cannot use cooperative kernels, staging is unavailable,
    /// or even one input would lose precision when stored as bf16.
    pub fn prompt_input(&self, x: &[f32]) -> Option<DeviceVec> {
        if self.prompt_cap() <= FEW_MAX || x.is_empty() || self.hidden % 2 != 0 || x.len() % self.hidden != 0 || x.len() > u32::MAX as usize {
            return None;
        }
        let bytes = x.len() as u64 * 2;
        let limits = &self.b.gpu.limits;
        if bytes > limits.max_buffer_size || bytes > u64::from(limits.max_storage_buffer_binding_size) {
            return None;
        }
        let packed = self.b.vec(x.len() / 2);
        if !write_packed(&self.b.gpu, &packed, &[(0, x)]) {
            return None;
        }
        let prompt = PromptInput { gpu: Arc::clone(&self.b.gpu), hidden: self.hidden, packed };
        Some(DeviceVec { len: prompt.packed.len, inner: Arc::new(prompt) })
    }

    /// Like [`Self::begin_many_weighted`] with indices into [`Self::prompt_input`].
    /// The index lists follow the sets, jobs and rows in `weights`. A one-row
    /// job still uses the ordinary input slice in `parts` to preserve its
    /// decode arithmetic. A multi-row job may pass an empty slice instead.
    pub fn begin_many_indexed<'a>(
        parts: &[(&'a QuantSlots, &[(usize, &[f32])])],
        limit: f32,
        weights: &[Vec<&[f32]>],
        input: &DeviceVec,
        indices: &[Vec<&[usize]>],
    ) -> SlotsBegun<'a> {
        let prompt = input.inner.downcast_ref::<PromptInput>().expect("quant slots: expected a prompt input");
        assert_eq!(parts.len(), weights.len());
        assert_eq!(parts.len(), indices.len());
        let tokens = prompt.packed.len * 2 / prompt.hidden;
        for (((s, jobs), ws), ids) in parts.iter().zip(weights).zip(indices) {
            assert!(Arc::ptr_eq(&s.b.gpu, &prompt.gpu) && s.hidden == prompt.hidden, "quant slots: wrong prompt input device or width");
            assert_eq!(jobs.len(), ws.len());
            assert_eq!(jobs.len(), ids.len());
            for (((slot, x), w), rows) in jobs.iter().zip(ws).zip(ids) {
                assert!(*slot < s.slots && rows.len() == w.len() && rows.iter().all(|&i| i < tokens), "quant slots: invalid prompt job");
                assert!(x.len() == rows.len() * s.hidden || (rows.len() > 1 && x.is_empty()), "quant slots: invalid prompt row count");
            }
        }
        Self::begin_parts(parts, limit, Some(weights), Some((prompt, indices)))
    }

    /// Finish an indexed call without expanding its weighted bf16 results.
    /// Every returned f32 is an opaque word, with the earlier value's bits
    /// in its low half. Each indexed job has its own read, so the ordinary
    /// word readback already gives the final allocation for that job.
    pub fn finish_indexed_packed(mut call: SlotsBegun<'_>) -> Vec<Vec<Vec<f32>>> {
        assert!(call.weighted || call.launched.is_none(), "quant slots: packed output requires weighted jobs");
        // The recorded widths count packed words. Select the plain word
        // readback in SlotsBegun::finish instead of expanding them there.
        call.weighted = false;
        call.finish()
    }

    fn begin_parts<'a>(
        parts: &[(&'a QuantSlots, &[(usize, &[f32])])],
        limit: f32,
        weights: Option<&[Vec<&[f32]>]>,
        indexed: Option<(&PromptInput, &[Vec<&[usize]>])>,
    ) -> SlotsBegun<'a> {
        let jobs: Vec<usize> = parts.iter().map(|(_, jobs)| jobs.len()).collect();
        let Some(&(first, _)) = parts.first() else { return SlotsBegun { launched: None, held: Vec::new(), subs: Vec::new(), jobs, weighted: false } };
        assert!(parts.iter().all(|(s, _)| Arc::ptr_eq(&s.b.gpu, &first.b.gpu)), "quant slots: sets on more than one GPU in one call");
        // (set, its jobs' places in its list, the jobs): each set's jobs of one row, then of more
        let mut subs: Vec<(usize, Vec<usize>, Vec<(usize, &[f32])>)> = Vec::new();
        for (i, (s, jobs)) in parts.iter().enumerate() {
            for one in [true, false] {
                let mine: Vec<usize> = (0..jobs.len()).filter(|&j| {
                    if let Some((_, ids)) = indexed {
                        let rows = ids[i][j].len();
                        rows > 0 && (rows == 1) == one
                    } else {
                        !jobs[j].1.is_empty() && (jobs[j].1.len() == s.hidden) == one
                    }
                }).collect();
                if !mine.is_empty() {
                    let these = mine.iter().map(|&j| jobs[j]).collect();
                    subs.push((i, mine, these));
                }
            }
        }
        if subs.is_empty() {
            return SlotsBegun { launched: None, held: Vec::new(), subs: Vec::new(), jobs, weighted: false };
        }
        let mut rec = crate::chain::Recorder::new(&first.b);
        // (a step's jobs through each set's kept vectors, their bind groups kept with them, where every part has its
        // own: as Exl3Slots' calls)
        let mut steps: Vec<Option<std::sync::MutexGuard<'a, Option<StepScratch>>>> = subs
            .iter()
            .map(|(i, _, these)| {
                let s = parts[*i].0;
                (these.len() <= STEP_JOBS && these.iter().all(|(_, x)| x.len() == s.hidden)).then(|| s.step.try_lock().ok()).flatten()
            })
            .collect();
        let weighted = weights.is_some();
        rec.keep_groups(!weighted && steps.iter().all(Option::is_some));
        // A recipe replaces the entire recording, before its reads. Several pools in one
        // recording still use their own stable vectors but record their dispatches together.
        let replay = !weighted && subs.len() == 1 && !crate::profile::chain_on() && !crate::profile::pieces_on();
        let recorded: Vec<(DeviceVec, Vec<usize>)> = subs
            .iter()
            .zip(&mut steps)
            .map(|((i, mine, these), step)| {
                let s = parts[*i].0;
                match step {
                    Some(g) => s.record_step(&mut rec, these, limit, g.get_or_insert_with(|| s.step_scratch()), replay),
                    None => {
                        let prompt = indexed.map(|(input, ids)| (input, mine.as_slice(), ids[*i].as_slice()));
                        s.record(&mut rec, these, limit, prompt).expect("jobs with rows")
                    }
                }
            })
            .collect();
        let mut reads = Vec::with_capacity(subs.len());
        for ((i, mine, _), (out, rows)) in subs.into_iter().zip(recorded) {
            let h = parts[i].0.hidden;
            let (out, h) = if let Some(weights) = weights {
                // The one-row and multi-row groups may be interleaved in the
                // caller's list. Gather weights in the recording's row order.
                let w: Vec<u32> = mine.iter().flat_map(|&j| weights[i][j].iter().map(|v| v.to_bits())).collect();
                (pack_weighted(&mut rec, &out, &w, h), h / 2)
            } else {
                (out, h)
            };
            // Indexed calls can keep the packed words through the final sum.
            // Read straight into per-expert vectors even for small sets in
            // these calls. The recorder shares staging for small reads.
            if (indexed.is_some() || out.len >= 2 << 20) && mine.len() > 1 {
                let mut offset = 0;
                for (job, n) in mine.into_iter().zip(rows) {
                    rec.read_range(&out, offset, n * h);
                    reads.push((i, vec![job], vec![n], h));
                    offset += n * h;
                }
                debug_assert_eq!(offset, out.len);
            } else {
                rec.read(&out);
                reads.push((i, mine, rows, h));
            }
        }
        let launched = Some(Box::new(rec).launch());
        let subs = reads;
        let held = steps.into_iter().flatten().map(|g| Box::new(g) as Box<dyn crate::exl3::Held + 'a>).collect();
        SlotsBegun { launched, held, subs, jobs, weighted }
    }

    /// A step's kept vectors for these slots ([`StepScratch`]).
    fn step_scratch(&self) -> StepScratch {
        let (h, f, n) = (self.hidden, self.ff, STEP_JOBS);
        let v = |len: usize| self.b.vec(len);
        StepScratch { x: v(n * h), jgu: v(4 * n), out_gu: v(2 * n * f), act: v(n * f), out_d: v(n * h), recipes: Default::default() }
    }

    /// One row per job with the step vectors locked through completion. The router usually
    /// sends the same input to all these experts, so only upload that row once.
    fn record_step(&self, rec: &mut crate::chain::Recorder, jobs: &[(usize, &[f32])], limit: f32, s: &mut StepScratch, replay: bool) -> (DeviceVec, Vec<usize>) {
        let n = jobs.len();
        debug_assert!((1..=STEP_JOBS).contains(&n));
        assert!(jobs.iter().all(|&(slot, x)| slot < self.slots && x.len() == self.hidden), "quant slots: a step's slot or input row");
        let first = jobs[0].1;
        let shared = jobs.iter().all(|&(_, x)| std::ptr::eq(x, first));
        if shared {
            DeviceChain::upload(&self.b, &s.x, first);
        } else {
            let mut xs = Vec::with_capacity(n * self.hidden);
            for &(_, x) in jobs {
                xs.extend_from_slice(x);
            }
            DeviceChain::upload(&self.b, &s.x, &xs);
        }
        let mut ids = [0u32; 4 * STEP_JOBS];
        for (r, &(slot, _)) in jobs.iter().enumerate() {
            let x = if shared { 0 } else { r as u32 };
            ids[4 * r..4 * r + 4].copy_from_slice(&[2 * slot as u32, x, 2 * slot as u32 + 1, x]);
        }
        DeviceChain::upload(&self.b, &s.jgu, bytemuck::cast_slice(&ids[..4 * n]));
        let recipe = &mut s.recipes[n - 1];
        if let Some((_, dispatches)) = recipe.as_ref().filter(|(bits, _)| replay && *bits == limit.to_bits()) {
            rec.replay(dispatches.clone());
        } else {
            pass(rec, &self.gu, &s.x, &s.jgu, 2 * n, Order::Jobs, &s.out_gu, self.slots, false);
            swiglu_pairs(rec, &s.out_gu, &s.act, self.ff, n, limit);
            pass(rec, &self.down, &s.act, &s.jgu, n, Order::DownFromGu, &s.out_d, self.slots, false);
            if replay {
                *recipe = rec.recipe().map(|dispatches| (limit.to_bits(), dispatches));
            }
        }
        (DeviceVec { len: n * self.hidden, inner: s.out_d.inner.clone() }, vec![1; n])
    }

    /// `jobs` recorded into `rec` as [`Self::forward`] runs them, through the recording's scratch.
    /// The vector their outputs will be in (`[rows, hidden]` each, in order) and each
    /// job's rows; None where they have no rows.
    fn record(
        &self,
        rec: &mut crate::chain::Recorder,
        jobs: &[(usize, &[f32])],
        limit: f32,
        indexed: Option<(&PromptInput, &[usize], &[&[usize]])>,
    ) -> Option<(DeviceVec, Vec<usize>)> {
        let (h, f) = (self.hidden, self.ff);
        let rows: Vec<usize> = match indexed {
            Some((_, mine, ids)) => mine.iter().map(|&j| ids[j].len()).collect(),
            None => jobs.iter().map(|(_, x)| x.len() / h).collect(),
        };
        let pairs: usize = rows.iter().sum();
        if pairs == 0 {
            return None;
        }
        assert!(jobs.iter().all(|&(s, x)| s < self.slots && x.len() % h == 0), "quant slots: a job's slot or rows");
        let one = rows.iter().all(|&n| n == 1);
        let cap = if one { FEW_MAX } else { self.prompt_cap() };
        let indexed = indexed.filter(|_| cap > FEW_MAX);
        // Only gate/up read the original prompt. Down reads the corresponding
        // SwiGLU result in submission order, just as for gathered inputs.
        let (mut jobs_gu, mut jobs_d) = (Vec::with_capacity(4 * pairs), Vec::with_capacity(2 * pairs));
        let mut r = 0u32;
        for (j, (&(slot, _), &n)) in jobs.iter().zip(&rows).enumerate() {
            for k in 0..n {
                let src = indexed.map_or(r, |(_, mine, ids)| ids[mine[j]][k] as u32);
                jobs_gu.extend([2 * slot as u32, src, 2 * slot as u32 + 1, src]);
                jobs_d.extend([slot as u32, r]);
                r += 1;
            }
        }
        let b = &self.b;
        let up = |v: &DeviceVec, data: &[u32]| DeviceChain::upload(b, v, bytemuck::cast_slice(data));
        let packed = if let Some((prompt, _, _)) = indexed {
            Some(prompt.packed.clone())
        } else if cap > FEW_MAX {
            packed_inputs(rec, jobs, pairs * h)
        } else {
            None
        };
        let bf16_input = packed.is_some();
        let x = packed.unwrap_or_else(|| {
            assert!(jobs.iter().zip(&rows).all(|((_, x), &n)| x.len() == n * h), "quant slots: missing ordinary input");
            let x = rec.scratch(pairs * h);
            upload_inputs(b, &x, jobs);
            x
        });
        let (jgu, jd) = (rec.scratch(4 * pairs), rec.scratch(2 * pairs));
        let (out_gu, act, out_d) = (rec.scratch(2 * pairs * f), rec.scratch(pairs * f), rec.scratch(pairs * h));
        up(&jgu, &jobs_gu);
        up(&jd, &jobs_d);
        let swiglu = |rec: &mut crate::chain::Recorder| swiglu_pairs(rec, &out_gu, &act, f, pairs, limit);
        if one {
            pass(rec, &self.gu, &x, &jgu, 2 * pairs, Order::Jobs, &out_gu, self.slots, false);
            swiglu(rec);
            pass(rec, &self.down, &act, &jd, pairs, Order::Jobs, &out_d, self.slots, false);
        } else {
            let (block, ogu, od) = prompt_orders(jobs.iter().zip(&rows).map(|(&(slot, _), &n)| (slot, n)), cap);
            let (ogv, odv) = (rec.scratch(ogu.len()), rec.scratch(od.len()));
            up(&ogv, &ogu);
            up(&odv, &od);
            pass_with_input(rec, &self.gu, &x, &jgu, 2 * pairs, Order::Blocks(&ogv, ogu.len() / block, block), &out_gu, self.slots, false, bf16_input);
            swiglu(rec);
            pass(rec, &self.down, &act, &jd, pairs, Order::Blocks(&odv, od.len() / block, block), &out_d, self.slots, false);
        }
        Some((out_d, rows))
    }

    /// Whether these are on `b`'s device.
    pub(crate) fn on(&self, b: &WgpuBackend) -> bool {
        self.b.same_device(b)
    }

    /// The hidden width these experts take and give.
    pub(crate) fn hidden(&self) -> usize {
        self.hidden
    }

    /// Their gates' and ups' words' buffer (what knows them on their device).
    pub(crate) fn words(&self) -> &wgpu::Buffer {
        &self.gu.words
    }

    /// A fused pass's vectors for `k` jobs ([`Self::record_fused`]), on the device for good (a program's arena's).
    pub(crate) fn fused_scratch(&self, k: usize) -> QuantFused {
        QuantFused { out_gu: self.b.vec(2 * k * self.ff), act: self.b.vec(k * self.ff) }
    }

    /// `k` one-row jobs of row 0 of `x` (`[hidden]`), their gate and up jobs `jgu` (`(2 slot, 0)` and `(2 slot + 1, 0)`
    /// each) and down jobs `jd` (`(slot, job)`) written on the device (a fused step's candidates, `exl3::ProgramStep::
    /// Held`), recorded into `rec` through `s` into `out` (`[k, hidden]`): each job's output as [`Self::forward`] makes
    /// it (the same kernels and order), a job whose slot is `u32::MAX` skipped (its row left as it was).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_fused(&self, rec: &mut crate::chain::Recorder<'_>, x: &DeviceVec, jgu: &DeviceVec, jd: &DeviceVec, k: usize, s: &QuantFused, out: &DeviceVec, limit: f32) {
        pass(rec, &self.gu, x, jgu, 2 * k, Order::Jobs, &s.out_gu, self.slots, true);
        swiglu_pairs(rec, &s.out_gu, &s.act, self.ff, k, limit);
        pass(rec, &self.down, &s.act, jd, k, Order::Jobs, out, self.slots, true);
    }
}

/// [`QuantSlots::record_fused`]'s vectors beside its inputs and output: the gate's and up's sums, the SwiGLU's.
pub(crate) struct QuantFused {
    out_gu: DeviceVec,
    act: DeviceVec,
}

/// Match the host's f32 product followed by round-to-nearest-even bf16.
/// The two products are independent. No reduction or change of summation order.
const PACK_WEIGHTED: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

fn rounded(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) { return (b >> 16u) | 0x40u; }
    return (b + 0x7fffu + ((b >> 16u) & 1u)) >> 16u;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let row = id.y + id.z * 65535u;
    if (id.x >= p[0].x || row >= p[0].y) { return; }
    let i = row * p[0].x + id.x;
    let v = x[i] * weights[row];
    dst[i] = rounded(v.x) | (rounded(v.y) << 16u);
}
"#;

fn pack_weighted(rec: &mut crate::chain::Recorder<'_>, out: &DeviceVec, weights: &[u32], hidden: usize) -> DeviceVec {
    debug_assert_eq!(out.len, weights.len() * hidden);
    let route = rec.host_table(weights);
    let packed = rec.scratch(out.len / 2);
    let (d, drw) = (rec.gpu().dummy().clone(), rec.gpu().dummy_rw().clone());
    let buf = |v: &DeviceVec| v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector").clone();
    let (cols, rows) = ((hidden / 2) as u32, weights.len() as u32);
    let grid = (cols.div_ceil(256), rows.min(65535), rows.div_ceil(65535));
    rec.dispatch_wide("quant-slots-pack-weighted", PACK_WEIGHTED, [&buf(out), &buf(&route), &d, &d, &d, &d, &buf(&packed), &drw], &[cols, rows], grid);
    packed
}

/// [`SWIGLU_BF16`] of `pairs` pairs of `ff` (`gu`, as the gate and up pass leaves them) into `act`.
fn swiglu_pairs(rec: &mut crate::chain::Recorder<'_>, gu: &DeviceVec, act: &DeviceVec, ff: usize, pairs: usize, limit: f32) {
    let (d, drw) = (rec.gpu().dummy().clone(), rec.gpu().dummy_rw().clone());
    let buf = |v: &DeviceVec| v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector").clone();
    let groups = ((pairs * ff) as u32).div_ceil(256);
    rec.dispatch_wide("quant-slots-swiglu-bf16", SWIGLU_BF16, [&buf(gu), &d, &d, &d, &d, &d, &buf(act), &drw], &[ff as u32, pairs as u32, limit.to_bits()], (groups.min(65535), groups.div_ceil(65535).max(1), 1));
}
