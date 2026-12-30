//! A decode step's ops chained on the adapter ([`ggml_rs::chain`]): vectors kept in buffers here, the ops recorded and
//! run in one compute pass of one submit, only what the host asks for read back. The quantized matmuls are the GGUF
//! kernels (`shaders`, one row of `x`); RMSNorm, the residual add, the SwiGLU of a fused gate-up, RoPE, a store into a
//! cache and a decode step's attention have kernels of their own here, on the same bind group layout (weights, a
//! table or a cache at 0, the input at 1, the output at 2, the parameters at 3).

use std::sync::{Arc, Mutex};

use ggml_rs::chain::{ChainRecipe, ChainRecorder, DeltaNet, DeviceChain, DeviceVec};
use ggml_rs::{QuantizedTensor, Tensor};

use crate::{Gpu, WgpuBackend, WgpuQuant};

mod attention;
mod conv;
mod device;
pub use device::WeightVec;
mod kernels;
pub(crate) mod matmul;
mod ops;
pub(crate) use ops::Launched;
mod packed;
mod recurrent;
#[cfg(test)]
mod tests;

pub(crate) use kernels::*;

/// A uniform's eight words, the rest of `words` zero.
fn words8(words: &[u32]) -> [u32; 8] {
    let mut all = [0u32; 8];
    all[..words.len()].copy_from_slice(words);
    all
}

fn buffer(v: &DeviceVec) -> &wgpu::Buffer {
    v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector")
}

/// A tensor that is a chain's vector itself ([`DeviceChain::alias`]), read back when the host asks for it.
struct Aliased {
    v: DeviceVec,
    gpu: Arc<Gpu>,
    serial: Arc<Mutex<()>>,
}

impl std::fmt::Debug for Aliased {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Aliased({})", self.v.len)
    }
}

/// A buffer for a chain's vector of `len`.
/// A grid of `groups` workgroups of 256 for a kernel that indexes over two of its dimensions (`id.x + id.y * 65535 *
/// 256`): a dimension takes 65,535 at most (a chunk of 1,024 rows' FFN is 69,632).
pub(crate) fn grid(groups: u32) -> (u32, u32, u32) {
    (groups.min(65535), groups.div_ceil(65535).max(1), 1)
}

fn vec_buffer(gpu: &Gpu, len: usize) -> wgpu::Buffer {
    gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("oaiy-chain-vec"),
        size: (len.max(1) * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

impl ggml_rs::DeviceStorage for Aliased {
    fn len(&self) -> usize {
        self.v.len
    }

    fn device_name(&self) -> &str {
        "webgpu"
    }

    fn copy_to_host(&self) -> Vec<f32> {
        let _one = self.serial.lock().unwrap_or_else(|p| p.into_inner());
        let len = self.v.len;
        let staging = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oaiy-chain-alias-read"),
            size: (len.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        if len > 0 {
            enc.copy_buffer_to_buffer(buffer(&self.v), 0, &staging, 0, (len * 4) as u64);
        }
        self.gpu.queue().submit([enc.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.gpu.wait(None);
        let view = staging.slice(..).get_mapped_range().expect("webgpu: mapping a finished buffer");
        // (as bytes: every target wgpu runs on is little-endian)
        let mut host = vec![0f32; len];
        bytemuck::cast_slice_mut::<f32, u8>(&mut host).copy_from_slice(&view[..len * 4]);
        drop(view);
        staging.unmap();
        host
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn clone_to_device(&self) -> Box<dyn ggml_rs::DeviceStorage> {
        let _one = self.serial.lock().unwrap_or_else(|p| p.into_inner());
        let copy = vec_buffer(&self.gpu, self.v.len);
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        if self.v.len > 0 {
            enc.copy_buffer_to_buffer(buffer(&self.v), 0, &copy, 0, (self.v.len * 4) as u64);
        }
        self.gpu.queue().submit([enc.finish()]);
        Box::new(Aliased { v: DeviceVec { len: self.v.len, inner: Arc::new(copy) }, gpu: Arc::clone(&self.gpu), serial: Arc::clone(&self.serial) })
    }
}

impl<'a> Recorder<'a> {
    /// A recording on `backend`, its bind groups kept (the crate's own measurements record kernels directly: its
    /// tests, and the timing of a step's row each way, `matmul::decode_in_int8`).
    pub(crate) fn new(backend: &'a WgpuBackend) -> Self {
        Recorder { backend, dispatches: Vec::new(), reads: Vec::new(), keep: true, recur: false, pooled: Vec::new(), spare: Vec::new(), low_rank: [None, None, None], q8: Vec::new(), x16: Vec::new(), att16: None, parts: None, exl3_tmp: None, moe_tmp: None, hold: false, held: Vec::new(), lists: Vec::new(), copied: 0, joined: Vec::new(), places: Vec::new(), flushed: None, stamps: None, stamped: None, timed: Vec::new(), weight: 0.0, alike: false, settles: Vec::new(), moe_stage: None, capture: None }
    }
}

/// One dispatch: its pipeline, bind group and grid.
use crate::Dispatch;

/// A bind group a chain makes again step after step: its pipeline, its three buffers and its parameters.
pub(crate) type GroupKey = (usize, wgpu::Buffer, wgpu::Buffer, wgpu::Buffer, [u32; 8]);

/// A bind group of the eight-buffer layout a chain makes again step after step (`Gpu::wide_layout`).
pub(crate) type WideKey = (usize, [wgpu::Buffer; 8], [u32; 8]);

/// Bind groups kept before the cache starts over (a cache grown from buffers that were replaced).
const KEEP_GROUPS: usize = 16384;

/// The work (FLOPs) a piece is submitted past ([`Recorder::weigh`]): 2^38 (some 0.3 s at a TFLOP a second), eight times
/// that on tensor cores; or `OAIY_PIECE_FLOPS`'s.
fn piece_flops(gpu: &crate::Gpu) -> f64 {
    static FLOPS: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    let set = *FLOPS.get_or_init(|| std::env::var("OAIY_PIECE_FLOPS").ok().and_then(|v| v.parse().ok()).filter(|&f: &f64| f > 0.0));
    // (a device that feeds its pieces a few at a time: the smaller ones, the one slow spell a card under a power limit
    // has through a long run of them 0.45 s shorter so, the 27B's 15,360 tokens 7.9 s the first time where 8.35, and
    // the run no slower after it)
    set.unwrap_or(if gpu.coop16() && !gpu.feeds() { (1u64 << 41) as f64 } else { (1u64 << 38) as f64 })
}

/// What a dispatch's workgroup counts for in a piece's work ([`piece_flops`]), whatever its kernel: its 256 values'
/// reads and writes, about what a thousand FLOPs a value take on the tensor cores (an elementwise op over 300 million
/// values a seventh of a piece: some 3 ms of 20, and under a throttled memory still well short of a second).
const WORKGROUP_FLOPS: f64 = 262_144.0;

/// Dispatches a piece of a run submits ([`Recorder::finish`]'s): 128, or `OAIY_PIECE`'s.
fn piece() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("OAIY_PIECE").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(128))
}

/// The most splits along k of a prompt's EXL3 projection on the tensor cores.
const COOP_SPLITS_MAX: usize = 8;

pub(crate) struct Recorder<'a> {
    backend: &'a WgpuBackend,
    /// Every op's dispatch, in order, run in one compute pass (a pass an op cost more than the ops).
    dispatches: Vec<Dispatch>,
    /// What to read back once they have run: the vector, the element it starts at, an optional
    /// per-read staging buffer (allocated lazily in [`Self::copy_reads`] only when not packed into
    /// a joined buffer), and the length.
    reads: Vec<(wgpu::Buffer, usize, Option<wgpu::Buffer>, usize)>,
    /// Whether bind groups are kept for the steps after ([`ChainRecorder::keep_groups`]).
    keep: bool,
    /// Whether those of sizes that come round again are too ([`ChainRecorder::sizes_recur`]).
    recur: bool,
    /// The scratch it took from the GPU's pool ([`Recorder::scratch`]), given back when it has run.
    pooled: Vec<(u64, wgpu::Buffer)>,
    /// Of that, what nothing recorded after reads (an input's f16 or int8 rows once the input is written): taken
    /// again before the pool's (a prompt's 27B chunk made 256 f16 copies, 3.6 GB held to its end).
    spare: Vec<(u64, wgpu::Buffer)>,
    /// The vectors a projection with a low-rank update computes through (`packed`'s `low_rank_scratch`): every
    /// such projection's in turn.
    low_rank: [Option<DeviceVec>; 3],
    /// Inputs of several rows quantized to int8 for the int8 kernels so far (the vector, its rows and width, the int8
    /// rows, and whether the int8 rows came from `self.scratch()` rather than persistent `Gpu::q8_kept`): each
    /// quantized once for the matmuls that read it, until something writes it.
    q8: Vec<(wgpu::Buffer, usize, usize, DeviceVec, bool)>,
    /// Inputs of a prompt's rows as f16 for the tensor cores so far, as `q8`.
    x16: Vec<(wgpu::Buffer, usize, usize, DeviceVec)>,
    /// The f16 queries and cache rows of the tensor cores' attention: each attention's converted into them as it runs.
    att16: Option<(DeviceVec, DeviceVec)>,
    /// The parts of a tensor-core matmul split along k, each split matmul's in turn.
    parts: Option<DeviceVec>,
    /// A prompt's EXL3 projections' scratch (transformed inputs, partial sums, outputs before the map), each
    /// projection's in turn (a device's layers one recording: each its own, they would all be held to its end).
    exl3_tmp: Option<[DeviceVec; 3]>,
    /// A prompt's routed experts' scratch, each layer's in turn (its shape: rows, top k, hidden, ff).
    pub(crate) moe_tmp: Option<([usize; 4], std::sync::Arc<crate::exl3::Step>)>,
    /// Whether what is recorded waits for [`ChainRecorder::finish`] ([`ChainRecorder::hold`]), and the pieces encoded
    /// as it is (each its command buffer, submitted in turn when it is let go).
    hold: bool,
    held: Vec<wgpu::CommandBuffer>,
    /// The held pieces that go by the device's feed ([`Recorder::fed`]): each its dispatches, encoded at its turn.
    lists: Vec<Vec<Dispatch>>,
    /// The reads copied out by a flush (the first so many of `reads`), and that flush's submission: a recording
    /// waits for its own work, not what went after it (the next chunk's).
    copied: usize,
    /// Staging buffers each holding several reads ([`Recorder::copy_reads`]), and how much of each is theirs; and a
    /// read's place, by its index among `reads`: (its buffer among those, where in it), None where it has its own.
    joined: Vec<(wgpu::Buffer, u64)>,
    places: Vec<Option<(usize, u64)>>,
    flushed: Option<crate::Piece>,
    /// `OAIY_PIECE_STAMPS`: the pieces' timestamps, and how many pieces so far; once a flush has copied them out
    /// (with its reads: a finish waits for its own work, not for what went after), where to
    stamps: Option<(wgpu::QuerySet, u32)>,
    stamped: Option<wgpu::Buffer>,
    /// `OAIY_CHAIN_PROFILE`: each piece's kernels and where their timestamps are copied (read at the finish).
    timed: Vec<(Vec<Arc<wgpu::ComputePipeline>>, wgpu::Buffer)>,
    /// The work (FLOPs) the heavy ops have said of the piece so far ([`Recorder::weigh`]).
    weight: f64,
    /// Whether a step's row takes the kernels a check's few rows take ([`ChainRecorder::rows_alike`]).
    alike: bool,
    /// The layers whose experts' use this recording reads as it finishes ([`crate::quant::moe::Cache`]: a card holding
    /// some of a layer's experts), each with its read's place among `reads`: the cache's, not the caller's.
    pub(crate) settles: Vec<(Arc<crate::quant::moe::Cache>, usize)>,
    /// A prompt's rows' experts copied from the host's memory for the tensor cores' kernels ([`crate::quant::moe::Cache`]):
    /// the gate and up group's and the down group's, each layer's in turn (their lengths).
    pub(crate) moe_stage: Option<([usize; 2], [DeviceVec; 2])>,
    /// Multi-piece dispatch capture enabled by [`ChainRecorder::capture_recipe`].
    capture: Option<Vec<Vec<Dispatch>>>,
}

/// Captured multi-piece WebGPU dispatch sequence stored inside [`ChainRecipe`].
pub(super) struct WgpuRecipe {
    pub(super) gpu: usize,
    pub(super) pieces: Vec<Vec<Dispatch>>,
}

impl Recorder<'_> {
    /// Its dispatches so far, where they are all it holds (nothing submitted or held while recording, none of the
    /// pool's scratch, no timing): what records the same work again ([`Self::replay`]), its bind groups kept with it.
    pub(crate) fn recipe(&self) -> Option<Vec<Dispatch>> {
        let simple = self.flushed.is_none() && self.held.is_empty() && self.lists.is_empty() && self.pooled.is_empty() && self.timed.is_empty() && self.stamps.is_none() && self.reads.is_empty();
        simple.then(|| self.dispatches.clone())
    }

    /// `dispatches` (a [`Self::recipe`]) as this recording's, in place of recording them again: its vectors and bind
    /// groups the ones they were made with, the same work.
    pub(crate) fn replay(&mut self, dispatches: Vec<Dispatch>) {
        assert!(self.dispatches.is_empty(), "chain: a recipe replayed into a recording that has its own dispatches");
        self.dispatches = dispatches;
    }

    /// A dispatch recorded; a piece of [`piece`]'s submitted as soon as it is recorded, so the GPU runs
    /// a run's first ops while the CPU records the rest. A later upload (`Queue::write_buffer`) lands after the pieces
    /// already submitted and before the ones after, as the recording's order has it.
    fn push(&mut self, d: Dispatch) {
        // (each workgroup some memory's worth of work whatever its kernel: an op over a large level's values is all
        // traffic, weighed by none, and a piece of 128 of them over a 3D decoder's 4.5 million voxels ran past the
        // OS's 2 s once the card's power limiter had its memory throttled: a lost device)
        let groups = d.2 .0 as f64 * d.2 .1 as f64 * d.2 .2 as f64;
        self.dispatches.push(d);
        self.weight += groups * WORKGROUP_FLOPS;
        if self.dispatches.len() >= piece() || self.weight >= piece_flops(self.gpu()) {
            self.submit_piece();
        }
    }

    /// The dispatches recorded so far encoded as a piece (one compute pass) and submitted (held: kept to be, see
    /// [`ChainRecorder::hold`]); profiled (`OAIY_CHAIN_PROFILE`), each its own pass between two timestamps (a piece
    /// at a time: the whole recording one submission would run past the OS's limit on one, Windows' 2 s).
    /// Whether this recording's pieces go by the device's feed as their dispatches (its pieces in flight are limited):
    /// not one that times its pieces or its kernels (their passes are its own to encode), nor one that has held
    /// command buffers already.
    fn fed(&self) -> bool {
        self.gpu().feeds() && self.held.is_empty() && !crate::profile::chain_on() && !crate::profile::pieces_on()
    }

    /// Everything recorded so far sent to the queue (what is held too), the recording going on: a write made now is
    /// after it ([`crate::quant::stream`]'s weights from a file). Its reads are copied out at its end, as before.
    pub(crate) fn submit_so_far(&mut self) {
        // (a held recording's pieces too: its hold is for what is recorded after)
        let hold = std::mem::replace(&mut self.hold, false);
        let held = std::mem::take(&mut self.held);
        if !held.is_empty() {
            self.gpu().submit_piece(held);
        }
        for list in std::mem::take(&mut self.lists) {
            self.gpu().feed(list);
        }
        self.submit_piece();
        self.hold = hold;
    }

    /// Whether what is recorded waits for the recording's end ([`ChainRecorder::hold`]).
    pub(crate) fn holding(&self) -> bool {
        self.hold
    }

    fn submit_piece(&mut self) {
        if !self.dispatches.is_empty() {
            if let Some(cap) = &mut self.capture {
                cap.push(self.dispatches.clone());
            }
        }
        if !self.dispatches.is_empty() && self.fed() {
            let list = std::mem::take(&mut self.dispatches);
            self.weight = 0.0;
            if self.hold {
                self.lists.push(list);
            } else {
                self.gpu().feed(list);
            }
            return;
        }
        if !self.dispatches.is_empty() {
            let _one = self.backend.serial.lock().unwrap_or_else(|p| p.into_inner());
            let start = std::time::Instant::now();
            let mut piece = self.gpu().device.create_command_encoder(&Default::default());
            if crate::profile::chain_on() && self.gpu().device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
                let n = self.dispatches.len();
                let device = &self.gpu().device;
                let set = device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("oaiy-chain-profile"), ty: wgpu::QueryType::Timestamp, count: 2 * n as u32 });
                for (i, (pipeline, group, (x, y, z))) in self.dispatches.iter().enumerate() {
                    let timestamp_writes = Some(wgpu::ComputePassTimestampWrites { query_set: &set, beginning_of_pass_write_index: Some(2 * i as u32), end_of_pass_write_index: Some(2 * i as u32 + 1) });
                    let mut pass = piece.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes });
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, group, &[]);
                    pass.dispatch_workgroups(*x, *y, *z);
                }
                let bytes = 16 * n as u64;
                let resolved = device.create_buffer(&wgpu::BufferDescriptor { label: Some("oaiy-chain-profile"), size: bytes, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
                let staging = device.create_buffer(&wgpu::BufferDescriptor { label: Some("oaiy-chain-profile-read"), size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
                piece.resolve_query_set(&set, 0..2 * n as u32, &resolved, 0);
                piece.copy_buffer_to_buffer(&resolved, 0, &staging, 0, bytes);
                self.timed.push((self.dispatches.iter().map(|(p, _, _)| Arc::clone(p)).collect(), staging));
            } else {
                let i = self.next_stamp();
                let timestamp_writes = self.stamp_writes(i);
                let mut pass = piece.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes });
                let mut last_pipe: Option<*const wgpu::ComputePipeline> = None;
                for (pipeline, group, (x, y, z)) in &self.dispatches {
                    let ptr = Arc::as_ptr(pipeline);
                    if last_pipe != Some(ptr) {
                        pass.set_pipeline(pipeline);
                        last_pipe = Some(ptr);
                    }
                    pass.set_bind_group(0, group, &[]);
                    pass.dispatch_workgroups(*x, *y, *z);
                }
            }
            self.held.push(piece.finish());
            self.dispatches.clear();
            self.weight = 0.0;
            if !self.hold {
                let held = std::mem::take(&mut self.held);
                self.gpu().submit_piece(held);
            }
            crate::profile::add(&crate::profile::CHAIN_ENCODE, start);
        }
    }

    /// A heavy op's work (its FLOPs) added to the piece's: a piece past [`piece_flops`]'s is submitted then, so none
    /// runs long enough for the OS to reset the GPU (Windows: a submission past 2 s), however slow the GPU and big the
    /// work (a step of 4,096 tokens without tensor cores: 128 dispatches some 2.3 s).
    pub(crate) fn weigh(&mut self, flops: f64) {
        self.weight += flops;
        if self.weight >= piece_flops(self.gpu()) {
            self.submit_piece();
        }
    }

    /// `OAIY_PIECE_STAMPS`: the next piece's place among the recording's timestamps (up to 512 pieces).
    fn next_stamp(&mut self) -> Option<u32> {
        if !crate::profile::pieces_on() || !self.gpu().device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        if self.stamps.is_none() {
            let set = self.gpu().device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("oaiy-chain-pieces"), ty: wgpu::QueryType::Timestamp, count: 1024 });
            self.stamps = Some((set, 0));
        }
        let (_, n) = self.stamps.as_mut().expect("made");
        if *n >= 512 {
            return None;
        }
        *n += 1;
        Some(*n - 1)
    }

    /// The pieces' timestamps resolved and copied out by `enc` (where there are any): the buffer they are read from.
    fn resolve_pieces(&mut self, enc: &mut wgpu::CommandEncoder) -> Option<wgpu::Buffer> {
        let (set, n) = self.stamps.take().filter(|(_, n)| *n > 0)?;
        let device = &self.gpu().device;
        let bytes = 16 * n as u64;
        let resolved = device.create_buffer(&wgpu::BufferDescriptor { label: Some("oaiy-chain-pieces"), size: bytes, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let staging = device.create_buffer(&wgpu::BufferDescriptor { label: Some("oaiy-chain-pieces-read"), size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        enc.resolve_query_set(&set, 0..2 * n, &resolved, 0);
        enc.copy_buffer_to_buffer(&resolved, 0, &staging, 0, bytes);
        Some(staging)
    }

    /// Piece `i`'s pass's timestamps.
    fn stamp_writes(&self, i: Option<u32>) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let (set, _) = self.stamps.as_ref()?;
        let i = i?;
        Some(wgpu::ComputePassTimestampWrites { query_set: set, beginning_of_pass_write_index: Some(2 * i), end_of_pass_write_index: Some(2 * i + 1) })
    }

    /// A vector of `len` for this recording alone (a prompt's scratch): from the GPU's pool, given back when the
    /// recording has run, so nothing may keep it. Its values are whatever it last held.
    pub(crate) fn scratch(&mut self, len: usize) -> DeviceVec {
        let bytes = ((len.max(1) * 4) as u64).next_power_of_two().max(256);
        self.scratch_bytes(len, bytes)
    }

    /// Like [`Self::scratch`], with a binding exactly as long as the vector.
    /// Reserve this for recurring sizes so the pool keeps few distinct lengths.
    pub(crate) fn scratch_exact(&mut self, len: usize) -> DeviceVec {
        self.scratch_bytes(len, (len.max(1) * 4) as u64)
    }

    fn scratch_bytes(&mut self, len: usize, bytes: u64) -> DeviceVec {
        if let Some(i) = self.spare.iter().position(|(b, _)| *b == bytes) {
            let (_, b) = self.spare.swap_remove(i);
            return DeviceVec { len, inner: Arc::new(b) };
        }
        let b = self.gpu().pooled(bytes);
        self.pooled.push((bytes, b.clone()));
        DeviceVec { len, inner: Arc::new(b) }
    }

    /// The backend recorded on.
    pub(crate) fn backend(&self) -> &WgpuBackend {
        self.backend
    }

    /// `v`, of [`Self::scratch`], has had its last reader recorded: the next scratch of its size is it again (what
    /// is recorded after writes it after that reader, in the queue's order), where it would be held to the
    /// recording's end beside a new one.
    pub(crate) fn done_with(&mut self, v: &DeviceVec) {
        let b = buffer(v);
        self.spare.push((b.size(), b.clone()));
    }

    /// `values` in a vector the host writes as this records (a table a kernel reads: an EXL3 run's jobs, its rows'
    /// order), held to the recording's end. Never a spare scratch: the host's write lands before anything recorded
    /// runs, so what read or wrote a scratch let go of earlier in this recording would run after it, over it (a vision
    /// tower's wide attention let go of each head's sums, 16 KiB as a 2,304-patch projection's row order is: the
    /// attention wrote its sums over the order, and Qwen3.8-Flash-Next read every picture as noise).
    pub(crate) fn host_table(&mut self, values: &[u32]) -> DeviceVec {
        let bytes = ((values.len().max(1) * 4) as u64).next_power_of_two().max(256);
        let b = self.gpu().pooled(bytes);
        self.pooled.push((bytes, b.clone()));
        let v = DeviceVec { len: values.len(), inner: Arc::new(b) };
        crate::exl3::upload_u32(self.backend, &v, values);
        v
    }

    /// A read of `len` elements of `buffer` from `offset`, as [`ChainRecorder::read_range`] records a vector's: its
    /// place among the recording's reads.
    pub(crate) fn read_of(&mut self, buffer: &wgpu::Buffer, offset: usize, len: usize) -> usize {
        self.reads.push((buffer.clone(), offset, None, len));
        self.reads.len() - 1
    }

    /// The reads recorded since the last copy, copied out into staging in `enc`: into one buffer together, each at its
    /// place, where they are several and small (a step's logits and its attention layers' new rows: one mapping where
    /// each had its own, and a card behind a link pays a round trip a mapping, TinyGPU's 50 us, nine a 9B's step); else
    /// each into its own (a prompt chunk's rows, copied out on every core).
    pub(crate) fn copy_reads(&mut self, enc: &mut wgpu::CommandEncoder) {
        let gpu = self.gpu();
        let sizes: Vec<u64> = self.reads[self.copied..].iter().map(|r| (r.3 as u64 * 4).max(4)).collect();
        let total: u64 = sizes.iter().sum();
        let group = if sizes.len() >= 2 && total <= 8 << 20 {
            self.joined.push((gpu.staging(total.next_power_of_two().max(256)), total));
            Some(self.joined.len() - 1)
        } else {
            None
        };
        let mut at = 0;
        let copied = self.copied;
        for (i, (from, offset, staging, len)) in self.reads[copied..].iter_mut().enumerate() {
            let place = group.map(|g| (g, at));
            if place.is_none() && staging.is_none() {
                *staging = Some(self.backend.gpu.staging(((*len).max(1) as u64 * 4).next_power_of_two().max(256)));
            }
            if *len > 0 {
                let (to, to_at) = match place {
                    Some((g, at)) => (&self.joined[g].0, at),
                    None => (staging.as_ref().expect("individual staging buffer"), 0),
                };
                enc.copy_buffer_to_buffer(from, (*offset * 4) as u64, to, to_at, (*len * 4) as u64);
            }
            self.places.push(place);
            at += sizes[i];
        }
        self.copied = self.reads.len();
    }

    /// Whether this recording keeps its bind groups.
    pub(crate) fn keeps(&self) -> bool {
        self.keep
    }

    pub(crate) fn gpu(&self) -> &Gpu {
        &self.backend.gpu
    }

    fn uniform(&self, words: &[u32]) -> wgpu::Buffer {
        let all = words8(words);
        let bytes: Vec<u8> = all.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buf = self.gpu().device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oaiy-chain-params"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // (a new buffer: its write is in no waiting piece's way, so not after them as `queue`'s are)
        self.gpu().queue_raw.write_buffer(&buf, 0, &bytes);
        buf
    }

    /// Allocate a Q8_0 activation buffer for `(src_buf, rows, width)` of `len` f32 words, returning
    /// `(buffer_vec, is_scratch)`. Uses persistent `Gpu::q8_kept` only when `self.keep` is true and
    /// `src_buf` is NOT a pooled scratch buffer (so pooled scratch buffers are never pinned in
    /// `Gpu::q8_kept`).
    pub(super) fn q8_buf(&mut self, src_buf: &wgpu::Buffer, rows: usize, width: usize, len: usize) -> (DeviceVec, bool) {
        let is_pooled = self.pooled.iter().any(|(_, b)| b == src_buf) || self.spare.iter().any(|(_, b)| b == src_buf);
        if self.keep && !is_pooled {
            (DeviceVec { len, inner: Arc::new(self.gpu().q8_kept(src_buf, rows, width, (len * 4) as u64)) }, false)
        } else {
            (self.scratch(len), true)
        }
    }

    /// A dispatch whose bind group is the same every step (its buffers and parameters): made once and kept.
    /// `b` written by what was just recorded: its int8 rows (if quantized) are stale.
    fn wrote(&mut self, b: &wgpu::Buffer) {
        let spare = &mut self.spare;
        // Recycle into `self.spare` ONLY when that specific `q8` entry was allocated from `self.scratch()`
        // (`is_scratch == true`), NEVER persistent `Gpu::q8_kept` buffers (even if `self.keep` changed).
        if !self.q8.is_empty() {
            self.q8.retain(|(x, _, _, v, is_scratch)| {
                if x != b {
                    return true;
                }
                if *is_scratch {
                    spare.push((buffer(v).size(), buffer(v).clone()));
                }
                false
            });
        }
        if !self.x16.is_empty() {
            self.x16.retain(|(x, _, _, v)| {
                if x != b {
                    return true;
                }
                // `x16_tiled` always allocates from `self.scratch()`.
                spare.push((buffer(v).size(), buffer(v).clone()));
                false
            });
        }
    }

    pub(crate) fn dispatch_kept(&mut self, pipeline: &Arc<wgpu::ComputePipeline>, at0: &wgpu::Buffer, at1: &wgpu::Buffer, at2: &wgpu::Buffer, words: &[u32], groups: (u32, u32, u32)) {
        self.wrote(at2);
        if !self.keep {
            let params = self.uniform(words);
            self.dispatch(pipeline, at0, at1, at2, &params, groups);
            return;
        }
        let key: GroupKey = (Arc::as_ptr(pipeline) as usize, at0.clone(), at1.clone(), at2.clone(), words8(words));
        let kept = self.gpu().chain_groups.lock().unwrap_or_else(|p| p.into_inner()).get(&key).cloned();
        let group = match kept {
            Some(group) => group,
            None => {
                let params = self.uniform(words);
                let group = self.group(at0, at1, at2, &params);
                let mut groups = self.gpu().chain_groups.lock().unwrap_or_else(|p| p.into_inner());
                if groups.len() >= KEEP_GROUPS {
                    groups.clear();
                }
                groups.insert(key, group.clone());
                group
            }
        };
        self.push((Arc::clone(pipeline), group, groups));
    }

    fn group(&self, at0: &wgpu::Buffer, at1: &wgpu::Buffer, at2: &wgpu::Buffer, params: &wgpu::Buffer) -> wgpu::BindGroup {
        self.gpu().device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oaiy-chain"),
            layout: &self.gpu().layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: at0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: at1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: at2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
            ],
        })
    }

    fn dispatch(&mut self, pipeline: &Arc<wgpu::ComputePipeline>, at0: &wgpu::Buffer, at1: &wgpu::Buffer, at2: &wgpu::Buffer, params: &wgpu::Buffer, groups: (u32, u32, u32)) {
        self.wrote(at2);
        let group = self.gpu().device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oaiy-chain"),
            layout: &self.gpu().layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: at0.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: at1.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: at2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
            ],
        });
        self.push((Arc::clone(pipeline), group, groups));
    }

    pub(crate) fn named(&self, name: &'static str, body: &'static str) -> Arc<wgpu::ComputePipeline> {
        self.gpu().named_pipeline(name, || format!("{HEAD}{body}"))
    }

    /// A row norm's pipeline for rows `n` long, and its grid for `rows` of them: [`rmsnorm_narrow4`]'s where a row is
    /// at most 128 vec4s (256 / its lanes rows a workgroup), else [`RMSNORM_ROWS4`]'s, a workgroup a row (or
    /// [`RMSNORM_ROWS`]'s for a row not a multiple of 4 long); with `silu` (a row a multiple of 4 long), the norm's
    /// output through SiLU. OAIY_NARROW_NORMS=0: a workgroup a row whatever its length.
    pub(crate) fn rmsnorm_pipeline(&self, n: usize, rows: usize, silu: bool) -> (Arc<wgpu::ComputePipeline>, (u32, u32, u32)) {
        let with_silu = |body: String| -> String {
            let at = "y4[at + i] = x4[at + i] * inv * w4[wat + i];";
            assert_eq!(body.matches(at).count(), 1, "the norm's store");
            body.replace(at, "let v = x4[at + i] * inv * w4[wat + i];\n        y4[at + i] = v / (vec4<f32>(1.0) + exp(-v));")
        };
        static NARROW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_sg = self.gpu().subgroups32();
        if n % 4 == 0 && (1..=128).contains(&(n / 4)) && *NARROW.get_or_init(|| std::env::var("OAIY_NARROW_NORMS").map_or(true, |v| v != "0")) {
            const NAMES: [[&str; 5]; 2] = [
                ["chain-rmsnorm-narrow-8", "chain-rmsnorm-narrow-16", "chain-rmsnorm-narrow-32", "chain-rmsnorm-narrow-64", "chain-rmsnorm-narrow-128"],
                ["chain-rmsnorm-silu-narrow-8", "chain-rmsnorm-silu-narrow-16", "chain-rmsnorm-silu-narrow-32", "chain-rmsnorm-silu-narrow-64", "chain-rmsnorm-silu-narrow-128"],
            ];
            const NAMES_SG: [[&str; 3]; 2] = [
                ["chain-rmsnorm-narrow-sg-8", "chain-rmsnorm-narrow-sg-16", "chain-rmsnorm-narrow-sg-32"],
                ["chain-rmsnorm-silu-narrow-sg-8", "chain-rmsnorm-silu-narrow-sg-16", "chain-rmsnorm-silu-narrow-sg-32"],
            ];
            let lanes = (n / 4).next_power_of_two().max(8);
            let idx = lanes.trailing_zeros() as usize - 3;
            let pipeline = if use_sg && lanes <= 32 {
                self.gpu().named_pipeline(NAMES_SG[usize::from(silu)][idx], || if silu { with_silu(rmsnorm_narrow4_sg(lanes)) } else { rmsnorm_narrow4_sg(lanes) })
            } else {
                self.gpu().named_pipeline(NAMES[usize::from(silu)][idx], || if silu { with_silu(rmsnorm_narrow4(lanes)) } else { rmsnorm_narrow4(lanes) })
            };
            let g = rows.div_ceil(256 / lanes) as u32;
            return (pipeline, (g.min(65535), g.div_ceil(65535), 1));
        }
        let pipeline = match (n % 4 == 0, silu, use_sg) {
            (true, false, true) => self.gpu().named_pipeline("chain-rmsnorm-rows4-sg", || RMSNORM_ROWS4_SG.to_string()),
            (true, true, true) => self.gpu().named_pipeline("chain-rmsnorm-silu-rows4-sg", || with_silu(RMSNORM_ROWS4_SG.to_string())),
            (true, false, false) => self.gpu().named_pipeline("chain-rmsnorm-rows4", || RMSNORM_ROWS4.to_string()),
            (true, true, false) => self.gpu().named_pipeline("chain-rmsnorm-silu-rows4", || with_silu(RMSNORM_ROWS4.to_string())),
            (false, _, _) => self.named("chain-rmsnorm-rows", RMSNORM_ROWS),
        };
        let r = rows as u32;
        (pipeline, (r.min(65535), r.div_ceil(65535), 1))
    }

    /// A dispatch of an eight-buffer kernel (`Gpu::wide_layout`, `Gpu::wide_ro7_layout`, or `Gpu::wide_rw3_layout`),
    /// its bind group kept as `dispatch_kept`'s. Shaders that do not reference `@binding(7)` use `wide_ro7_layout`
    /// with the read-only `dummy` buffer at binding 7 so consecutive independent wide dispatches never serialize
    /// on a false `dummy_rw` WAW hazard.
    pub(crate) fn dispatch_wide(&mut self, name: &'static str, body: &str, bufs: [&wgpu::Buffer; 8], words: &[u32], groups: (u32, u32, u32)) {
        self.dispatch_wide_with(self.keep, name, body, bufs, words, groups);
    }

    /// Like [`Self::dispatch_wide`], but never caches the bind group in `chain_groups_wide`
    /// (for ops whose uniform `words` include per-step dynamic offsets like `past` or `nb`).
    pub(crate) fn dispatch_wide_uncached(&mut self, name: &'static str, body: &str, bufs: [&wgpu::Buffer; 8], words: &[u32], groups: (u32, u32, u32)) {
        self.dispatch_wide_with(false, name, body, bufs, words, groups);
    }

    fn dispatch_wide_with(&mut self, keep: bool, name: &'static str, body: &str, bufs: [&wgpu::Buffer; 8], words: &[u32], groups: (u32, u32, u32)) {
        let (pipeline, kind) = self.gpu().wide_pipeline_auto(name, body);
        let (rw5, ro7) = (kind == 2, kind == 1);
        if rw5 {
            self.wrote(bufs[5]);
        }
        self.wrote(bufs[6]);
        if !ro7 {
            self.wrote(bufs[7]);
        }
        let dummy_ro;
        let (bg_layout, eff_bufs) = if rw5 {
            (&self.gpu().wide_rw3_layout().0, bufs)
        } else if ro7 {
            dummy_ro = self.gpu().dummy().clone();
            let mut b = bufs;
            b[7] = &dummy_ro;
            (&self.gpu().wide_ro7_layout().0, b)
        } else {
            (&self.gpu().wide_layout().0, bufs)
        };
        let group = if keep {
            let key: WideKey = (Arc::as_ptr(&pipeline) as usize, eff_bufs.map(|b| b.clone()), words8(words));
            let kept = self.gpu().chain_groups_wide.lock().unwrap_or_else(|p| p.into_inner()).get(&key).cloned();
            match kept {
                Some(group) => group,
                None => {
                    let params = self.uniform(words);
                    let entries = [
                        wgpu::BindGroupEntry { binding: 0, resource: eff_bufs[0].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: eff_bufs[1].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: eff_bufs[2].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: eff_bufs[3].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: eff_bufs[4].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: eff_bufs[5].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: eff_bufs[6].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 7, resource: eff_bufs[7].as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 8, resource: params.as_entire_binding() },
                    ];
                    let group = self.gpu().device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("oaiy-chain-wide"), layout: bg_layout, entries: &entries });
                    let mut groups = self.gpu().chain_groups_wide.lock().unwrap_or_else(|p| p.into_inner());
                    if groups.len() >= KEEP_GROUPS {
                        groups.clear();
                    }
                    groups.insert(key, group.clone());
                    group
                }
            }
        } else {
            let params = self.uniform(words);
            let entries = [
                wgpu::BindGroupEntry { binding: 0, resource: eff_bufs[0].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: eff_bufs[1].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: eff_bufs[2].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: eff_bufs[3].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: eff_bufs[4].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: eff_bufs[5].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: eff_bufs[6].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: eff_bufs[7].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: params.as_entire_binding() },
            ];
            self.gpu().device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("oaiy-chain-wide"), layout: bg_layout, entries: &entries })
        };
        self.push((pipeline, group, groups));
    }
}
