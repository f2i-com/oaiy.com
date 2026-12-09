//! The device's own functions: its pipelines and bind groups, its pools of scratch, its waits and read-backs,
//! its uploads.

use crate::*;

impl Drop for Gpu {
    fn drop(&mut self) {
        self.feed.state.lock().unwrap_or_else(|p| p.into_inner()).closed = true;
        self.feed.changed.notify_all();
    }
}

impl Gpu {
    /// Whether the device has the 16 x 16 cooperative matrices every tensor-core kernel is written in.
    pub(crate) fn coop16(&self) -> bool {
        self.coop_tile == 16
    }

    /// The cooperative matrices' fragment side (16, 8: Metal's, the K-quants' and Q8_0's prompt matmuls alone; 0: none).
    pub(crate) fn coop_tile(&self) -> u32 {
        self.coop_tile
    }

    /// Whether the kernels may add across a subgroup (`subgroupAdd`), every subgroup 32 lanes: the device has
    /// subgroups' operations and its adapter's subgroups are 32 lanes at least and at most.
    pub(crate) fn subgroups32(&self) -> bool {
        self.subgroups32
    }

    /// The EXL3 projections' few-rows scratch ([`exl3::FewScratch`]), made by `b` when first asked for.
    pub(crate) fn few(&self, b: &WgpuBackend) -> &exl3::FewScratch {
        self.few.get_or_init(|| exl3::FewScratch::new(b))
    }

    /// How many units (SMs) the GPU's workgroups are shared out to ([`shaders::COOP_UNITS_PROBE`]'s count of
    /// workgroups of 1024 threads that each work a while: those started before any had finished), counted once; 1
    /// where a workgroup cannot be that large. 256 workgroups first, and 4,096 only where nearly all of those started
    /// at once (more units than the 256 tell): each works some 0.1 ms on an RTX 5090 and 5.4 on an NVIDIA A2, whose
    /// 10 units took 4,096 of them 2.2 s, paid by every process's first tensor-core matmul (each media job's).
    pub(crate) fn coop_units(&self) -> u32 {
        *self.coop_units.get_or_init(|| {
            if self.limits.max_compute_invocations_per_workgroup < 1024 || self.limits.max_compute_workgroup_size_x < 1024 {
                return 1;
            }
            let first = self.coop_units_probe(256);
            if first < 200 { first } else { self.coop_units_probe(4096) }
        })
    }

    /// [`Self::coop_units`]'s count over `groups` workgroups.
    fn coop_units_probe(&self, groups: u32) -> u32 {
        let pipeline = self.named_pipeline("coop-units-probe", || shaders::COOP_UNITS_PROBE.to_string());
        let counts = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oaiy-coop-units"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("oaiy-coop-units-params"), size: 32, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut words = [0u8; 32];
        words[..4].copy_from_slice(&65536u32.to_le_bytes());
        self.queue().write_buffer(&params, 0, &words);
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("oaiy-coop-units"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.dummy().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.dummy().as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: counts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: params.as_entire_binding() },
            ],
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        self.queue().submit([enc.finish()]);
        let got = self.read(&counts, 8);
        u32::from_le_bytes([got[0], got[1], got[2], got[3]]).max(1)
    }

    /// Copy `len` bytes of `src` back to the host.
    pub(crate) fn read(&self, src: &wgpu::Buffer, len: u64) -> Vec<u8> {
        let len = len.div_ceil(4) * 4;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oaiy-readback"),
            size: len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, len);
        self.queue().submit([enc.finish()]);
        self.map_read(&staging, len)
    }

    /// The device's queue, for a write or a submission of the caller's own: after everything handed to the feed has
    /// gone to it (a write is before the submissions after it; a piece still waiting would run after a write made
    /// since it was recorded).
    pub(crate) fn queue(&self) -> &wgpu::Queue {
        self.settle();
        &self.queue_raw
    }

    /// Whether the device's pieces in flight are limited: its chains' pieces go by its feed.
    pub(crate) fn feeds(&self) -> bool {
        pieces_in_flight_asked().unwrap_or_else(|| self.in_flight_limit.load(Ordering::Relaxed)) > 0
    }

    /// Waits until everything handed to the feed is submitted (at once where nothing is waiting).
    pub(crate) fn settle(&self) {
        let mut s = self.feed.state.lock().unwrap_or_else(|p| p.into_inner());
        while s.gone < s.handed {
            if let Some(why) = &s.failed {
                panic!("webgpu: {why}");
            }
            s = self.feed.changed.wait(s).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// `fare` handed to the feed (its thread begun at the first), where its submission will be said.
    pub(crate) fn hand(&self, fare: Fare) -> Piece {
        let slot = Arc::new(Mutex::new(None));
        let mut s = self.feed.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(why) = &s.failed {
            panic!("webgpu: {why}");
        }
        s.waiting.push_back((fare, Arc::clone(&slot)));
        s.handed += 1;
        if !s.fed {
            s.fed = true;
            let (feed, device, queue, watch, lost, limit) = (Arc::clone(&self.feed), self.device.clone(), self.queue_raw.clone(), Arc::clone(&self.watch), Arc::clone(&self.lost), Arc::clone(&self.in_flight_limit));
            std::thread::Builder::new().name("oaiy-webgpu-feed".into()).spawn(move || feed_pieces(feed, device, queue, watch, lost, limit)).expect("webgpu: a thread for the device's queue");
        }
        drop(s);
        self.feed.changed.notify_all();
        Piece::Fed(slot)
    }

    /// A chain's piece as its dispatches: where the device's pieces in flight are limited
    /// ([`WgpuBackend::pieces_in_flight_at_most`]), to its feed, which encodes and submits it once all but the limit
    /// less one of those before it have run (the caller goes on at once); else encoded and submitted here.
    pub(crate) fn feed(&self, dispatches: Vec<Dispatch>) {
        if self.feeds() {
            self.hand(Fare::Dispatches(dispatches));
        } else {
            self.queue().submit([encode(&self.device, &dispatches)]);
        }
    }

    /// A chain's piece its recorder encoded (its command buffers, in turn) submitted: where the device's pieces in
    /// flight are limited, by its feed a command buffer a piece, and waited for until the last of them has gone to the
    /// queue (all but the limit less one of those before it have run: such a piece keeps its recorder to the queue's
    /// pace). The piece returned is the last of them.
    pub(crate) fn submit_piece(&self, commands: Vec<wgpu::CommandBuffer>) -> Piece {
        if !self.feeds() || commands.is_empty() {
            return Piece::Gone(self.queue().submit(commands));
        }
        let mut last = None;
        for command in commands {
            last = Some(self.hand(Fare::Commands(vec![command])));
        }
        Piece::Gone(self.gone(last.expect("a command buffer")))
    }

    /// A recording's copies out (its reads, its timestamps) submitted after its pieces: by the feed where the device's
    /// pieces in flight are limited (the caller goes on at once), else here.
    pub(crate) fn submit_after(&self, commands: Vec<wgpu::CommandBuffer>) -> Piece {
        if self.feeds() {
            self.hand(Fare::Commands(commands))
        } else {
            Piece::Gone(self.queue().submit(commands))
        }
    }

    /// `piece`'s submission, once it has gone to the queue (a buffer it copies into can be mapped from then, not
    /// before).
    pub(crate) fn gone(&self, piece: Piece) -> wgpu::SubmissionIndex {
        let slot = match piece {
            Piece::Gone(index) => return index,
            Piece::Fed(slot) => slot,
        };
        let mut s = self.feed.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(index) = slot.lock().unwrap_or_else(|p| p.into_inner()).clone() {
                return index;
            }
            if let Some(why) = &s.failed {
                panic!("webgpu: {why}");
            }
            s = self.feed.changed.wait(s).unwrap_or_else(|p| p.into_inner());
        }
    }

    /// Waits for submission `index` (else everything submitted, the feed's pieces too), a second at a time: a lost
    /// device (its callback has said so) fails the job rather than leaving it waiting for good.
    pub(crate) fn wait(&self, index: Option<wgpu::SubmissionIndex>) {
        if index.is_none() {
            self.settle();
        }
        if let Err(why) = wait_for(&self.device, &self.watch, &self.lost, index) {
            panic!("webgpu: {why}");
        }
    }

    /// [`Self::wait`] for submission `index` whose read-back sets `mapped` when it is there: the device polled for up
    /// to `spin` first, so a round trip a fraction of a millisecond away does not park the thread and wake it (the
    /// OS's wake was most of such a wait).
    pub(crate) fn wait_soon(&self, index: wgpu::SubmissionIndex, mapped: &std::sync::atomic::AtomicBool, spin: std::time::Duration) {
        let began = std::time::Instant::now();
        let timed = crate::profile::polls_on();
        while !mapped.load(Ordering::Acquire) {
            if began.elapsed() >= spin {
                return self.wait(Some(index));
            }
            let polled = timed.then(std::time::Instant::now);
            let _ = self.device.poll(wgpu::PollType::Poll);
            if let Some(t) = polled {
                crate::profile::add(&crate::profile::CHAIN_POLLS, t);
            }
            std::hint::spin_loop();
        }
        if let Some(why) = self.lost.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
            panic!("webgpu: the device was lost ({why})");
        }
    }

    pub(crate) fn map_read(&self, staging: &wgpu::Buffer, len: u64) -> Vec<u8> {
        let slice = staging.slice(..len);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.wait(None);
        let out = slice.get_mapped_range().expect("webgpu: mapping a finished buffer").to_vec();
        staging.unmap();
        out
    }

    /// [`Self::map_read`] for a read-back that is a fraction of a millisecond away (a decode step's dense call): the
    /// device polled for [`SPIN`] before it is waited for, so the thread is not parked and woken for each (the OS's
    /// wake of a parked thread was most of such a call's wait). OAIY_DENSE_NO_SPIN: waited for from the start.
    pub(crate) fn map_read_soon(&self, staging: &wgpu::Buffer, len: u64) -> Vec<u8> {
        /// How long the device is polled before the thread waits.
        const SPIN: std::time::Duration = std::time::Duration::from_millis(2);
        static NO_SPIN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *NO_SPIN.get_or_init(|| std::env::var_os("OAIY_DENSE_NO_SPIN").is_some()) {
            return self.map_read(staging, len);
        }
        let slice = staging.slice(..len);
        let mapped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&mapped);
        slice.map_async(wgpu::MapMode::Read, move |_| flag.store(true, Ordering::Release));
        self.settle();
        let began = std::time::Instant::now();
        while !mapped.load(Ordering::Acquire) {
            if began.elapsed() > SPIN {
                if let Err(why) = wait_for(&self.device, &self.watch, &self.lost, None) {
                    panic!("webgpu: {why}");
                }
                break;
            }
            let _ = self.device.poll(wgpu::PollType::Poll);
            std::hint::spin_loop();
        }
        let out = slice.get_mapped_range().expect("webgpu: mapping a finished buffer").to_vec();
        staging.unmap();
        out
    }

    /// `data` (a multiple of 4 bytes) into `buffer` at `offset` ([`write_bytes`]): at once, or, behind pieces still
    /// waiting for the queue, in its turn after them by the feed (a copy of the bytes), the caller going on (a
    /// prompt's next chunk is recorded as the one before runs: its embeddings' upload waiting for the queue kept the
    /// recording to the GPU's last pieces). A large write ([`WRITE_BY_PIECES`]) goes a piece at a time, each waited
    /// for: a write's staging memory is let go when its submission has run, so each piece's is the allocator's same
    /// block again, where a whole write's (or pieces' not waited for) was new memory, first touched as it was
    /// written: 1 GiB in 53 ms where 280 to 360 (`measure_an_uploads_ways`), and no more of the card held than a
    /// piece (a model's weights whole held 31 GB of a 32 GB card for Qwen Image's 14).
    pub(crate) fn write(&self, buffer: &wgpu::Buffer, offset: u64, data: &[u8]) {
        let holds = {
            let s = self.feed.state.lock().unwrap_or_else(|p| p.into_inner());
            s.gone < s.handed && s.failed.is_none()
        };
        // (a large write where the queue's staging memory is slow: the feed's pieces submitted first, then through the
        // host's memory in turn. Handed to the feed, it went through the queue's staging, 0.21 GB/s on an NVIDIA A2
        // over Thunderbolt 3, a copy of it held until then: a 27B model's load reached 5.5 GB of the host's memory)
        let large = data.len() >= HOST_WRITE_MIN && self.host_staging();
        if holds && !large {
            self.hand(Fare::Write(buffer.clone(), offset, data.to_vec()));
        } else if large {
            self.settle();
            self.write_through_host(buffer, offset, data.len(), &|from, part| part.copy_from_slice(&data[from..from + part.len()]));
        } else if data.len() < WRITE_BY_PIECES || whole_writes() {
            write_bytes(self.queue(), buffer, offset, data);
        } else {
            for (i, piece) in data.chunks(WRITE_PIECE).enumerate() {
                write_bytes(self.queue(), buffer, offset + (i * WRITE_PIECE) as u64, piece);
                self.queue().submit([]);
                self.wait(None);
            }
        }
    }

    /// [`write_with`]: `len` bytes of `buffer` from `offset` made in place by `fill`, a large one a piece at a time as
    /// [`Self::write`]'s. False where a piece still waits for the queue (nothing written: such a write goes in its
    /// turn, by its bytes), or the queue gives no staging memory (the caller writes the bytes, all of them).
    pub(crate) fn write_with(&self, buffer: &wgpu::Buffer, offset: u64, len: usize, fill: &(dyn Fn(usize, &mut [u8]) + Sync)) -> bool {
        let holds = {
            let s = self.feed.state.lock().unwrap_or_else(|p| p.into_inner());
            s.gone < s.handed && s.failed.is_none()
        };
        if holds {
            return false;
        }
        if len >= HOST_WRITE_MIN && self.host_staging() {
            self.write_through_host(buffer, offset, len, fill);
            return true;
        }
        let pieces = len >= WRITE_BY_PIECES && !whole_writes();
        let piece = if pieces { WRITE_PIECE } else { len };
        for at in (0..len).step_by(piece.max(1)) {
            let n = piece.min(len - at);
            if !write_with(self.queue(), buffer, offset + at as u64, n, &|from, part| fill(at + from, part)) {
                return false;
            }
            if pieces {
                self.queue().submit([]);
                self.wait(None);
            }
        }
        true
    }

    /// `bytes` more written since the queue was last flushed: flushed and waited for at a piece's worth
    /// ([`WRITE_PIECE`]), as a large write is by itself ([`Self::write`]): weights uploaded in turn and never waited
    /// for each took new staging memory, and all of it was held until the next submission (loading a 16 GB model
    /// exhausted it).
    pub(crate) fn staged_more(&self, bytes: u64) {
        if bytes >= WRITE_BY_PIECES as u64 && !whole_writes() {
            return self.staged.store(0, Ordering::Relaxed);
        }
        let pending = self.staged.fetch_add(bytes, Ordering::Relaxed) + bytes;
        if pending >= if whole_writes() { 256 << 20 } else { WRITE_PIECE as u64 } {
            self.staged.store(0, Ordering::Relaxed);
            self.queue().submit([]);
            self.wait(None);
        }
    }

    /// `bytes` (a multiple of 4 of them) in a storage buffer in the HOST's memory, which a kernel reads over the bus:
    /// a read-mappable storage buffer, for which wgpu's Vulkan backend asks for the host's cached memory (the system's,
    /// on a card of its own; a write-mappable one it puts in the card's own host-visible memory where there is such,
    /// which is the card's speed and the card's room). None where the device has no mappable storage buffers. It
    /// costs the card none of its memory and a kernel its bytes at the bus's speed: an RTX 5090 on eight lanes of
    /// PCIe 5 reads it at 26.6 GB a second, on four at 13.3 (`measure_a_matrix_in_the_hosts_memory`), where its own
    /// memory gives 1,400.
    pub(crate) fn host_buffer(&self, bytes: &[u8]) -> Option<wgpu::Buffer> {
        if bytes.is_empty() || bytes.len() % 4 != 0 || !self.device.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS) {
            return None;
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("oaiy-host-weights"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.write(&buffer, 0, bytes);
        self.staged_more(bytes.len() as u64);
        Some(buffer)
    }

    /// Upload whole rows into buffers below the binding limit.
    pub(crate) fn upload_rows(&self, bytes: &[u8], row_bytes: usize, _hint: usize) -> Vec<(wgpu::Buffer, u32, u32)> {
        let rows = bytes.len() / row_bytes;
        let per = ((chunk_limit(&self.limits) as usize) / row_bytes).max(1);
        let mut chunks = Vec::new();
        let mut r = 0;
        while r < rows {
            let n = per.min(rows - r);
            let data = &bytes[r * row_bytes..(r + n) * row_bytes];
            let size = (data.len() as u64).div_ceil(4) * 4;
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("oaiy-weight"),
                size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            if data.len() % 4 == 0 {
                self.write(&buffer, 0, data);
            } else {
                let mut padded = data.to_vec();
                padded.resize(size as usize, 0);
                self.write(&buffer, 0, &padded);
            }
            chunks.push((buffer, r as u32, n as u32));
            r += n;
            self.staged_more(size);
        }
        chunks
    }

    /// A kernel's module, its workgroup memory checked first where the device has less than 48 KB of it (Apple's 32,
    /// OAIY_PORTABLE_LIMITS's): wgpu 30 does not check it, and a kernel past the limit fails where it runs, if its
    /// driver says at all.
    pub(crate) fn shader(&self, name: &str, source: String) -> wgpu::ShaderModule {
        // Metal: the packed dot products go through a function of their own (`packed_dots_wrapped` says why).
        let source = if self.wraps_packed_dots() { packed_dots_wrapped(source) } else { source };
        if self.limits.max_compute_workgroup_storage_size < 48 << 10 {
            if let Some(bytes) = workgroup_bytes(&source) {
                assert!(
                    bytes <= self.limits.max_compute_workgroup_storage_size as u64,
                    "webgpu: kernel {name} takes {bytes} bytes of a workgroup's memory, past this device's {}",
                    self.limits.max_compute_workgroup_storage_size
                );
            }
        }
        // (the tests: no kernel writes a component of a workgroup vector a thread, which races on a Mac; `lane_writes`)
        #[cfg(test)]
        {
            let racing = lane_writes(&source);
            assert!(racing.is_empty(), "webgpu: kernel {name} writes single components of the workgroup's vectors {racing:?}, which threads race on (a Mac's compiler writes the whole vector): stage them as scalars");
        }
        // OAIY_KERNEL_DUMP: a folder each kernel's text is written to as it is made, one file a text (its name and a
        // hash of it): to read one, and to give them all to another API's translator where no such GPU is at hand (a
        // Mac's is naga's Metal writer, which runs anywhere)
        if let Some(dir) = std::env::var_os("OAIY_KERNEL_DUMP") {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            source.hash(&mut h);
            let plain: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{plain}-{:016x}.wgsl", h.finish())), &source);
        }
        self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(name), source: wgpu::ShaderSource::Wgsl(source.into()) })
    }

    /// Whether a few rows' K-quant matmuls (a prompt's short chunk, a check of drafts) take the int8 kernels: not
    /// where the packed dot products they are made of are wrapped ([`Self::wraps_packed_dots`]), on Metal, where they
    /// are the slower: an M5 Pro's Q4_K [17408, 5120] took 9.6 ms for 20 rows in int8 and 4.3 in f32 (one row: 1.3
    /// and 0.25), a conversation's next turn of 20 tokens 0.8 s and 0.4 (Qwen3.5 9B).
    pub(crate) fn int8_rows(&self) -> bool {
        *self.int8_rows.get_or_init(|| !self.wraps_packed_dots())
    }

    /// Whether this device's kernels have their packed dot products wrapped: on Metal, and anywhere
    /// `OAIY_WRAP_PACKED_DOTS=1` asks (so the wrapped kernels can be run and compared where there is no Mac).
    fn wraps_packed_dots(&self) -> bool {
        self.device.adapter_info().backend == wgpu::Backend::Metal || std::env::var_os("OAIY_WRAP_PACKED_DOTS").is_some_and(|v| v == "1")
    }

    pub(crate) fn exl3_pipeline(&self, many: bool) -> Arc<wgpu::ComputePipeline> {
        let mut slots = self.exl3.lock().unwrap_or_else(|p| p.into_inner());
        let slot = &mut slots[many as usize];
        if let Some(p) = slot.as_ref() {
            return Arc::clone(p);
        }
        let module = self.shader("oaiy-exl3", exl3::shader(many));
        let pipeline = Arc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("oaiy-exl3"),
            layout: Some(&self.pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        }));
        *slot = Some(Arc::clone(&pipeline));
        pipeline
    }

    /// The pipeline `name`, made from the WGSL `source` gives the first time it is asked for.
    pub(crate) fn named_pipeline(&self, name: &'static str, source: impl FnOnce() -> String) -> Arc<wgpu::ComputePipeline> {
        self.named_pipeline_in(name, &self.pipeline_layout, source)
    }

    /// The layout of eight storage buffers (the first six read, the last two written) and the parameters at 8.
    pub(crate) fn wide_layout(&self) -> &(wgpu::BindGroupLayout, wgpu::PipelineLayout) {
        self.wide.get_or_init(|| {
            let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            };
            let mut entries: Vec<wgpu::BindGroupLayoutEntry> = (0..8).map(|b| storage(b, b < 6)).collect();
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            });
            let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("oaiy-chain-wide"), entries: &entries });
            let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("oaiy-chain-wide"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            (layout, pipeline_layout)
        })
    }

    /// A small buffer for the bindings a kernel does not read.
    pub(crate) fn dummy(&self) -> &wgpu::Buffer {
        self.dummy.get_or_init(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("oaiy-dummy"), size: 16, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false })
        })
    }

    /// Another, for a written binding a kernel does not write (one buffer may not be bound written twice).
    pub(crate) fn dummy_rw(&self) -> &wgpu::Buffer {
        self.dummy_rw.get_or_init(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("oaiy-dummy-rw"), size: 16, usage: wgpu::BufferUsages::STORAGE, mapped_at_creation: false })
        })
    }

    /// A named kernel of eight buffers ([`Gpu::wide_layout`]).
    /// A scratch buffer of `bytes` (a power of two) from the pool, or a new one.
    /// The kept int8 rows (`bytes` long) of `m` rows of `k` of the vector in `x` ([`Gpu::q8_kept`]), made at the first
    /// ask: a kept recording's quantized rows the same buffer every run, as its own vectors are (a pooled one each run
    /// made its recording one no run could replay: a GGUF's trunk recorded every program again, some 100 us of the
    /// host's a call).
    pub(crate) fn q8_kept(&self, x: &wgpu::Buffer, m: usize, k: usize, bytes: u64) -> wgpu::Buffer {
        let mut kept = self.q8_kept.lock().unwrap_or_else(|p| p.into_inner());
        // (a vector the device let go of keeps its rows here until then: some few thousand at most, started over)
        if kept.len() >= 4096 {
            kept.clear();
        }
        kept.entry((x.clone(), m, k))
            .or_insert_with(|| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("oaiy-q8-kept"),
                    size: bytes.next_power_of_two().max(256),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
            .clone()
    }

    pub(crate) fn pooled(&self, bytes: u64) -> wgpu::Buffer {
        let taken = {
            let mut pool = self.pool.lock().unwrap_or_else(|p| p.into_inner());
            pool.iter().position(|(b, _)| *b == bytes).map(|i| pool.swap_remove(i).1)
        };
        taken.unwrap_or_else(|| {
            SCRATCH_MADE.fetch_add(bytes, Ordering::Relaxed);
            self.with_room(|| {
                self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("oaiy-chain-scratch"),
                    size: bytes,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
        })
    }

    /// What is kept for the next run let go: the bind groups made once and kept (each holds its buffers, a cache's
    /// layers among them, for as long as it is kept: a cache made again larger stayed on the card beside the new one,
    /// Flash-Next's 768 MB at 16,384 rows), the scratch (up to [`POOL_BYTES`]) and the read-backs' staging. A device
    /// short of room has it back; what is recorded and not yet run holds its own.
    pub(crate) fn let_go(&self) {
        self.chain_groups.lock().unwrap_or_else(|p| p.into_inner()).clear();
        self.chain_groups_wide.lock().unwrap_or_else(|p| p.into_inner()).clear();
        self.q8_kept.lock().unwrap_or_else(|p| p.into_inner()).clear();
        self.pool.lock().unwrap_or_else(|p| p.into_inner()).clear();
        self.staging.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }

    /// `make`'s buffer; and where the device has no room for it, what the pools keep is let go and it is asked for
    /// once more. The pool kept 1.5 GiB of a prompt's scratch for the next, of whatever sizes that prompt used, and
    /// kept it while a buffer of another size was refused: a card with Flash-Next's experts and a 32,768-row cache
    /// on it had no 512 MB for a second prompt's chunk, with three times that idle. (A device with no room refuses
    /// by a panic where it is the card's adapter, which is what is caught; wgpu's own report an error later, and
    /// are as they were.)
    pub(crate) fn with_room<T>(&self, make: impl Fn() -> T) -> T {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(&make)) {
            Ok(made) => made,
            // (only a refusal for want of room: anything else, a request the device answered out of turn say, is
            // not made good by asking again, and goes on as it came)
            Err(panic) if ggml_rs::chain::no_room(panic.as_ref()) => {
                self.let_go();
                make()
            }
            Err(panic) => std::panic::resume_unwind(panic),
        }
    }

    /// A staging buffer of `bytes` (a power of two) for a read-back: one a read before used, or a new one.
    pub(crate) fn staging(&self, bytes: u64) -> wgpu::Buffer {
        let taken = {
            let mut pool = self.staging.lock().unwrap_or_else(|p| p.into_inner());
            pool.iter().position(|(b, _)| *b == bytes).map(|i| pool.swap_remove(i).1)
        };
        taken.unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("oaiy-chain-read"),
                size: bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
    }

    /// Staging buffers back (unmapped), to be used again; past [`STAGING_BYTES`] the largest are let go.
    pub(crate) fn unstage(&self, buffers: Vec<(u64, wgpu::Buffer)>) {
        let mut pool = self.staging.lock().unwrap_or_else(|p| p.into_inner());
        pool.extend(buffers);
        let mut total: u64 = pool.iter().map(|(b, _)| b).sum();
        if total > STAGING_BYTES {
            pool.sort_by_key(|(b, _)| *b);
            while total > STAGING_BYTES {
                let Some((b, _)) = pool.pop() else { break };
                total -= b;
            }
        }
    }

    /// Scratch buffers back to the pool, once what used them has run; past [`POOL_BYTES`] the largest are let go.
    pub(crate) fn unpool(&self, buffers: Vec<(u64, wgpu::Buffer)>) {
        let mut pool = self.pool.lock().unwrap_or_else(|p| p.into_inner());
        pool.extend(buffers);
        let mut total: u64 = pool.iter().map(|(b, _)| b).sum();
        if total > POOL_BYTES {
            pool.sort_by_key(|(b, _)| *b);
            while total > POOL_BYTES {
                let Some((b, _)) = pool.pop() else { break };
                total -= b;
            }
        }
    }

    /// A pipeline's name, for a chain's profile.
    pub(crate) fn name_of(&self, pipeline: &Arc<wgpu::ComputePipeline>) -> &'static str {
        self.names.lock().unwrap_or_else(|p| p.into_inner()).get(&(Arc::as_ptr(pipeline) as usize)).copied().unwrap_or("other")
    }

    /// A generated kernel's source, made once for its name and kept (what a recorder's wide dispatch is given each
    /// time, its pipeline made of it the first).
    pub(crate) fn named_source(&self, name: &'static str, make: impl FnOnce() -> String) -> &'static str {
        static MADE: Mutex<Vec<(&'static str, &'static str)>> = Mutex::new(Vec::new());
        let mut made = MADE.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, source)) = made.iter().find(|(n, _)| *n == name) {
            return source;
        }
        let source: &'static str = Box::leak(make().into_boxed_str());
        made.push((name, source));
        source
    }

    /// Variant of [`Self::wide_layout`] where binding 7 is read-only (only binding 6 is read-write):
    /// eliminates false WAW barriers on `dummy_rw` between independent wide dispatches.
    pub(crate) fn wide_ro7_layout(&self) -> &(wgpu::BindGroupLayout, wgpu::PipelineLayout) {
        self.wide_ro7.get_or_init(|| {
            let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            };
            let mut entries: Vec<wgpu::BindGroupLayoutEntry> = (0..8).map(|b| storage(b, b != 6)).collect();
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            });
            let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("oaiy-chain-wide-ro7"), entries: &entries });
            let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("oaiy-chain-wide-ro7"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            (layout, pipeline_layout)
        })
    }

    /// Variant of [`Self::wide_layout`] where bindings 5, 6 and 7 are read-write (5 read-only, 3 read-write).
    pub(crate) fn wide_rw3_layout(&self) -> &(wgpu::BindGroupLayout, wgpu::PipelineLayout) {
        self.wide_rw3.get_or_init(|| {
            let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            };
            let mut entries: Vec<wgpu::BindGroupLayoutEntry> = (0..8).map(|b| storage(b, b < 5)).collect();
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            });
            let layout = self.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("oaiy-chain-wide-rw3"), entries: &entries });
            let pipeline_layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("oaiy-chain-wide-rw3"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
            (layout, pipeline_layout)
        })
    }

    pub(crate) fn named_pipeline_wide(&self, name: &'static str, source: impl FnOnce() -> String) -> Arc<wgpu::ComputePipeline> {
        let layout = &self.wide_layout().1;
        self.named_pipeline_in(name, layout, source)
    }

    pub(crate) fn named_pipeline_wide_ro7(&self, name: &'static str, source: impl FnOnce() -> String) -> Arc<wgpu::ComputePipeline> {
        let layout = &self.wide_ro7_layout().1;
        self.named_pipeline_in(name, layout, source)
    }

    pub(crate) fn named_pipeline_wide_rw3(&self, name: &'static str, source: impl FnOnce() -> String) -> Arc<wgpu::ComputePipeline> {
        let layout = &self.wide_rw3_layout().1;
        self.named_pipeline_in(name, layout, source)
    }

    /// Look up or compile a wide compute pipeline by `name`, caching its layout kind (`0` = rw2,
    /// `1` = ro7, `2` = rw3) so warm dispatches skip WGSL substring inspection.
    pub(crate) fn wide_pipeline_auto(&self, name: &'static str, body: &str) -> (Arc<wgpu::ComputePipeline>, u8) {
        if let Some((p, kind)) = self.wide_pipelines.lock().unwrap_or_else(|p| p.into_inner()).get(name) {
            return (Arc::clone(p), *kind);
        }
        let kind = if body.contains("@binding(5) var<storage, read_write>") {
            2u8
        } else if !body.contains("@binding(7)") {
            1u8
        } else {
            0u8
        };
        let pipeline = match kind {
            2 => self.named_pipeline_wide_rw3(name, || body.to_string()),
            1 => self.named_pipeline_wide_ro7(name, || body.to_string()),
            _ => self.named_pipeline_wide(name, || body.to_string()),
        };
        self.wide_pipelines.lock().unwrap_or_else(|p| p.into_inner()).insert(name, (Arc::clone(&pipeline), kind));
        (pipeline, kind)
    }

    pub(crate) fn named_pipeline_in(&self, name: &'static str, layout: &wgpu::PipelineLayout, source: impl FnOnce() -> String) -> Arc<wgpu::ComputePipeline> {
        let mut cache = self.named.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(p) = cache.get(name) {
            return Arc::clone(p);
        }
        let began = std::time::Instant::now();
        let module = self.shader(name, source());
        let pipeline = Arc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        }));
        made(name, began);
        cache.insert(name, Arc::clone(&pipeline));
        self.names.lock().unwrap_or_else(|p| p.into_inner()).insert(Arc::as_ptr(&pipeline) as usize, name);
        pipeline
    }

    /// `dtype`'s kernel for `m` rows of `x`: the decode kernel for one, the one-row kernel for a few, the tiled one
    /// a prompt takes.
    pub(crate) fn pipeline(&self, dtype: GgmlType, m: usize) -> Option<Arc<wgpu::ComputePipeline>> {
        let kind = shaders::kind(dtype, m);
        let mut cache = self.pipelines.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(p) = cache.get(&(dtype, kind)) {
            return Some(Arc::clone(p));
        }
        let source = match kind {
            1 => shaders::source_many(dtype)?,
            2 => shaders::source_decode(dtype)?,
            3 => shaders::source_multi(dtype)?,
            _ => shaders::source(dtype)?,
        };
        let began = std::time::Instant::now();
        let module = self.shader(&format!("oaiy-linear-q ({dtype:?}, kind {kind})"), source);
        // a name for a chain's profile (a few, made once each)
        let name: &'static str = Box::leak(format!("matmul-{dtype:?}-{}", ["one", "tiled", "decode", "multi"][kind as usize]).into_boxed_str());
        let pipeline = Arc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: Some(&self.pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        }));
        cache.insert((dtype, kind), Arc::clone(&pipeline));
        made(name, began);
        self.names.lock().unwrap_or_else(|p| p.into_inner()).insert(Arc::as_ptr(&pipeline) as usize, name);
        Some(pipeline)
    }
}
