//! The backend as a chain's device: its vectors, what it holds, and a recording's start.
use super::*;

/// A weight's vector counted against the weight budget while it lives ([`WgpuBackend::weight_of_bytes`]).
pub struct WeightVec {
    pub v: DeviceVec,
    used: Arc<std::sync::atomic::AtomicU64>,
    bytes: u64,
}

impl Drop for WeightVec {
    fn drop(&mut self) {
        self.used.fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

impl WgpuBackend {
    /// [`Self::vec_of_bytes`] counted against the weight budget while it lives, as a model's other weights are (what
    /// the budget then has left is what slots and caches sized after it take): None where it has no room for them.
    pub fn weight_of_bytes(&self, bytes: &[u8]) -> Option<WeightVec> {
        use std::sync::atomic::Ordering;
        let n = bytes.len() as u64;
        if self.used.fetch_add(n, Ordering::Relaxed) + n > self.budget {
            self.used.fetch_sub(n, Ordering::Relaxed);
            return None;
        }
        Some(WeightVec { v: self.vec_of_bytes(bytes), used: Arc::clone(&self.used), bytes: n })
    }

    /// `words` written into `v` from its `at`-th value on, in the queue's order: a recording submitted after this reads
    /// them, one submitted before it does not (a table of where experts are, changed as they are moved).
    pub fn write_words(&self, v: &DeviceVec, at: usize, words: &[u32]) {
        assert!(at + words.len() <= v.len, "chain: {} words at {at} of a vector of {}", words.len(), v.len);
        let buf = v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU vector");
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.gpu.write(buf, (at * 4) as u64, &bytes);
    }

    /// A vector holding `bytes` as they are (a multiple of 4 of them): a checkpoint's weights in a form a kernel
    /// reads as stored (BF16 for [`ChainRecorder::matmul_bf16_rows_f32`]).
    pub fn vec_of_bytes(&self, bytes: &[u8]) -> DeviceVec {
        assert!(bytes.len() % 4 == 0 && !bytes.is_empty(), "chain: a vector of {} bytes", bytes.len());
        let v = DeviceChain::vec(self, bytes.len() / 4);
        self.fill_bytes(&v, bytes);
        v
    }

    /// A vector holding `bytes` as they are (a multiple of 4 of them) in the HOST's memory, which a kernel reads over
    /// the bus ([`Gpu::host_buffer`]). None where the device has no such buffers.
    pub fn host_vec_of_bytes(&self, bytes: &[u8]) -> Option<DeviceVec> {
        assert!(bytes.len() % 4 == 0 && !bytes.is_empty(), "chain: a vector of {} bytes", bytes.len());
        let b = self.gpu.host_buffer(bytes)?;
        Some(DeviceVec { len: bytes.len() / 4, inner: Arc::new(b) })
    }

    /// A vector of `bytes` bytes (a multiple of 4) filled in place by `fill`, which is given each part of them (where
    /// it starts, and the part) on a thread of its own: a file's bytes read straight into the write's staging memory,
    /// with no copy of them in a vector of the host's between ([`Gpu::write_with`]). None where the device cannot
    /// just now (the caller reads them and takes [`Self::vec_of_bytes`]).
    pub fn vec_filled(&self, bytes: usize, fill: &(dyn Fn(usize, &mut [u8]) + Sync)) -> Option<DeviceVec> {
        assert!(bytes % 4 == 0 && bytes > 0, "chain: a vector of {bytes} bytes");
        let v = DeviceChain::vec(self, bytes / 4);
        self.gpu.write_with(buffer(&v), 0, bytes, fill).then_some(v)
    }

    /// `bytes` written into `v` from its start, as they are (a multiple of 4 of them, no more than `v` holds): a
    /// vector's weights replaced by the next of the same shape, once what read them has run.
    pub fn fill_bytes(&self, v: &DeviceVec, bytes: &[u8]) {
        assert!(bytes.len() % 4 == 0 && bytes.len() <= v.len * 4, "chain: {} bytes into a vector of {}", bytes.len(), v.len);
        self.gpu.write(buffer(v), 0, bytes);
        // (a large write's staging let go now, as `upload_at`'s)
        if bytes.len() >= 64 << 20 {
            self.gpu.queue().submit([]);
            self.gpu.wait(None);
        }
    }

    /// [`DeviceChain::conv_weights`] from the weights' own F16 bytes (`[cout, cin, k, k]` little-endian halves, as a
    /// safetensors file keeps them): each half moved to its place on every core, none converted (through f32 a UNet's
    /// convolutions were decoded on one core and rounded back: half of its load). None where a half is an infinity
    /// or not a number, or the shape is not the bytes'.
    pub fn conv_weights_halves(&self, w: &[u8], cout: usize, cin: usize, k: usize) -> Option<DeviceVec> {
        use rayon::prelude::*;
        let taps = k * k;
        if !matches!(k, 1 | 3 | 7) || w.len() != cout * cin * taps * 2 {
            return None;
        }
        let cp = cin.div_ceil(32) * 32;
        // an output's taps in turn, a tap's channels padded to 32: two halves a word
        let mut words = vec![0f32; cout * taps * cp / 2];
        let fine = std::sync::atomic::AtomicBool::new(true);
        words.par_chunks_mut(taps * cp / 2).zip(w.par_chunks(cin * taps * 2)).for_each(|(out, src)| {
            let mut ok = true;
            let mut row = vec![0u16; taps * cp];
            for c in 0..cin {
                for tap in 0..taps {
                    let at = (c * taps + tap) * 2;
                    let h = u16::from_le_bytes([src[at], src[at + 1]]);
                    ok &= h & 0x7c00 != 0x7c00;
                    row[tap * cp + c] = h;
                }
            }
            for (o, p) in out.iter_mut().zip(row.chunks_exact(2)) {
                *o = f32::from_bits(p[0] as u32 | (p[1] as u32) << 16);
            }
            if !ok {
                fine.store(false, std::sync::atomic::Ordering::Relaxed);
            }
        });
        if !fine.into_inner() {
            return None;
        }
        let v = self.vec(words.len());
        DeviceChain::upload(self, &v, &words);
        Some(v)
    }

    /// Whether this GPU supports 16x16 cooperative matrix (tensor-core) attention & matmul kernels.
    pub fn has_coop16(&self) -> bool {
        self.gpu.coop16()
    }

    /// Maximum single storage-buffer binding size in bytes supported by this adapter.
    pub fn max_binding_bytes(&self) -> u64 {
        self.gpu.limits.max_storage_buffer_binding_size as u64
    }

    /// Quantize an on-device packed f16 matrix (`[rows, cols]`, `cols % 64 == 0`, two halves per word)
    /// directly into a GPU-resident `Q8_0` [`QuantizedTensor`] without copying weights back to the host.
    /// Returns `None` if `cols % 64 != 0`, `Q8_0` is unsupported, or the weight budget has no room.
    pub fn quantize_f16_to_q8_0(&self, f16_words: &DeviceVec, rows: usize, cols: usize) -> Option<QuantizedTensor> {
        use std::sync::atomic::Ordering;
        if rows == 0 || cols == 0 || cols % 64 != 0 || f16_words.len < rows * (cols / 2) {
            return None;
        }
        let dtype = ggml_quants::GgmlType::Q8_0;
        self.gpu.pipeline(dtype, 2)?;
        let row_bytes = (cols / 32) * 34;
        let limit = crate::chunk_limit(&self.gpu.limits) as usize;
        if row_bytes > limit {
            return None;
        }
        let nbytes = row_bytes.checked_mul(rows)?;
        let prev = self.used.fetch_add(nbytes as u64, Ordering::Relaxed);
        if prev.saturating_add(nbytes as u64) > self.budget {
            self.used.fetch_sub(nbytes as u64, Ordering::Relaxed);
            return None;
        }
        let per = (limit / row_bytes).max(1);
        let mut chunks = Vec::with_capacity(rows.div_ceil(per));
        let cols_pairs = cols / 64;
        let dm = self.gpu.dummy().clone();
        let drw = self.gpu.dummy_rw().clone();
        let mut rec = Recorder::new(self);
        rec.keep_groups(false);
        let mut r = 0usize;
        while r < rows {
            let take = per.min(rows - r);
            let bytes = take * row_bytes;
            let buf = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("oaiy-weight-q8"),
                size: bytes as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let pairs = (take * cols_pairs) as u32;
            rec.dispatch_wide(
                "chain-f16-to-q8-0",
                F16_TO_Q8_0,
                [buffer(f16_words), &dm, &dm, &dm, &dm, &dm, &buf, &drw],
                &[r as u32, take as u32, cols as u32],
                grid(pairs.div_ceil(256)),
            );
            chunks.push((buf, r as u32, take as u32));
            r += take;
        }
        Box::new(rec).send();
        let storage = crate::quant::WgpuQuant {
            gpu: Arc::clone(&self.gpu),
            dtype,
            chunks,
            row_bytes,
            nbytes,
            used: Some(Arc::clone(&self.used)),
            host: false,
            file: None,
        };
        Some(QuantizedTensor::from_device(Box::new(storage), vec![rows, cols]))
    }
}

impl DeviceChain for WgpuBackend {
    fn pieces_in_flight_at_most(&self, pieces: usize) {
        WgpuBackend::pieces_in_flight_at_most(self, pieces);
    }

    fn has_room(&self, bytes: u64) -> bool {
        // (the adapter's own count of its memory in use against its budget; a gigabyte left after)
        self.memory_budget().is_some_and(|(budget, used)| used.saturating_add(bytes).saturating_add(1 << 30) <= budget)
    }

    fn room_known(&self) -> bool {
        self.memory_budget().is_some()
    }

    fn refuses_at_once(&self) -> bool {
        // (the card's adapter answers each buffer as it is asked for: `wgpu_tinygpu`'s, at "tinygpu" on no bus)
        self.adapter().pci_bus_id == "tinygpu"
    }

    fn halves_only(&self, n_h: usize, n_kv: usize, head_dim: usize) -> bool {
        // (OAIY_KV_F32: the cache's f32 copy kept, and its halves beside it where a step reads them, as before)
        static F32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        !*F32.get_or_init(|| std::env::var_os("OAIY_KV_F32").is_some())
            && self.attention_halves(n_h, n_kv, head_dim)
            && self.gpu.coop16()
            && matches!(head_dim, 64 | 128 | 256)
            && n_kv > 0
            && n_h.is_multiple_of(n_kv)
    }

    fn halves_few_rows(&self, n_h: usize, n_kv: usize, head_dim: usize) -> bool {
        let g = if n_kv > 0 && n_h % n_kv == 0 { n_h / n_kv } else { 0 };
        self.attention_halves(n_h, n_kv, head_dim) && attention_group_wide_for(g, head_dim, self.gpu.limits.max_compute_workgroup_storage_size)
    }

    fn x16_tiled_words(&self, rows: usize, k: usize) -> usize {
        if rows > 0 && k > 0 && k % 32 == 0 && self.gpu.coop16() && self.gpu.subgroups32() {
            crate::quant::shaders::x_f16_tiled_words(rows, k)
        } else {
            0
        }
    }

    fn attention_halves(&self, n_h: usize, n_kv: usize, head_dim: usize) -> bool {
        // (OAIY_ATTENTION_F32: a step's attention over the cache as it is)
        static F32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let g = if n_kv > 0 && n_h % n_kv == 0 { n_h / n_kv } else { 0 };
        !*F32.get_or_init(|| std::env::var_os("OAIY_ATTENTION_F32").is_some() || std::env::var_os("OAIY_ATTENTION_PART4").is_some())
            && self.gpu.device.features().contains(wgpu::Features::SHADER_F16)
            // (a KV head's query heads in whole shares where all of them are more than a workgroup holds: the 35B
            // MiniCPM-V's 8 of 256 in two fours; or all of them with the workgroup's memory grown, where no share
            // takes them: Nanbeige4.3's seven of 128)
            && (attention_group_of(g, head_dim, self.gpu.limits.max_compute_workgroup_storage_size, 0).is_some()
                || attention_group_wide_for(g, head_dim, self.gpu.limits.max_compute_workgroup_storage_size))
    }

    fn vec(&self, len: usize) -> DeviceVec {
        DeviceVec { len, inner: Arc::new(self.gpu.with_room(|| vec_buffer(&self.gpu, len))) }
    }

    fn vec_once(&self, len: usize) -> DeviceVec {
        DeviceVec { len, inner: Arc::new(vec_buffer(&self.gpu, len)) }
    }

    fn let_go_of_spare(&self) {
        // (and the device's work waited for: wgpu's own devices free a dropped buffer at a poll)
        self.release_cached();
    }

    fn vec_f16(&self, values: &[f32]) -> Option<DeviceVec> {
        use rayon::prelude::*;
        // checked and packed on every core (a model's hyper-connections are some 700 million values)
        let exact = values.len() % 2 == 0 && values.par_chunks(1 << 16).all(|c| c.iter().all(|&v| half::f16::from_f32(v).to_f32().to_bits() == v.to_bits()));
        if !exact {
            return None;
        }
        let words: Vec<f32> = values.par_chunks_exact(2).map(|p| f32::from_bits(half::f16::from_f32(p[0]).to_bits() as u32 | (half::f16::from_f32(p[1]).to_bits() as u32) << 16)).collect();
        let v = self.vec(words.len());
        DeviceChain::upload(self, &v, &words);
        Some(v)
    }

    fn conv3d_weights(&self, w: &[f32], cout: usize, cin: usize) -> Option<DeviceVec> {
        // (the tensor cores' kernel's layout, the f32 one's too: CONV_F32_TILED)
        if w.len() != cout * cin * 27 {
            return None;
        }
        let cp = cin.div_ceil(32) * 32;
        let mut packed = vec![0f32; cout * 27 * cp];
        for co in 0..cout {
            for c in 0..cin {
                for tap in 0..27 {
                    packed[(co * 27 + tap) * cp + c] = w[(co * cin + c) * 27 + tap];
                }
            }
        }
        self.vec_f16_rounded(&packed)
    }

    fn conv1d_weights(&self, w: &[f32], cout: usize, cin: usize, k: usize) -> Option<DeviceVec> {
        if w.len() != cout * cin * k {
            return None;
        }
        let cp = cin.div_ceil(32) * 32;
        let mut packed = vec![0f32; cout * k * cp];
        for co in 0..cout {
            for c in 0..cin {
                for tap in 0..k {
                    packed[(co * k + tap) * cp + c] = w[(co * cin + c) * k + tap];
                }
            }
        }
        self.vec_f16_rounded(&packed)
    }

    fn conv_weights(&self, w: &[f32], cout: usize, cin: usize, k: usize) -> Option<DeviceVec> {
        let taps = k * k;
        if !matches!(k, 1 | 3 | 7) || w.len() != cout * cin * taps {
            return None;
        }
        let cp = cin.div_ceil(32) * 32;
        let mut packed = vec![0f32; cout * taps * cp];
        for co in 0..cout {
            for c in 0..cin {
                for tap in 0..taps {
                    packed[(co * taps + tap) * cp + c] = w[(co * cin + c) * taps + tap];
                }
            }
        }
        self.vec_f16_rounded(&packed)
    }

    fn attention_rows_full_out_len(&self, rows: usize, n_h: usize, head_dim: usize, kv_len: usize) -> usize {
        // the tensor cores' kernels write their rows padded to 32 (the rows kernel's to 64) and keep nothing else there
        if rows >= 16 && matches!(head_dim, 64 | 128 | 256) && self.gpu.coop16() {
            rows.div_ceil(64) * 64 * n_h * head_dim
        } else if super::attention::wide_attention_for(&self.gpu, head_dim, rows) {
            // (a head wider than the tiled kernels take, as matmuls: the output alone)
            rows * n_h * head_dim
        } else {
            self.attention_rows_out_len(rows, n_h, head_dim, kv_len)
        }
    }

    fn nvfp4_weights(&self, packed: &[u8], scales: &[u8], global: f32, rows: usize, cols: usize) -> Option<(DeviceVec, DeviceVec)> {
        if cols % 64 != 0 || packed.len() != rows * cols / 2 || scales.len() != rows * cols / 16 || !self.gpu.coop16() {
            return None;
        }
        // a row's nibbles' words, then its scales' (four a word)
        let (nb, sb) = (cols / 2, cols / 16);
        let mut words: Vec<f32> = Vec::with_capacity(rows * (nb + sb) / 4);
        for r in 0..rows {
            let row = packed[r * nb..(r + 1) * nb].iter().chain(&scales[r * sb..(r + 1) * sb]);
            let bytes: Vec<u8> = row.copied().collect();
            words.extend(bytes.chunks_exact(4).map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]]))));
        }
        let w = self.vec(words.len());
        DeviceChain::upload(self, &w, &words);
        let s = self.vec(4);
        DeviceChain::upload(self, &s, &[1.0, global, 0.0, 0.0]);
        Some((w, s))
    }

    fn vec_f16_rounded(&self, values: &[f32]) -> Option<DeviceVec> {
        use rayon::prelude::*;
        if values.len() % 2 != 0 || values.par_chunks(1 << 16).any(|c| c.iter().any(|v| !v.is_finite() || v.abs() > 65504.0)) {
            return None;
        }
        let words: Vec<f32> = values.par_chunks_exact(2).map(|p| f32::from_bits(half::f16::from_f32(p[0]).to_bits() as u32 | (half::f16::from_f32(p[1]).to_bits() as u32) << 16)).collect();
        let v = self.vec(words.len());
        DeviceChain::upload(self, &v, &words);
        Some(v)
    }

    fn zero(&self, v: &DeviceVec) {
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        enc.clear_buffer(buffer(v), 0, None);
        self.gpu.queue().submit([enc.finish()]);
    }

    fn alias(&self, v: &DeviceVec, shape: Vec<usize>) -> Tensor {
        assert_eq!(shape.iter().product::<usize>(), v.len, "chain: an alias of {} values as {shape:?}", v.len);
        let storage = Aliased { v: v.clone(), gpu: Arc::clone(&self.gpu), serial: Arc::clone(&self.serial) };
        Tensor::from_device(Box::new(storage), shape)
    }

    fn aliased(&self, t: &Tensor) -> Option<DeviceVec> {
        let a = t.device_storage()?.as_any().downcast_ref::<Aliased>()?;
        Arc::ptr_eq(&a.gpu, &self.gpu).then(|| a.v.clone())
    }

    fn upload_at(&self, v: &DeviceVec, offset: usize, data: &[f32]) {
        assert!(offset + data.len() <= v.len, "chain: {} values at {offset} into a vector of {}", data.len(), v.len);
        if !data.is_empty() {
            // (the values' own bytes: every target wgpu runs on is little-endian)
            self.gpu.write(buffer(v), (offset * 4) as u64, bytemuck::cast_slice(data));
            // a large write's staging (device memory, with Resizable BAR) let go now: a model's weights uploaded in
            // turn held it all until the next submit (Qwen Image's 14 GB took 31 of a 32 GB card)
            if data.len() >= 16 << 20 {
                self.gpu.queue().submit([]);
                self.gpu.wait(None);
            }
        }
    }

    fn resize(&self, v: &DeviceVec, len: usize) -> DeviceVec {
        let grown = self.vec(len);
        let keep = v.len.min(len);
        if keep > 0 {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(buffer(v), 0, buffer(&grown), 0, (keep * 4) as u64);
            let copied = self.gpu.queue().submit([enc.finish()]);
            // The copy done before this returns: until it is, the device holds `v`'s buffer for it, and whoever
            // grows a cache a vector at a time (letting each old one go as its new one comes) would have every old
            // one still there beside every new one.
            self.gpu.wait(Some(copied));
        }
        grown
    }

    fn attention_out_len(&self, n_h: usize, head_dim: usize, cap: usize) -> usize {
        n_h * head_dim + n_h * cap.div_ceil(SPLIT).max(1) * (head_dim + 2)
    }

    fn attention_rows_out_len(&self, rows: usize, n_h: usize, head_dim: usize, kv_len: usize) -> usize {
        // (one pass, tiled, or on the tensor cores, their rows padded to 64: the output alone; else its runs' parts. The
        // grouped kernel stores its workgroups' rows whole, 64 / g of them a workgroup, so 64 where each query head has a
        // KV head of its own: the speech codec's 325 rows were stored as 384 into room for 352)
        let padded = rows.div_ceil(64) * 64 * n_h * head_dim;
        if attention_tiled_for(rows, head_dim) {
            padded
        } else {
            padded.max(attention_runs_out_len(rows, n_h, head_dim, kv_len))
        }
    }

    fn qsa_attention_out_len(&self, rows: usize, n_h: usize, head_dim: usize, keep: usize, ratio: usize) -> usize {
        // the selection sorts 4096 blocks' keys and indices in a workgroup's memory (32 KB, past WebGPU's default 16)
        if self.gpu.limits.max_compute_workgroup_storage_size < 32768 {
            return 0;
        }
        if rows >= 16 && ratio > 0 && matches!(head_dim, 64 | 128 | 256) && self.gpu.coop16() {
            return rows.div_ceil(32) * 32 * n_h * head_dim;
        }
        rows * n_h * head_dim + rows * n_h * (keep * ratio + ratio).div_ceil(256) * (head_dim + 2)
    }

    fn holds_exl3(&self, w: &dyn ggml_rs::exl3::PackedLinear) -> bool {
        // (a projection with a low-rank update beside it, a LoRA adapter's: held when its three matrices are)
        if let Some(l) = w.as_any().and_then(|a| a.downcast_ref::<crate::quant::linear::LowRank>()) {
            return self.holds_exl3(&*l.base) && self.holds_exl3(&*l.a) && self.holds_exl3(&*l.b);
        }
        // (a GGUF's matrix where a packed projection is asked for: held as a quantized weight is)
        if let Some(q) = w.as_any().and_then(|a| a.downcast_ref::<crate::quant::linear::QuantLinear>()) {
            return self.holds(&q.w);
        }
        if let Some(f) = w.as_any().and_then(|a| a.downcast_ref::<crate::quant::linear::HalfLinear>()) {
            return f.is_on(&self.gpu);
        }
        w.as_any()
            .and_then(|a| a.downcast_ref::<crate::exl3::Exl3Gpu>())
            .is_some_and(|g| g.is_on(&self.gpu) && g.single_chunk().is_some())
    }

    fn holds_experts(&self, e: &dyn ggml_rs::exl3::Experts) -> bool {
        // (EXL3's groups, or a GGUF's quant blocks)
        e.as_any().is_some_and(|a| {
            a.downcast_ref::<crate::exl3::Exl3MoeGrouped>().is_some_and(|g| g.is_on(&self.gpu))
                || a.downcast_ref::<crate::quant::moe::QuantMoe>().is_some_and(|g| g.is_on(&self.gpu))
                || a.downcast_ref::<crate::exl3::Exl3MoeTiered>().is_some_and(|t| t.held_on(&self.gpu))
        })
    }

    fn moe_routed_max_rows(&self, e: &dyn ggml_rs::exl3::Experts) -> usize {
        if let Some(q) = e.as_any().and_then(|a| a.downcast_ref::<crate::quant::moe::QuantMoe>()) {
            if q.is_on(&self.gpu) && q.coop_enabled() {
                return 65535;
            }
        }
        64
    }

    fn holds(&self, w: &QuantizedTensor) -> bool {
        w.device_storage().and_then(|s| s.as_any().downcast_ref::<WgpuQuant>()).is_some_and(|q| Arc::ptr_eq(&q.gpu, &self.gpu))
    }

    fn copy_weight(&self, w: &QuantizedTensor) -> Option<QuantizedTensor> {
        WgpuBackend::copy_weight(self, w)
    }

    fn begin(&self) -> Box<dyn ChainRecorder + '_> {
        Box::new(Recorder::new(self))
    }
}
