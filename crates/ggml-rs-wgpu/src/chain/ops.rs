//! The ops a recording takes ([`ChainRecorder`]): each one's checks and its kernels' dispatches.
use super::*;

impl ChainRecorder for Recorder<'_> {
    fn matmul_rows(&mut self, w: &QuantizedTensor, x: &DeviceVec, y: &DeviceVec, m: usize) {
        // (a weight in the host's memory: a prompt's rows have it copied into the card first, `stream`)
        let staged = self.stage(w, m);
        let w = staged.as_ref().unwrap_or(w);
        // several rows (a check of drafts, a short chunk) from int8 activations, where the type has kernels for them
        // (OAIY_NO_Q8: the f32 ones); the K-quants' only where the device does them well (`Gpu::int8_rows`: on Metal
        // their f32 ones)
        static Q8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let q8 = *Q8.get_or_init(|| std::env::var_os("OAIY_NO_Q8").is_none());
        let kq8 = q8 && self.gpu().int8_rows();
        // (a prompt's rows: the tensor cores where the device has them (f16 into f32), else the int8 tiled kernel,
        // llama.cpp's MMQ's arithmetic, where the type has one)
        // (IQ4_XS against a step's row or a check's few: a kernel of its own, a check's rows from int8 activations as
        // the K-quants' are; OAIY_NO_IQ4_FEW: the generic one)
        static IQ4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let iq4 = *IQ4.get_or_init(|| std::env::var_os("OAIY_NO_IQ4_FEW").is_none());
        // (a step's row too where the recording's rows are alike: [`ChainRecorder::rows_alike`])
        // (and a step's one row where it is the faster from int8 activations on this device: timed at the first,
        // `decode_in_int8`)
        let one = self.alike || (m == 1 && kq8 && super::matmul::decode_in_int8(self.backend, w));
        let done = (iq4 && q8 && (m >= 2 || one) && self.matmul_rows_iq4_xs_q8(w, x, y, m))
            || (iq4 && self.matmul_rows_iq4_xs(w, x, y, m))
            || (((2..=crate::quant::shaders::MULTI_MAX).contains(&m) || (one && m == 1)) && kq8 && self.matmul_rows_q8(w, x, y, m))
            || (m > crate::quant::shaders::MULTI_MAX && self.matmul_rows_coop(w, x, y, m))
            || (m > crate::quant::shaders::MULTI_MAX && kq8 && self.matmul_rows_tq8(w, x, y, m));
        if !done {
            self.matmul_rows_f32(w, x, y, m);
        }
        self.weigh(2.0 * m as f64 * w.shape().iter().product::<usize>() as f64);
    }

    fn matmul_rows_ranged(&mut self, w: &QuantizedTensor, x: &DeviceVec, y: &DeviceVec, m: usize) {
        let staged = self.stage(w, m);
        let w = staged.as_ref().unwrap_or(w);
        if m > crate::quant::shaders::MULTI_MAX && self.matmul_rows_coop_scaled(w, x, y, m) {
            self.weigh(2.0 * m as f64 * w.shape().iter().product::<usize>() as f64);
            return;
        }
        self.matmul_rows_f32(w, x, y, m);
        self.weigh(2.0 * m as f64 * w.shape().iter().product::<usize>() as f64);
    }

    fn matmul_rows_x16(&mut self, w: &QuantizedTensor, x16: &DeviceVec, y: &DeviceVec, m: usize) -> bool {
        let staged = self.stage(w, m);
        let w = staged.as_ref().unwrap_or(w);
        if self.matmul_rows_coop_prepacked_x16(w, x16, y, m) {
            self.weigh(2.0 * m as f64 * w.shape().iter().product::<usize>() as f64);
            return true;
        }
        false
    }

    fn matmul_rows_x16_f32(&mut self, w: &QuantizedTensor, x16: &DeviceVec, y: &DeviceVec, m: usize) -> bool {
        let staged = self.stage(w, m);
        let w = staged.as_ref().unwrap_or(w);
        if self.matmul_rows_coop_prepacked_x16_f32(w, x16, y, m) {
            self.weigh(2.0 * m as f64 * w.shape().iter().product::<usize>() as f64);
            return true;
        }
        false
    }

    fn norm_mod_x16_rows(&mut self, x: &DeviceVec, out_x16: &DeviceVec, rows: usize, n: usize, mods: &DeviceVec, scale_at: usize, shift_at: Option<usize>, norm: ggml_rs::RowNorm, eps: f32) -> bool {
        if rows == 0
            || n == 0
            || n % 32 != 0
            || scale_at % 4 != 0
            || shift_at.is_some_and(|s| s % 4 != 0)
            || !self.gpu().coop16()
            || !self.gpu().subgroups32()
        {
            return false;
        }
        let need_x16 = crate::quant::shaders::x_f16_tiled_words(rows, n);
        assert!(
            x.len >= rows * n
                && out_x16.len >= need_x16
                && mods.len >= scale_at + n
                && shift_at.is_none_or(|s| mods.len >= s + n),
            "chain: norm_mod_x16_rows of {rows} rows of {n}"
        );
        let padded = rows.div_ceil(crate::quant::shaders::COOP_TILE as usize) * crate::quant::shaders::COOP_TILE as usize;
        let mode = match norm {
            ggml_rs::RowNorm::None => 0u32,
            ggml_rs::RowNorm::Rms => 1,
            ggml_rs::RowNorm::Layer => 2,
        };
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let words = [n as u32, eps.to_bits(), scale_at as u32, shift_at.map_or(u32::MAX, |s| s as u32), rows as u32, mode, padded as u32, 0];
        let pr = padded as u32;
        self.dispatch_wide(
            "chain-layernorm-mod-x16-rows4-sg",
            LAYERNORM_MOD_X16_ROWS4_SG,
            [buffer(x), buffer(mods), &d, &d, &d, &d, buffer(out_x16), &drw],
            &words,
            (pr.min(65535), pr.div_ceil(65535), 1),
        );
        true
    }

    fn silu_mul_split_x16_rows(&mut self, fused: &DeviceVec, out_x16: &DeviceVec, rows: usize, ff: usize) -> bool {
        if rows == 0 || ff == 0 || ff % 32 != 0 || !self.gpu().coop16() {
            return false;
        }
        let padded = rows.div_ceil(crate::quant::shaders::COOP_TILE as usize) * crate::quant::shaders::COOP_TILE as usize;
        let steps = ff / 32;
        if steps > 65535 || padded / 32 > 65535 {
            return false;
        }
        let need_x16 = crate::quant::shaders::x_f16_tiled_words(rows, ff);
        assert!(
            fused.len >= rows * 2 * ff && out_x16.len >= need_x16,
            "chain: silu_mul_split_x16_rows of {rows} rows of {ff}"
        );
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide(
            "chain-silu-mul-split-x16-rows4",
            SILU_MUL_SPLIT_X16_ROWS4,
            [buffer(fused), &d, &d, &d, &d, &d, buffer(out_x16), &drw],
            &[(ff / 4) as u32, rows as u32, padded as u32, 0],
            (steps as u32, (padded / 32) as u32, 1),
        );
        true
    }

    fn attention_rows_full_halved_q16_x16(&mut self, q16: &DeviceVec, kv: &DeviceVec, scratch_f32: &DeviceVec, out_x16: &DeviceVec, rows: usize, n_h: usize, n_kv: usize, head_dim: usize, kv_len: usize, scale: f32) -> bool {
        self.attention_rows_coop_full_halved_q16_x16(q16, kv, scratch_f32, out_x16, rows, n_h, n_kv, head_dim, kv_len, scale)
    }

    fn matmul_add(&mut self, w: &QuantizedTensor, x: &DeviceVec, acc: &DeviceVec, tmp: &DeviceVec) {
        // (a step's row from int8 activations with the k-split kernel: its sums added where they are stored, a weight on
        // the card (one in its file is written into the card's slots first: as `matmul_rows` has it))
        static Q8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let q8 = *Q8.get_or_init(|| std::env::var_os("OAIY_NO_Q8").is_none());
        let on_card = w.device_storage().and_then(|s| s.as_any().downcast_ref::<crate::quant::WgpuQuant>()).is_some_and(|q| q.file.is_none());
        if on_card && q8 && self.gpu().int8_rows() && super::matmul::decode_in_int8(self.backend, w) && self.matmul_q8_add(w, x, acc) {
            self.weigh(2.0 * w.shape().iter().product::<usize>() as f64);
            return;
        }
        self.matmul(w, x, tmp);
        self.add(acc, tmp);
    }

    fn rmsnorm(&mut self, x: &DeviceVec, w: &DeviceVec, out: &DeviceVec, eps: f32) {
        // (its int8 rows made in the same pass, for the int8 matmuls that read it: `rmsnorm_q8`)
        if self.rmsnorm_q8(x, w, out, eps) {
            return;
        }
        // (a row a multiple of 4 long: the rows' kernel, vec4 loads and three barriers, where this one's scalar loads
        // and tree of halvings took 16 us of a 7,168-wide row on an RTX 5090, 105 of them a 33B's step, 1.7 ms of 22)
        if x.len % 4 == 0 && x.len > 0 {
            self.rmsnorm_rows(x, w, out, 1, eps);
            return;
        }
        let pipeline = self.named("chain-rmsnorm", RMSNORM);
        self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(out), &[x.len as u32, eps.to_bits()], (1, 1, 1));
    }

    fn rmsnorm_rows(&mut self, x: &DeviceVec, w: &DeviceVec, out: &DeviceVec, rows: usize, eps: f32) {
        assert!(rows > 0 && x.len % rows == 0 && w.len >= x.len / rows && out.len >= x.len, "chain: rmsnorm of {rows} rows of {}", x.len);
        let n = x.len / rows;
        if rows == 1 && n >= 512 && self.rmsnorm_q8(x, w, out, eps) {
            return;
        }
        // rows a multiple of 4 long (a model's width, a head's): vec4 loads
        let (pipeline, groups) = self.rmsnorm_pipeline(n, rows, false);
        self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(out), &[n as u32, eps.to_bits(), 0, rows as u32], groups);
    }

    fn rmsnorm_heads_rows(&mut self, x: &DeviceVec, w: &DeviceVec, out: &DeviceVec, rows: usize, heads: usize, eps: f32) {
        let r = rows * heads;
        assert!(r > 0 && x.len % r == 0 && w.len >= x.len / rows && out.len >= x.len, "chain: a multi-head rmsnorm of {rows} rows of {heads} heads ({})", x.len);
        let n = x.len / r;
        // (the norms' kernels take the weight's rows in turn: row r of x by w's row r % heads)
        let (pipeline, groups) = self.rmsnorm_pipeline(n, r, false);
        self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(out), &[n as u32, eps.to_bits(), heads as u32, r as u32], groups);
    }

    fn rmsnorm_silu_rows(&mut self, x: &DeviceVec, w: &DeviceVec, out: &DeviceVec, rows: usize, eps: f32) {
        assert!(rows > 0 && x.len % rows == 0 && w.len >= x.len / rows && out.len >= x.len, "chain: rmsnorm and SiLU of {rows} rows of {}", x.len);
        let n = x.len / rows;
        assert!(n % 4 == 0, "chain: rmsnorm and SiLU of rows {n} long (a multiple of 4)");
        let (pipeline, groups) = self.rmsnorm_pipeline(n, rows, true);
        self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(out), &[n as u32, eps.to_bits(), 0, rows as u32], groups);
    }

    fn add_rmsnorm_rows(&mut self, x: &DeviceVec, y: &DeviceVec, w: &DeviceVec, out: &DeviceVec, rows: usize, eps: f32) {
        let n = x.len / rows.max(1);
        if rows == 0
            || n % 4 != 0
            || n * rows != x.len
            || y.len < x.len
            || w.len < n
            || out.len < x.len
            || Arc::ptr_eq(&x.inner, &out.inner)
            || Arc::ptr_eq(&y.inner, &x.inner)
            || Arc::ptr_eq(&y.inner, &out.inner)
            || Arc::ptr_eq(&w.inner, &x.inner)
            || Arc::ptr_eq(&w.inner, &out.inner)
        {
            self.add(x, y);
            self.rmsnorm_rows(x, w, out, rows, eps);
            return;
        }
        if rows == 1 && n >= 512 && self.add_rmsnorm_q8(x, y, w, out, eps) {
            return;
        }
        let d = self.gpu().dummy().clone();
        let r = rows as u32;
        if self.gpu().subgroups32() {
            self.dispatch_wide("chain-add-rmsnorm-rows4-sg", ADD_RMSNORM_ROWS4_SG, [buffer(y), buffer(w), &d, &d, &d, &d, buffer(x), buffer(out)], &[n as u32, eps.to_bits(), r], (r.min(65535), r.div_ceil(65535), 1));
        } else {
            self.dispatch_wide("chain-add-rmsnorm-rows4", ADD_RMSNORM_ROWS4, [buffer(y), buffer(w), &d, &d, &d, &d, buffer(x), buffer(out)], &[n as u32, eps.to_bits(), r], (r.min(65535), r.div_ceil(65535), 1));
        }
    }

    fn add(&mut self, acc: &DeviceVec, y: &DeviceVec) {
        let pipeline = self.named("chain-add", ADD);
        self.dispatch_kept(&pipeline, buffer(y), buffer(y), buffer(acc), &[acc.len as u32], grid((acc.len as u32).div_ceil(256)));
    }

    fn silu_mul_split_rows(&mut self, fused: &DeviceVec, out: &DeviceVec, rows: usize) {
        let ff = out.len / rows;
        assert!(rows > 0 && out.len == rows * ff && fused.len >= 2 * out.len, "chain: SwiGLU of {rows} rows");
        if rows == 1 && self.act_mul_split_q8(fused, out, false) {
            return;
        }
        // For one to eight rows, match the scalar rounding in matvec_f16_swiglu_lanes.
        if rows > 8 && ff % 4 == 0 && rows <= 65535 && (ff / 4).div_ceil(256) <= 65535 {
            let d = self.gpu().dummy().clone();
            let drw = self.gpu().dummy_rw().clone();
            let ff4 = (ff / 4) as u32;
            self.dispatch_wide("chain-silu-mul-split4", SILU_MUL_SPLIT4, [buffer(fused), &d, &d, &d, &d, &d, buffer(out), &drw], &[ff4, rows as u32], (ff4.div_ceil(256), rows as u32, 1));
            return;
        }
        let pipeline = self.named("chain-silu-mul-split", SILU_MUL_SPLIT);
        self.dispatch_kept(&pipeline, buffer(fused), buffer(fused), buffer(out), &[ff as u32, rows as u32], grid((out.len as u32).div_ceil(256)));
    }

    fn gelu_mul_split_rows(&mut self, fused: &DeviceVec, out: &DeviceVec, rows: usize) {
        let ff = out.len / rows;
        assert!(rows > 0 && out.len == rows * ff && fused.len >= 2 * out.len, "chain: GeGLU of {rows} rows");
        if rows == 1 && self.act_mul_split_q8(fused, out, true) {
            return;
        }
        let pipeline = self.named("chain-gelu-mul-split", GELU_MUL_SPLIT);
        self.dispatch_kept(&pipeline, buffer(fused), buffer(fused), buffer(out), &[ff as u32, rows as u32], grid((out.len as u32).div_ceil(256)));
    }

    fn keep_groups(&mut self, keep: bool) {
        self.keep = keep;
    }

    fn sizes_recur(&mut self, on: bool) {
        self.recur = on;
    }

    fn rows_alike(&mut self, on: bool) {
        self.alike = on;
    }

    fn hold(&mut self) {
        self.hold = true;
    }

    fn flush(&mut self) {
        // let go: what is held, then what is left, then the reads so far copied out after them
        self.hold = false;
        let held = std::mem::take(&mut self.held);
        if !held.is_empty() {
            self.gpu().submit_piece(held);
        }
        for list in std::mem::take(&mut self.lists) {
            self.gpu().feed(list);
        }
        let profiled = crate::profile::chain_on();
        if profiled || self.fed() {
            self.submit_piece();
            let mut enc = self.gpu().device.create_command_encoder(&Default::default());
            self.copy_reads(&mut enc);
            if let Some(staging) = self.resolve_pieces(&mut enc) {
                self.stamped = Some(staging);
            }
            self.flushed = Some(self.gpu().submit_after(vec![enc.finish()]));
            return;
        }
        let _one = self.backend.serial.lock().unwrap_or_else(|p| p.into_inner());
        let start = std::time::Instant::now();
        let mut enc = self.gpu().device.create_command_encoder(&Default::default());
        if !self.dispatches.is_empty() {
            if let Some(cap) = &mut self.capture {
                cap.push(self.dispatches.clone());
            }
            let i = self.next_stamp();
            let timestamp_writes = self.stamp_writes(i);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes });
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
            self.dispatches.clear();
            self.weight = 0.0;
        }
        self.copy_reads(&mut enc);
        if let Some(staging) = self.resolve_pieces(&mut enc) {
            self.stamped = Some(staging);
        }
        let cmd = enc.finish();
        crate::profile::add(&crate::profile::CHAIN_ENCODE, start);
        self.flushed = Some(self.gpu().submit_after(vec![cmd]));
    }

    fn send(mut self: Box<Self>) {
        // (reads, or a profile's or the pieces' times to resolve: finished as any recording is)
        if !self.reads.is_empty() || !self.settles.is_empty() || crate::profile::chain_on() || crate::profile::pieces_on() {
            let _ = self.finish();
            return;
        }
        self.flush();
        // its scratch back to the pool at once: whatever takes it next goes to the queue behind this recording's work
        let pooled = std::mem::take(&mut self.pooled);
        self.gpu().unpool(pooled);
    }

    fn exl3_rows(&mut self, w: &dyn ggml_rs::exl3::PackedLinear, x: &DeviceVec, y: &DeviceVec, rows: usize) {
        self.exl3_rows_of(w, x, None, y, rows);
    }

    fn rmsnorm_streams(&mut self, x: &DeviceVec, w: &DeviceVec, out: &DeviceVec, rows: usize, streams: usize, eps: f32) {
        let n = x.len / (rows * streams).max(1);
        assert!(rows > 0 && streams > 0 && n * rows * streams == x.len && w.len >= streams * n && out.len >= x.len, "chain: a norm of {rows} rows of {streams} streams");
        // (streams a multiple of 4 long: vec4 loads, as a row's norm)
        let pipeline = if n % 4 == 0 {
            if self.gpu().subgroups32() {
                self.gpu().named_pipeline("chain-rmsnorm-rows4-sg", || RMSNORM_ROWS4_SG.to_string())
            } else {
                self.gpu().named_pipeline("chain-rmsnorm-rows4", || RMSNORM_ROWS4.to_string())
            }
        } else {
            self.named("chain-rmsnorm-rows", RMSNORM_ROWS)
        };
        let r = (rows * streams) as u32;
        self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(out), &[n as u32, eps.to_bits(), streams as u32, r], (r.min(65535), r.div_ceil(65535), 1));
    }

    fn stream_apply_rmsnorm(&mut self, x: &DeviceVec, y: &DeviceVec, post: &DeviceVec, w: &DeviceVec, out: &DeviceVec, rows: usize, streams: usize, d: usize, eps: f32) {
        assert!(
            rows > 0 && streams > 0 && d > 0 && x.len == rows * streams * d && y.len >= rows * d && post.len >= rows * streams && w.len >= streams * d && out.len >= x.len,
            "chain: fused stream_apply_rmsnorm of {rows} rows of {streams} streams of {d}"
        );
        if d % 4 != 0
            || !self.gpu().subgroups32()
            || Arc::ptr_eq(&x.inner, &out.inner)
            || Arc::ptr_eq(&y.inner, &x.inner)
            || Arc::ptr_eq(&y.inner, &out.inner)
            || Arc::ptr_eq(&post.inner, &x.inner)
            || Arc::ptr_eq(&post.inner, &out.inner)
            || Arc::ptr_eq(&w.inner, &x.inner)
            || Arc::ptr_eq(&w.inner, &out.inner)
        {
            self.stream_apply(x, y, post, rows, streams, d);
            self.rmsnorm_streams(x, w, out, rows, streams, eps);
            return;
        }
        let dummy = self.gpu().dummy().clone();
        let r = (rows * streams) as u32;
        self.dispatch_wide(
            "chain-stream-apply-rmsnorm-sg",
            STREAM_APPLY_RMSNORM_SG,
            [buffer(y), buffer(post), buffer(w), &dummy, &dummy, &dummy, buffer(x), buffer(out)],
            &[d as u32, eps.to_bits(), streams as u32, r],
            (r.min(65535), r.div_ceil(65535), 1),
        );
    }

    fn hc_down_gates(&mut self, w: &DeviceVec, k: usize, x: &DeviceVec, t: &DeviceVec, post: &DeviceVec, rows: usize, rank: usize, writes: usize, streams: usize) {
        let n = rank + writes;
        // a step's row or a check's few, where the matmul would take its lanes' kernel: that kernel with the gates
        // (OAIY_HC_UNFUSED: the two kernels)
        if !(1..=8).contains(&rows) || k % 4 != 0 || writes == 0 || !hc_fused() {
            self.matmul_f16_rows(w, n, k, x, t, rows);
            self.hc_gates(t, post, rows, rank, writes, streams);
            return;
        }
        assert!(w.len * 2 >= n * k && x.len >= rows * k && t.len >= rows * n && post.len >= rows * writes && n <= 65535, "chain: a hyper-connection's down projection of {rows} rows");
        let lanes = f16_lanes(k);
        let (name, source) = fused_kernel("chain-hc-down-gates", rows, lanes, 0, || hc_down_gates_lanes(rows, lanes));
        let d = self.gpu().dummy().clone();
        let groups = (n as u32).div_ceil((256 / lanes) as u32);
        self.dispatch_wide(name, source, [buffer(w), buffer(x), &d, &d, &d, &d, buffer(t), buffer(post)], &[n as u32, k as u32, rank as u32, streams as u32], (groups.min(65535), groups.div_ceil(65535), 1));
        self.weigh(2.0 * (rows * n) as f64 * k as f64);
    }

    fn hc_up_mix(&mut self, w: &DeviceVec, k: usize, t: &DeviceVec, logits: &DeviceVec, normed: &DeviceVec, out: &DeviceVec, rows: usize, streams: usize, d: usize) {
        let n = streams * d;
        let lanes = f16_lanes(k);
        // (as the down projection's; the streams must divide a workgroup's rows)
        if !(1..=8).contains(&rows) || k % 4 != 0 || streams == 0 || (256 / lanes) % streams != 0 || !hc_fused() {
            self.matmul_f16_rows(w, n, k, t, logits, rows);
            self.hc_mix(logits, normed, out, rows, streams, d);
            return;
        }
        assert!(w.len * 2 >= n * k && t.len >= rows * k && normed.len >= rows * n && out.len >= rows * d, "chain: a hyper-connection's up projection of {rows} rows");
        let (name, source) = fused_kernel("chain-hc-up-mix", rows, lanes, streams, || hc_up_mix_lanes(rows, lanes, streams));
        let dm = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let groups = (d as u32).div_ceil((256 / lanes / streams) as u32);
        self.dispatch_wide(name, source, [buffer(w), buffer(t), buffer(normed), &dm, &dm, &dm, buffer(out), &drw], &[n as u32, k as u32, d as u32, streams as u32], (groups.min(65535), groups.div_ceil(65535), 1));
        self.weigh(2.0 * (rows * n) as f64 * k as f64);
    }

    fn hc_gates(&mut self, t: &DeviceVec, post: &DeviceVec, rows: usize, rank: usize, writes: usize, streams: usize) {
        assert!(t.len >= rows * (rank + writes) && post.len >= rows * writes.max(1), "chain: a hyper-connection's gates");
        let len = (rows * (rank + writes)) as u32;
        let g = len.div_ceil(256);
        // nothing read: a dummy at the read bindings (a buffer written may not be bound as read too)
        let d = self.gpu().dummy().clone();
        self.dispatch_wide("chain-hc-gates", HC_GATES, [&d, &d, &d, &d, &d, &d, buffer(t), buffer(post)], &[rank as u32, writes as u32, streams as u32, rows as u32], (g.min(65535), g.div_ceil(65535).max(1), 1));
    }

    fn hc_mix(&mut self, logits: &DeviceVec, normed: &DeviceVec, out: &DeviceVec, rows: usize, streams: usize, d: usize) {
        assert!(logits.len >= rows * streams * d && normed.len >= rows * streams * d && out.len >= rows * d, "chain: a hyper-connection's mix");
        let pipeline = self.named("chain-hc-mix", HC_MIX);
        let g = ((rows * d) as u32).div_ceil(256);
        self.dispatch_kept(&pipeline, buffer(logits), buffer(normed), buffer(out), &[d as u32, streams as u32, rows as u32], (g.min(65535), g.div_ceil(65535).max(1), 1));
    }

    fn stream_apply(&mut self, x: &DeviceVec, y: &DeviceVec, post: &DeviceVec, rows: usize, streams: usize, d: usize) {
        assert!(x.len >= rows * streams * d && y.len >= rows * d && post.len >= rows * streams, "chain: a hyper-connection's write-back");
        let pipeline = self.named("chain-stream-apply", STREAM_APPLY);
        let g = ((rows * streams * d) as u32).div_ceil(256);
        self.dispatch_kept(&pipeline, buffer(post), buffer(y), buffer(x), &[d as u32, streams as u32, rows as u32], (g.min(65535), g.div_ceil(65535).max(1), 1));
    }

    fn moe_rows(&mut self, experts: &dyn ggml_rs::exl3::Experts, x: &DeviceVec, out: &DeviceVec, assign: &[Vec<(usize, f32)>]) {
        if let Some(q) = experts.as_any().and_then(|a| a.downcast_ref::<crate::quant::moe::QuantMoe>()) {
            return q.record(self, x, out, assign);
        }
        if let Some(t) = experts.as_any().and_then(|a| a.downcast_ref::<crate::exl3::Exl3MoeTiered>()) {
            return t.record(self, x, out, assign);
        }
        let g = experts.as_any().and_then(|a| a.downcast_ref::<crate::exl3::Exl3MoeGrouped>()).expect("experts this adapter holds as groups");
        g.record(self, x, out, assign);
    }

    fn moe_routed(&mut self, experts: &dyn ggml_rs::exl3::Experts, x: &DeviceVec, out: &DeviceVec, logits: &DeviceVec, top_k: usize, rows: usize) -> bool {
        if let Some(q) = experts.as_any().and_then(|a| a.downcast_ref::<crate::quant::moe::QuantMoe>()) {
            return q.record_routed(self, x, out, logits, top_k, rows, None);
        }
        if let Some(t) = experts.as_any().and_then(|a| a.downcast_ref::<crate::exl3::Exl3MoeTiered>()) {
            return t.record_routed(self, x, out, logits, top_k, rows, None);
        }
        let Some(g) = experts.as_any().and_then(|a| a.downcast_ref::<crate::exl3::Exl3MoeGrouped>()) else { return false };
        g.record_routed(self, x, out, logits, top_k, rows, None)
    }

    fn moe_routed_into(&mut self, experts: &dyn ggml_rs::exl3::Experts, x: &DeviceVec, streams_x: &DeviceVec, post: &DeviceVec, logits: &DeviceVec, top_k: usize, rows: usize, streams: usize) -> bool {
        // no vector for the sums: they go into the streams
        let none = self.gpu().dummy_rw().clone();
        let out = DeviceVec { len: 0, inner: Arc::new(none) };
        if let Some(q) = experts.as_any().and_then(|a| a.downcast_ref::<crate::quant::moe::QuantMoe>()) {
            return q.record_routed(self, x, &out, logits, top_k, rows, Some((streams_x, post, streams)));
        }
        if let Some(t) = experts.as_any().and_then(|a| a.downcast_ref::<crate::exl3::Exl3MoeTiered>()) {
            return t.record_routed(self, x, &out, logits, top_k, rows, Some((streams_x, post, streams)));
        }
        let Some(g) = experts.as_any().and_then(|a| a.downcast_ref::<crate::exl3::Exl3MoeGrouped>()) else { return false };
        g.record_routed(self, x, &out, logits, top_k, rows, Some((streams_x, post, streams)))
    }

    fn moe_shared(&mut self, experts: &dyn ggml_rs::exl3::Experts, x: &DeviceVec, out: &DeviceVec, rows: usize) -> bool {
        if let Some(t) = experts.as_any().and_then(|a| a.downcast_ref::<crate::exl3::Exl3MoeTiered>()) {
            return t.record_shared(self, x, out, rows);
        }
        let Some(host) = experts.as_any().and_then(|a| a.downcast_ref::<crate::quant::host::QuantMoeHost>()) else { return false };
        host.record_shared(self, x, out, rows)
    }

    fn axpy_at(&mut self, acc: &DeviceVec, y: &DeviceVec, weights: &DeviceVec, at: usize, len: usize) {
        assert!(acc.len >= len && y.len >= len && weights.len > at, "chain: a weighted term of {len}");
        let pipeline = self.named("chain-axpy-at", AXPY_AT);
        self.dispatch_kept(&pipeline, buffer(weights), buffer(y), buffer(acc), &[len as u32, at as u32], grid((len as u32).div_ceil(256)));
    }

    fn copy_cols(&mut self, src: &DeviceVec, dst: &DeviceVec, rows: usize, width: usize, stride: usize, at: usize) {
        assert!(rows > 0 && at + width <= stride && src.len >= rows * stride && dst.len >= rows * width, "chain: {rows} rows' columns {at}..{} of {stride}", at + width);
        let pipeline = self.named("chain-copy-cols", COPY_COLS);
        self.dispatch_kept(&pipeline, buffer(src), buffer(src), buffer(dst), &[width as u32, rows as u32, stride as u32, at as u32], grid(((rows * width) as u32).div_ceil(256)));
    }

    fn rope_partial_rows(&mut self, x: &DeviceVec, rows: usize, heads: usize, head_dim: usize, rot: usize, table: &DeviceVec) {
        assert!(rot > 0 && rot % 2 == 0 && rot <= head_dim && x.len >= rows * heads * head_dim && table.len >= rows * rot, "chain: RoPE of {rot} of {head_dim}");
        let pipeline = self.named("chain-rope", ROPE);
        let pairs = (rows * heads * rot / 2) as u32;
        self.dispatch_kept(&pipeline, buffer(table), buffer(table), buffer(x), &[heads as u32, head_dim as u32, 1, rows as u32, rot as u32], grid(pairs.div_ceil(256)));
    }

    fn matmul_f16_rows_f32(&mut self, w: &DeviceVec, n: usize, k: usize, x: &DeviceVec, y: &DeviceVec, rows: usize) {
        if rows <= 8 {
            self.matmul_f16_rows(w, n, k, x, y, rows);
        } else {
            assert!(k % 2 == 0 && w.len * 2 >= n * k && x.len >= rows * k && y.len >= rows * n && n <= 65535 && rows.div_ceil(64) <= 65535, "chain: an f16 matmul [{n}, {k}] of {rows} rows");
            self.matmul_f16_tiled(w, n, k, x, y, rows);
            self.weigh(2.0 * (rows * n) as f64 * k as f64);
        }
    }

    fn matmul_f16_rows_ranged(&mut self, w: &DeviceVec, n: usize, k: usize, x: &DeviceVec, y: &DeviceVec, rows: usize) {
        // (OAIY_F16_EXACT=1: the f32 inputs' kernel for these too)
        static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let exact = *EXACT.get_or_init(|| std::env::var("OAIY_F16_EXACT").is_ok_and(|v| v == "1"));
        assert!(k % 2 == 0 && w.len * 2 >= n * k && x.len >= rows * k && y.len >= rows * n && n <= 65535 && rows.div_ceil(64) <= 65535, "chain: an f16 matmul [{n}, {k}] of {rows} rows");
        if rows > 8 && !exact && self.matmul_f16_scaled(w, n, k, x, y, rows) {
            self.weigh(2.0 * (rows * n) as f64 * k as f64);
        } else {
            self.matmul_f16_rows_f32(w, n, k, x, y, rows);
        }
    }

    fn matmul_bf16_rows_f32(&mut self, w: &DeviceVec, n: usize, k: usize, x: &DeviceVec, y: &DeviceVec, rows: usize) {
        assert!(k % 2 == 0 && w.len * 2 >= n * k && x.len >= rows * k && y.len >= rows * n && n <= 65535 && rows.div_ceil(64) <= 65535, "chain: a BF16 matmul [{n}, {k}] of {rows} rows");
        if rows <= 8 && k % 4 == 0 {
            // the f16 lanes' kernel, a word's two BF16 values widened by a shift where it unpacked two f16
            let lanes = f16_lanes(k);
            let (name, source) = fused_kernel("chain-matvec-bf16", rows, lanes, 0, || {
                let f16 = matvec_f16_lanes(rows, lanes);
                let unpack = "            let a = unpack2x16float(pr.x);\n            let b = unpack2x16float(pr.y);\n            let wv = vec4<f32>(a.x, a.y, b.x, b.y);";
                assert_eq!(f16.matches(unpack).count(), 1, "the f16 lanes' kernel's read of its weights");
                f16.replace(unpack, "            let wv = bitcast<vec4<f32>>(vec4<u32>(pr.x << 16u, pr.x & 0xffff0000u, pr.y << 16u, pr.y & 0xffff0000u));")
            });
            let pipeline = self.gpu().named_pipeline(name, || source.to_string());
            let groups = (n as u32).div_ceil((256 / lanes) as u32);
            self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(y), &[n as u32, k as u32], (groups.min(65535), groups.div_ceil(65535), 1));
        } else {
            self.matmul_half_tiled(w, n, k, x, y, rows, true);
        }
        self.weigh(2.0 * (rows * n) as f64 * k as f64);
    }

    fn norm_mod_rows_clean(&mut self, x: &DeviceVec, out: &DeviceVec, rows: usize, n: usize, mods: &DeviceVec, scale_at: usize, shift_at: Option<usize>, norm: ggml_rs::RowNorm, eps: f32, clean: ggml_rs::CleanRows) {
        let set = if clean == ggml_rs::CleanRows::NONE { 0 } else { clean.offset };
        assert!(rows > 0 && x.len >= rows * n && out.len >= rows * n && mods.len >= set + scale_at + n && shift_at.is_none_or(|s| mods.len >= set + s + n) && set < 1 << 30, "chain: a modulated norm of {rows} rows of {n}");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let mode = match norm {
            ggml_rs::RowNorm::None => 0u32,
            ggml_rs::RowNorm::Rms => 1,
            ggml_rs::RowNorm::Layer => 2,
        };
        let bound = |v: usize| v.min(u32::MAX as usize) as u32;
        let words = [n as u32, eps.to_bits(), scale_at as u32, shift_at.map_or(u32::MAX, |s| s as u32), rows as u32, mode | (set as u32) << 2, bound(clean.before), bound(clean.from)];
        let r = rows as u32;
        if n % 4 == 0 && scale_at % 4 == 0 && shift_at.is_none_or(|s| s % 4 == 0) && set % 4 == 0 && self.gpu().subgroups32() {
            self.dispatch_wide("chain-layernorm-mod-rows4-sg", LAYERNORM_MOD_ROWS4_SG, [buffer(x), buffer(mods), &d, &d, &d, &d, buffer(out), &drw], &words, (r.min(65535), r.div_ceil(65535), 1));
        } else {
            self.dispatch_wide("chain-layernorm-mod-rows", LAYERNORM_MOD_ROWS, [buffer(x), buffer(mods), &d, &d, &d, &d, buffer(out), &drw], &words, (r.min(65535), r.div_ceil(65535), 1));
        }
    }

    fn add_gated_rows_clean(&mut self, x: &DeviceVec, y: &DeviceVec, rows: usize, n: usize, mods: &DeviceVec, gate_at: usize, tanh: bool, clean: ggml_rs::CleanRows) {
        let set = if clean == ggml_rs::CleanRows::NONE { 0 } else { clean.offset };
        assert!(x.len >= rows * n && y.len >= rows * n && mods.len >= set + gate_at + n, "chain: a gated residual of {rows} rows of {n}");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let bound = |v: usize| v.min(u32::MAX as usize) as u32;
        let words = [n as u32, rows as u32, gate_at as u32, tanh as u32, bound(clean.before), bound(clean.from), set as u32, 0];
        self.dispatch_wide("chain-add-gated-rows", ADD_GATED_ROWS, [buffer(y), buffer(mods), &d, &d, &d, &d, buffer(x), &drw], &words, grid(((rows * n) as u32).div_ceil(256)));
    }

    fn subsample2x_rows(&mut self, x: &DeviceVec, out: &DeviceVec, h: usize, w: usize, c: usize) {
        assert!(h % 2 == 0 && w % 2 == 0 && x.len >= h * w * c && out.len >= h * w * c / 4, "chain: subsampling {h}x{w} pixels of {c}");
        let dm = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let n = (h * w * c / 4) as u32;
        self.dispatch_wide("chain-subsample2x-rows", SUBSAMPLE2X_ROWS, [buffer(x), &dm, &dm, &dm, &dm, &dm, buffer(out), &drw], &[h as u32, w as u32, c as u32], grid(n.div_ceil(256)));
    }

    fn shuffle_down_mean_add_rows(&mut self, x: &DeviceVec, out: &DeviceVec, h: usize, w: usize, cin: usize, cout: usize, ft: usize, fs: usize) {
        assert!(fs >= 1 && ft >= 1 && h % fs == 0 && w % fs == 0 && (cin * ft * fs * fs) % cout == 0 && x.len >= h * w * cin && out.len >= h * w / (fs * fs) * cout, "chain: a shuffled mean of {h}x{w} pixels of {cin} into {cout}");
        let dm = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let n = (h * w / (fs * fs) * cout) as u32;
        self.dispatch_wide("chain-shuffle-down-mean-add-rows", SHUFFLE_DOWN_MEAN_ADD_ROWS, [buffer(x), &dm, &dm, &dm, &dm, &dm, buffer(out), &drw], &[h as u32, w as u32, cin as u32, cout as u32, ft as u32, fs as u32], grid(n.div_ceil(256)));
    }

    fn space_to_depth_rows(&mut self, x: &DeviceVec, out: &DeviceVec, h: usize, w: usize, c: usize, st: usize, sh: usize, sw: usize) {
        let vol = st * sh * sw;
        assert!(vol > 0 && h % sh == 0 && w % sw == 0 && x.len >= h * w * c && out.len >= h * w / (sh * sw) * c * vol, "chain: space to depth of {h}x{w} pixels of {c} by ({st}, {sh}, {sw})");
        let dm = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let n = (h * w / (sh * sw) * c * vol) as u32;
        self.dispatch_wide("chain-space-to-depth-rows", SPACE_TO_DEPTH_ROWS, [buffer(x), &dm, &dm, &dm, &dm, &dm, buffer(out), &drw], &[h as u32, w as u32, c as u32, 0, st as u32, sh as u32, sw as u32], grid(n.div_ceil(256)));
    }

    fn group_mean_add_rows(&mut self, x: &DeviceVec, out: &DeviceVec, rows: usize, cin: usize, cout: usize) {
        assert!(cout > 0 && cin % cout == 0 && x.len >= rows * cin && out.len >= rows * cout, "chain: a group mean of {rows} rows of {cin} into {cout}");
        let dm = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let n = (rows * cout) as u32;
        self.dispatch_wide("chain-group-mean-add-rows", GROUP_MEAN_ADD_ROWS, [buffer(x), &dm, &dm, &dm, &dm, &dm, buffer(out), &drw], &[rows as u32, cin as u32, cout as u32], grid(n.div_ceil(256)));
    }

    fn add_f16(&mut self, w: &DeviceVec, d: &DeviceVec, len: usize) {
        self.add_f16_at(w, 0, d, len);
    }

    fn add_f16_at(&mut self, w: &DeviceVec, w_word_off: usize, d: &DeviceVec, len: usize) {
        assert!(
            len % 2 == 0 && w_word_off + len / 2 <= w.len && d.len >= len,
            "chain: {len} f16 values plus f32 at word {w_word_off} of {}",
            w.len
        );
        let dm = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let words = (len / 2) as u32;
        self.dispatch_wide("chain-add-f16", ADD_F16, [buffer(d), &dm, &dm, &dm, &dm, &dm, buffer(w), &drw], &[words, w_word_off as u32], grid(words.div_ceil(256)));
    }

    fn reflect_pad_2d_rows(&mut self, x: &DeviceVec, out: &DeviceVec, h: usize, w: usize, c: usize, pl: usize, pr: usize, pt: usize, pb: usize) {
        let (oh, ow) = (h + pt + pb, w + pl + pr);
        let total = oh * ow * c;
        assert!(
            h > 0 && w > 0 && c > 0 && x.len >= h * w * c && out.len >= total,
            "chain: reflect pad {h}x{w}x{c} by ({pl},{pr},{pt},{pb})"
        );
        let dm = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let words = [h as u32, w as u32, c as u32, oh as u32, ow as u32, pt as u32, pl as u32, 0];
        self.dispatch_wide("chain-reflect-pad-2d-rows", REFLECT_PAD_2D_ROWS, [buffer(x), &dm, &dm, &dm, &dm, &dm, buffer(out), &drw], &words, grid((total as u32).div_ceil(256)));
    }

    fn crop_stride_2d_rows(&mut self, x: &DeviceVec, out: &DeviceVec, h: usize, w: usize, c: usize, off_y: usize, off_x: usize, stride: usize, oh: usize, ow: usize) {
        let total = oh * ow * c;
        assert!(
            stride > 0 && oh > 0 && ow > 0 && c > 0
                && off_y + (oh - 1) * stride < h
                && off_x + (ow - 1) * stride < w
                && x.len >= h * w * c
                && out.len >= total,
            "chain: crop_stride {h}x{w}x{c} -> {oh}x{ow}x{c} (off=({off_y},{off_x}), stride={stride})"
        );
        let dm = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let words = [w as u32, c as u32, oh as u32, ow as u32, off_y as u32, off_x as u32, stride as u32, 0];
        self.dispatch_wide("chain-crop-stride-2d-rows", CROP_STRIDE_2D_ROWS, [buffer(x), &dm, &dm, &dm, &dm, &dm, buffer(out), &drw], &words, grid((total as u32).div_ceil(256)));
    }

    fn conv3d_rows(&mut self, w: &DeviceVec, b: &DeviceVec, cout: usize, cin: usize, x: &DeviceVec, frames: usize, h: usize, wd: usize, y: &DeviceVec) {
        self.conv_taps(w, b, cout, cin, 27, x, cin, frames, h, wd, y);
    }

    fn depth_to_space_rows(&mut self, x: &DeviceVec, out: &DeviceVec, frames: usize, h: usize, w: usize, c: usize, st: usize, sh: usize, sw: usize, drop: usize) {
        let ot = frames * st - drop;
        let voxels = ot * h * sh * w * sw;
        assert!(drop < frames * st && x.len >= frames * h * w * c * st * sh * sw && out.len >= voxels * c, "chain: depth to space of {frames}x{h}x{w} voxels of {c} channels by ({st}, {sh}, {sw})");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide("chain-depth-to-space-rows", DEPTH_TO_SPACE_ROWS, [buffer(x), &d, &d, &d, &d, &d, buffer(out), &drw], &[c as u32, st as u32, sh as u32, sw as u32, voxels as u32, (h * sh) as u32, (w * sw) as u32, drop as u32], grid(((voxels * c) as u32).div_ceil(256)));
    }

    fn conv_rows(&mut self, w: &DeviceVec, b: &DeviceVec, cout: usize, cin: usize, k: usize, x: &DeviceVec, h: usize, wd: usize, y: &DeviceVec) {
        assert!(matches!(k, 1 | 3 | 7), "chain: a {k}x{k} convolution");
        self.conv_taps(w, b, cout, cin, k * k, x, cin, 1, h, wd, y);
    }

    fn conv_rows_strided(&mut self, w: &DeviceVec, b: &DeviceVec, cout: usize, cin: usize, k: usize, x: &DeviceVec, xs: usize, h: usize, wd: usize, y: &DeviceVec) {
        assert!(matches!(k, 1 | 3 | 7), "chain: a {k}x{k} convolution");
        self.conv_taps(w, b, cout, cin, k * k, x, xs, 1, h, wd, y);
    }

    fn w4a8_f16(&mut self, codes: &DeviceVec, rel: &DeviceVec, channel: &DeviceVec, book: &DeviceVec, rows: usize, cols: usize, rotation: usize, out: &DeviceVec) {
        assert!(
            rows > 0 && cols % 16 == 0 && codes.len * 8 >= rows * cols && rel.len * 4 >= rows * cols / 16 && channel.len >= rows && book.len >= 16 && out.len * 2 >= rows * cols,
            "chain: a W4A8 matrix of {rows} by {cols}"
        );
        assert!(rotation == 0 || (rotation.is_power_of_two() && rotation.trailing_zeros() % 2 == 0 && (4..=4096).contains(&rotation) && cols % rotation == 0), "chain: W4A8's rotation of {rotation} over {cols} columns");
        let drw = self.gpu().dummy_rw().clone();
        let d = self.gpu().dummy().clone();
        let bufs = [buffer(codes), buffer(rel), buffer(channel), buffer(book), &d, &d, buffer(out), &drw];
        let words = [rows as u32, cols as u32];
        if rotation == 0 {
            let n = (rows * cols / 2) as u32;
            self.dispatch_wide("chain-w4a8-f16", W4A8_F16, bufs, &words, grid(n.div_ceil(256)));
        } else {
            let name: &'static str = match rotation {
                4 => "chain-w4a8-f16-rotated-4",
                16 => "chain-w4a8-f16-rotated-16",
                64 => "chain-w4a8-f16-rotated-64",
                256 => "chain-w4a8-f16-rotated-256",
                1024 => "chain-w4a8-f16-rotated-1024",
                _ => "chain-w4a8-f16-rotated-4096",
            };
            let body = W4A8_F16_ROTATED.replace("GS_u", &format!("{rotation}u"));
            let r = rows as u32;
            self.dispatch_wide(name, &body, bufs, &words, ((cols / rotation) as u32, r.min(65535), r.div_ceil(65535)));
        }
    }

    fn window_rows(&mut self, x: &DeviceVec, out: &DeviceVec, h: usize, w: usize, c: usize, win: usize, shift: usize) {
        let (hp, wp) = (h.div_ceil(win) * win, w.div_ceil(win) * win);
        assert!(shift < win && x.len >= h * w * c && out.len >= hp * wp * c, "chain: windows of {h}x{w} tokens of {c}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (hp * wp * c) as u32;
        self.dispatch_wide("chain-window-rows", WINDOW_ROWS, [buffer(x), &d, &d, &d, &d, &d, buffer(out), &drw], &[h as u32, w as u32, c as u32, win as u32, shift as u32, hp as u32, wp as u32], grid(n.div_ceil(256)));
    }

    fn unwindow_add_rows(&mut self, windows: &DeviceVec, acc: &DeviceVec, h: usize, w: usize, c: usize, win: usize, shift: usize) {
        let (hp, wp) = (h.div_ceil(win) * win, w.div_ceil(win) * win);
        assert!(shift < win && windows.len >= hp * wp * c && acc.len >= h * w * c, "chain: windows of {h}x{w} tokens of {c}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (h * w * c) as u32;
        self.dispatch_wide("chain-unwindow-add-rows", UNWINDOW_ADD_ROWS, [buffer(windows), &d, &d, &d, &d, &d, buffer(acc), &drw], &[h as u32, w as u32, c as u32, win as u32, shift as u32, hp as u32, wp as u32], grid(n.div_ceil(256)));
    }

    fn window_attention(&mut self, qkv: &DeviceVec, table: &DeviceVec, out: &DeviceVec, h: usize, w: usize, heads: usize, win: usize, shift: usize, scale: f32) {
        let (hp, wp) = (h.div_ceil(win) * win, w.div_ceil(win) * win);
        let (n, c) = (win * win, heads * 32);
        assert!(n <= 256 && shift < win && qkv.len >= hp * wp * 3 * c && table.len >= (2 * win - 1) * (2 * win - 1) * heads && out.len >= hp * wp * c, "chain: window attention of {h}x{w} tokens, {heads} heads");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        // (a pipeline a window's size: its threads, a query each)
        let name: &'static str = match n {
            144 => "chain-window-attention-144",
            49 => "chain-window-attention-49",
            16 => "chain-window-attention-16",
            _ => panic!("chain: window attention of {win}x{win} windows"),
        };
        let body = WINDOW_ATTENTION.replace("N_u", &format!("{n}u"));
        self.dispatch_wide(name, &body, [buffer(qkv), buffer(table), &d, &d, &d, &d, buffer(out), &drw], &[hp as u32, wp as u32, heads as u32, win as u32, shift as u32, scale.to_bits()], (((hp / win) * (wp / win)) as u32, heads as u32, 1));
        self.weigh(4.0 * (hp * wp * n) as f64 * c as f64);
    }

    fn neighborhood_attention_3d(&mut self, q: &DeviceVec, k: &DeviceVec, v: &DeviceVec, out: &DeviceVec, t: usize, h: usize, w: usize, heads: usize, kernel: [usize; 3]) {
        let len = t * h * w * heads * 64;
        assert!(len > 0 && kernel.iter().all(|&k| k > 0) && q.len >= len && k.len >= len && v.len >= len && out.len >= len, "chain: 3D neighborhood attention over {t}x{h}x{w} tokens of {heads} heads");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        // (a workgroup a block of 4 rows by 64 columns of a (time, head): those past 65,535 in the grid's third dimension)
        let runs = (t * h.div_ceil(4) * heads) as u32;
        let words = [t as u32, h as u32, w as u32, heads as u32, kernel[0] as u32, kernel[1] as u32, kernel[2] as u32, 0];
        // (the query's 16 vec4s and its sums named one by one, not an array: an array indexed in a loop goes to the
        // thread's memory, not its registers, on Apple's GPUs)
        static BODY: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let body = BODY.get_or_init(|| {
            let each = |f: &dyn Fn(usize) -> String| (0..16).map(f).collect::<Vec<_>>().join("\n");
            // (a balanced tree of the 16 dot products: summed in turn they were one chain of 64 dependent multiply-adds
            // a key, each thread waiting on the last; as a tree the chain is 4 dots and 4 adds long)
            let mut score: Vec<String> = (0..16).map(|d| format!("dot(q{d}, ks[b + {d}u])")).collect();
            while score.len() > 1 {
                score = score.chunks(2).map(|pair| format!("({} + {})", pair[0], pair[1])).collect();
            }
            let score = score.pop().unwrap_or_default();
            NEIGHBORHOOD_ATTENTION_3D
                .replace("QLOADS", &each(&|d| format!("    let q{d} = q[qo + {d}u];\n    var a{d} = vec4<f32>();")))
                .replace("SCORE", &score)
                .replace("ACCUMULATE", &each(&|d| format!("                    a{d} = a{d} * a + e * vs[b + {d}u];")))
                .replace("STORES", &each(&|d| format!("        out[qo + {d}u] = a{d} * inv;")))
        });
        self.dispatch_wide("chain-neighborhood-attention-3d", body, [buffer(q), buffer(k), buffer(v), &d, &d, &d, buffer(out), &drw], &words, (w.div_ceil(64) as u32, runs.min(65535), runs.div_ceil(65535)));
        let window = kernel[0].min(t) * kernel[1].min(h) * kernel[2].min(w);
        self.weigh(4.0 * (t * h * w * window) as f64 * (heads * 64) as f64);
    }

    fn rope_3d_rows(&mut self, x: &DeviceVec, table: &DeviceVec, t: usize, h: usize, w: usize, heads: usize, pairs: [usize; 3]) {
        let n = pairs.iter().sum::<usize>();
        let all = t * h * w * heads * n;
        assert!(all > 0 && x.len >= 2 * all && table.len >= 2 * (t * pairs[0] + h * pairs[1] + w * pairs[2]), "chain: 3D RoPE of {t}x{h}x{w} tokens of {heads} heads");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let words = [t as u32, h as u32, w as u32, heads as u32, pairs[0] as u32, pairs[1] as u32, pairs[2] as u32, all as u32];
        self.dispatch_wide("chain-rope-3d-rows", ROPE_3D_ROWS, [buffer(table), &d, &d, &d, &d, &d, buffer(x), &drw], &words, grid((all as u32).div_ceil(256)));
    }

    fn resize_bilinear_rows(&mut self, x: &DeviceVec, out: &DeviceVec, h: usize, w: usize, c: usize, oh: usize, ow: usize) {
        assert!(h > 0 && w > 0 && x.len >= h * w * c && out.len >= oh * ow * c, "chain: a resize of {h}x{w} to {oh}x{ow}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (oh * ow * c) as u32;
        self.dispatch_wide("chain-resize-bilinear-rows", RESIZE_BILINEAR_ROWS, [buffer(x), &d, &d, &d, &d, &d, buffer(out), &drw], &[h as u32, w as u32, c as u32, oh as u32, ow as u32], grid(n.div_ceil(256)));
    }

    fn blocks_to_channels_rows(&mut self, x: &DeviceVec, out: &DeviceVec, s: usize, c: usize, size: usize) {
        assert!(size > 0 && s % size == 0 && x.len >= s * s * c && out.len >= s * s * c, "chain: patches of {size} of a {s}-pixel picture");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (s * s * c) as u32;
        self.dispatch_wide("chain-blocks-to-channels-rows", BLOCKS_TO_CHANNELS_ROWS, [buffer(x), &d, &d, &d, &d, &d, buffer(out), &drw], &[s as u32, c as u32, size as u32], grid(n.div_ceil(256)));
    }

    fn deform_im2col_rows(&mut self, x: &DeviceVec, offsets: &DeviceVec, modulators: &DeviceVec, out: &DeviceVec, h: usize, w: usize, c: usize, k: usize, first: usize, pixels: usize) {
        let kk = k * k;
        assert!(k % 2 == 1 && first + pixels <= h * w && x.len >= h * w * c && offsets.len >= h * w * 2 * kk && modulators.len >= h * w * kk && out.len >= pixels * kk * c, "chain: a deformable convolution's taps of {pixels} pixels");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (pixels * kk * c) as u32;
        self.dispatch_wide("chain-deform-im2col-rows", DEFORM_IM2COL_ROWS, [buffer(x), buffer(offsets), buffer(modulators), &d, &d, &d, buffer(out), &drw], &[h as u32, w as u32, c as u32, k as u32, first as u32, pixels as u32], grid(n.div_ceil(256)));
    }

    fn conv1d_padded_rows(&mut self, w: &DeviceVec, b: &DeviceVec, cout: usize, cin: usize, k: usize, dilation: usize, pad: usize, x: &DeviceVec, len: usize, y: &DeviceVec) {
        let cp = cin.div_ceil(32) * 32;
        assert!(dilation > 0 && len > 0 && pad <= (k - 1) * dilation && w.len * 2 >= cout * k * cp && b.len >= cout && x.len >= len * cin && y.len >= len * cout, "chain: a 1-D convolution of {len} steps, {cin} channels to {cout}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let tiles = len.div_ceil(64);
        let per_tile = 2.0 * 64.0 * (cout * cin * k) as f64;
        let chunk = ((CONV_DISPATCH_FLOPS / per_tile) as usize).clamp(1, 65535);
        let mut first = 0;
        while first < tiles {
            let n = chunk.min(tiles - first);
            let words = [cout as u32, cin as u32, len as u32, k as u32, dilation as u32, first as u32, pad as u32];
            self.dispatch_wide("chain-conv1d-f32-tiled", CONV1D_F32_TILED, [buffer(w), buffer(x), buffer(b), &d, &d, &d, buffer(y), &drw], &words, ((cout as u32).div_ceil(64), n as u32, 1));
            self.weigh(per_tile * n as f64);
            first += n;
        }
    }

    fn conv1d_strided_rows(&mut self, w: &DeviceVec, b: &DeviceVec, cout: usize, cin: usize, k: usize, stride: usize, dilation: usize, pad: usize, x: &DeviceVec, in_len: usize, out_len: usize, y: &DeviceVec) {
        let cp = cin.div_ceil(32) * 32;
        assert!(
            stride > 0 && stride <= 0xffff && dilation > 0 && dilation <= 0xffff && in_len > 0 && out_len > 0
                && w.len * 2 >= cout * k * cp && b.len >= cout && x.len >= in_len * cin && y.len >= out_len * cout,
            "chain: a strided 1-D convolution of {in_len}->{out_len} steps (s={stride}, d={dilation}), {cin}->{cout}"
        );
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let tiles = out_len.div_ceil(64);
        let per_tile = 2.0 * 64.0 * (cout * cin * k) as f64;
        let chunk = ((CONV_DISPATCH_FLOPS / per_tile) as usize).clamp(1, 65535);
        let sd = (stride as u32) | ((dilation as u32) << 16);
        let mut first = 0;
        while first < tiles {
            let n = chunk.min(tiles - first);
            let words = [cout as u32, cin as u32, out_len as u32, k as u32, sd, first as u32, pad as u32, in_len as u32];
            self.dispatch_wide("chain-conv1d-strided-f32-tiled", CONV1D_STRIDED_F32_TILED, [buffer(w), buffer(x), buffer(b), &d, &d, &d, buffer(y), &drw], &words, ((cout as u32).div_ceil(64), n as u32, 1));
            self.weigh(per_tile * n as f64);
            first += n;
        }
    }

    fn conv_transpose1d_rows(&mut self, w: &DeviceVec, b: &DeviceVec, cout: usize, cin: usize, k: usize, stride: usize, pad: usize, x: &DeviceVec, len: usize, out: usize, y: &DeviceVec) {
        assert!(out + pad <= (len - 1) * stride + k + stride && cin % 4 == 0 && stride > 0 && w.len >= cout * k * cin && b.len >= cout && x.len >= len * cin && y.len >= out * cout, "chain: a transposed 1-D convolution of {len} steps, {cin} channels to {cout}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (out * cout) as u32;
        self.dispatch_wide("chain-conv-transpose1d-rows", CONV_TRANSPOSE1D_ROWS, [buffer(w), buffer(x), buffer(b), &d, &d, &d, buffer(y), &drw], &[cout as u32, cin as u32, len as u32, k as u32, stride as u32, pad as u32, out as u32], grid(n.div_ceil(256)));
        self.weigh(2.0 * (out * cout) as f64 * (cin * k.div_ceil(stride)) as f64);
    }

    fn sample_top_k(&mut self, x: &DeviceVec, from: usize, n: usize, k: usize, temperature: f32, seed: u32, draws: &DeviceVec, out: &DeviceVec, at: usize) {
        assert!(n > 0 && x.len >= from + n && from + n < 1 << 31 && out.len > at && draws.len > 0 && temperature >= 0.0, "chain: a draw of {n} logits");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        // (the words the same for every draw at `at`: the draw number is read from `draws`, so the bind group is kept)
        self.dispatch_wide("chain-sample-top-k", SAMPLE_TOP_K, [buffer(x), buffer(draws), &d, &d, &d, &d, buffer(out), &drw], &[from as u32, n as u32, k as u32, temperature.to_bits(), seed, at as u32], (1, 1, 1));
    }

    fn gather_rows(&mut self, x: &DeviceVec, index: &DeviceVec, out: &DeviceVec, rows: usize, c: usize, first: usize, src_rows: usize) {
        assert!(index.len >= first + rows && out.len >= rows * c && x.len >= src_rows * c && rows * c < 1 << 32, "chain: a gather of {rows} rows of {c}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (rows * c) as u32;
        self.dispatch_wide("chain-gather-rows", GATHER_ROWS, [buffer(x), buffer(index), &d, &d, &d, &d, buffer(out), &drw], &[rows as u32, c as u32, src_rows as u32, first as u32], grid(n.div_ceil(256)));
    }

    fn repeat_cols_add_rows(&mut self, x: &DeviceVec, out: &DeviceVec, rows: usize, c: usize, repeat: usize) {
        assert!(x.len >= rows * c && out.len >= rows * c * repeat && repeat > 0, "chain: {rows} rows of {c} repeated {repeat} times");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (rows * c * repeat) as u32;
        self.dispatch_wide("chain-repeat-cols-add-rows", REPEAT_COLS_ADD_ROWS, [buffer(x), &d, &d, &d, &d, &d, buffer(out), &drw], &[rows as u32, c as u32, repeat as u32], grid(n.div_ceil(256)));
    }

    fn depthwise_causal_conv1d_rows(&mut self, w: &DeviceVec, b: &DeviceVec, c: usize, k: usize, x: &DeviceVec, len: usize, y: &DeviceVec) {
        assert!(w.len >= c * k && b.len >= c && x.len >= len * c && y.len >= len * c, "chain: a depthwise convolution of {len} steps of {c}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (len * c) as u32;
        self.dispatch_wide("chain-depthwise-causal-conv1d-rows", DEPTHWISE_CAUSAL_CONV1D_ROWS, [buffer(w), buffer(x), buffer(b), &d, &d, &d, buffer(y), &drw], &[c as u32, k as u32, len as u32], grid(n.div_ceil(256)));
    }

    fn snake_beta_rows(&mut self, x: &DeviceVec, freq: &DeviceVec, scale: &DeviceVec, rows: usize, c: usize) {
        assert!(x.len >= rows * c && freq.len >= c && scale.len >= c, "chain: SnakeBeta of {rows} rows of {c}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (rows * c) as u32;
        self.dispatch_wide("chain-snake-beta-rows", SNAKE_BETA_ROWS, [buffer(freq), buffer(scale), &d, &d, &d, &d, buffer(x), &drw], &[rows as u32, c as u32], grid(n.div_ceil(256)));
    }

    fn snake_beta_alias_rows(&mut self, x: &DeviceVec, filters: &DeviceVec, ku: usize, kd: usize, freq: &DeviceVec, scale: &DeviceVec, len: usize, c: usize, mid: &DeviceVec, y: &DeviceVec) {
        assert!(ku >= 2 && ku % 2 == 0 && kd >= 1 && len > 0 && filters.len >= ku + kd && freq.len >= c && scale.len >= c && x.len >= len * c && mid.len >= 2 * len * c && y.len >= len * c, "chain: SnakeBeta without aliasing of {len} steps of {c}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (2 * len * c) as u32;
        self.dispatch_wide("chain-snake-beta-up-rows", SNAKE_BETA_UP_ROWS, [buffer(x), buffer(filters), buffer(freq), buffer(scale), &d, &d, buffer(mid), &drw], &[len as u32, c as u32, ku as u32], grid(n.div_ceil(256)));
        self.dispatch_wide("chain-snake-beta-down-rows", SNAKE_BETA_DOWN_ROWS, [buffer(mid), buffer(filters), &d, &d, &d, &d, buffer(y), &drw], &[len as u32, c as u32, ku as u32, kd as u32], grid((n / 2).div_ceil(256)));
    }

    fn clamp_in_place(&mut self, x: &DeviceVec, len: usize, lo: f32, hi: f32) {
        assert!(x.len >= len, "chain: a clamp of {len}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = len as u32;
        self.dispatch_wide("chain-clamp-in-place", CLAMP_IN_PLACE, [&d, &d, &d, &d, &d, &d, buffer(x), &drw], &[n, lo.to_bits(), hi.to_bits()], grid(n.div_ceil(256)));
    }

    fn snake_rows(&mut self, x: &DeviceVec, alpha: &DeviceVec, rows: usize, c: usize) {
        assert!(x.len >= rows * c && alpha.len >= c, "chain: Snake of {rows} rows of {c}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (rows * c) as u32;
        self.dispatch_wide("chain-snake-rows", SNAKE_ROWS, [buffer(alpha), &d, &d, &d, &d, &d, buffer(x), &drw], &[rows as u32, c as u32], grid(n.div_ceil(256)));
    }

    fn mish_in_place(&mut self, x: &DeviceVec, len: usize) {
        assert!(x.len >= len, "chain: Mish of {len}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = len as u32;
        self.dispatch_wide("chain-mish-in-place", MISH_IN_PLACE, [&d, &d, &d, &d, &d, &d, buffer(x), &drw], &[n], grid(n.div_ceil(256)));
    }

    fn tanh_in_place(&mut self, x: &DeviceVec, len: usize) {
        assert!(x.len >= len, "chain: tanh of {len}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = len as u32;
        self.dispatch_wide("chain-tanh-in-place", TANH_IN_PLACE, [&d, &d, &d, &d, &d, &d, buffer(x), &drw], &[n], grid(n.div_ceil(256)));
    }

    fn scale_in_place(&mut self, x: &DeviceVec, len: usize, s: f32) {
        assert!(x.len >= len, "chain: a scale of {len}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = len as u32;
        self.dispatch_wide("chain-scale-in-place", SCALE_IN_PLACE, [&d, &d, &d, &d, &d, &d, buffer(x), &drw], &[n, s.to_bits()], grid(n.div_ceil(256)));
    }

    fn mul_sigmoid_rows(&mut self, x: &DeviceVec, gate: &DeviceVec, rows: usize, c: usize) {
        assert!(x.len >= rows * c && gate.len >= rows, "chain: a gate of {rows} rows of {c}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (rows * c) as u32;
        self.dispatch_wide("chain-mul-sigmoid-rows", MUL_SIGMOID_ROWS, [buffer(gate), &d, &d, &d, &d, &d, buffer(x), &drw], &[rows as u32, c as u32], grid(n.div_ceil(256)));
    }

    fn mean_rows(&mut self, x: &DeviceVec, out: &DeviceVec, rows: usize, c: usize) {
        assert!(rows > 0 && x.len >= rows * c && out.len >= c, "chain: a mean of {rows} rows of {c}");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        self.dispatch_wide("chain-mean-rows", MEAN_ROWS, [buffer(x), &d, &d, &d, &d, &d, buffer(out), &drw], &[rows as u32, c as u32], ((c as u32).div_ceil(64), 1, 1));
    }

    fn broadcast_rows(&mut self, src: &DeviceVec, dst: &DeviceVec, rows: usize, c: usize, stride: usize, at: usize) {
        assert!(src.len >= c && at + c <= stride && dst.len >= rows * stride, "chain: a broadcast of {c} into {rows} rows");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let n = (rows * c) as u32;
        self.dispatch_wide("chain-broadcast-rows", BROADCAST_ROWS, [buffer(src), &d, &d, &d, &d, &d, buffer(dst), &drw], &[rows as u32, c as u32, stride as u32, at as u32], grid(n.div_ceil(256)));
    }

    fn leaky_relu(&mut self, x: &DeviceVec, out: &DeviceVec, len: usize, slope: f32) {
        assert!(x.len >= len && out.len >= len, "chain: a leaky ReLU of {len}");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let n = len as u32;
        if Arc::ptr_eq(&x.inner, &out.inner) {
            // (in place: the one buffer bound once, written where it is read)
            let body = LEAKY_RELU.replace("@group(0) @binding(0) var<storage, read> x: array<f32>;
", "").replace("let v = x[i];", "let v = out[i];");
            self.dispatch_wide("chain-leaky-relu-in-place", &body, [&d, &d, &d, &d, &d, &d, buffer(out), &drw], &[n, slope.to_bits()], grid(n.div_ceil(256)));
        } else {
            self.dispatch_wide("chain-leaky-relu", LEAKY_RELU, [buffer(x), &d, &d, &d, &d, &d, buffer(out), &drw], &[n, slope.to_bits()], grid(n.div_ceil(256)));
        }
    }

    fn matmul_nvfp4_rows(&mut self, w: &DeviceVec, scale: &DeviceVec, b: &DeviceVec, n: usize, k: usize, x: &DeviceVec, y: &DeviceVec, rows: usize) {
        assert!(k % 64 == 0 && w.len >= n * (k / 8 + k / 64) && scale.len >= 2 && b.len >= n && x.len >= rows * k && y.len >= rows * n && rows.div_ceil(crate::quant::shaders::COOP_TILE as usize) <= 65535, "chain: an NVFP4 matmul [{n}, {k}] of {rows} rows");
        let x16 = self.x16_tiled(x, rows, k);
        let tile = crate::quant::shaders::COOP_TILE;
        let pipeline = self.gpu().named_pipeline("chain-coop-nvfp4", crate::quant::shaders::coop_tiled_nvfp4);
        let tiles = (n as u32).div_ceil(tile) * (rows as u32).div_ceil(tile);
        let (splits, out, parts) = self.coop_parts(tiles, k, rows, n, y, None);
        let words = [k as u32, n as u32, rows as u32, 0, n as u32, (k / 8 + k / 64) as u32, splits, 0];
        self.dispatch_kept(&pipeline, buffer(w), buffer(&x16), &out, &words, ((n as u32).div_ceil(tile), (rows as u32).div_ceil(tile), splits));
        self.coop_sum(parts, rows, n, y, splits);
        // the tensor's own scale, and the bias
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide("chain-unscale-bias-rows", UNSCALE_BIAS_ROWS, [buffer(b), buffer(scale), &d, &d, &d, &d, buffer(y), &drw], &[n as u32, rows as u32], grid(((rows * n) as u32).div_ceil(256)));
        self.weigh(2.0 * (rows * n) as f64 * k as f64);
    }

    fn add_bias_rows(&mut self, y: &DeviceVec, b: &DeviceVec, rows: usize, n: usize) {
        assert!(y.len >= rows * n && b.len >= n, "chain: a bias on {rows} rows of {n}");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide("chain-add-bias-rows", ADD_BIAS_ROWS, [buffer(b), &d, &d, &d, &d, &d, buffer(y), &drw], &[n as u32, rows as u32], grid(((rows * n) as u32).div_ceil(256)));
    }

    fn upsample2x_rows(&mut self, x: &DeviceVec, out: &DeviceVec, h: usize, w: usize, c: usize) {
        assert!(x.len >= h * w * c && out.len >= 4 * h * w * c, "chain: upsampling {h}x{w} pixels of {c}");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide("chain-upsample2x-rows", UPSAMPLE2X_ROWS, [buffer(x), &d, &d, &d, &d, &d, buffer(out), &drw], &[c as u32, h as u32, w as u32], grid(((4 * h * w * c) as u32).div_ceil(256)));
    }

    fn shuffle_up_add_rows(&mut self, x: &DeviceVec, out: &DeviceVec, h: usize, w: usize, cin: usize, cout: usize, ft: usize) {
        self.shuffle_up_add_rows_slot(x, out, h, w, cin, cout, ft, ft.saturating_sub(1));
    }

    fn shuffle_up_add_rows_slot(&mut self, x: &DeviceVec, out: &DeviceVec, h: usize, w: usize, cin: usize, cout: usize, ft: usize, t_slot: usize) {
        let repeats = cout * ft * 4 / cin.max(1);
        assert!(ft > 0 && t_slot < ft && repeats > 0 && repeats * cin == cout * ft * 4 && x.len >= h * w * cin && out.len >= 4 * h * w * cout, "chain: an upsampling shortcut of {cin} channels to {cout} slot {t_slot}/{ft}");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide("chain-shuffle-up-add-rows", SHUFFLE_UP_ADD_ROWS, [buffer(x), &d, &d, &d, &d, &d, buffer(out), &drw], &[cin as u32, cout as u32, ft as u32, repeats as u32, h as u32, w as u32, t_slot as u32], grid(((4 * h * w * cout) as u32).div_ceil(256)));
    }

    fn conv2d_batched_rows(&mut self, w: &DeviceVec, b: &DeviceVec, cout: usize, cin: usize, k: usize, x: &DeviceVec, frames: usize, h: usize, wd: usize, y: &DeviceVec) {
        assert!(frames > 0 && matches!(k, 1 | 3 | 7), "chain: a batched {k}x{k} convolution over {frames} frames");
        self.conv_taps(w, b, cout, cin, k * k, x, cin, frames, h, wd, y);
    }

    fn shuffle_up_add_rows_batched(&mut self, x: &DeviceVec, out: &DeviceVec, frames: usize, h: usize, w: usize, cin: usize, cout: usize, ft: usize) {
        let repeats = cout * ft * 4 / cin.max(1);
        let total = frames * ft * 4 * h * w * cout;
        assert!(
            frames > 0 && ft > 0 && repeats > 0 && repeats * cin == cout * ft * 4
                && x.len >= frames * h * w * cin
                && out.len >= total,
            "chain: batched shuffle_up_add of {frames} frames {h}x{w} {cin}->{cout} ft={ft}"
        );
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide(
            "chain-shuffle-up-add-rows-batched",
            SHUFFLE_UP_ADD_ROWS_BATCHED,
            [buffer(x), &d, &d, &d, &d, &d, buffer(out), &drw],
            &[cin as u32, cout as u32, ft as u32, repeats as u32, h as u32, w as u32, frames as u32, 0],
            grid((total as u32).div_ceil(256)),
        );
    }

    fn deinterleave_time2_rows(&mut self, src: &DeviceVec, dst: &DeviceVec, frames: usize, rows_per_frame: usize, c: usize) {
        let total = 2 * frames * rows_per_frame * c;
        assert!(
            frames > 0 && rows_per_frame > 0 && c > 0 && src.len >= total && dst.len >= total,
            "chain: deinterleave_time2 {frames} frames x {rows_per_frame} rows x {c} ch"
        );
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide(
            "chain-deinterleave-time2-rows",
            DEINTERLEAVE_TIME2_ROWS,
            [buffer(src), &d, &d, &d, &d, &d, buffer(dst), &drw],
            &[frames as u32, rows_per_frame as u32, c as u32, 0],
            grid((total as u32).div_ceil(256)),
        );
    }

    fn gelu_erf(&mut self, x: &DeviceVec, out: &DeviceVec, len: usize) {
        assert!(x.len >= len && out.len >= len, "chain: an exact GELU of {len}");
        let pipeline = self.named("chain-gelu-erf", GELU_ERF);
        self.dispatch_kept(&pipeline, buffer(x), buffer(x), buffer(out), &[len as u32], grid((len as u32).div_ceil(256)));
    }

    fn gelu(&mut self, x: &DeviceVec, out: &DeviceVec, len: usize) {
        assert!(x.len >= len && out.len >= len, "chain: a GELU of {len}");
        // (Windows' software adapter has a tanh for small values: -1.02 at -6.5, -1.5 at -15)
        let software = self.backend.adapter().device_type == "Cpu";
        let pipeline = if software { self.named("chain-gelu-logistic", GELU_LOGISTIC) } else { self.named("chain-gelu", GELU) };
        self.dispatch_kept(&pipeline, buffer(x), buffer(x), buffer(out), &[len as u32], grid((len as u32).div_ceil(256)));
    }

    fn quick_gelu(&mut self, x: &DeviceVec, out: &DeviceVec, len: usize) {
        assert!(x.len >= len && out.len >= len, "chain: a quick_gelu of {len}");
        let pipeline = self.named("chain-quick-gelu", QUICK_GELU);
        self.dispatch_kept(&pipeline, buffer(x), buffer(x), buffer(out), &[len as u32], grid((len as u32).div_ceil(256)));
    }

    fn sam_rel_attention(
        &mut self,
        qkv: &DeviceVec,
        rel_h: &DeviceVec,
        rel_w: &DeviceVec,
        out: &DeviceVec,
        batch: usize,
        h: usize,
        w: usize,
        heads: usize,
        head_dim: usize,
        scale: f32,
    ) {
        let hw = h * w;
        assert!(
            head_dim == 64 && batch > 0 && h > 0 && w > 0 && heads > 0
                && qkv.len >= batch * hw * 3 * heads * head_dim
                && rel_h.len >= (2 * h - 1) * head_dim
                && rel_w.len >= (2 * w - 1) * head_dim
                && out.len >= batch * hw * heads * head_dim,
            "chain: sam_rel_attention bad shape batch={batch} {h}x{w} heads={heads} hd={head_dim}"
        );
        let bh_total = batch * heads;
        let per_bh = hw * (h + w);
        // Cap temporary bias_h + bias_w scratch at ~64 MiB (16M f32s) per chunk.
        let chunk_cap = (16_777_216usize / per_bh.max(1)).clamp(1, bh_total);
        let bias_h = self.scratch(chunk_cap * hw * h);
        let bias_w = self.scratch(chunk_cap * hw * w);
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let mut bh_start = 0usize;
        while bh_start < bh_total {
            let chunk_bh = (bh_total - bh_start).min(chunk_cap);
            let groups = (chunk_bh * hw * (h + w)).div_ceil(64) as u32;
            let bias_grid = (groups.min(65535), groups.div_ceil(65535).max(1), 1);
            self.dispatch_wide(
                "chain-sam-rel-bias-64",
                SAM_REL_BIAS_64,
                [buffer(qkv), buffer(rel_h), buffer(rel_w), &d, &d, &d, buffer(&bias_h), buffer(&bias_w)],
                &[h as u32, w as u32, heads as u32, bh_start as u32, chunk_bh as u32],
                bias_grid,
            );
            let q_tiles = hw.div_ceil(32) as u32;
            self.dispatch_wide(
                "chain-sam-rel-attn-64",
                SAM_REL_ATTN_64,
                [buffer(qkv), buffer(&bias_h), buffer(&bias_w), &d, &d, &d, buffer(out), &drw],
                &[h as u32, w as u32, heads as u32, bh_start as u32, scale.to_bits()],
                (q_tiles, chunk_bh as u32, 1),
            );
            bh_start += chunk_bh;
        }
    }

    fn attention_relative_rows(&mut self, q: &DeviceVec, kv: &DeviceVec, places: &DeviceVec, biases: &DeviceVec, out: &DeviceVec, rows: usize, heads: usize, head_dim: usize, kv_len: usize, farthest: usize, scale: f32) {
        let width = heads * head_dim;
        assert!(width > 0 && rows > 0 && rows <= kv_len && kv_len <= 1024 && heads.max(rows) <= 65535, "chain: {rows} queries of {heads} heads over {kv_len} positions by distance");
        let distances = places.len / width;
        assert!(farthest + 1 >= kv_len && farthest + rows <= distances, "chain: {rows} queries over {kv_len} positions with places for {distances} distances from {farthest}");
        assert!(q.len >= rows * width && kv.len >= kv_len * 2 * width && biases.len >= 2 * width && out.len >= rows * width, "chain: the buffers of an attention by distance");
        let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
        let words = [rows as u32, heads as u32, head_dim as u32, kv_len as u32, distances as u32, farthest as u32, scale.to_bits()];
        self.dispatch_wide("chain-attention-relative-rows", ATTENTION_RELATIVE_ROWS, [buffer(q), buffer(kv), buffer(places), buffer(biases), &d, &d, buffer(out), &drw], &words, (heads as u32, rows as u32, 1));
        self.weigh(6.0 * (rows * kv_len) as f64 * width as f64);
    }

    fn attention_rows_full(&mut self, q: &DeviceVec, kv: &DeviceVec, out: &DeviceVec, rows: usize, n_h: usize, n_kv: usize, head_dim: usize, kv_len: usize, scale: f32) {
        assert!(rows > 0 && kv_len > 0, "chain: a full attention of {rows} queries over {kv_len} positions");
        // (a full attention's `past` is its positions: no query's own place among them)
        if !self.attention_rows_coop_masked(q, kv, out, rows, n_h, n_kv, head_dim, kv_len, None, scale, true) {
            self.attention_rows_f32_masked(q, kv, out, rows, n_h, n_kv, head_dim, kv_len, None, scale, true);
        }
    }

    fn attention_rows_full_halved(&mut self, q: &DeviceVec, kv: &DeviceVec, out: &DeviceVec, rows: usize, n_h: usize, n_kv: usize, head_dim: usize, kv_len: usize, scale: f32) -> bool {
        assert!(rows > 0 && kv_len > 0, "chain: a halved full attention of {rows} queries over {kv_len} positions");
        self.attention_rows_coop_of(q, kv, true, out, rows, n_h, n_kv, head_dim, kv_len, None, scale, true)
    }

    fn attention_rows_full_halved_q16(&mut self, q16: &DeviceVec, kv: &DeviceVec, out: &DeviceVec, rows: usize, n_h: usize, n_kv: usize, head_dim: usize, kv_len: usize, scale: f32) -> bool {
        assert!(rows > 0 && kv_len > 0, "chain: a q16 halved full attention of {rows} queries over {kv_len} positions");
        self.attention_rows_coop_full_halved_q16(q16, kv, out, rows, n_h, n_kv, head_dim, kv_len, scale)
    }

    fn qkv_norm_rope_bias_kv_halved(
        &mut self,
        qkv: &DeviceVec,
        q_norm: &DeviceVec,
        k_norm: &DeviceVec,
        rope: &DeviceVec,
        r_embed: Option<&DeviceVec>,
        q16: &DeviceVec,
        kv_buf: &DeviceVec,
        k_save_half: Option<&DeviceVec>,
        rows: usize,
        rows_pad: usize,
        heads: usize,
        head_dim: usize,
        kv_row_off: usize,
        v_ring_row_off: Option<usize>,
        eps: f32,
    ) -> bool {
        if head_dim != 128 || heads == 0 || rows == 0 || rows_pad < rows || rows_pad > 65535 || !self.gpu().subgroups32() {
            return false;
        }
        let h = heads * 128;
        let hh = h / 2;
        assert!(
            qkv.len >= rows * 3 * h
                && q_norm.len >= 128
                && k_norm.len >= 128
                && rope.len >= rows * 128
                && q16.len >= rows_pad * hh
                && kv_buf.len >= (kv_row_off + rows) * h,
            "chain: qkv_norm_rope_bias_kv_halved buffers"
        );
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let mut flags = 0u32;
        let rb_buf = match r_embed {
            Some(v) => {
                assert!(v.len >= h, "chain: qkv r_embed len");
                flags |= 1;
                buffer(v)
            }
            None => &d,
        };
        let ks_buf = match k_save_half {
            Some(v) => {
                assert!(v.len >= rows * hh, "chain: qkv k_save_half len");
                flags |= 2;
                buffer(v)
            }
            None => &drw,
        };
        let vr_off = match v_ring_row_off {
            Some(off) => {
                assert!(kv_buf.len >= (off + rows) * h, "chain: qkv v_ring_row_off");
                flags |= 4;
                off as u32
            }
            None => 0u32,
        };
        let words = [rows as u32, heads as u32, kv_row_off as u32, rows_pad as u32, flags, eps.to_bits(), vr_off, 0];
        self.dispatch_wide(
            "chain-qkv-norm-rope-bias-kv-128-sg",
            QKV_NORM_ROPE_BIAS_KV_HALVED_128_SG,
            [buffer(qkv), buffer(q_norm), buffer(k_norm), buffer(rope), rb_buf, ks_buf, buffer(q16), buffer(kv_buf)],
            &words,
            ((heads as u32).div_ceil(8), rows_pad as u32, 1),
        );
        true
    }

    fn unhalve_rope_bias_store_kv_halved(
        &mut self,
        src_k: &DeviceVec,
        rope: &DeviceVec,
        r_embed: Option<&DeviceVec>,
        kv_buf: &DeviceVec,
        rows: usize,
        heads: usize,
        head_dim: usize,
        rope_row_off: usize,
        dst_row_off: usize,
    ) -> bool {
        if head_dim != 128 || heads == 0 || rows == 0 || rows > 65535 || !self.gpu().subgroups32() {
            return false;
        }
        let h = heads * 128;
        let hh = h / 2;
        assert!(
            src_k.len >= rows * hh && rope.len >= (rope_row_off + rows) * 128 && kv_buf.len >= (dst_row_off + rows) * h,
            "chain: unhalve_rope_bias_store_kv_halved buffers"
        );
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let (rb_buf, has_bias) = match r_embed {
            Some(v) => {
                assert!(v.len >= h, "chain: unhalve r_embed len");
                (buffer(v), 1u32)
            }
            None => (&d, 0u32),
        };
        let words = [rows as u32, heads as u32, rope_row_off as u32, dst_row_off as u32, has_bias, 0, 0, 0];
        self.dispatch_wide(
            "chain-unhalve-rope-bias-kv-128-sg",
            UNHALVE_ROPE_BIAS_STORE_KV_HALVED_128_SG,
            [buffer(src_k), buffer(rope), rb_buf, &d, &d, &d, buffer(kv_buf), &drw],
            &words,
            ((heads as u32).div_ceil(8), rows as u32, 1),
        );
        true
    }

    fn rmsnorm_add_gated_rows(
        &mut self,
        x: &DeviceVec,
        y: &DeviceVec,
        mods: &DeviceVec,
        rows: usize,
        n: usize,
        gate_at: usize,
        eps: f32,
    ) -> bool {
        if rows == 0 || n == 0 || n % 4 != 0 || gate_at % 4 != 0 || !self.gpu().subgroups32() {
            return false;
        }
        assert!(x.len >= rows * n && y.len >= rows * n && mods.len >= gate_at + n, "chain: rmsnorm_add_gated_rows buffers");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let r = rows as u32;
        let words = [n as u32, eps.to_bits(), (gate_at / 4) as u32, r];
        self.dispatch_wide(
            "chain-rmsnorm-add-gated-rows4-sg",
            RMSNORM_ADD_GATED_ROWS4_SG,
            [buffer(y), buffer(mods), &d, &d, &d, &d, buffer(x), &drw],
            &words,
            (r.min(65535), r.div_ceil(65535), 1),
        );
        true
    }

    fn conv3d_causal_rows(
        &mut self,
        w: &DeviceVec,
        b: &DeviceVec,
        cout: usize,
        cin: usize,
        x: &DeviceVec,
        out_frames: usize,
        h: usize,
        wd: usize,
        y: &DeviceVec,
    ) -> bool {
        self.conv_taps_causal3d(w, b, cout, cin, x, out_frames, h, wd, y)
    }

    fn rope_split_rows(&mut self, x: &DeviceVec, rows: usize, heads: usize, head_dim: usize, table: &DeviceVec) {
        assert!(x.len >= rows * heads * head_dim && table.len >= rows * heads * head_dim, "chain: a split RoPE of {rows} rows");
        let pipeline = self.named("chain-rope", ROPE);
        let pairs = (rows * heads * head_dim / 2) as u32;
        self.dispatch_kept(&pipeline, buffer(table), buffer(table), buffer(x), &[heads as u32, head_dim as u32, 1, rows as u32, 0, 1], grid(pairs.div_ceil(256)));
    }

    fn group_norm_rows(&mut self, x: &DeviceVec, weight: &DeviceVec, bias: &DeviceVec, out: &DeviceVec, stats: &DeviceVec, pixels: usize, c: usize, groups: usize, eps: f32, silu: bool) {
        let chunks = pixels.div_ceil(256);
        assert!(
            groups > 0 && c % groups == 0 && pixels > 0 && chunks <= 65535 && x.len >= pixels * c && out.len >= pixels * c && weight.len >= c && bias.len >= c && stats.len >= groups * (chunks + 1) * 2,
            "chain: a group norm of {pixels} pixels of {c} in {groups} groups"
        );
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let words = [pixels as u32, c as u32, groups as u32, chunks as u32, eps.to_bits(), silu as u32];
        self.dispatch_wide("chain-group-norm-sums", GROUP_NORM_SUMS, [buffer(x), &d, &d, &d, &d, &d, buffer(stats), &drw], &words, (groups as u32, chunks as u32, 1));
        self.dispatch_wide("chain-group-norm-stats", GROUP_NORM_STATS, [buffer(x), &d, &d, &d, &d, &d, buffer(stats), &drw], &words, (groups as u32, 1, 1));
        self.dispatch_wide("chain-group-norm-apply", GROUP_NORM_APPLY, [buffer(x), buffer(weight), buffer(bias), buffer(stats), &d, &d, buffer(out), &drw], &words, grid(((pixels * c) as u32).div_ceil(256)));
    }

    fn geglu_rows(&mut self, fused: &DeviceVec, out: &DeviceVec, rows: usize, ff: usize) {
        assert!(fused.len >= rows * 2 * ff && out.len >= rows * ff, "chain: GEGLU of {rows} rows of {ff}");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide("chain-geglu-rows", GEGLU_ROWS, [buffer(fused), &d, &d, &d, &d, &d, buffer(out), &drw], &[rows as u32, ff as u32], grid(((rows * ff) as u32).div_ceil(256)));
    }

    fn situ_rows(&mut self, fused: &DeviceVec, out: &DeviceVec, rows: usize, ff: usize) {
        assert!(fused.len >= rows * 2 * ff && out.len >= rows * ff, "chain: SiTU of {rows} rows of {ff}");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide("chain-situ-rows", SITU_ROWS, [buffer(fused), &d, &d, &d, &d, &d, buffer(out), &drw], &[rows as u32, ff as u32], grid(((rows * ff) as u32).div_ceil(256)));
    }

    fn subsample2x_even_rows(&mut self, x: &DeviceVec, out: &DeviceVec, h: usize, w: usize, c: usize) {
        assert!(h % 2 == 0 && w % 2 == 0 && x.len >= h * w * c && out.len >= h * w * c / 4, "chain: subsampling {h}x{w} pixels of {c}");
        let dm = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let n = (h * w * c / 4) as u32;
        self.dispatch_wide("chain-subsample2x-even-rows", SUBSAMPLE2X_EVEN_ROWS, [buffer(x), &dm, &dm, &dm, &dm, &dm, buffer(out), &drw], &[h as u32, w as u32, c as u32], grid(n.div_ceil(256)));
    }

    fn nag_mix(&mut self, pos: &DeviceVec, neg: &DeviceVec, rows: usize, width: usize, scale: f32, tau: f32, alpha: f32) {
        assert!(width % 4 == 0 && pos.len >= rows * width && neg.len >= rows * width, "chain: a guidance mix of {rows} rows of {width}");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let rows32 = rows as u32;
        self.dispatch_wide("chain-nag-mix", NAG_MIX, [buffer(neg), &d, &d, &d, &d, &d, buffer(pos), &drw], &[width as u32, rows32, scale.to_bits(), tau.to_bits(), alpha.to_bits()], (rows32.min(65535), rows32.div_ceil(65535), 1));
    }

    fn head_gate_rows(&mut self, y: &DeviceVec, logits: &DeviceVec, rows: usize, heads: usize, head_dim: usize) {
        assert!(y.len >= rows * heads * head_dim && logits.len >= rows * heads, "chain: a head gate of {rows} rows");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let len = (rows * heads * head_dim) as u32;
        self.dispatch_wide("chain-head-gate-rows", HEAD_GATE_ROWS, [buffer(logits), &d, &d, &d, &d, &d, buffer(y), &drw], &[head_dim as u32, len], grid(len.div_ceil(256)));
    }

    fn mul_sigmoid(&mut self, x: &DeviceVec, gate: &DeviceVec, out: &DeviceVec, len: usize) {
        assert!(x.len >= len && gate.len >= len && out.len >= len && !Arc::ptr_eq(&x.inner, &out.inner), "chain: a gate of {len}");
        if self.mul_sigmoid_q8(x, gate, out, len) {
            return;
        }
        let pipeline = self.named("chain-mul-sigmoid", MUL_SIGMOID);
        self.dispatch_kept(&pipeline, buffer(x), buffer(gate), buffer(out), &[len as u32], grid((len as u32).div_ceil(256)));
    }

    fn silu_mul(&mut self, gate: &DeviceVec, up: &DeviceVec, out: &DeviceVec, len: usize) {
        assert!(gate.len >= len && up.len >= len && out.len >= len, "chain: a SwiGLU of {len}");
        if self.silu_mul_q8(gate, up, out, len) {
            return;
        }
        let pipeline = self.named("chain-silu-mul", SILU_MUL);
        self.dispatch_kept(&pipeline, buffer(gate), buffer(up), buffer(out), &[len as u32], grid((len as u32).div_ceil(256)));
    }

    fn ple_gate(&mut self, key: &DeviceVec, x: &DeviceVec, value: &DeviceVec, norm_key: &DeviceVec, norm_query: &DeviceVec, norm_conv: &DeviceVec, gated: &DeviceVec, conv_in: &DeviceVec, rows: usize, streams: usize, d: usize, eps: f32) {
        let width = streams * d;
        assert!(key.len >= rows * width && x.len >= rows * width && value.len >= rows * d && norm_key.len >= width && norm_query.len >= width && norm_conv.len >= width && gated.len >= rows * width && conv_in.len >= rows * width, "chain: an n-gram gate of {rows} rows of {streams} streams of {d}");
        let body = format!("{}{PLE_GATE}", crate::exl3::HALF);
        self.dispatch_wide("chain-ple-gate", &body, [buffer(key), buffer(x), buffer(value), buffer(norm_key), buffer(norm_query), buffer(norm_conv), buffer(gated), buffer(conv_in)], &[d as u32, streams as u32, eps.to_bits()], ((rows * streams) as u32, 1, 1));
    }

    fn ple_conv(&mut self, x: &DeviceVec, gated: &DeviceVec, conv_in: &DeviceVec, window: &DeviceVec, weight: &DeviceVec, rows: usize, width: usize, kernel: usize, dilation: usize) {
        assert!(kernel >= 1 && x.len >= rows * width && gated.len >= rows * width && conv_in.len >= rows * width && window.len >= (kernel - 1) * dilation * width && weight.len >= width * kernel, "chain: an n-gram conv of {rows} rows of {width}");
        let d = self.gpu().dummy().clone();
        self.dispatch_wide("chain-ple-conv", PLE_CONV, [buffer(gated), buffer(conv_in), buffer(weight), &d, &d, &d, buffer(x), buffer(window)], &[width as u32, rows as u32, kernel as u32, dilation as u32], ((width as u32).div_ceil(256), 1, 1));
    }

    fn matmul_f16_rows(&mut self, w: &DeviceVec, n: usize, k: usize, x: &DeviceVec, y: &DeviceVec, rows: usize) {
        assert!(k % 2 == 0 && w.len * 2 >= n * k && x.len >= rows * k && y.len >= rows * n, "chain: an f16 matmul [{n}, {k}] of {rows} rows");
        // (the tiled kernels take a grid's 65,535 tiles of rows: 64 rows each, the tensor cores' 32)
        assert!(n <= 65535 && rows.div_ceil(64) <= 65535, "chain: an f16 matmul [{n}, {k}] of {rows} rows");
        // a step's row or a check's few against a width of whole fours: an output row's lanes side by side
        // (OAIY_F16_FIRST: the first kernels, a workgroup an output row or eight threads an output)
        static LANES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if rows <= 8 && k % 4 == 0 && *LANES.get_or_init(|| std::env::var_os("OAIY_F16_FIRST").is_none()) {
            type Made = ((usize, usize), &'static str);
            static NAMES: Mutex<Vec<Made>> = Mutex::new(Vec::new());
            let lanes = f16_lanes(k);
            let name = {
                let mut names = NAMES.lock().unwrap_or_else(|p| p.into_inner());
                match names.iter().find(|(key, _)| *key == (rows, lanes)) {
                    Some((_, name)) => *name,
                    None => {
                        let name: &'static str = Box::leak(format!("chain-matvec-f16-{rows}-{lanes}").into_boxed_str());
                        names.push(((rows, lanes), name));
                        name
                    }
                }
            };
            let pipeline = self.gpu().named_pipeline(name, || matvec_f16_lanes(rows, lanes));
            let groups = (n as u32).div_ceil((256 / lanes) as u32);
            self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(y), &[n as u32, k as u32], (groups.min(65535), groups.div_ceil(65535), 1));
            self.weigh(2.0 * (rows * n) as f64 * k as f64);
            return;
        }
        if rows == 1 {
            // a long row a workgroup (as the f32 one sums it); short ones eight threads each, 32 a workgroup
            if k >= 2048 && k % 4 == 0 {
                let pipeline = self.gpu().named_pipeline("chain-matvec-f16-4", || MATVEC_F16.to_string());
                self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(y), &[n as u32, k as u32], (n as u32, 1, 1));
            } else {
                let pipeline = self.named("chain-matvec-f16-narrow", MATVEC_F16_NARROW);
                self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(y), &[n as u32, k as u32], ((n as u32).div_ceil(32), 1, 1));
            }
            return;
        }
        // a few rows (a check of drafts): each weight read once for all of them, each row summed as one row is
        if rows <= 8 {
            const NAMES: [[&str; 7]; 2] = [
                ["chain-matvec-f16-rows-2", "chain-matvec-f16-rows-3", "chain-matvec-f16-rows-4", "chain-matvec-f16-rows-5", "chain-matvec-f16-rows-6", "chain-matvec-f16-rows-7", "chain-matvec-f16-rows-8"],
                ["chain-matvec-f16-narrow-2", "chain-matvec-f16-narrow-3", "chain-matvec-f16-narrow-4", "chain-matvec-f16-narrow-5", "chain-matvec-f16-narrow-6", "chain-matvec-f16-narrow-7", "chain-matvec-f16-narrow-8"],
            ];
            let wide = k >= 2048 && k % 4 == 0;
            let pipeline = self.gpu().named_pipeline(NAMES[!wide as usize][rows - 2], || matvec_f16_rows(rows, !wide));
            let groups = if wide { n as u32 } else { (n as u32).div_ceil(32) };
            self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(y), &[n as u32, k as u32], (groups, 1, 1));
            return;
        }
        // a prompt's rows on the tensor cores (f16 tokens, f32 sums: Qwen3.8-Flash-Next's hyper-connections' 324 by
        // 10,240 and back, its routers' and its delta nets' `ba` some 14 ms of a chunk of 512 where 33; OAIY_NO_COOP_F16
        // the f32 tiled kernel)
        if std::env::var_os("OAIY_NO_COOP_F16").is_some() || !self.matmul_f16_coop(w, n, k, x, y, rows, None) {
            self.matmul_f16_tiled(w, n, k, x, y, rows);
        }
        self.weigh(2.0 * (rows * n) as f64 * k as f64);
    }

    fn matmul_f32_rows(&mut self, w: &DeviceVec, n: usize, k: usize, x: &DeviceVec, y: &DeviceVec, rows: usize) {
        assert!(w.len >= n * k && x.len >= rows * k && y.len >= rows * n && n <= 65535 && rows.div_ceil(64) <= 65535, "chain: an f32 matmul [{n}, {k}] of {rows} rows");
        if rows == 1 {
            let pipeline = if k % 4 == 0 {
                if self.gpu().subgroups32() {
                    self.gpu().named_pipeline("chain-matvec-f32-4-sg", || MATVEC_F32_4_SG.to_string())
                } else {
                    self.gpu().named_pipeline("chain-matvec-f32-4", || MATVEC_F32_4.to_string())
                }
            } else {
                self.named("chain-matmul-f32", MATMUL_F32)
            };
            self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(y), &[n as u32, k as u32], (n as u32, 1, 1));
            return;
        }
        // a few rows (a check of drafts): each weight read once for all of them, where the tiled kernel's 64-row tiles
        // and its split sums cost a prompt's
        if rows <= 8 && k % 4 == 0 {
            let pipeline = self.gpu().named_pipeline("chain-matvec-f32-4-rows", || MATVEC_F32_4_ROWS.to_string());
            self.dispatch_kept(&pipeline, buffer(w), buffer(x), buffer(y), &[n as u32, k as u32, rows as u32], (n as u32, 1, 1));
            return;
        }
        // a prompt's rows in 64x64 tiles; few tiles (few outputs) split k for a second pass to add up, enough
        // workgroups to fill the GPU, 256 of k a split at least
        let tiles = n.div_ceil(64) * rows.div_ceil(64);
        let want = 1024usize.div_ceil(tiles).min(k / 256).max(1);
        let kc = k.div_ceil(want).div_ceil(16) * 16;
        let splits = k.div_ceil(kc);
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let grid = (n.div_ceil(64) as u32, rows.div_ceil(64) as u32, splits as u32);
        let words = [n as u32, k as u32, rows as u32, kc as u32];
        if splits == 1 {
            self.dispatch_wide("chain-matmul-f32-tiled", MATMUL_F32_TILED, [buffer(w), buffer(x), &d, &d, &d, &d, buffer(y), &drw], &words, grid);
        } else {
            let part = self.scratch(splits * rows * n);
            self.dispatch_wide("chain-matmul-f32-tiled", MATMUL_F32_TILED, [buffer(w), buffer(x), &d, &d, &d, &d, buffer(&part), &drw], &words, grid);
            let len = (rows * n) as u32;
            self.dispatch_wide("chain-sum-splits", SUM_SPLITS, [buffer(&part), &d, &d, &d, &d, &d, buffer(y), &drw], &[len, splits as u32], (len.div_ceil(256).min(65535), len.div_ceil(256 * 65535), 1));
            // (its parts read: spare for the next split's, where each had its own to the recording's end, a sound
            // step's 360 of 18 MB without tensor cores)
            self.spare.push((buffer(&part).size(), buffer(&part).clone()));
        }
        self.weigh(2.0 * (rows * n) as f64 * k as f64);
    }

    fn ssm_conv(&mut self, qkv: &DeviceVec, weight: &DeviceVec, state: &DeviceVec, out: &DeviceVec, rows: usize, channels: usize, kernel: usize) {
        assert!((2..=8).contains(&kernel) && qkv.len >= rows * channels && weight.len >= channels * kernel && state.len >= (kernel - 1) * channels && out.len >= rows * channels, "chain: a conv of {kernel} over {rows} rows of {channels}");
        let q = buffer(qkv);
        let words = [channels as u32, rows as u32, kernel as u32];
        let groups = (channels as u32).div_ceil(256);
        // a prompt's a thread a (channel, token) where the thread a channel walked its tokens (0.26 ms of a 27B's
        // layer for 512), then the state; a step's and a check's as they were
        if rows >= 16 && rows <= 65535 {
            let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
            self.dispatch_wide("chain-ssm-conv-rows", SSM_CONV_ROWS, [q, buffer(weight), buffer(state), &d, &d, &d, buffer(out), &drw], &words, (groups, rows as u32, 1));
            self.dispatch_wide("chain-ssm-conv-state", SSM_CONV_STATE, [q, &d, &d, &d, &d, &d, buffer(state), &drw], &words, (groups, 1, 1));
            return;
        }
        self.dispatch_wide("chain-ssm-conv", SSM_CONV, [q, buffer(weight), q, q, q, q, buffer(state), buffer(out)], &words, (groups, 1, 1));
    }

    fn short_conv(&mut self, bcx: &DeviceVec, weight: &DeviceVec, state: &DeviceVec, out: &DeviceVec, rows: usize, channels: usize, kernel: usize) {
        assert!((2..=8).contains(&kernel) && bcx.len >= rows * 3 * channels && weight.len >= channels * kernel && state.len >= (kernel - 1) * channels && out.len >= rows * channels, "chain: a short conv of {kernel} over {rows} rows of {channels}");
        let x = buffer(bcx);
        let words = [channels as u32, rows as u32, kernel as u32];
        let groups = (channels as u32).div_ceil(256);
        // a prompt's a thread a (channel, token), then the state; a step's and a few rows' a thread a channel
        if rows >= 16 && rows <= 65535 {
            let (d, drw) = (self.gpu().dummy().clone(), self.gpu().dummy_rw().clone());
            self.dispatch_wide("chain-short-conv-rows", SHORT_CONV_ROWS, [x, buffer(weight), buffer(state), &d, &d, &d, buffer(out), &drw], &words, (groups, rows as u32, 1));
            self.dispatch_wide("chain-short-conv-state", SHORT_CONV_STATE, [x, &d, &d, &d, &d, &d, buffer(state), &drw], &words, (groups, 1, 1));
            return;
        }
        self.dispatch_wide("chain-short-conv", SHORT_CONV, [x, buffer(weight), x, x, x, x, buffer(state), buffer(out)], &words, (groups, 1, 1));
    }

    fn delta_net(&mut self, conv: &DeviceVec, z: &DeviceVec, beta_alpha: &DeviceVec, ssm_a: &DeviceVec, dt_bias: &DeviceVec, norm: &DeviceVec, state: &DeviceVec, out: &DeviceVec, d: DeltaNet) {
        let ch = 2 * d.k_heads * d.k_dim + d.v_heads * d.v_dim;
        // a pipeline a head size, the size a constant of it
        let name: &'static str = match d.k_dim {
            16 => "chain-delta-net-16",
            32 => "chain-delta-net-32",
            64 => "chain-delta-net-64",
            128 => "chain-delta-net-128",
            other => panic!("chain: a delta net of heads of {other} (16, 32, 64 or 128)"),
        };
        assert!(d.k_dim == d.v_dim && d.k_heads > 0, "chain: a delta net of heads of {} and {} (one size)", d.k_dim, d.v_dim);
        assert!(
            conv.len >= d.rows * ch && z.len >= d.rows * d.v_heads * d.v_dim && beta_alpha.len >= d.rows * 2 * d.v_heads && ssm_a.len >= d.v_heads && dt_bias.len >= d.v_heads
                && norm.len >= d.v_dim && state.len >= d.v_heads * d.k_dim * d.v_dim && out.len >= d.rows * d.v_heads * d.v_dim,
            "chain: a delta net's buffers"
        );
        let words = [d.v_heads as u32, d.k_heads as u32, d.k_dim as u32, d.v_dim as u32, d.rows as u32, d.scale_q.to_bits(), d.eps.to_bits(), d.sigmoid_gate as u32];
        // in three passes (the recurrence's alone in turn, a warp's 32 rows of a head a workgroup), a step's and a
        // check's few rows as a prompt's: the one kernel (a workgroup a head) was 30 us a layer of Qwen3.8 27B's step
        // on an RTX 4090 over Thunderbolt, 48 of its 128 SMs busy, and the three passes take a 9B's steps from 97 to
        // 103 tokens a second there, the same tokens, and Metal's as they were (27.9). OAIY_DELTA_NET_ONE=1: the one
        // kernel for a step's and a check's rows (a check's rows a step's bit for bit either way)
        static ONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let one = *ONE.get_or_init(|| std::env::var_os("OAIY_DELTA_NET_ONE").is_some_and(|v| v == "1"));
        if (d.rows >= 16 || !one) && d.k_dim >= 32 && d.v_heads % d.k_heads == 0 {
            self.delta_net_rows(conv, z, beta_alpha, ssm_a, dt_bias, norm, state, out, &d, &words);
            return;
        }
        self.dispatch_wide(name, &delta_net_one(d.k_dim), [buffer(conv), buffer(z), buffer(beta_alpha), buffer(ssm_a), buffer(dt_bias), buffer(norm), buffer(state), buffer(out)], &words, (d.v_heads as u32, 1, 1));
    }

    fn rope_rows(&mut self, x: &DeviceVec, rows: usize, heads: usize, head_dim: usize, table: &DeviceVec, neox: bool) {
        assert!(x.len >= rows * heads * head_dim && table.len >= rows * head_dim, "chain: RoPE of {rows} rows");
        let pipeline = self.named("chain-rope", ROPE);
        let pairs = (rows * heads * head_dim / 2) as u32;
        self.dispatch_kept(&pipeline, buffer(table), buffer(table), buffer(x), &[heads as u32, head_dim as u32, neox as u32, rows as u32], grid(pairs.div_ceil(256)));
    }

    fn store_rows(&mut self, src: &DeviceVec, dst: &DeviceVec, rows: usize, len: usize, start: usize, stride: usize, at: usize) {
        assert!(src.len >= rows * len && at + len <= stride && dst.len >= (start + rows) * stride, "chain: storing {rows} rows");
        let pipeline = self.named("chain-store-rows", STORE_ROWS);
        let params = self.uniform(&[len as u32, start as u32, stride as u32, at as u32, rows as u32]);
        self.dispatch(&pipeline, buffer(src), buffer(src), buffer(dst), &params, grid(((rows * len) as u32).div_ceil(256)));
    }

    fn store_rows_halved(&mut self, src: &DeviceVec, dst: &DeviceVec, rows: usize, len: usize, start: usize, stride: usize, at: usize) {
        assert!(
            len % 2 == 0 && stride % 2 == 0 && at % 2 == 0 && src.len >= rows * len && at + len <= stride && dst.len * 2 >= (start + rows) * stride,
            "chain: storing {rows} rows as halves"
        );
        if rows == 0 {
            return;
        }
        let pipeline = self.gpu().named_pipeline("chain-store-rows-halved", || STORE_ROWS_HALVED.to_string());
        let params = self.uniform(&[(len / 2) as u32, start as u32, (stride / 2) as u32, (at / 2) as u32, rows as u32]);
        let d = self.gpu().dummy().clone();
        let groups = ((rows * len / 2) as u32).div_ceil(256);
        self.dispatch(&pipeline, &d, buffer(src), buffer(dst), &params, (groups.min(65535), groups.div_ceil(65535), 1));
    }

    fn store_rows_halved_nearest(&mut self, src: &DeviceVec, dst: &DeviceVec, rows: usize, len: usize, start: usize, stride: usize, at: usize) {
        assert!(
            len % 2 == 0 && stride % 2 == 0 && at % 2 == 0 && src.len >= rows * len && at + len <= stride && dst.len * 2 >= (start + rows) * stride,
            "chain: storing {rows} rows as the nearest halves"
        );
        if rows == 0 {
            return;
        }
        let pipeline = self.gpu().named_pipeline("chain-store-rows-halved-nearest", store_rows_halved_nearest);
        let words = [(len / 2) as u32, start as u32, (stride / 2) as u32, (at / 2) as u32, rows as u32];
        let d = self.gpu().dummy().clone();
        let groups = ((rows * len / 2) as u32).div_ceil(256);
        self.dispatch_kept(&pipeline, &d, buffer(src), buffer(dst), &words, (groups.min(65535), groups.div_ceil(65535), 1));
    }

    fn attention_rows_halved(&mut self, q: &DeviceVec, kv: &DeviceVec, out: &DeviceVec, rows: usize, n_h: usize, n_kv: usize, head_dim: usize, past: usize, scale: f32) -> bool {
        self.attention_rows_coop_of(q, kv, true, out, rows, n_h, n_kv, head_dim, past, None, scale, false)
    }

    fn attention_rows_halved_grouped(&mut self, q: &DeviceVec, kv: &DeviceVec, out: &DeviceVec, rows: usize, n_h: usize, n_kv: usize, head_dim: usize, past: usize, scale: f32) -> bool {
        let per_kv = if n_kv > 0 && n_h % n_kv == 0 { n_h / n_kv } else { 0 };
        if rows == 0 || !self.backend.attention_halves(n_h, n_kv, head_dim) || !attention_group_wide_for(per_kv, head_dim, self.gpu().limits.max_compute_workgroup_storage_size) {
            return false;
        }
        self.attention_rows_group_wide(q, kv, true, out, rows, n_h, n_kv, head_dim, past, None, scale);
        true
    }

    fn attention_rows(&mut self, q: &DeviceVec, kv: &DeviceVec, out: &DeviceVec, rows: usize, n_h: usize, n_kv: usize, head_dim: usize, past: usize, window: Option<usize>, scale: f32) {
        if !self.attention_rows_coop(q, kv, out, rows, n_h, n_kv, head_dim, past, window, scale) {
            self.attention_rows_f32(q, kv, out, rows, n_h, n_kv, head_dim, past, window, scale);
        }
    }

    fn copy_cols_bf16(&mut self, src: &DeviceVec, src_stride: usize, src_at: usize, dst: &DeviceVec, dst_stride: usize, dst_at: usize, width: usize, rows: usize) {
        assert!(
            rows > 0 && src_at + width <= src_stride && dst_at + width <= dst_stride && src.len >= (rows - 1) * src_stride + src_at + width && dst.len >= (rows - 1) * dst_stride + dst_at + width,
            "chain: {rows} rows' columns {src_at}..{} of {src_stride} to {dst_at}.. of {dst_stride} as bf16",
            src_at + width
        );
        let pipeline = self.named("chain-copy-cols-bf16", COPY_COLS_BF16);
        self.dispatch_kept(&pipeline, buffer(src), buffer(src), buffer(dst), &[width as u32, dst_at as u32, src_at as u32, rows as u32, dst_stride as u32, src_stride as u32], grid(((rows * width) as u32).div_ceil(256)));
    }

    fn copy(&mut self, src: &DeviceVec, src_at: usize, dst: &DeviceVec, dst_at: usize, len: usize) {
        assert!(src_at + len <= src.len && dst_at + len <= dst.len, "chain: copying {len} from {src_at} of {} to {dst_at} of {}", src.len, dst.len);
        let pipeline = self.named("chain-copy", COPY);
        // (past 16.8 million values the grid's second dimension: a 1024x1024 reference image's tokens in a prefix)
        self.dispatch_kept(&pipeline, buffer(src), buffer(src), buffer(dst), &[len as u32, dst_at as u32, src_at as u32], grid((len as u32).div_ceil(256)));
    }

    fn attention(&mut self, q: &DeviceVec, kv: &DeviceVec, out: &DeviceVec, n_h: usize, n_kv: usize, head_dim: usize, lo: usize, kv_len: usize, cap: usize, scale: f32) {
        // (OAIY_ATTENTION_PART4: a workgroup a query head, as before the groups' kernel)
        static HEADS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let group = !*HEADS.get_or_init(|| std::env::var_os("OAIY_ATTENTION_PART4").is_some());
        self.attention_by(q, kv, out, n_h, n_kv, head_dim, lo, kv_len, cap, scale, group);
    }

    fn halve(&mut self, src: &DeviceVec, dst: &DeviceVec, at: usize, len: usize) {
        assert!(at % 2 == 0 && len % 2 == 0 && at + len <= src.len && (at + len) / 2 <= dst.len, "chain: halves of {len} values at {at} of {} into {}", src.len, dst.len);
        if len == 0 {
            return;
        }
        let pipeline = self.gpu().named_pipeline("chain-halve", || HALVE.to_string());
        let params = self.uniform(&[(at / 2) as u32, (len / 2) as u32]);
        let d = self.gpu().dummy().clone();
        let groups = ((len / 2) as u32).div_ceil(256);
        self.dispatch(&pipeline, &d, buffer(src), buffer(dst), &params, (groups.min(65535), groups.div_ceil(65535), 1));
    }

    fn unhalve(&mut self, src: &DeviceVec, src_at: usize, dst: &DeviceVec, dst_at: usize, len: usize) {
        assert!(
            src_at % 2 == 0 && dst_at % 2 == 0 && len % 2 == 0 && (src_at + len) / 2 <= src.len && dst_at + len <= dst.len,
            "chain: unhalving {len} values from {src_at} of {} into {dst_at} of {}",
            src.len,
            dst.len
        );
        if len == 0 {
            return;
        }
        let pipeline = self.gpu().named_pipeline("chain-unhalve", || UNHALVE.to_string());
        let words = [(src_at / 2) as u32, (dst_at / 2) as u32, (len / 2) as u32];
        let d = self.gpu().dummy().clone();
        let groups = ((len / 2) as u32).div_ceil(256);
        let grid = (groups.min(65535), groups.div_ceil(65535), 1);
        if self.recur {
            self.dispatch_kept(&pipeline, &d, buffer(src), buffer(dst), &words, grid);
            return;
        }
        let params = self.uniform(&words);
        self.dispatch(&pipeline, &d, buffer(src), buffer(dst), &params, grid);
    }

    fn attention_halved(&mut self, q: &DeviceVec, kv: &DeviceVec, out: &DeviceVec, n_h: usize, n_kv: usize, head_dim: usize, lo: usize, kv_len: usize, cap: usize, scale: f32) {
        let runs = kv_len.saturating_sub(lo).div_ceil(SPLIT).max(1);
        assert!(
            self.backend.attention_halves(n_h, n_kv, head_dim) && kv.len >= cap * n_kv * head_dim && kv_len <= cap && out.len >= n_h * head_dim + n_h * runs * (head_dim + 2),
            "chain: attention's buffers"
        );
        let params = self.uniform(&[n_h as u32, n_kv as u32, head_dim as u32, kv_len as u32, lo as u32, runs as u32, scale.to_bits()]);
        const NAMES: [&str; 9] = ["", "", "chain-attention-halves-2", "chain-attention-halves-3", "chain-attention-halves-4", "chain-attention-halves-5", "chain-attention-halves-6", "chain-attention-halves-7", "chain-attention-halves-8"];
        // (a device whose subgroups are 32 lanes: a key's row read by a subgroup's lanes together,
        // [`attention_part_group_lanes`]; OAIY_ATTENTION_LANES=0: a thread a key)
        const LANES: [[&str; 3]; 9] = [
            ["", "", ""],
            ["", "", ""],
            ["chain-attention-lanes-2-64", "chain-attention-lanes-2-128", "chain-attention-lanes-2-256"],
            ["chain-attention-lanes-3-64", "chain-attention-lanes-3-128", "chain-attention-lanes-3-256"],
            ["chain-attention-lanes-4-64", "chain-attention-lanes-4-128", "chain-attention-lanes-4-256"],
            ["chain-attention-lanes-5-64", "chain-attention-lanes-5-128", "chain-attention-lanes-5-256"],
            ["chain-attention-lanes-6-64", "chain-attention-lanes-6-128", "chain-attention-lanes-6-256"],
            ["chain-attention-lanes-7-64", "chain-attention-lanes-7-128", "chain-attention-lanes-7-256"],
            ["chain-attention-lanes-8-64", "chain-attention-lanes-8-128", "chain-attention-lanes-8-256"],
        ];
        static LANES_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let lanes = self.gpu().subgroups32() && *LANES_ON.get_or_init(|| std::env::var("OAIY_ATTENTION_LANES").map_or(true, |v| v != "0"));
        // a KV head's query heads at once, or in whole shares (`attention_halves`: one there is), a workgroup a share;
        // else its whole group with the workgroup's memory grown for it (seven heads of 128: `attention_group_wide_for`)
        let Some(g) = attention_group_of(n_h / n_kv, head_dim, self.gpu().limits.max_compute_workgroup_storage_size, 0) else {
            const WIDE: [[&str; 3]; 9] = [
                ["", "", ""],
                ["", "", ""],
                ["chain-attention-halves-wide-2-64", "chain-attention-halves-wide-2-128", "chain-attention-halves-wide-2-256"],
                ["chain-attention-halves-wide-3-64", "chain-attention-halves-wide-3-128", "chain-attention-halves-wide-3-256"],
                ["chain-attention-halves-wide-4-64", "chain-attention-halves-wide-4-128", "chain-attention-halves-wide-4-256"],
                ["chain-attention-halves-wide-5-64", "chain-attention-halves-wide-5-128", "chain-attention-halves-wide-5-256"],
                ["chain-attention-halves-wide-6-64", "chain-attention-halves-wide-6-128", "chain-attention-halves-wide-6-256"],
                ["chain-attention-halves-wide-7-64", "chain-attention-halves-wide-7-128", "chain-attention-halves-wide-7-256"],
                ["chain-attention-halves-wide-8-64", "chain-attention-halves-wide-8-128", "chain-attention-halves-wide-8-256"],
            ];
            const WIDE_LANES: [[&str; 3]; 9] = [
                ["", "", ""],
                ["", "", ""],
                ["chain-attention-halves-wide-lanes-2-64", "chain-attention-halves-wide-lanes-2-128", "chain-attention-halves-wide-lanes-2-256"],
                ["chain-attention-halves-wide-lanes-3-64", "chain-attention-halves-wide-lanes-3-128", "chain-attention-halves-wide-lanes-3-256"],
                ["chain-attention-halves-wide-lanes-4-64", "chain-attention-halves-wide-lanes-4-128", "chain-attention-halves-wide-lanes-4-256"],
                ["chain-attention-halves-wide-lanes-5-64", "chain-attention-halves-wide-lanes-5-128", "chain-attention-halves-wide-lanes-5-256"],
                ["chain-attention-halves-wide-lanes-6-64", "chain-attention-halves-wide-lanes-6-128", "chain-attention-halves-wide-lanes-6-256"],
                ["chain-attention-halves-wide-lanes-7-64", "chain-attention-halves-wide-lanes-7-128", "chain-attention-halves-wide-lanes-7-256"],
                ["chain-attention-halves-wide-lanes-8-64", "chain-attention-halves-wide-lanes-8-128", "chain-attention-halves-wide-lanes-8-256"],
            ];
            let per_kv = n_h / n_kv;
            assert!(attention_group_wide_for(per_kv, head_dim, self.gpu().limits.max_compute_workgroup_storage_size), "chain: no group's kernel for {per_kv} heads of {head_dim} a KV head");
            let at = match head_dim { 64 => 0, 128 => 1, _ => 2 };
            let names = if lanes { &WIDE_LANES } else { &WIDE };
            let part = self.gpu().named_pipeline(names[per_kv][at], || attention_part_group_wide_halved(per_kv, head_dim, lanes));
            self.dispatch(&part, buffer(kv), buffer(q), buffer(out), &params, (n_kv as u32, runs as u32, 1));
            let join = if self.gpu().subgroups32() { self.named("chain-attention-join-sg", &ATTENTION_JOIN_SG) } else { self.named("chain-attention-join", &ATTENTION_JOIN) };
            self.dispatch(&join, buffer(kv), buffer(q), buffer(out), &params, (n_h as u32, 1, 1));
            return;
        };
        let part = if lanes {
            let at = match head_dim { 64 => 0, 128 => 1, _ => 2 };
            self.gpu().named_pipeline(LANES[g][at], || attention_part_group_lanes(g, head_dim))
        } else {
            self.gpu().named_pipeline(NAMES[g], || attention_part_group_halved(g))
        };
        self.dispatch(&part, buffer(kv), buffer(q), buffer(out), &params, ((n_h / g) as u32, runs as u32, 1));
        let join = if self.gpu().subgroups32() { self.named("chain-attention-join-sg", &ATTENTION_JOIN_SG) } else { self.named("chain-attention-join", &ATTENTION_JOIN) };
        self.dispatch(&join, buffer(kv), buffer(q), buffer(out), &params, (n_h as u32, 1, 1));
    }

    fn qsa_pool(&mut self, raw: &DeviceVec, pooled: &DeviceVec, blocks: usize, ratio: usize, d: usize) {
        assert!(d <= 256 && raw.len >= blocks * ratio * d && pooled.len >= blocks * d, "chain: QSA's pool of {blocks} blocks");
        let dd = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let b = blocks as u32;
        self.dispatch_wide_uncached("chain-qsa-pool", QSA_POOL, [buffer(raw), &dd, &dd, &dd, &dd, &dd, buffer(pooled), &drw], &[b, ratio as u32, d as u32], (b.min(65535), b.div_ceil(65535), 1));
    }

    fn qsa_pool_norm_rope(&mut self, raw: &DeviceVec, w: &DeviceVec, table: &DeviceVec, out: &DeviceVec, from_block: usize, to_block: usize, ratio: usize, d: usize, rot: usize, eps: f32) {
        if from_block >= to_block {
            return;
        }
        assert!(
            d > 0 && d <= 256 && rot > 0 && rot % 2 == 0 && rot <= d && raw.len >= to_block * ratio * d && w.len >= d && table.len >= to_block * rot && out.len >= to_block * d,
            "chain: QSA pool+norm+rope of {from_block}..{to_block}"
        );
        let dd = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let count = (to_block - from_block) as u32;
        self.dispatch_wide_uncached(
            "chain-qsa-pool-norm-rope",
            QSA_POOL_NORM_ROPE,
            [buffer(raw), buffer(w), buffer(table), &dd, &dd, &dd, buffer(out), &drw],
            &[from_block as u32, count, ratio as u32, d as u32, rot as u32, eps.to_bits()],
            (count.min(65535), count.div_ceil(65535), 1),
        );
    }

    fn qsa_scores(&mut self, q: &DeviceVec, pooled: &DeviceVec, scores: &DeviceVec, rows: usize, heads: usize, d: usize, nb: usize, first: usize, ratio: usize, scale: f32) {
        assert!(heads * d <= 2048 && q.len >= rows * heads * d && pooled.len >= nb * d && scores.len >= rows * nb, "chain: QSA's scores of {rows} rows over {nb} blocks");
        static SCORES_F1: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static SCORES_NOSG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let f1 = *SCORES_F1.get_or_init(|| std::env::var_os("OAIY_QSA_SCORES_F1").is_some());
        let nosg = *SCORES_NOSG.get_or_init(|| std::env::var_os("OAIY_QSA_SCORES_NOSG").is_some());
        let dd = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        // Subgroup-coalesced path: 32 lanes read one pooled key contiguously (1 or 4 query rows per workgroup).
        if !f1 && !nosg && d % 4 == 0 && d / 4 <= 64 && (1..=8).contains(&heads) && self.gpu().subgroups32() {
            let rtile = if rows >= 4 && heads <= 4 && (nb as u32).div_ceil(8) <= 65535 { 4 } else { 1 };
            let gx = (nb as u32).div_ceil(8);
            let gy = (rows as u32).div_ceil(rtile as u32);
            if gx <= 65535 && gy <= 65535 {
                const NAMES1: [&str; 9] = ["", "chain-qsa-scores4-sg1-1", "chain-qsa-scores4-sg1-2", "chain-qsa-scores4-sg1-3", "chain-qsa-scores4-sg1-4", "chain-qsa-scores4-sg1-5", "chain-qsa-scores4-sg1-6", "chain-qsa-scores4-sg1-7", "chain-qsa-scores4-sg1-8"];
                const NAMES4: [&str; 5] = ["", "chain-qsa-scores4-sg4-1", "chain-qsa-scores4-sg4-2", "chain-qsa-scores4-sg4-3", "chain-qsa-scores4-sg4-4"];
                let name = if rtile == 4 { NAMES4[heads] } else { NAMES1[heads] };
                let src = self.gpu().named_source(name, || qsa_scores4_sg(heads, rtile));
                self.dispatch_wide_uncached(name, src, [buffer(q), buffer(pooled), &dd, &dd, &dd, &dd, buffer(scores), &drw], &[rows as u32, heads as u32, d as u32, nb as u32, first as u32, ratio as u32, scale.to_bits()], (gx, gy, 1));
                return;
            }
        }
        // a head a multiple of 4 wide, 8 heads at most: each pooled key read once for them all, a vec4 at a time
        if !f1 && d % 4 == 0 && (1..=8).contains(&heads) {
            const NAMES: [&str; 9] = ["", "chain-qsa-scores4-1", "chain-qsa-scores4-2", "chain-qsa-scores4-3", "chain-qsa-scores4-4", "chain-qsa-scores4-5", "chain-qsa-scores4-6", "chain-qsa-scores4-7", "chain-qsa-scores4-8"];
            let src = self.gpu().named_source(NAMES[heads], || qsa_scores4(heads));
            self.dispatch_wide_uncached(NAMES[heads], src, [buffer(q), buffer(pooled), &dd, &dd, &dd, &dd, buffer(scores), &drw], &[rows as u32, heads as u32, d as u32, nb as u32, first as u32, ratio as u32, scale.to_bits()], ((nb as u32).div_ceil(256), rows as u32, 1));
            return;
        }
        self.dispatch_wide_uncached("chain-qsa-scores", QSA_SCORES, [buffer(q), buffer(pooled), &dd, &dd, &dd, &dd, buffer(scores), &drw], &[rows as u32, heads as u32, d as u32, nb as u32, first as u32, ratio as u32, scale.to_bits()], ((nb as u32).div_ceil(256), rows as u32, 1));
    }

    fn qsa_select(&mut self, scores: &DeviceVec, list: &DeviceVec, rows: usize, nb: usize, first: usize, ratio: usize, keep: usize) {
        assert!(keep > 0 && scores.len >= rows * nb && list.len >= rows * keep, "chain: QSA's selection of {keep} of {nb} blocks");
        static SELECT_OLD: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let old = *SELECT_OLD.get_or_init(|| std::env::var_os("OAIY_QSA_SELECT_OLD").is_some());
        let dd = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let (name, body) = if !old && nb > QSA_RANKED && self.gpu().subgroups32() {
            ("chain-qsa-select-radix", QSA_SELECT_RADIX)
        } else if nb > QSA_SORTED {
            ("chain-qsa-select-wide", QSA_SELECT_WIDE)
        } else if nb <= QSA_RANKED && rows <= 8 {
            ("chain-qsa-select-ranked", QSA_SELECT_RANKED)
        } else {
            ("chain-qsa-select", QSA_SELECT)
        };
        self.dispatch_wide_uncached(name, body, [buffer(scores), &dd, &dd, &dd, &dd, &dd, buffer(list), &drw], &[rows as u32, nb as u32, first as u32, ratio as u32, keep as u32], (rows as u32, 1, 1));
    }

    fn qsa_attention(&mut self, q: &DeviceVec, kv: &DeviceVec, list: &DeviceVec, out: &DeviceVec, rows: usize, n_h: usize, n_kv: usize, head_dim: usize, first: usize, ratio: usize, keep: usize, scale: f32) {
        // a prompt's rows on the tensor cores where the device has them (a check's few as a step's)
        if rows > 8 && self.qsa_attention_coop(q, kv, list, out, rows, n_h, n_kv, head_dim, first, ratio, keep, scale) {
            return;
        }
        self.qsa_attention_f32(q, kv, list, out, rows, n_h, n_kv, head_dim, first, ratio, keep, scale);
    }

    fn argmax_softmax(&mut self, x: &DeviceVec, out: &DeviceVec) {
        self.argmax_rows(x, 1, x.len, out)
    }

    fn argmax_rows(&mut self, x: &DeviceVec, rows: usize, n: usize, out: &DeviceVec) {
        assert!(rows > 0 && n > 0 && x.len >= rows * n && out.len + 1 >= 4 * rows, "chain: {rows} rows' tokens of {n} logits each");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        // a workgroup of the first pass a row's 4,096 logits' largest and share, then a row's of those
        let groups = n.div_ceil(4096);
        assert!(groups <= 65535 && rows <= 65535, "chain: {rows} rows' tokens of {n} logits each");
        let parts = self.scratch(4 * groups * rows);
        self.dispatch_wide("chain-argmax-softmax-parts", ARGMAX_SOFTMAX_PARTS, [buffer(x), &d, &d, &d, &d, &d, buffer(&parts), &drw], &[n as u32, groups as u32], (groups as u32, rows as u32, 1));
        self.dispatch_wide("chain-argmax-softmax", ARGMAX_SOFTMAX, [buffer(&parts), &d, &d, &d, &d, &d, buffer(out), &drw], &[groups as u32], (rows as u32, 1, 1));
    }

    fn control_blend_at(&mut self, cur: &DeviceVec, cur_off: usize, msg: &DeviceVec, msg_off: usize, gain: &DeviceVec, forget: &DeviceVec, out: &DeviceVec, len: usize) {
        assert!(cur.len >= cur_off + len && msg.len >= msg_off + len && gain.len >= len && forget.len >= len && out.len >= len, "chain: control_blend_at of {len}");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide(
            "chain-control-blend",
            CONTROL_BLEND,
            [buffer(cur), buffer(msg), buffer(gain), buffer(forget), &d, &d, buffer(out), &drw],
            &[len as u32, cur_off as u32, msg_off as u32],
            grid((len as u32).div_ceil(256)),
        );
    }

    fn inkling2_mix_depth_rows(&mut self, blocks: &DeviceVec, cur: &DeviceVec, query: &DeviceVec, out: &DeviceVec, n_blocks: usize, n_queries: usize, seq: usize, hidden: usize, cur_is_normed: bool) {
        assert!(n_blocks < 32 && n_queries > 0 && seq > 0 && hidden > 0 && cur.len >= seq * hidden && query.len >= n_queries * hidden && out.len >= n_queries * seq * hidden, "chain: inkling2_mix_depth_rows");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let (name, src) = if hidden % 4 == 0 && self.gpu().subgroups32() {
            ("chain-inkling2-mix-depth-sg", INKLING2_MIX_DEPTH_SG)
        } else {
            ("chain-inkling2-mix-depth", INKLING2_MIX_DEPTH)
        };
        self.dispatch_wide(
            name,
            src,
            [buffer(blocks), buffer(cur), buffer(query), &d, &d, &d, buffer(out), &drw],
            &[hidden as u32, n_blocks as u32, n_queries as u32, u32::from(cur_is_normed), seq as u32],
            (n_queries as u32, seq as u32, 1),
        );
    }

    fn inkling2_control_cat_rows(&mut self, cur: &DeviceVec, cur_off: usize, msg: &DeviceVec, msg_off: usize, out: &DeviceVec, seq: usize, hidden: usize) {
        assert!(seq > 0 && hidden > 0 && cur.len >= cur_off + seq * hidden && msg.len >= msg_off + seq * hidden && out.len >= seq * 2 * hidden, "chain: inkling2_control_cat_rows");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide(
            "chain-inkling2-control-cat",
            INKLING2_CONTROL_CAT,
            [buffer(cur), buffer(msg), &d, &d, &d, &d, buffer(out), &drw],
            &[hidden as u32, cur_off as u32, msg_off as u32],
            (2, seq as u32, 1),
        );
    }

    fn inkling2_short_conv_step(&mut self, x: &DeviceVec, weight: &DeviceVec, dyn_taps: Option<&DeviceVec>, hist: &DeviceVec, out: &DeviceVec, channels: usize, kernel: usize, n_heads: usize) {
        assert!(channels > 0 && kernel >= 2 && x.len >= channels && weight.len >= channels * kernel && hist.len >= (kernel - 1) * channels && out.len >= channels, "chain: inkling2_short_conv_step");
        let d = self.gpu().dummy().clone();
        let dyn_buf = dyn_taps.map(buffer).unwrap_or(&d);
        self.dispatch_wide(
            "chain-inkling2-short-conv-step",
            INKLING2_SHORT_CONV_STEP,
            [buffer(x), buffer(weight), dyn_buf, &d, &d, &d, buffer(hist), buffer(out)],
            &[channels as u32, kernel as u32, n_heads as u32],
            grid((channels as u32).div_ceil(256)),
        );
    }

    fn inkling2_l2_clip_heads(&mut self, x: &DeviceVec, scale_w: Option<&DeviceVec>, step_params: &DeviceVec, n_heads: usize, head_dim: usize, threshold: f32, use_tau: bool) {
        assert!(n_heads > 0 && head_dim > 0 && x.len >= n_heads * head_dim && step_params.len >= 2, "chain: inkling2_l2_clip_heads");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let sw = scale_w.map(buffer).unwrap_or(&d);
        self.dispatch_wide(
            "chain-inkling2-l2-clip-heads",
            INKLING2_L2_CLIP_HEADS,
            [sw, buffer(step_params), &d, &d, &d, &d, buffer(x), &drw],
            &[n_heads as u32, head_dim as u32, u32::from(scale_w.is_some()), threshold.to_bits(), u32::from(use_tau)],
            (n_heads as u32, 1, 1),
        );
    }

    fn inkling2_v_norm_kv_store(&mut self, k_in: &DeviceVec, v_in: &DeviceVec, step_params: &DeviceVec, k_cache: &DeviceVec, v_cache: &DeviceVec, n_kv_heads: usize, head_dim: usize, kv_cap: usize, rms_eps: f32) {
        let kv_dim = n_kv_heads * head_dim;
        assert!(kv_dim > 0 && kv_cap > 0 && k_in.len >= kv_dim && v_in.len >= kv_dim && k_cache.len >= kv_cap * kv_dim && v_cache.len >= kv_cap * kv_dim && step_params.len >= 1, "chain: inkling2_v_norm_kv_store");
        let d = self.gpu().dummy().clone();
        self.dispatch_wide(
            "chain-inkling2-v-norm-kv-store",
            INKLING2_V_NORM_KV_STORE,
            [buffer(k_in), buffer(v_in), buffer(step_params), &d, &d, &d, buffer(k_cache), buffer(v_cache)],
            &[n_kv_heads as u32, head_dim as u32, kv_cap as u32, rms_eps.to_bits()],
            (n_kv_heads as u32, 1, 1),
        );
    }

    fn inkling2_attend_step(&mut self, q: &DeviceVec, r: &DeviceVec, sinks: &DeviceVec, rel_bias: &DeviceVec, k_cache: &DeviceVec, v_cache: &DeviceVec, out: &DeviceVec, step_params: &DeviceVec, n_heads: usize, n_kv_heads: usize, head_dim: usize, d_rel: usize, rel_extent: usize, kv_cap: usize, sliding_window: usize) {
        let kv_dim = n_kv_heads * head_dim;
        assert!(n_heads > 0 && n_kv_heads > 0 && head_dim > 0 && head_dim <= 256 && q.len >= n_heads * head_dim && r.len >= n_heads * d_rel && sinks.len >= n_heads && rel_bias.len >= rel_extent * d_rel && k_cache.len >= kv_cap * kv_dim && v_cache.len >= kv_cap * kv_dim && out.len >= n_heads * head_dim && step_params.len >= 1, "chain: inkling2_attend_step");
        let use_sg = head_dim == 128 && d_rel <= 32 && self.gpu().subgroups32();
        let (name, src) = if use_sg {
            ("chain-inkling2-attend-step-sg", INKLING2_ATTEND_STEP_SG)
        } else {
            ("chain-inkling2-attend-step", INKLING2_ATTEND_STEP)
        };
        self.dispatch_wide(
            name,
            src,
            [buffer(q), buffer(r), buffer(sinks), buffer(rel_bias), buffer(k_cache), buffer(v_cache), buffer(out), buffer(step_params)],
            &[n_heads as u32, n_kv_heads as u32, head_dim as u32, d_rel as u32, rel_extent as u32, kv_cap as u32, sliding_window as u32],
            (n_heads as u32, 1, 1),
        );
    }

    fn inkling2_block_push_rows(&mut self, inp_sa: &DeviceVec, attn_conv: &DeviceVec, blocks: &DeviceVec, ffn_inp: &DeviceVec, seq: usize, hidden: usize, block_slot: Option<usize>, skip_ffn_inp: bool) {
        assert!(seq > 0 && hidden > 0 && inp_sa.len >= seq * hidden && (skip_ffn_inp || (attn_conv.len >= seq * hidden && ffn_inp.len >= seq * hidden)), "chain: inkling2_block_push_rows");
        let d = self.gpu().dummy().clone();
        let slot = block_slot.map_or(u32::MAX, |s| s as u32);
        let (name, src) = if self.gpu().subgroups32() {
            ("chain-inkling2-block-push-sg", INKLING2_BLOCK_PUSH_SG)
        } else {
            ("chain-inkling2-block-push", INKLING2_BLOCK_PUSH)
        };
        self.dispatch_wide(
            name,
            src,
            [buffer(inp_sa), buffer(attn_conv), &d, &d, &d, &d, buffer(blocks), buffer(ffn_inp)],
            &[hidden as u32, slot, u32::from(skip_ffn_inp), seq as u32],
            (seq as u32, 1, 1),
        );
    }

    fn inkling2_softcap(&mut self, logits: &DeviceVec, len: usize, cap: f32) {
        assert!(logits.len >= len, "chain: inkling2_softcap");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide(
            "chain-inkling2-softcap",
            INKLING2_SOFTCAP,
            [&d, &d, &d, &d, &d, &d, buffer(logits), &drw],
            &[len as u32, cap.to_bits()],
            grid((len as u32).div_ceil(256)),
        );
    }

    fn inkling2_ctrl_cat_down_rows(&mut self, w_down_f16: &DeviceVec, cur: &DeviceVec, cur_off: usize, cur_stride: usize, msg: &DeviceVec, msg_off: usize, mid_out: &DeviceVec, seq: usize, hidden: usize, gate_rank: usize, n_streams: usize) {
        assert!(seq > 0 && n_streams > 0 && hidden > 0 && hidden % 2 == 0 && gate_rank > 0 && w_down_f16.len >= n_streams * gate_rank * hidden && cur.len >= cur_off + (n_streams - 1) * cur_stride + seq * hidden && msg.len >= msg_off + n_streams * seq * hidden && mid_out.len >= n_streams * seq * gate_rank, "chain: inkling2_ctrl_cat_down_rows");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let (name, src) = if self.gpu().subgroups32() {
            ("chain-inkling2-ctrl-cat-down-sg", INKLING2_CTRL_CAT_DOWN_SG)
        } else {
            ("chain-inkling2-ctrl-cat-down", INKLING2_CTRL_CAT_DOWN)
        };
        self.dispatch_wide(
            name,
            src,
            [buffer(w_down_f16), buffer(cur), buffer(msg), &d, &d, &d, buffer(mid_out), &drw],
            &[hidden as u32, gate_rank as u32, cur_off as u32, msg_off as u32, cur_stride as u32, seq as u32],
            (gate_rank as u32, n_streams as u32, seq as u32),
        );
    }

    fn inkling2_ctrl_up_blend_rows(&mut self, w_gf_f16: &DeviceVec, mid: &DeviceVec, cur: &DeviceVec, cur_off: usize, cur_stride: usize, msg: &DeviceVec, msg_off: usize, out: &DeviceVec, seq: usize, hidden: usize, gate_rank: usize, n_streams: usize) {
        assert!(seq > 0 && n_streams > 0 && hidden > 0 && gate_rank > 0 && gate_rank % 2 == 0 && gate_rank <= 256 && w_gf_f16.len * 2 >= n_streams * 2 * hidden * gate_rank && mid.len >= n_streams * seq * gate_rank && cur.len >= cur_off + (n_streams - 1) * cur_stride + seq * hidden && msg.len >= msg_off + n_streams * seq * hidden && out.len >= n_streams * seq * hidden, "chain: inkling2_ctrl_up_blend_rows");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        self.dispatch_wide(
            "chain-inkling2-ctrl-up-blend",
            INKLING2_CTRL_UP_BLEND,
            [buffer(w_gf_f16), buffer(mid), buffer(cur), buffer(msg), &d, &d, buffer(out), &drw],
            &[hidden as u32, gate_rank as u32, cur_off as u32, msg_off as u32, cur_stride as u32, seq as u32],
            ((hidden as u32).div_ceil(256), n_streams as u32, seq as u32),
        );
    }

    fn inkling2_kv_conv_clip_store(&mut self, k_raw: &DeviceVec, v_raw: &DeviceVec, kv_conv_w: &DeviceVec, dyn_k: Option<&DeviceVec>, dyn_v: Option<&DeviceVec>, packed_dyn: bool, step_params: &DeviceVec, kv_hist: &DeviceVec, kv_cache: &DeviceVec, n_kv_heads: usize, head_dim: usize, kernel: usize, kv_cap: usize, qk_clip: f32, rms_eps: f32) {
        let kv_dim = n_kv_heads * head_dim;
        assert!(kv_dim > 0 && head_dim <= 256 && kernel >= 2 && kv_cap > 0 && k_raw.len >= kv_dim && v_raw.len >= kv_dim && kv_conv_w.len >= 2 * kv_dim * kernel && kv_hist.len >= 2 * (kernel - 1) * kv_dim && kv_cache.len >= 2 * kv_cap * kv_dim && step_params.len >= 1, "chain: inkling2_kv_conv_clip_store");
        let d = self.gpu().dummy().clone();
        let dyn_mode: u32 = if packed_dyn {
            2
        } else if dyn_k.is_some() && dyn_v.is_some() {
            1
        } else {
            0
        };
        let (name, src) = if self.gpu().subgroups32() {
            ("chain-inkling2-kv-conv-clip-store-sg", INKLING2_KV_CONV_CLIP_STORE_SG)
        } else {
            ("chain-inkling2-kv-conv-clip-store", INKLING2_KV_CONV_CLIP_STORE)
        };
        self.dispatch_wide(
            name,
            src,
            [buffer(k_raw), buffer(v_raw), buffer(kv_conv_w), dyn_k.map(buffer).unwrap_or(&d), dyn_v.map(buffer).unwrap_or(&d), buffer(step_params), buffer(kv_hist), buffer(kv_cache)],
            &[n_kv_heads as u32, head_dim as u32, kernel as u32, dyn_mode, kv_cap as u32, qk_clip.to_bits(), rms_eps.to_bits()],
            (n_kv_heads as u32, 1, 1),
        );
    }

    fn inkling2_kv_conv_clip_store_rows(&mut self, k_raw: &DeviceVec, v_raw: &DeviceVec, kv_conv_w: &DeviceVec, dyn_k: Option<&DeviceVec>, dyn_v: Option<&DeviceVec>, packed_dyn: bool, kv_hist: &DeviceVec, kv_cache: &DeviceVec, past_len: usize, seq: usize, n_kv_heads: usize, head_dim: usize, kernel: usize, kv_cap: usize, qk_clip: f32, rms_eps: f32) {
        let kv_dim = n_kv_heads * head_dim;
        let dyn_dim = n_kv_heads * kernel;
        let kv_stride = kv_dim + if packed_dyn { dyn_dim } else { 0 };
        let past = kernel - 1;
        assert!(seq > 0 && kv_dim > 0 && head_dim <= 256 && kernel >= 2 && kv_cap > 0 && k_raw.len >= seq * kv_stride && v_raw.len >= seq * kv_stride && kv_conv_w.len >= 2 * kv_dim * kernel && kv_hist.len >= 2 * past * kv_dim && kv_cache.len >= 2 * kv_cap * kv_dim, "chain: inkling2_kv_conv_clip_store_rows");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let dyn_mode: u32 = if packed_dyn {
            2
        } else if dyn_k.is_some() && dyn_v.is_some() {
            1
        } else {
            0
        };
        let (name, src) = if self.gpu().subgroups32() {
            ("chain-inkling2-kv-conv-clip-store-rows-sg", INKLING2_KV_CONV_CLIP_STORE_ROWS_SG)
        } else {
            ("chain-inkling2-kv-conv-clip-store-rows", INKLING2_KV_CONV_CLIP_STORE_ROWS)
        };
        let p0x = (n_kv_heads as u32) | ((head_dim as u32) << 16);
        let p0y = (kernel as u32) | (dyn_mode << 16);
        self.dispatch_wide(
            name,
            src,
            [buffer(k_raw), buffer(v_raw), buffer(kv_conv_w), dyn_k.map(buffer).unwrap_or(&d), dyn_v.map(buffer).unwrap_or(&d), buffer(kv_hist), buffer(kv_cache), &drw],
            &[p0x, p0y, kv_cap as u32, past_len as u32, seq as u32, qk_clip.to_bits(), rms_eps.to_bits()],
            (n_kv_heads as u32, seq as u32, 1),
        );
        if past > 0 {
            self.dispatch_wide(
                "chain-inkling2-conv-hist-update",
                INKLING2_CONV_HIST_UPDATE,
                [buffer(k_raw), buffer(v_raw), &d, &d, &d, &d, buffer(kv_hist), &drw],
                &[kv_dim as u32, kv_stride as u32, past as u32, seq as u32, 2],
                ((kv_dim as u32).div_ceil(256), 2, 1),
            );
        }
    }

    fn inkling2_attend_fused(&mut self, q: &DeviceVec, r: &DeviceVec, sinks: &DeviceVec, attn_consts: &DeviceVec, kv_cache: &DeviceVec, gate: &DeviceVec, out: &DeviceVec, step_params: &DeviceVec, n_heads: usize, n_kv_heads: usize, head_dim: usize, d_rel: usize, rel_extent: usize, kv_cap: usize, sliding_window: usize, qk_clip: f32, rel_clip: f32) -> bool {
        let kv_dim = n_kv_heads * head_dim;
        assert!(n_heads > 0 && n_kv_heads > 0 && head_dim > 0 && head_dim <= 256 && d_rel <= 64 && q.len >= n_heads * head_dim && r.len >= n_heads * d_rel && sinks.len >= n_heads && attn_consts.len >= rel_extent * d_rel + n_heads * head_dim + n_heads * d_rel && kv_cache.len >= 2 * kv_cap * kv_dim && gate.len >= n_heads * head_dim && out.len >= n_heads * head_dim && step_params.len >= 2, "chain: inkling2_attend_fused");
        if head_dim == 128 && d_rel <= 32 && self.gpu().subgroups32() {
            self.dispatch_wide(
                "chain-inkling2-attend-fused-sg",
                INKLING2_ATTEND_FUSED_SG,
                [buffer(q), buffer(r), buffer(sinks), buffer(attn_consts), buffer(kv_cache), buffer(gate), buffer(out), buffer(step_params)],
                &[n_heads as u32, n_kv_heads as u32, d_rel as u32, rel_extent as u32, kv_cap as u32, sliding_window as u32, qk_clip.to_bits(), rel_clip.to_bits()],
                (n_heads as u32, 1, 1),
            );
        } else {
            let clips = (half::f16::from_f32(qk_clip).to_bits() as u32) | ((half::f16::from_f32(rel_clip).to_bits() as u32) << 16);
            self.dispatch_wide(
                "chain-inkling2-attend-fused-portable",
                INKLING2_ATTEND_FUSED_PORTABLE,
                [buffer(q), buffer(r), buffer(sinks), buffer(attn_consts), buffer(kv_cache), buffer(gate), buffer(out), buffer(step_params)],
                &[n_heads as u32, n_kv_heads as u32, head_dim as u32, d_rel as u32, rel_extent as u32, kv_cap as u32, sliding_window as u32, clips],
                (n_heads as u32, 1, 1),
            );
        }
        true
    }

    fn inkling2_attend_fused_packed(&mut self, qrsg: &DeviceVec, attn_consts: &DeviceVec, kv_cache: &DeviceVec, out: &DeviceVec, step_params: &DeviceVec, split_buf: Option<&DeviceVec>, n_heads: usize, n_kv_heads: usize, head_dim: usize, d_rel: usize, rel_extent: usize, kv_cap: usize, sliding_window: usize, qk_clip: f32, rel_clip: f32) -> bool {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let qrsg_need = q_dim + n_heads * d_rel + n_heads + q_dim;
        assert!(n_heads > 0 && n_kv_heads > 0 && head_dim > 0 && head_dim <= 256 && d_rel <= 64 && qrsg.len >= qrsg_need && attn_consts.len >= rel_extent * d_rel + q_dim + n_heads * d_rel && kv_cache.len >= 2 * kv_cap * kv_dim && out.len >= q_dim && step_params.len >= 2, "chain: inkling2_attend_fused_packed");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        if head_dim == 128 && d_rel <= 32 && self.gpu().subgroups32() {
            let write_q8 = self.gpu().int8_rows();
            let ob = buffer(out).clone();
            let xq_opt = if write_q8 {
                let (len, _) = crate::quant::shaders::q8_len(1, q_dim);
                Some(self.q8_buf(&ob, 1, q_dim, len))
            } else {
                None
            };
            let q8_buf = xq_opt.as_ref().map(|(v, _)| buffer(v)).unwrap_or(&drw);
            let h_word = (n_heads as u32) | if write_q8 { 0x8000_0000u32 } else { 0 };

            static NO_SPLITK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let n_splits: usize = if *NO_SPLITK.get_or_init(|| std::env::var_os("OAIY_INKLING2_NO_SPLITK").is_some()) {
                1
            } else if sliding_window == 0 {
                16
            } else if sliding_window >= 256 {
                8
            } else {
                1
            };

            if let Some(sb) = split_buf.filter(|sb| n_splits > 1 && sb.len >= n_heads * n_splits * 132) {
                let sink_buf_off = q_dim + n_heads * d_rel;
                let gate_buf_off = sink_buf_off + n_heads;
                let p0x = (n_heads as u32) | ((n_splits as u32) << 16);
                self.dispatch_wide(
                    "chain-inkling2-attend-split-part-sg",
                    INKLING2_ATTEND_SPLIT_PART_SG,
                    [buffer(qrsg), buffer(attn_consts), buffer(kv_cache), buffer(step_params), &d, &d, buffer(sb), &drw],
                    &[p0x, n_kv_heads as u32, d_rel as u32, rel_extent as u32, kv_cap as u32, sliding_window as u32, qk_clip.to_bits(), rel_clip.to_bits()],
                    (n_heads as u32, n_splits as u32, 1),
                );
                self.dispatch_wide(
                    "chain-inkling2-attend-split-join-sg",
                    INKLING2_ATTEND_SPLIT_JOIN_SG,
                    [buffer(qrsg), buffer(sb), &d, &d, &d, &d, buffer(out), q8_buf],
                    &[h_word, n_splits as u32, sink_buf_off as u32, gate_buf_off as u32],
                    (n_heads as u32, 1, 1),
                );
            } else {
                self.dispatch_wide(
                    "chain-inkling2-attend-fused-sg-packed",
                    INKLING2_ATTEND_FUSED_SG_PACKED,
                    [buffer(qrsg), buffer(attn_consts), buffer(kv_cache), buffer(step_params), &d, &d, buffer(out), q8_buf],
                    &[h_word, n_kv_heads as u32, d_rel as u32, rel_extent as u32, kv_cap as u32, sliding_window as u32, qk_clip.to_bits(), rel_clip.to_bits()],
                    (n_heads as u32, 1, 1),
                );
            }
            if let Some((xq, is_scratch)) = xq_opt {
                self.q8.push((ob, 1, q_dim, xq, is_scratch));
            }
        } else {
            let clips = (half::f16::from_f32(qk_clip).to_bits() as u32) | ((half::f16::from_f32(rel_clip).to_bits() as u32) << 16);
            self.dispatch_wide(
                "chain-inkling2-attend-fused-portable",
                INKLING2_ATTEND_FUSED_PORTABLE,
                [buffer(qrsg), buffer(qrsg), buffer(qrsg), buffer(attn_consts), buffer(kv_cache), buffer(qrsg), buffer(out), buffer(step_params)],
                &[(n_heads as u32) | 0x8000_0000u32, n_kv_heads as u32, head_dim as u32, d_rel as u32, rel_extent as u32, kv_cap as u32, sliding_window as u32, clips],
                (n_heads as u32, 1, 1),
            );
        }
        true
    }

    fn inkling2_attend_prefill(&mut self, q: &DeviceVec, r: Option<&DeviceVec>, sinks: Option<&DeviceVec>, gate: Option<&DeviceVec>, packed_qrsg: bool, attn_consts: &DeviceVec, kv_cache: &DeviceVec, out: &DeviceVec, tau_params: &DeviceVec, past_len: usize, seq: usize, n_heads: usize, n_kv_heads: usize, head_dim: usize, d_rel: usize, rel_extent: usize, kv_cap: usize, sliding_window: usize) -> bool {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        assert!(seq > 0 && n_heads > 0 && n_kv_heads > 0 && head_dim > 0 && head_dim <= 256 && d_rel <= 64 && rel_extent <= 65535 && attn_consts.len >= rel_extent * d_rel + q_dim + n_heads * d_rel && kv_cache.len >= 2 * kv_cap * kv_dim && out.len >= seq * q_dim && tau_params.len >= 4, "chain: inkling2_attend_prefill");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let p0x = (n_heads as u32) | ((n_kv_heads as u32) << 16);
        let p0y = (d_rel as u32) | ((rel_extent as u32) << 16);
        if packed_qrsg && head_dim == 128 && d_rel <= 32 && self.gpu().subgroups32() {
            let row_stride = 2 * q_dim + n_heads * d_rel + n_heads;
            assert!(q.len >= seq * row_stride, "chain: inkling2_attend_prefill packed qrsg");
            self.dispatch_wide(
                "chain-inkling2-attend-prefill-sg-packed",
                INKLING2_ATTEND_PREFILL_SG_PACKED,
                [buffer(q), buffer(attn_consts), buffer(kv_cache), buffer(tau_params), &d, &d, buffer(out), &drw],
                &[p0x, p0y, kv_cap as u32, sliding_window as u32, past_len as u32, seq as u32],
                (n_heads as u32, (seq as u32).div_ceil(8), 1),
            );
        } else {
            let rb = if packed_qrsg { buffer(q) } else { buffer(r.expect("unpacked r")) };
            let sb = if packed_qrsg { buffer(q) } else { buffer(sinks.expect("unpacked sinks")) };
            let gb = if packed_qrsg { buffer(q) } else { buffer(gate.expect("unpacked gate")) };
            let hd_word = (head_dim as u32) | if packed_qrsg { 0x8000_0000u32 } else { 0 };
            self.dispatch_wide(
                "chain-inkling2-attend-prefill-portable",
                INKLING2_ATTEND_PREFILL_PORTABLE,
                [buffer(q), rb, sb, buffer(attn_consts), buffer(kv_cache), gb, buffer(out), buffer(tau_params)],
                &[p0x, p0y, kv_cap as u32, sliding_window as u32, past_len as u32, seq as u32, hd_word],
                (n_heads as u32, seq as u32, 1),
            );
        }
        true
    }

    fn inkling2_post_conv_add(&mut self, x: &DeviceVec, weight: &DeviceVec, residual: &DeviceVec, hist: &DeviceVec, out: &DeviceVec, channels: usize, kernel: usize) {
        assert!(channels > 0 && kernel >= 2 && x.len >= channels && weight.len >= channels * kernel && residual.len >= channels && hist.len >= (kernel - 1) * channels && out.len >= channels, "chain: inkling2_post_conv_add");
        let d = self.gpu().dummy().clone();
        self.dispatch_wide(
            "chain-inkling2-post-conv-add",
            INKLING2_POST_CONV_ADD,
            [buffer(x), buffer(weight), buffer(residual), &d, &d, &d, buffer(hist), buffer(out)],
            &[channels as u32, kernel as u32],
            grid((channels as u32).div_ceil(256)),
        );
    }

    fn inkling2_post_conv_rows(&mut self, x: &DeviceVec, weight: &DeviceVec, residual: Option<&DeviceVec>, hist: &DeviceVec, out: &DeviceVec, seq: usize, channels: usize, kernel: usize) {
        let past = kernel - 1;
        assert!(seq > 0 && channels > 0 && kernel >= 2 && x.len >= seq * channels && weight.len >= channels * kernel && residual.is_none_or(|r| r.len >= seq * channels) && hist.len >= past * channels && out.len >= seq * channels, "chain: inkling2_post_conv_rows");
        let d = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        let res_buf = residual.map(buffer).unwrap_or(&d);
        self.dispatch_wide(
            "chain-inkling2-static-conv-rows",
            INKLING2_STATIC_CONV_ROWS,
            [buffer(x), buffer(weight), buffer(hist), res_buf, &d, &d, buffer(out), &drw],
            &[channels as u32, kernel as u32, seq as u32, u32::from(residual.is_some())],
            ((channels as u32).div_ceil(256), seq as u32, 1),
        );
        if past > 0 {
            self.dispatch_wide(
                "chain-inkling2-conv-hist-update",
                INKLING2_CONV_HIST_UPDATE,
                [buffer(x), &d, &d, &d, &d, &d, buffer(hist), &drw],
                &[channels as u32, channels as u32, past as u32, seq as u32, 1],
                ((channels as u32).div_ceil(256), 1, 1),
            );
        }
    }

    fn moe_routed_post_conv_add(&mut self, experts: &dyn ggml_rs::exl3::Experts, x: &DeviceVec, logits: &DeviceVec, conv_w: &DeviceVec, residual: &DeviceVec, conv_state: &DeviceVec, out: &DeviceVec, top_k: usize, kernel: usize) -> bool {
        if let Some(q) = experts.as_any().and_then(|a| a.downcast_ref::<crate::quant::moe::QuantMoe>()) {
            if q.is_on(&self.backend.gpu) {
                return q.record_routed_post_conv_add(self, x, logits, conv_w, residual, conv_state, out, top_k, kernel);
            }
        }
        false
    }

    fn rmsnorm_multi_q8(&mut self, x: &DeviceVec, w: &DeviceVec, out: &DeviceVec, n_streams: usize, k: usize, separate_w: bool, eps: f32) -> bool {
        self.rmsnorm_q8_multi(x, w, out, n_streams, k, separate_w, eps)
    }

    fn matmul_row_of(&mut self, w: &QuantizedTensor, x: &DeviceVec, rows: usize, row_idx: usize, y: &DeviceVec) -> bool {
        self.matmul_row_of_q8(w, x, rows, row_idx, y)
    }

    fn capture_recipe(&mut self) {
        static NO_RECIPE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !crate::profile::chain_on()
            && !crate::profile::pieces_on()
            && !*NO_RECIPE.get_or_init(|| std::env::var_os("OAIY_NO_RECIPE").is_some())
        {
            self.capture = Some(Vec::new());
        }
    }

    fn take_recipe(&mut self) -> Option<ChainRecipe> {
        let mut pieces = self.capture.take()?;
        let ok = self.pooled.is_empty()
            && self.settles.is_empty()
            && self.held.is_empty()
            && self.lists.is_empty()
            && self.flushed.is_none()
            && self.timed.is_empty()
            && self.stamps.is_none()
            && !crate::profile::chain_on()
            && !crate::profile::pieces_on();
        if !ok {
            return None;
        }
        if !self.dispatches.is_empty() {
            pieces.push(self.dispatches.clone());
        }
        Some(ChainRecipe {
            inner: Arc::new(WgpuRecipe {
                gpu: Arc::as_ptr(&self.backend.gpu) as usize,
                pieces,
            }),
        })
    }

    fn replay_recipe(&mut self, recipe: &ChainRecipe) -> bool {
        if !self.dispatches.is_empty() || crate::profile::chain_on() || crate::profile::pieces_on() {
            return false;
        }
        let Some(r) = recipe.inner.downcast_ref::<WgpuRecipe>() else {
            return false;
        };
        if r.gpu != Arc::as_ptr(&self.backend.gpu) as usize {
            return false;
        }
        if let Some((last, head)) = r.pieces.split_last() {
            for piece in head {
                if self.fed() {
                    if self.hold {
                        self.lists.push(piece.clone());
                    } else {
                        self.gpu().feed(piece.clone());
                    }
                } else {
                    self.dispatches = piece.clone();
                    self.submit_piece();
                }
            }
            self.dispatches = last.clone();
        }
        true
    }

    fn read_range(&mut self, v: &DeviceVec, offset: usize, len: usize) {
        assert!(offset + len <= v.len, "chain: reading {len} at {offset} of {}", v.len);
        self.reads.push((buffer(v).clone(), offset, None, len));
    }

    fn finish(self: Box<Self>) -> Vec<Vec<f32>> {
        self.launch().wait()
    }

    fn submit<'s>(self: Box<Self>) -> Box<dyn ggml_rs::chain::ChainSubmitted + 's>
    where
        Self: 's,
    {
        Box::new(self.launch())
    }
}

impl ggml_rs::chain::ChainSubmitted for Launched<'_> {
    fn wait(self: Box<Self>) -> Vec<Vec<f32>> {
        Launched::wait(*self)
    }
}

/// A recording submitted, its reads not yet waited for ([`Recorder::launch`]): what the caller does before
/// [`Launched::wait`] runs beside the device's work (a decode step's held experts on two cards and the reads of the
/// rest, no thread started for either).
pub(crate) struct Launched<'a> {
    rec: Box<Recorder<'a>>,
    index: wgpu::SubmissionIndex,
    mapped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    count: usize,
    pieces: Option<wgpu::Buffer>,
    start: std::time::Instant,
    submitted: std::time::Instant,
}

impl<'a> Recorder<'a> {
    /// [`ChainRecorder::finish`]'s first half: everything recorded submitted and its reads' mappings asked for.
    pub(crate) fn launch(mut self: Box<Self>) -> Launched<'a> {
        // (profiled: what is left a piece of its own, timed as the others)
        let profiled = crate::profile::chain_on();
        // (by the feed: what is left a piece of its own too, encoded at its turn as the others)
        if profiled || self.fed() {
            self.submit_piece();
        }
        let one = self.backend.serial.lock().unwrap_or_else(|p| p.into_inner());
        let start = std::time::Instant::now();
        let mut enc = self.gpu().device.create_command_encoder(&Default::default());
        if !self.dispatches.is_empty() {
            // what the pieces submitted while recording left (`push`), with the reads
            let i = self.next_stamp();
            let timestamp_writes = self.stamp_writes(i);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes });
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
        // (the pieces since a flush, if any, resolved with this; else the flush's)
        let late = self.resolve_pieces(&mut enc);
        let pieces = late.clone().or_else(|| self.stamped.take());
        let reads_since = self.copied < self.reads.len();
        self.copy_reads(&mut enc);
        // nothing recorded since a flush: its submission the one waited for (profiled: this one, after every timed piece)
        let since = !self.dispatches.is_empty() || !self.held.is_empty() || !self.lists.is_empty() || reads_since || profiled || late.is_some();
        let command = enc.finish();
        crate::profile::add(&crate::profile::CHAIN_ENCODE, start);
        let submitted = std::time::Instant::now();
        let last = match self.flushed.take() {
            Some(piece) if !since => piece,
            _ => {
                // (a held recording's pieces first, in turn)
                let held = std::mem::take(&mut self.held);
                if !held.is_empty() {
                    self.gpu().submit_piece(held);
                }
                for list in std::mem::take(&mut self.lists) {
                    self.gpu().feed(list);
                }
                self.gpu().submit_after(vec![command])
            }
        };
        // (gone to the queue before its staging buffers are mapped: a submission may not copy into a mapped one)
        let index = self.gpu().gone(last);
        crate::profile::add(&crate::profile::CHAIN_SUBMIT, submitted);
        // Flip `mapped` only after EVERY async staging mapping callback has completed, so
        // `wait_soon` cannot return while an earlier mapping is still pending.
        let count = self.reads.len();
        let mut mappings: Vec<(&wgpu::Buffer, u64)> = self
            .reads
            .iter()
            .zip(&self.places)
            .filter(|(_, place)| place.is_none())
            .map(|((_, _, staging, len), _)| (staging.as_ref().expect("individual staging buffer"), (*len as u64 * 4).max(4)))
            .collect();
        mappings.extend(self.joined.iter().map(|(staging, total)| (staging, *total)));
        let maps = mappings.len();
        let mapped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(maps == 0));
        let remaining = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(maps));
        for (staging, bytes) in mappings {
            let flag = std::sync::Arc::clone(&mapped);
            let rem = std::sync::Arc::clone(&remaining);
            staging.slice(..bytes).map_async(wgpu::MapMode::Read, move |_| {
                if rem.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) == 1 {
                    flag.store(true, std::sync::atomic::Ordering::Release);
                }
            });
        }
        for (_, staging) in &self.timed {
            staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        }
        if let Some(staging) = &pieces {
            staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        }
        // (the queue let go once this is in it: what another thread records on this device goes in after it, in the
        // queue's order, and need not wait for this one's round trip as well as its own; and a recording launched and
        // not yet waited for holds nothing another needs)
        drop(one);
        Launched { rec: self, index, mapped, count, pieces, start, submitted }
    }
}

impl Launched<'_> {
    /// Whether its reads are there already (the device polled once).
    pub(crate) fn done(&self) -> bool {
        let _ = self.rec.gpu().device.poll(wgpu::PollType::Poll);
        self.mapped.load(std::sync::atomic::Ordering::Acquire)
    }

    /// [`ChainRecorder::finish`]'s second half: the reads waited for, each one's values.
    pub(crate) fn wait(self) -> Vec<Vec<f32>> {
        self.wait_reads(None)
    }

    /// Each read holds adjacent jobs of packed bf16 pairs. Return one vector
    /// per job, in read order, without copying the packed words to the heap.
    pub(crate) fn wait_bf16(self, groups: &[(&[usize], usize)]) -> Vec<Vec<f32>> {
        self.wait_reads(Some(groups))
    }

    fn wait_reads(self, bf16: Option<&[(&[usize], usize)]>) -> Vec<Vec<f32>> {
        let Launched { mut rec, index, mapped, count, pieces, start, submitted } = self;
        // this recording's work waited for, not what was submitted after it (the next chunk's, as this one's rows
        // are read). Its reads are polled for 20 ms first (OAIY_CHAIN_SPIN_MS another time, 0 none): a step, a check
        // of drafts, a draft and a host layer's round trip end within that, and parking the thread to be woken cost
        // each some 0.1 ms (Flash-Next on one card with 15 host layers 300 tokens in 6.38 to 6.50 s where 6.54 to
        // 6.78; on two, drafting, 256 in 2.09 to 2.31 s where 2.14 to 2.36). A core is busy for it, as a CUDA
        // program's is by that runtime's default; a prompt's chunk or a picture's step is waited for after the 20 ms.
        static SPIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let spin = *SPIN.get_or_init(|| std::env::var("OAIY_CHAIN_SPIN_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(20));
        if spin > 0 && count > 0 && rec.timed.is_empty() && pieces.is_none() {
            rec.gpu().wait_soon(index, &mapped, std::time::Duration::from_millis(spin));
        } else {
            rec.gpu().wait(Some(index));
        }
        crate::profile::add(&crate::profile::CHAIN_WAIT, submitted);
        let pooled = std::mem::take(&mut rec.pooled);
        // (OAIY_SCRATCH_LOG: what the recording held of the pool's scratch, by size, where it is 64 MB or more)
        static SCRATCH_LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *SCRATCH_LOG.get_or_init(|| std::env::var_os("OAIY_SCRATCH_LOG").is_some()) {
            let total: u64 = pooled.iter().map(|(b, _)| b).sum();
            if total >= 64 << 20 {
                let mut sizes: Vec<(u64, usize)> = Vec::new();
                for (b, _) in &pooled {
                    match sizes.iter_mut().find(|(s, _)| s == b) {
                        Some((_, n)) => *n += 1,
                        None => sizes.push((*b, 1)),
                    }
                }
                sizes.sort_by_key(|(s, n)| std::cmp::Reverse(s * *n as u64));
                let most: Vec<String> = sizes.iter().take(8).map(|(s, n)| format!("{n} of {} MB", s >> 20)).collect();
                eprintln!("    a recording's scratch: {} buffers, {:.2} GiB ({}); spare {:.2} GiB", pooled.len(), total as f64 / (1u64 << 30) as f64, most.join(", "), rec.spare.iter().map(|(b, _)| b).sum::<u64>() as f64 / (1u64 << 30) as f64);
            }
        }
        rec.gpu().unpool(pooled);
        if let Some(staging) = pieces {
            let period = rec.gpu().queue().get_timestamp_period() as f64;
            let view = staging.slice(..).get_mapped_range().expect("webgpu: mapping the pieces' times");
            let ticks: Vec<u64> = view.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes"))).collect();
            drop(view);
            staging.unmap();
            let busy: u64 = ticks.chunks_exact(2).map(|p| p[1].saturating_sub(p[0])).sum();
            let span = ticks.last().copied().unwrap_or(0).saturating_sub(ticks.first().copied().unwrap_or(0));
            use std::sync::atomic::Ordering as O;
            crate::profile::PIECES[0].fetch_add((busy as f64 * period) as u64, O::Relaxed);
            crate::profile::PIECES[1].fetch_add((span as f64 * period) as u64, O::Relaxed);
            crate::profile::PIECES[2].fetch_add(ticks.len() as u64 / 2, O::Relaxed);
            if std::env::var("OAIY_PIECE_STAMPS").is_ok_and(|v| v == "2") {
                // each piece: its start after the first's, and how long (ms)
                static BASE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
                let base = *BASE.get_or_init(|| ticks[0]);
                let at = |t: u64| t.saturating_sub(base) as f64 * period / 1e6;
                eprintln!("    a recording's {} pieces, {:.1} ms busy over {:.1}, on the GPU's clock {:.1}..{:.1}", ticks.len() / 2, busy as f64 * period / 1e6, span as f64 * period / 1e6, at(ticks[0]), at(*ticks.last().expect("a piece")));
            }
        }
        for (pipelines, staging) in std::mem::take(&mut rec.timed) {
            let period = rec.gpu().queue().get_timestamp_period() as f64;
            let view = staging.slice(..).get_mapped_range().expect("webgpu: mapping the profile");
            let ticks: Vec<u64> = view.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes"))).collect();
            drop(view);
            staging.unmap();
            let mut k = crate::profile::KERNELS.lock().unwrap_or_else(|p| p.into_inner());
            for (i, pipeline) in pipelines.iter().enumerate() {
                let ns = (ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * period) as u64;
                let e = k.entry(rec.gpu().name_of(pipeline)).or_default();
                e.0 += ns;
                e.1 += 1;
            }
        }
        let mut out = match bf16 {
            Some(groups) => Self::read_bf16(&rec, groups),
            None => Self::read_f32(&rec, count),
        };
        let mut staged: Vec<(u64, wgpu::Buffer)> = std::mem::take(&mut rec.reads)
            .into_iter()
            .filter_map(|(_, _, staging, _)| staging.map(|s| (s.size(), s)))
            .collect();
        staged.extend(std::mem::take(&mut rec.joined).into_iter().map(|(staging, _)| (staging.size(), staging)));
        rec.places.clear();
        rec.gpu().unstage(staged);
        // (the layers' experts' use, read for what a card holds of them: not the caller's reads; the last first, each
        // from its place)
        let mut settles = std::mem::take(&mut rec.settles);
        settles.sort_by_key(|(_, at)| std::cmp::Reverse(*at));
        for (cache, at) in settles {
            cache.settle(&out.remove(at));
        }
        crate::profile::add(&crate::profile::LINEAR_WAIT, start);
        out
    }

    fn read_f32(rec: &Recorder<'_>, count: usize) -> Vec<Vec<f32>> {
        // copied as bytes (a 512-row chunk's cache rows, 64 MB: a value at a time some 15 ms), 8 MB or more of them on
        // every core, the host's pages first touched there (a checkpoint's 96 recurrent states, 149 MB: 34 ms on one)
        let copied = |staging: &wgpu::Buffer, len: usize| {
            use rayon::prelude::*;
            let view = staging.slice(..(len as u64 * 4).max(4)).get_mapped_range().expect("webgpu: mapping a finished buffer");
            let mut v = vec![0f32; len];
            let (to, from) = (bytemuck::cast_slice_mut::<f32, u8>(&mut v), &view[..len * 4]);
            if from.len() >= 8 << 20 {
                to.par_chunks_mut(1 << 20).zip(from.par_chunks(1 << 20)).for_each(|(t, f)| t.copy_from_slice(f));
            } else {
                to.copy_from_slice(from);
            }
            drop(view);
            staging.unmap();
            v
        };
        // (each read from its own staging buffer, or from its place in one it shares)
        let own: Vec<usize> = (0..count).filter(|&i| rec.places[i].is_none()).collect();
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); count];
        let theirs: Vec<Vec<f32>> = if own.iter().map(|&i| rec.reads[i].3 * 4).sum::<usize>() >= 8 << 20 && own.len() > 1 {
            use rayon::prelude::*;
            own.par_iter().map(|&i| copied(rec.reads[i].2.as_ref().expect("individual staging buffer"), rec.reads[i].3)).collect()
        } else {
            own.iter().map(|&i| copied(rec.reads[i].2.as_ref().expect("individual staging buffer"), rec.reads[i].3)).collect()
        };
        for (i, v) in own.into_iter().zip(theirs) {
            out[i] = v;
        }
        for (g, (staging, total)) in rec.joined.iter().enumerate() {
            let view = staging.slice(..*total).get_mapped_range().expect("webgpu: mapping a finished buffer");
            for (i, place) in rec.places.iter().enumerate() {
                if let Some((_, at)) = place.filter(|(pg, _)| *pg == g) {
                    let len = rec.reads[i].3;
                    let mut v = vec![0f32; len];
                    bytemuck::cast_slice_mut::<f32, u8>(&mut v).copy_from_slice(&view[at as usize..at as usize + len * 4]);
                    out[i] = v;
                }
            }
            drop(view);
            staging.unmap();
        }
        out
    }

    fn read_bf16(rec: &Recorder<'_>, groups: &[(&[usize], usize)]) -> Vec<Vec<f32>> {
        use rayon::prelude::*;
        assert!(rec.settles.is_empty());
        assert_eq!(groups.len(), rec.reads.len());
        // Small reads can share a buffer. Map each buffer only once and keep
        // its view alive until all workers have finished reading their slices.
        let map = |b: &wgpu::Buffer, len: u64| b.slice(..len).get_mapped_range().expect("webgpu: mapping bf16 outputs");
        let joined: Vec<_> = rec.joined.iter().map(|(b, len)| map(b, *len)).collect();
        let own: Vec<_> = rec.reads.iter().map(|(_, _, b, len)| b.as_ref().map(|b| map(b, (*len * 4) as u64))).collect();
        let mut jobs = Vec::with_capacity(groups.iter().map(|(rows, _)| rows.len()).sum());
        let mut total = 0;
        for (i, &(rows, width)) in groups.iter().enumerate() {
            let len = rec.reads[i].3 * 4;
            let bytes: &[u8] = match rec.places[i] {
                Some((g, at)) => &joined[g][at as usize..at as usize + len],
                None => own[i].as_ref().expect("individual bf16 staging buffer"),
            };
            let mut at = 0;
            for &n in rows {
                let end = at + n * width * 4;
                jobs.push(&bytes[at..end]);
                at = end;
            }
            assert_eq!(at, len);
            total += len;
        }
        let out = if total >= 1 << 20 && jobs.len() > 1 {
            jobs.into_par_iter().map(expand_bf16).collect()
        } else {
            jobs.into_iter().map(expand_bf16).collect()
        };
        drop((joined, own));
        for (_, _, b, _) in &rec.reads {
            if let Some(b) = b {
                b.unmap();
            }
        }
        for (b, _) in &rec.joined {
            b.unmap();
        }
        out
    }
}

fn expand_bf16(src: &[u8]) -> Vec<f32> {
    use rayon::prelude::*;
    let expand = |v: &[u8]| f32::from_le_bytes([0, 0, v[0], v[1]]);
    if src.len() >= 8 << 20 {
        let mut out = vec![0.0; src.len() / 2];
        out.par_chunks_mut(1 << 17).zip(src.par_chunks(1 << 18)).for_each(|(dst, bytes)| {
            for (v, pair) in dst.iter_mut().zip(bytes.chunks_exact(2)) {
                *v = expand(pair);
            }
        });
        out
    } else {
        src.chunks_exact(2).map(expand).collect()
    }
}

#[test]
fn deepseek_bf16_readback_preserves_every_bit() {
    let bytes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    for src in [bytes.clone(), bytes.repeat(65)] {
        let values = expand_bf16(&src);
        assert_eq!(values.len() * 2, src.len());
        assert!(values.iter().enumerate().all(|(i, v)| v.to_bits() == (i as u32) << 16));
    }
}

/// Whether a hyper-connection's projections take their fused kernels (OAIY_HC_UNFUSED: each its two kernels).
fn hc_fused() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("OAIY_HC_UNFUSED").is_none())
}

/// A generated kernel's name and source, made once for its rows, lanes and streams (a pipeline is named for good).
pub(super) fn fused_kernel(what: &'static str, rows: usize, lanes: usize, streams: usize, make: impl FnOnce() -> String) -> (&'static str, &'static str) {
    type Made = ((&'static str, usize, usize, usize), (&'static str, &'static str));
    static MADE: Mutex<Vec<Made>> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|p| p.into_inner());
    let key = (what, rows, lanes, streams);
    if let Some((_, k)) = made.iter().find(|(k, _)| *k == key) {
        return *k;
    }
    let name: &'static str = Box::leak(format!("{what}-{rows}-{lanes}-{streams}").into_boxed_str());
    let source: &'static str = Box::leak(make().into_boxed_str());
    made.push((key, (name, source)));
    (name, source)
}
