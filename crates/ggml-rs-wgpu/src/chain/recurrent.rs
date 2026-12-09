//! The recorder's delta net of a prompt's rows.
use super::*;

impl Recorder<'_> {
    /// [`ChainRecorder::delta_net`] for a prompt's rows ([`DELTA_NET_PREP`], [`DELTA_NET_SCAN`], [`DELTA_NET_NORM`]):
    /// every token's q, k and gates at once, then the recurrence a thread a state's row, then every token's norm.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn delta_net_rows(&mut self, conv: &DeviceVec, z: &DeviceVec, beta_alpha: &DeviceVec, ssm_a: &DeviceVec, dt_bias: &DeviceVec, norm: &DeviceVec, state: &DeviceVec, out: &DeviceVec, d: &DeltaNet, words: &[u32]) {
        let names: [&'static str; 3] = match d.k_dim {
            32 => ["chain-delta-net-prep-32", "chain-delta-net-scan-32", "chain-delta-net-norm-32"],
            64 => ["chain-delta-net-prep-64", "chain-delta-net-scan-64", "chain-delta-net-norm-64"],
            128 => ["chain-delta-net-prep-128", "chain-delta-net-scan-128", "chain-delta-net-norm-128"],
            other => panic!("chain: a delta net of heads of {other}"),
        };
        let dk = d.k_dim;
        let qk = self.scratch(d.rows * d.k_heads * 2 * dk + d.rows * d.v_heads * 2);
        let dd = self.gpu().dummy().clone();
        let drw = self.gpu().dummy_rw().clone();
        // a workgroup a warp's 32 rows (more of them than of heads: 0.32 ms a layer of Qwen3.8 27B's for 512 tokens,
        // as a head's 128; 64 0.44)
        let r = 32;
        let size = |s: &str| s.replace("DK_VALUE", &dk.to_string());
        let rows = d.rows as u32;
        let sg128 = dk == 128 && self.gpu().subgroups32();
        if sg128 {
            self.dispatch_wide("chain-delta-net-prep-sg-128", DELTA_NET_PREP_SG_128, [buffer(conv), &dd, buffer(beta_alpha), buffer(ssm_a), buffer(dt_bias), &dd, buffer(&qk), &drw], words, (d.k_heads as u32, rows, 1));
        } else {
            let source = self.gpu().named_source(names[0], || size(DELTA_NET_PREP));
            self.dispatch_wide(names[0], source, [buffer(conv), &dd, buffer(beta_alpha), buffer(ssm_a), buffer(dt_bias), &dd, buffer(&qk), &drw], words, (d.k_heads as u32, rows, 1));
        }
        // (a step's one token where subgroups are 32 lanes and the heads 128 wide: a subgroup a row, [`DELTA_NET_STEP`];
        // not where the recording's rows are alike, a check's rows a step's bit for bit, the scan's order of sums
        // theirs; OAIY_DELTA_NET_STEP=0: the scan)
        static STEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let step = d.rows == 1 && !self.alike && dk == 128 && (d.v_heads * dk) % 32 == 0 && self.gpu().subgroups32() && *STEP.get_or_init(|| std::env::var("OAIY_DELTA_NET_STEP").map_or(true, |v| v != "0"));
        if step {
            let source = self.gpu().named_source("chain-delta-net-step-128", delta_net_step);
            self.dispatch_wide("chain-delta-net-step-128", source, [buffer(&qk), buffer(conv), buffer(&qk), &dd, &dd, &dd, buffer(state), buffer(out)], words, ((d.v_heads * dk / 32) as u32, 1, 1));
        } else {
            let groups = (d.v_heads * dk / r) as u32;
            let source = self.gpu().named_source(names[1], || delta_net_scan(dk, r));
            self.dispatch_wide(names[1], source, [buffer(&qk), buffer(conv), buffer(&qk), &dd, &dd, &dd, buffer(state), buffer(out)], words, (groups, 1, 1));
        }
        if sg128 {
            static NORM_Q8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static NO_Q8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let fuse_q8 = d.rows <= crate::quant::shaders::MULTI_MAX
                && self.keeps()
                && self.gpu().int8_rows()
                && !*NO_Q8.get_or_init(|| std::env::var_os("OAIY_NO_Q8").is_some())
                && *NORM_Q8.get_or_init(|| std::env::var("OAIY_NORM_Q8").map_or(true, |v| v != "0"));
            if fuse_q8 {
                let width = d.v_heads * dk;
                let (qlen, xs_at) = crate::quant::shaders::q8_len(d.rows, width);
                let ob = buffer(out).clone();
                let (xq, is_scratch) = self.q8_buf(&ob, d.rows, width, qlen);
                let qwords = [d.v_heads as u32, xs_at as u32, d.eps.to_bits(), d.sigmoid_gate as u32];
                self.dispatch_wide("chain-delta-net-norm-sg-128-q8", DELTA_NET_NORM_SG_128_Q8, [&dd, buffer(z), &dd, &dd, &dd, buffer(norm), buffer(out), buffer(&xq)], &qwords, (d.v_heads as u32, rows, 1));
                self.q8.push((ob, d.rows, width, xq, is_scratch));
            } else {
                self.dispatch_wide("chain-delta-net-norm-sg-128", DELTA_NET_NORM_SG_128, [&dd, buffer(z), &dd, &dd, &dd, buffer(norm), buffer(out), &drw], words, (d.v_heads as u32, rows, 1));
            }
        } else {
            let source = self.gpu().named_source(names[2], || size(DELTA_NET_NORM));
            self.dispatch_wide(names[2], source, [&dd, buffer(z), &dd, &dd, &dd, buffer(norm), buffer(out), &drw], words, (d.v_heads as u32, rows, 1));
        }
        // (the scan was the scratch's last reader: the next layer's delta net takes it again. Each of Flash-Next's
        // 36 such layers held its own to the recording's end, 16 MB at 512 rows: half of what a chunk took)
        self.done_with(&qk);
    }
}
