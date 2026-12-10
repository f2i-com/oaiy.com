//! A MoE layer's routing on the device: a row's top experts and their weights, the weighted sums of their
//! outputs, and a prompt's jobs counted, scanned and scattered into blocks.

use super::*;

/// Each row's experts summed in its own order, each weighted (as `Exl3MoeHost::forward`): `out[r, i] = sum over j < K
/// of w[r, j] * d[r K + j, i]`, then `+ w[r, K] * sh[r, i]` (the shared expert, skipped when `p[1].x != 0`).
/// `p[0]`: hidden, K, rows; `p[1].x`: 1 when there is no shared expert.
pub(crate) const WSUM_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read> d: array<f32>;
@group(0) @binding(1) var<storage, read> sh: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let h = p[0].x;
    let kk = p[0].y;
    let i = id.x + id.y * 16776960u;
    if (i >= h * p[0].z) { return; }
    let r = i / h;
    let c = i % h;
    var acc = 0.0;
    // (a weight of 0 adds nothing: an expert the device does not hold, whose place another's output fills)
    for (var j = 0u; j < kk; j++) {
        let wj = w[r * (kk + 1u) + j];
        if (wj != 0.0) { acc += wj * d[(r * kk + j) * h + c]; }
    }
    if (p[1].x == 0u) {
        let ws = w[r * (kk + 1u) + kk];
        if (ws != 0.0) { acc += ws * sh[r * h + c]; }
    }
    out[i] = acc;
}
"#;

/// [`WSUM_ROWS`] with each row's sum added to its streams (`xs[r, s] += post[r, s] * sum`, `p[0].w` streams), as
/// `ChainRecorder::stream_apply` writes it back. `p[0]`: hidden, K, rows, streams; `p[1].x`: 1 when there is no
/// shared expert.
pub(crate) const WSUM_APPLY: &str = r#"
@group(0) @binding(0) var<storage, read> d: array<f32>;
@group(0) @binding(1) var<storage, read> sh: array<f32>;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> post: array<f32>;
@group(0) @binding(6) var<storage, read_write> xs: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let h = p[0].x;
    let kk = p[0].y;
    let streams = p[0].w;
    let i = id.x + id.y * 16776960u;
    if (i >= h * p[0].z) { return; }
    let r = i / h;
    let c = i % h;
    var acc = 0.0;
    // (a weight of 0 adds nothing: an expert the device does not hold, whose place another's output fills)
    for (var j = 0u; j < kk; j++) {
        let wj = w[r * (kk + 1u) + j];
        if (wj != 0.0) { acc += wj * d[(r * kk + j) * h + c]; }
    }
    if (p[1].x == 0u) {
        let ws = w[r * (kk + 1u) + kk];
        if (ws != 0.0) { acc += ws * sh[r * h + c]; }
    }
    for (var s = 0u; s < streams; s++) {
        let at = (r * streams + s) * h + c;
        xs[at] = xs[at] + post[r * streams + s] * acc;
    }
}
"#;

/// The routing on the GPU, as `ggml_rs::exl3::route` routes, in two kernels ([`record_route`]). This one ranks: the
/// top `p[0].y` of a row's `p[0].x` routed logits by logit, a tie to the lower index (each logit placed by how many
/// beat it), and writes their down jobs by rank, `[e, j]` for pair `j = r k + rank` (the experts' down projections
/// take hidden row `j`). A workgroup 64 of a row's logits (the grid's second axis), four threads a logit, each every
/// fourth of the comparisons' quads: one workgroup a row gave a thread two or three logits' every comparison, some 390
/// turns of four, and a layer's routing was 14.6 us whatever its rows (0.7 ms of a Flash-Next step's 11). `p[0]`:
/// routed (at most 1024), k (at most 32).
pub(crate) const ROUTE_RANK: &str = r#"
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(6) var<storage, read_write> jd: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

// the row's logits four at a time (the comparisons' reads)
var<workgroup> l4: array<vec4<f32>, 256>;
var<workgroup> beat: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let n = p[0].x;
    let k = p[0].y;
    let r = wg.x;
    let lr = r * (n + 1u);
    let quads = (n + 3u) / 4u;
    // past the last logit, -inf (beats none); map NaNs to -inf so ranking is a total order
    if (t < quads) {
        var v = vec4<f32>(bitcast<f32>(0xff800000u));
        for (var c = 0u; c < 4u; c++) {
            if (4u * t + c < n) {
                let raw = logits[lr + 4u * t + c];
                v[c] = select(bitcast<f32>(0xff800000u), raw, (bitcast<u32>(raw) & 0x7fffffffu) <= 0x7f800000u);
            }
        }
        l4[t] = v;
    }
    workgroupBarrier();
    let i = wg.y * 64u + t / 4u;
    let live = i < n;
    var above = 0u;
    if (live) {
        // how many beat logit `i` (a higher logit, or as high at a lower index), among this thread's quads
        let raw = logits[lr + i];
        let v = select(bitcast<f32>(0xff800000u), raw, (bitcast<u32>(raw) & 0x7fffffffu) <= 0x7f800000u);
        for (var q = t % 4u; q < quads; q += 4u) {
            let u = l4[q];
            let j = 4u * q;
            above += select(0u, 1u, u.x > v || (u.x == v && j < i));
            above += select(0u, 1u, u.y > v || (u.y == v && j + 1u < i));
            above += select(0u, 1u, u.z > v || (u.z == v && j + 2u < i));
            above += select(0u, 1u, u.w > v || (u.w == v && j + 3u < i));
        }
    }
    beat[t] = above;
    workgroupBarrier();
    if (live && t % 4u == 0u) {
        let rank = beat[t] + beat[t + 1u] + beat[t + 2u] + beat[t + 3u];
        if (rank < k) {
            let pair = r * k + rank;
            jd[2u * pair] = i;
            jd[2u * pair + 1u] = pair;
        }
    }
}
"#;

/// [`ROUTE_RANK`]'s second kernel, a workgroup a row `r`, a thread an expert of its top k: their weights (a softmax
/// among themselves, their exponentials summed in rank order) and the shared expert's (the logit after the routed
/// ones, by its gate's sigmoid), `w` from `r (k + 1)`: the top k's, the shared one's last; and the row's jobs as the
/// grouped experts take them, gate and up `[2e, r, 2e + 1, r]` an expert (`jobs`, from pair `r k`). `p[0]`: routed, k
/// (at most 32).
pub(crate) const ROUTE_WEIGHTS: &str = r#"
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> jd: array<u32>;
@group(0) @binding(6) var<storage, read_write> jobs: array<u32>;
@group(0) @binding(7) var<storage, read_write> w: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> ex: array<f32, 32>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) j: u32) {
    let n = p[0].x;
    let k = p[0].y;
    let r = wg.x;
    let lr = r * (n + 1u);
    let mx = logits[lr + jd[2u * r * k]];
    var e = 0u;
    var v = 0.0;
    if (j < k) {
        e = jd[2u * (r * k + j)];
        v = exp(logits[lr + e] - mx);
    }
    ex[j] = v;
    workgroupBarrier();
    if (j < k) {
        var sum = 0.0;
        for (var i = 0u; i < k; i++) { sum += ex[i]; }
        w[r * (k + 1u) + j] = v / sum;
        let at = 4u * (r * k + j);
        jobs[at] = 2u * e;
        jobs[at + 1u] = r;
        jobs[at + 2u] = 2u * e + 1u;
        jobs[at + 3u] = r;
    }
    if (j == 0u) {
        w[r * (k + 1u) + k] = 1.0 / (1.0 + exp(-logits[lr + n]));
    }
}
"#;

/// DeepSeek-V2 / Unlimited-SVG unrenormalized softmax weights (`Routing::SoftmaxUnnorm`): sums `exp(logits - max)`
/// across ALL `n` routed experts, then writes `exp(logits[e] - max) / total * scale` for each top-`k` expert and
/// `0.0` in the shared expert slot. `p[0]`: routed, k, bitcast<u32>(scale).
pub(crate) const ROUTE_WEIGHTS_UNNORM: &str = r#"
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> jd: array<u32>;
@group(0) @binding(6) var<storage, read_write> jobs: array<u32>;
@group(0) @binding(7) var<storage, read_write> w: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> part: array<f32, 32>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) j: u32) {
    let n = p[0].x;
    let k = p[0].y;
    let scale = bitcast<f32>(p[0].z);
    let r = wg.x;
    let lr = r * (n + 1u);
    let mx = logits[lr + jd[2u * r * k]];
    var local_sum = 0.0;
    for (var e = j; e < n; e += 32u) {
        local_sum += exp(logits[lr + e] - mx);
    }
    part[j] = local_sum;
    workgroupBarrier();
    var total = 0.0;
    for (var i = 0u; i < 32u; i++) { total += part[i]; }
    if (j < k) {
        let e = jd[2u * (r * k + j)];
        w[r * (k + 1u) + j] = exp(logits[lr + e] - mx) / total * scale;
        let at = 4u * (r * k + j);
        jobs[at] = 2u * e;
        jobs[at + 1u] = r;
        jobs[at + 2u] = 2u * e + 1u;
        jobs[at + 3u] = r;
    }
    if (j == 0u) {
        w[r * (k + 1u) + k] = 0.0;
    }
}
"#;

/// A row's routed experts sent to the slots a device holds them in (`map[e]`, [`NONE`] for one it does not), before
/// [`ROUTE_SLOT_JOBS`]: an expert it does not hold weighted 0, for the host to add (its place in the jobs is slot 0's,
/// whose output the weighted sums then pass over). A thread a pair. `p[0]`: pairs, k.
pub(crate) const ROUTE_SLOT_WEIGHTS: &str = r#"
@group(0) @binding(0) var<storage, read> jd: array<u32>;
@group(0) @binding(1) var<storage, read> map: array<u32>;
@group(0) @binding(6) var<storage, read_write> w: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.x;
    if (j >= p[0].x) { return; }
    let k = p[0].y;
    if (map[jd[2u * j]] == 0xffffffffu) {
        w[(j / k) * (k + 1u) + j % k] = 0.0;
    }
}
"#;

/// [`ROUTE_SLOT_WEIGHTS`]'s second kernel: each pair's down job and its gate and up jobs at its expert's slot (slot 0
/// where the device does not hold it). A thread a pair. `p[0]`: pairs.
pub(crate) const ROUTE_SLOT_JOBS: &str = r#"
@group(0) @binding(0) var<storage, read> map: array<u32>;
@group(0) @binding(6) var<storage, read_write> jd: array<u32>;
@group(0) @binding(7) var<storage, read_write> jobs: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.x;
    if (j >= p[0].x) { return; }
    var s = map[jd[2u * j]];
    if (s == 0xffffffffu) { s = 0u; }
    jd[2u * j] = s;
    jobs[4u * j] = 2u * s;
    jobs[4u * j + 2u] = 2u * s + 1u;
}
"#;

/// `rows` rows' routed experts (`st`'s jobs and weights, as [`record_route`] left them) sent to the slots `map` names.
pub(crate) fn record_slot_map(rec: &mut crate::chain::Recorder<'_>, st: &Step, map: &DeviceVec, top_k: usize, rows: usize) {
    let buf = |v: &DeviceVec| v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector").clone();
    let d = rec.gpu().dummy().clone();
    let drw = rec.gpu().dummy_rw().clone();
    let pairs = (rows * top_k) as u32;
    let (jd, mb) = (buf(&st.jobs_d), buf(map));
    rec.dispatch_wide("moe-slot-weights", ROUTE_SLOT_WEIGHTS, [&jd, &mb, &d, &d, &d, &d, &buf(&st.w), &drw], &[pairs, top_k as u32], (pairs.div_ceil(256), 1, 1));
    rec.dispatch_wide("moe-slot-jobs", ROUTE_SLOT_JOBS, [&mb, &d, &d, &d, &d, &d, &jd, &buf(&st.jobs_gu)], &[pairs], (pairs.div_ceil(256), 1, 1));
}

/// `rows` rows' routing recorded from their router's `logits` (`[rows, routed + 1]`): each row's top `top_k` experts'
/// down jobs by rank into `st` ([`ROUTE_RANK`]), then their weights and gate and up jobs ([`ROUTE_WEIGHTS`]).
pub(crate) fn record_route(rec: &mut crate::chain::Recorder<'_>, logits: &wgpu::Buffer, st: &Step, routed: usize, top_k: usize, rows: usize) {
    let buf = |v: &DeviceVec| v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector").clone();
    assert!(routed <= 1024 && top_k <= 32 && top_k <= routed, "moe: the top {top_k} of {routed} experts");
    let d = rec.gpu().dummy().clone();
    let drw = rec.gpu().dummy_rw().clone();
    let words = [routed as u32, top_k as u32];
    let jd = buf(&st.jobs_d);
    rec.dispatch_wide("moe-route-rank", ROUTE_RANK, [logits, &d, &d, &d, &d, &d, &jd, &drw], &words, (rows as u32, (routed as u32).div_ceil(64), 1));
    rec.dispatch_wide("moe-route-weights", ROUTE_WEIGHTS, [logits, &jd, &d, &d, &d, &d, &buf(&st.jobs_gu), &buf(&st.w)], &words, (rows as u32, 1, 1));
}

/// Single-row (`rows == 1`, `routed <= 256`, `top_k <= 32`) fully fused softmax top-k routing:
/// writes `jobs_gu` (`[2*e, 0, 2*e+1, 0]` per rank) and renormalized softmax weights `w[0..k]` plus
/// the shared expert's gate `w[k] = sigmoid(logits[n])` in ONE dispatch, matching [`ROUTE_RANK`] +
/// [`ROUTE_WEIGHTS`] (ties broken by lower expert index, NaN treated as `-inf`, exponentials summed
/// in rank order). `p[0]`: routed, top_k.
pub(crate) const ROUTE_SOFTMAX_STEP_FUSED: &str = r#"
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(6) var<storage, read_write> jobs_gu: array<u32>;
@group(0) @binding(7) var<storage, read_write> w: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> vals: array<f32, 256>;
var<workgroup> top_e: array<u32, 32>;
var<workgroup> top_l: array<f32, 32>;
var<workgroup> ex: array<f32, 32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    let n = p[0].x;
    let k = p[0].y;
    if (li < n) {
        let raw = logits[li];
        vals[li] = select(bitcast<f32>(0xff800000u), raw, (bitcast<u32>(raw) & 0x7fffffffu) <= 0x7f800000u);
    }
    workgroupBarrier();
    if (li < n) {
        let v = vals[li];
        var above = 0u;
        for (var e = 0u; e < n; e++) {
            let u = vals[e];
            if (u > v || (u == v && e < li)) { above += 1u; }
        }
        if (above < k) {
            top_e[above] = li;
            top_l[above] = v;
        }
    }
    workgroupBarrier();
    if (li < k) {
        let mx = top_l[0];
        ex[li] = exp(top_l[li] - mx);
    }
    workgroupBarrier();
    if (li < k) {
        var sum = 0.0;
        for (var i = 0u; i < k; i++) { sum += ex[i]; }
        let e = top_e[li];
        w[li] = ex[li] / sum;
        let at = 4u * li;
        jobs_gu[at] = 2u * e;
        jobs_gu[at + 1u] = 0u;
        jobs_gu[at + 2u] = 2u * e + 1u;
        jobs_gu[at + 3u] = 0u;
    }
    if (li == 0u) {
        w[k] = 1.0 / (1.0 + exp(-logits[n]));
    }
}
"#;

/// Single-dispatch fused softmax routing for `rows == 1 && routed <= 256`: writes `st.jobs_gu` and `st.w`
/// directly (down pass reads `e = jobs_gu[4*j] >> 1`, row `j` via `Order::DownFromGu`, eliminating
/// `jobs_d` write and one serial GPU dispatch per layer).
pub(crate) fn record_route_softmax_step_fused(rec: &mut crate::chain::Recorder<'_>, logits: &wgpu::Buffer, st: &Step, routed: usize, top_k: usize) {
    let buf = |v: &DeviceVec| v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector").clone();
    assert!(routed <= 256 && top_k <= 32 && top_k <= routed, "moe: the top {top_k} of {routed} experts");
    let d = rec.gpu().dummy().clone();
    rec.dispatch_wide("moe-route-softmax-step-fused", ROUTE_SOFTMAX_STEP_FUSED, [logits, &d, &d, &d, &d, &d, &buf(&st.jobs_gu), &buf(&st.w)], &[routed as u32, top_k as u32], (1, 1, 1));
}

/// [`record_route`] for [`ggml_rs::exl3::Routing::SoftmaxUnnorm`]: full-softmax weights times `scale`, shared weight 0.
pub(crate) fn record_route_softmax_unnorm(rec: &mut crate::chain::Recorder<'_>, logits: &wgpu::Buffer, st: &Step, routed: usize, top_k: usize, rows: usize, scale: f32) {
    let buf = |v: &DeviceVec| v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector").clone();
    assert!(routed <= 1024 && top_k <= 32 && top_k <= routed, "moe: the top {top_k} of {routed} experts");
    let d = rec.gpu().dummy().clone();
    let drw = rec.gpu().dummy_rw().clone();
    let words = [routed as u32, top_k as u32, scale.to_bits()];
    let jd = buf(&st.jobs_d);
    rec.dispatch_wide("moe-route-rank", ROUTE_RANK, [logits, &d, &d, &d, &d, &d, &jd, &drw], &[routed as u32, top_k as u32], (rows as u32, (routed as u32).div_ceil(64), 1));
    rec.dispatch_wide("moe-route-weights-unnorm", ROUTE_WEIGHTS_UNNORM, [logits, &jd, &d, &d, &d, &d, &buf(&st.jobs_gu), &buf(&st.w)], &words, (rows as u32, 1, 1));
}

/// LFM2's routing ([`ggml_rs::exl3::Routing::Sigmoid`]) on the GPU, the first of three kernels
/// ([`record_route_sigmoid`]): each routed expert's score (its logit's sigmoid) plus its selection bias, in the
/// logits' layout (`[rows, routed + 1]`, the place after the routed ones 0), for [`ROUTE_RANK`] to rank. A thread a
/// place. `p[0]`: routed, rows.
pub(crate) const ROUTE_SIGMOID_PICK: &str = r#"
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> pick: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = p[0].x;
    let i = id.x + id.y * (65535u * 256u);
    if (i >= (n + 1u) * p[0].y) { return; }
    let e = i % (n + 1u);
    if (e == n) {
        pick[i] = 0.0;
        return;
    }
    pick[i] = 1.0 / (1.0 + exp(-logits[i])) + bias[e];
}
"#;

/// [`ROUTE_SIGMOID_PICK`]'s last kernel, after [`ROUTE_RANK`] (as [`ROUTE_WEIGHTS`]: a workgroup a row, a thread an
/// expert of its top k): their weights, each one's score over the scores' sum (in rank order, plus 1e-6) times the
/// scale, the place after them (a shared expert's) 0; and the row's gate and up jobs. `p[0]`: routed, k (at most 32),
/// the scale's bits.
pub(crate) const ROUTE_SIGMOID_WEIGHTS: &str = r#"
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> jd: array<u32>;
@group(0) @binding(6) var<storage, read_write> jobs: array<u32>;
@group(0) @binding(7) var<storage, read_write> w: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> sc: array<f32, 32>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) j: u32) {
    let n = p[0].x;
    let k = p[0].y;
    let scale = bitcast<f32>(p[0].z);
    let shared_w = bitcast<f32>(p[0].w);
    let eps = select(bitcast<f32>(p[1].x), 1e-6, p[1].x == 0u);
    let r = wg.x;
    let lr = r * (n + 1u);
    var e = 0u;
    var v = 0.0;
    if (j < k) {
        e = jd[2u * (r * k + j)];
        v = 1.0 / (1.0 + exp(-logits[lr + e]));
    }
    sc[j] = v;
    workgroupBarrier();
    if (j < k) {
        var sum = 0.0;
        for (var i = 0u; i < k; i++) { sum += sc[i]; }
        w[r * (k + 1u) + j] = v / (sum + eps) * scale;
        let at = 4u * (r * k + j);
        jobs[at] = 2u * e;
        jobs[at + 1u] = r;
        jobs[at + 2u] = 2u * e + 1u;
        jobs[at + 3u] = r;
    }
    if (j == 0u) {
        w[r * (k + 1u) + k] = shared_w;
    }
}
"#;

/// Single-row (`rows == 1`, `routed <= 256`, `top_k <= 32`) fused sigmoid + bias top-k ranking
/// into `jd` in ONE dispatch with zero `pick` scratch allocation (ties to lower index).
/// `p[0]`: routed, top_k.
pub(crate) const ROUTE_SIGMOID_RANK_STEP: &str = r#"
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> jd: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> pk: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    let n = p[0].x;
    let k = p[0].y;
    if (li < n) {
        let raw = 1.0 / (1.0 + exp(-logits[li])) + bias[li];
        pk[li] = select(bitcast<f32>(0xff800000u), raw, (bitcast<u32>(raw) & 0x7fffffffu) <= 0x7f800000u);
    }
    workgroupBarrier();
    if (li < n) {
        let v = pk[li];
        var above = 0u;
        for (var e = 0u; e < n; e++) {
            let u = pk[e];
            if (u > v || (u == v && e < li)) { above += 1u; }
        }
        if (above < k) {
            jd[2u * above] = li;
            jd[2u * above + 1u] = above;
        }
    }
}
"#;

/// Single-row (`rows == 1`, `routed <= 256`, `top_k <= 32`) fully fused sigmoid+bias top-k routing:
/// writes `jobs_gu` (binding 6: `[2*e, 0, 2*e+1, 0]` per rank) AND normalized expert weights `w`
/// (binding 7: `sigmoid(logits[e]) / (sum + 1e-6) * scale`, with `w[k] = 0.0`) in ONE dispatch.
/// `p[0]`: routed, top_k, scale bits, 0.
pub(crate) const ROUTE_SIGMOID_STEP_FUSED: &str = r#"
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> jobs_gu: array<u32>;
@group(0) @binding(7) var<storage, read_write> w: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> pk: array<f32, 256>;
var<workgroup> sig: array<f32, 256>;
var<workgroup> top_e: array<u32, 32>;
var<workgroup> top_s: array<f32, 32>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    let n = p[0].x;
    let k = p[0].y;
    let scale = bitcast<f32>(p[0].z);
    let shared_w = bitcast<f32>(p[0].w);
    let eps = select(bitcast<f32>(p[1].x), 1e-6, p[1].x == 0u);
    if (li < n) {
        let s = 1.0 / (1.0 + exp(-logits[li]));
        let s_ok = select(0.0, s, (bitcast<u32>(s) & 0x7fffffffu) <= 0x7f800000u);
        let raw = s_ok + bias[li];
        sig[li] = s_ok;
        pk[li] = select(bitcast<f32>(0xff800000u), raw, (bitcast<u32>(raw) & 0x7fffffffu) <= 0x7f800000u);
    }
    workgroupBarrier();
    if (li < n) {
        let v = pk[li];
        var above = 0u;
        for (var e = 0u; e < n; e++) {
            let u = pk[e];
            if (u > v || (u == v && e < li)) { above += 1u; }
        }
        if (above < k) {
            top_e[above] = li;
            top_s[above] = sig[li];
        }
    }
    workgroupBarrier();
    if (li < k) {
        var sum = 0.0;
        for (var i = 0u; i < k; i++) { sum += top_s[i]; }
        let e = top_e[li];
        w[li] = top_s[li] / (sum + eps) * scale;
        let at = 4u * li;
        jobs_gu[at] = 2u * e;
        jobs_gu[at + 1u] = 0u;
        jobs_gu[at + 2u] = 2u * e + 1u;
        jobs_gu[at + 3u] = 0u;
    }
    if (li == 0u) {
        w[k] = shared_w;
    }
}
"#;

/// Single-dispatch fused sigmoid routing for `rows == 1 && routed <= 256`: writes `st.jobs_gu` and `st.w`
/// directly (down pass reads `e = jobs_gu[4*j] >> 1`, row `j` via `mode == 2`, eliminating `jobs_d` write
/// and one full serial GPU dispatch per layer).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_route_sigmoid_step_fused(
    rec: &mut crate::chain::Recorder<'_>,
    logits: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    st: &Step,
    routed: usize,
    top_k: usize,
    scale: f32,
    shared_weight: f32,
    norm_eps: f32,
) {
    let buf = |v: &DeviceVec| v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector").clone();
    assert!(routed <= 256 && top_k <= 32 && top_k <= routed, "moe: the top {top_k} of {routed} experts");
    let d = rec.gpu().dummy().clone();
    rec.dispatch_wide(
        "moe-route-sigmoid-step-fused",
        ROUTE_SIGMOID_STEP_FUSED,
        [logits, bias, &d, &d, &d, &d, &buf(&st.jobs_gu), &buf(&st.w)],
        &[routed as u32, top_k as u32, scale.to_bits(), shared_weight.to_bits(), norm_eps.to_bits()],
        (1, 1, 1),
    );
}

/// [`record_route`] for LFM2's / MiniCPM5's routing: the scores and their bias into `pick` (`[rows, routed + 1]`, a scratch
/// vector), ranked there, then weighted from the logits ([`ROUTE_SIGMOID_PICK`], [`ROUTE_RANK`],
/// [`ROUTE_SIGMOID_WEIGHTS`]). For `rows == 1 && routed <= 256`, fuses pick+rank in workgroup memory with zero scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_route_sigmoid(
    rec: &mut crate::chain::Recorder<'_>,
    logits: &wgpu::Buffer,
    bias: &wgpu::Buffer,
    pick: Option<&wgpu::Buffer>,
    st: &Step,
    routed: usize,
    top_k: usize,
    rows: usize,
    scale: f32,
    shared_weight: f32,
    norm_eps: f32,
) {
    let buf = |v: &DeviceVec| v.inner.downcast_ref::<wgpu::Buffer>().expect("a WebGPU chain's vector").clone();
    assert!(routed <= 1024 && top_k <= 32 && top_k <= routed, "moe: the top {top_k} of {routed} experts");
    let d = rec.gpu().dummy().clone();
    let drw = rec.gpu().dummy_rw().clone();
    let jd = buf(&st.jobs_d);
    if rows == 1 && routed <= 256 {
        rec.dispatch_wide("moe-route-sigmoid-rank-step", ROUTE_SIGMOID_RANK_STEP, [logits, bias, &d, &d, &d, &d, &jd, &drw], &[routed as u32, top_k as u32], (1, 1, 1));
    } else {
        let pick = pick.expect("pick scratch for multi-row or wide sigmoid routing");
        let places = (rows * (routed + 1)) as u32;
        let g = places.div_ceil(256);
        rec.dispatch_wide("moe-route-sigmoid-pick", ROUTE_SIGMOID_PICK, [logits, bias, &d, &d, &d, &d, pick, &drw], &[routed as u32, rows as u32], (g.min(65535), g.div_ceil(65535).max(1), 1));
        rec.dispatch_wide("moe-route-rank", ROUTE_RANK, [pick, &d, &d, &d, &d, &d, &jd, &drw], &[routed as u32, top_k as u32], (rows as u32, (routed as u32).div_ceil(64), 1));
    }
    rec.dispatch_wide(
        "moe-route-sigmoid-weights",
        ROUTE_SIGMOID_WEIGHTS,
        [logits, &jd, &d, &d, &d, &d, &buf(&st.jobs_gu), &buf(&st.w)],
        &[routed as u32, top_k as u32, scale.to_bits(), shared_weight.to_bits(), norm_eps.to_bits()],
        (rows as u32, 1, 1),
    );
}

/// A prompt's routed jobs grouped by expert on the GPU, as [`many_order`] groups them on the host: each expert's down
/// jobs in blocks of `p[0].w` (a block one expert's, its unused places [`NONE`]; the blocks in the experts' order, a
/// job's place among its expert's as the atomics fall), and their gate and up jobs in blocks `2 b` and `2 b + 1`.
/// `od`: the down order (`p[0].y` blocks), then each expert's count, first block and filled places (`p[0].z`
/// experts); `og` the gate and up order. First every place unused and every count 0.
///
/// `p[1].x` not 0: an expert with that many jobs or fewer takes no block of those; its jobs go to a block of its own
/// of `p[1].x` places in a second order, the down one from `od[p[1].y]` (block `e` expert `e`'s) and the gate and up
/// one from `og[p[1].z]` (blocks `2 e` and `2 e + 1`): the few rows' kernel's, where the tensor cores' would decode
/// a matrix for a block of mostly empty rows.
pub(crate) const MANY_CLEAR: &str = r#"
@group(0) @binding(6) var<storage, read_write> og: array<u32>;
@group(0) @binding(7) var<storage, read_write> od: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 256u;
    let places = p[0].w * p[0].y;
    if (i < 2u * places) { og[i] = 0xffffffffu; }
    if (i < places) { od[i] = 0xffffffffu; }
    if (i < 3u * p[0].z) { od[places + i] = 0u; }
    let few = p[1].x;
    if (few > 0u) {
        if (i < 2u * p[0].z * few) { og[p[1].z + i] = 0xffffffffu; }
        if (i < p[0].z * few) { od[p[1].y + i] = 0xffffffffu; }
    }
}
"#;

/// [`MANY_CLEAR`]'s second pass: each expert's jobs counted, a thread a pair. `p[0]`: the pairs, the blocks.
pub(crate) const MANY_COUNT: &str = r#"
@group(0) @binding(0) var<storage, read> jd: array<u32>;
@group(0) @binding(6) var<storage, read_write> od: array<atomic<u32>>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.x;
    if (j >= p[0].x) { return; }
    atomicAdd(&od[p[0].w * p[0].y + jd[2u * j]], 1u);
}
"#;

/// [`MANY_CLEAR`]'s third: each expert's first block, the blocks of the experts before it, one workgroup a thread an
/// expert (1024 at most). `p[0]`: the pairs, the blocks, the experts, the jobs a block.
pub(crate) const MANY_SCAN: &str = r#"
@group(0) @binding(6) var<storage, read_write> od: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> sums: array<u32, 1024>;

@compute @workgroup_size(1024)
fn main(@builtin(local_invocation_index) e: u32) {
    let bs = p[0].w;
    let at = bs * p[0].y;
    let ne = p[0].z;
    var nb = 0u;
    if (e < ne) { nb = (od[at + e] + bs - 1u) / bs; }
    // (an expert of few jobs: none of these blocks, its own in the second order)
    if (p[1].x > 0u && e < ne && od[at + e] <= p[1].x) { nb = 0u; }
    sums[e] = nb;
    workgroupBarrier();
    for (var st = 1u; st < 1024u; st *= 2u) {
        var v = sums[e];
        if (e >= st) { v += sums[e - st]; }
        workgroupBarrier();
        sums[e] = v;
        workgroupBarrier();
    }
    if (e < ne) { od[at + ne + e] = sums[e] - nb; }
}
"#;

/// [`MANY_CLEAR`]'s last: each pair's down job into its expert's blocks, and its gate and up jobs (`2 j`, `2 j + 1`)
/// into theirs, a thread a pair. `p[0]`: the pairs, the blocks, the experts.
pub(crate) const MANY_SCATTER: &str = r#"
@group(0) @binding(0) var<storage, read> jd: array<u32>;
@group(0) @binding(6) var<storage, read_write> og: array<u32>;
@group(0) @binding(7) var<storage, read_write> od: array<atomic<u32>>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let j = id.x;
    if (j >= p[0].x) { return; }
    let bs = p[0].w;
    let at = bs * p[0].y;
    let ne = p[0].z;
    let e = jd[2u * j];
    let pos = atomicAdd(&od[at + 2u * ne + e], 1u);
    let few = p[1].x;
    if (few > 0u && atomicLoad(&od[at + e]) <= few) {
        atomicStore(&od[p[1].y + e * few + pos], j);
        og[p[1].z + 2u * e * few + pos] = 2u * j;
        og[p[1].z + (2u * e + 1u) * few + pos] = 2u * j + 1u;
        return;
    }
    let b = atomicLoad(&od[at + ne + e]) + pos / bs;
    let slot = pos % bs;
    atomicStore(&od[b * bs + slot], j);
    og[2u * b * bs + slot] = 2u * j;
    og[(2u * b + 1u) * bs + slot] = 2u * j + 1u;
}
"#;

/// A group's low-rank updates (a LoRA adapter's `B (A x)` beside some of its matrices), the first half ([`LORA_B`] the
/// second): job `j`'s `A x`, `low[j, r] = sum over c of a[s, r, c] * x[row, c]`, `s` the slot of the job's matrix
/// (`slot[jobs[2j]]`; `0xffffffff`, none: zeros) and `row` its input row (`jobs[2j + 1]`). With `p[0].w` set the input is
/// a SwiGLU computed as it is read, `silu(g) * u` of rows `2 row` and `2 row + 1` of `x` (a group's gate and up rows of
/// one hidden row), as the down projections' input transform reads it. A thread a (job, rank row): a job's sums are
/// its own whatever jobs are beside it, so a check's rows are their steps'. The tables are storage buffers. `p[0]`: k,
/// rank, jobs, pairs.
pub(crate) const LORA_A: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> slot: array<u32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(6) var<storage, read_write> low: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let k = p[0].x;
    let rank = p[0].y;
    let i = id.x + id.y * 16776960u;
    if (i >= p[0].z * rank) { return; }
    let j = i / rank;
    let s = slot[jobs[2u * j]];
    var acc = 0.0;
    if (s != 0xffffffffu) {
        let row = jobs[2u * j + 1u];
        let at = (s * rank + i % rank) * k;
        if (p[0].w == 0u) {
            for (var c = 0u; c < k; c++) { acc += a[at + c] * x[row * k + c]; }
        } else {
            for (var c = 0u; c < k; c++) {
                let g = x[2u * row * k + c];
                acc += a[at + c] * ((g / (1.0 + exp(-g))) * x[(2u * row + 1u) * k + c]);
            }
        }
    }
    low[i] = acc;
}
"#;

/// [`LORA_A`]'s second half: `y[j, c] += sum over r of b[s, c, r] * low[j, r]`, a thread an output of a job (a job
/// whose matrix has no update is left as it is). `p[0]`: n, rank, jobs.
pub(crate) const LORA_B: &str = r#"
@group(0) @binding(0) var<storage, read> low: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read> slot: array<u32>;
@group(0) @binding(3) var<storage, read> jobs: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = p[0].x;
    let rank = p[0].y;
    let i = id.x + id.y * 16776960u;
    if (i >= p[0].z * n) { return; }
    let j = i / n;
    let s = slot[jobs[2u * j]];
    if (s == 0xffffffffu) { return; }
    let at = (s * n + i % n) * rank;
    var acc = 0.0;
    for (var r = 0u; r < rank; r++) { acc += b[at + r] * low[j * rank + r]; }
    y[i] = y[i] + acc;
}
"#;
