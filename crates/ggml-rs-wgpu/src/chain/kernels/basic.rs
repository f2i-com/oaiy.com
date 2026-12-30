//! The norms, the residual adds, the gated activations, the copies and the draft's argmax: a language model's small ops.

pub(in crate::chain) const HEAD: &str = r#"
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;
"#;

/// `y = x / sqrt(mean(x^2) + eps) * w` over `p[0].x` elements (`p[0].y` the bits of `eps`), one workgroup.
pub(in crate::chain) const RMSNORM: &str = r#"
var<workgroup> part: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    let n = p[0].x;
    var s = 0.0;
    for (var i = li; i < n; i += 256u) { let v = x[i]; s += v * v; }
    part[li] = s;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if (li < stride) { part[li] += part[li + stride]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(part[0] / f32(n) + bitcast<f32>(p[0].y));
    for (var i = li; i < n; i += 256u) { y[i] = x[i] * inv * bitcast<f32>(w[i]); }
}
"#;

/// [`RMSNORM`] of row `wg.x + 65535 wg.y` of `x` (rows of `p[0].x`, `p[0].w` of them), every row with the same
/// weights `w`, or with `p[0].z` rows of them the row's `row % p[0].z` (a hyper-connection's streams).
pub(in crate::chain) const RMSNORM_ROWS: &str = r#"
var<workgroup> part: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n = p[0].x;
    let row = wg.x + wg.y * 65535u;
    if (row >= p[0].w) { return; }
    let at = row * n;
    var wrows = p[0].z;
    if (wrows == 0u) { wrows = 1u; }
    let wat = (row % wrows) * n;
    var s = 0.0;
    for (var i = li; i < n; i += 256u) { let v = x[at + i]; s += v * v; }
    part[li] = s;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride /= 2u) {
        if (li < stride) { part[li] += part[li + stride]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(part[0] / f32(n) + bitcast<f32>(p[0].y));
    for (var i = li; i < n; i += 256u) { y[at + i] = x[at + i] * inv * bitcast<f32>(w[wat + i]); }
}
"#;

/// [`RMSNORM_ROWS`] of rows a multiple of 4 long: vec4 loads, a thread's squares in four running sums (its loads in
/// flight together, where one sum waited on each load in turn). `p[0]`: n, the bits of eps, weight rows, rows.
pub(in crate::chain) const RMSNORM_ROWS4: &str = r#"
@group(0) @binding(0) var<storage, read> w4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y4: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;
var<workgroup> part: array<f32, 256>;
var<workgroup> lead: array<f32, 16>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n4 = p[0].x / 4u;
    let row = wg.x + wg.y * 65535u;
    if (row >= p[0].w) { return; }
    let at = row * n4;
    var wrows = p[0].z;
    if (wrows == 0u) { wrows = 1u; }
    let wat = (row % wrows) * n4;
    var s = vec4<f32>(0.0);
    for (var i = li; i < n4; i += 256u) { let v = x4[at + i]; s += v * v; }
    part[li] = s.x + s.y + s.z + s.w;
    workgroupBarrier();
    // the threads' sums in sixteens, then the sixteens by one thread: three barriers, where a tree of halvings took
    // eight (a Flash-Next reply has 16,000 of these norms, 4 us each with the tree). Every thread adding the
    // sixteens for itself was 4,096 reads a row: a prompt's rows by the thousand were the slower for it (the 27B's
    // 15.6K tokens 7.0 to 7.6 s where 6.3 to 6.5).
    if (li < 16u) {
        var t = 0.0;
        for (var j = 0u; j < 16u; j++) { t += part[li * 16u + j]; }
        lead[li] = t;
    }
    workgroupBarrier();
    if (li == 0u) {
        var total = 0.0;
        for (var j = 0u; j < 16u; j++) { total += lead[j]; }
        lead[0] = total;
    }
    workgroupBarrier();
    let inv = 1.0 / sqrt(lead[0] / f32(p[0].x) + bitcast<f32>(p[0].y));
    for (var i = li; i < n4; i += 256u) { y4[at + i] = x4[at + i] * inv * w4[wat + i]; }
}
"#;

/// [`RMSNORM_ROWS4`] for 32-lane subgroup devices: reduces across each warp via `subgroupAdd` and
/// combines the 8 warps with a single `workgroupBarrier()` (down from 3 barriers).
pub(in crate::chain) const RMSNORM_ROWS4_SG: &str = r#"
@group(0) @binding(0) var<storage, read> w4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y4: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;
var<workgroup> wpart: array<f32, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_id) sgi: u32) {
    let n4 = p[0].x / 4u;
    let row = wg.x + wg.y * 65535u;
    if (row >= p[0].w) { return; }
    let at = row * n4;
    var wrows = p[0].z;
    if (wrows == 0u) { wrows = 1u; }
    let wat = (row % wrows) * n4;
    var s = vec4<f32>(0.0);
    for (var i = li; i < n4; i += 256u) { let v = x4[at + i]; s += v * v; }
    let ws = subgroupAdd(s.x + s.y + s.z + s.w);
    if (lane == 0u) { wpart[sgi] = ws; }
    workgroupBarrier();
    let total = ((wpart[0] + wpart[1]) + (wpart[2] + wpart[3])) + ((wpart[4] + wpart[5]) + (wpart[6] + wpart[7]));
    let inv = 1.0 / sqrt(total / f32(p[0].x) + bitcast<f32>(p[0].y));
    for (var i = li; i < n4; i += 256u) { y4[at + i] = x4[at + i] * inv * w4[wat + i]; }
}
"#;

/// [`RMSNORM_ROWS4`] for rows of at most `lanes` vec4s (8 to 128, a power of two): 256 / `lanes` rows a workgroup, a
/// thread a vec4, where RMSNORM_ROWS4's workgroup a row left all but a row's threads idle through its barriers (a
/// head's norm, 32 vec4s a row: Qwen Image 2.1's queries' and keys', 132,000 rows a block, 8.3 ms where 1.1 on an
/// NVIDIA A2). Its sums are RMSNORM_ROWS4's, in sixteens then theirs in turn: the same bits on the A2, and a few
/// ulps apart on an RTX 5090 under Windows' Vulkan, where the row's scale (worked out once and shared) rounds
/// otherwise.
pub(in crate::chain) fn rmsnorm_narrow4(lanes: usize) -> String {
    assert!(lanes.is_power_of_two() && (8..=128).contains(&lanes), "a narrow norm's {lanes} lanes");
    r#"@group(0) @binding(0) var<storage, read> w4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y4: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;
// a row's lanes, the rows a workgroup, and a row's sixteens of lanes
const L: u32 = LANES_Nu;
const RPW: u32 = ROWS_Nu;
const GROUPS: u32 = GROUPS_Nu;
var<workgroup> part: array<f32, 256>;
var<workgroup> invs: array<f32, ROWS_N>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n4 = p[0].x / 4u;
    let r = li / L;
    let i = li % L;
    let row = (wg.x + wg.y * 65535u) * RPW + r;
    let live = row < p[0].w && i < n4;
    let at = row * n4;
    var wrows = p[0].z;
    if (wrows == 0u) { wrows = 1u; }
    let wat = (row % wrows) * n4;
    // (the square summed into a vector as RMSNORM_ROWS4 sums it, rounded before the vector's sum: a square fused into
    // that sum's adds rounds otherwise)
    var s = vec4<f32>(0.0);
    if (live) {
        let v = x4[at + i];
        s += v * v;
    }
    part[li] = s.x + s.y + s.z + s.w;
    workgroupBarrier();
    if (i == 0u) {
        var total = 0.0;
        for (var g = 0u; g < GROUPS; g++) {
            var t = 0.0;
            for (var j = 0u; j < min(16u, L); j++) { t += part[r * L + g * 16u + j]; }
            total += t;
        }
        invs[r] = 1.0 / sqrt(total / f32(p[0].x) + bitcast<f32>(p[0].y));
    }
    workgroupBarrier();
    let inv = invs[r];
    if (live) {
        y4[at + i] = x4[at + i] * inv * w4[wat + i];
    }
}
"#
    .replace("LANES_N", &lanes.to_string())
    .replace("ROWS_N", &(256 / lanes).to_string())
    .replace("GROUPS_N", &lanes.div_ceil(16).to_string())
}

/// Subgroup-reduced [`rmsnorm_narrow4`] for `lanes <= 32` (`head_dim <= 128`, 32-lane subgroup GPUs):
/// uses `subgroupShuffleXor` / `subgroupAdd` with ZERO `workgroupBarrier()`s and ZERO workgroup shared memory.
pub(in crate::chain) fn rmsnorm_narrow4_sg(lanes: usize) -> String {
    assert!(matches!(lanes, 8 | 16 | 32), "subgroup narrow norm takes 8, 16 or 32 lanes, got {lanes}");
    let reduce = match lanes {
        8 => "    sq += subgroupShuffleXor(sq, 1u);\n    sq += subgroupShuffleXor(sq, 2u);\n    sq += subgroupShuffleXor(sq, 4u);",
        16 => "    sq += subgroupShuffleXor(sq, 1u);\n    sq += subgroupShuffleXor(sq, 2u);\n    sq += subgroupShuffleXor(sq, 4u);\n    sq += subgroupShuffleXor(sq, 8u);",
        32 => "    sq = subgroupAdd(sq);",
        _ => unreachable!(),
    };
    r#"@group(0) @binding(0) var<storage, read> w4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y4: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;
const L: u32 = LANES_Nu;
const RPW: u32 = ROWS_Nu;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n4 = p[0].x / 4u;
    let r = li / L;
    let i = li % L;
    let row = (wg.x + wg.y * 65535u) * RPW + r;
    let live = row < p[0].w && i < n4;
    let at = row * n4;
    var wrows = p[0].z;
    if (wrows == 0u) { wrows = 1u; }
    let wat = (row % wrows) * n4;
    var s = vec4<f32>(0.0);
    if (live) {
        let v = x4[at + i];
        s += v * v;
    }
    var sq = s.x + s.y + s.z + s.w;
REDUCE_BODY
    let inv = 1.0 / sqrt(sq / f32(p[0].x) + bitcast<f32>(p[0].y));
    if (live) {
        y4[at + i] = x4[at + i] * inv * w4[wat + i];
    }
}
"#
    .replace("LANES_N", &lanes.to_string())
    .replace("ROWS_N", &(256 / lanes).to_string())
    .replace("REDUCE_BODY", reduce)
}

/// [`ADD_RMSNORM_ROWS4`] for 32-lane subgroup devices: reduces across each warp via `subgroupAdd` and
/// combines the 8 warps with a single `workgroupBarrier()` (down from 3 barriers).
pub(in crate::chain) const ADD_RMSNORM_ROWS4_SG: &str = r#"
@group(0) @binding(0) var<storage, read> yv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w4: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> x4: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;
var<workgroup> wpart: array<f32, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_id) sgi: u32) {
    let n4 = p[0].x / 4u;
    let row = wg.x + wg.y * 65535u;
    if (row >= p[0].z) { return; }
    let at = row * n4;
    var s = vec4<f32>(0.0);
    for (var i = li; i < n4; i += 256u) {
        let v = x4[at + i] + yv[at + i];
        x4[at + i] = v;
        s += v * v;
    }
    let ws = subgroupAdd(s.x + s.y + s.z + s.w);
    if (lane == 0u) { wpart[sgi] = ws; }
    workgroupBarrier();
    let total = ((wpart[0] + wpart[1]) + (wpart[2] + wpart[3])) + ((wpart[4] + wpart[5]) + (wpart[6] + wpart[7]));
    let inv = 1.0 / sqrt(total / f32(p[0].x) + bitcast<f32>(p[0].y));
    for (var i = li; i < n4; i += 256u) { out[at + i] = x4[at + i] * inv * w4[i]; }
}
"#;

/// Fused `x[r, s] += post[r, s] * y[r]` and per-stream RMSNorm `out[r, s] = rmsnorm(x[r, s], eps) * w[s]`
/// for rows a multiple of 4 wide on 32-lane subgroup GPUs (`p[0]`: `d`, `eps.to_bits()`, `streams`, `rows * streams`).
pub(in crate::chain) const STREAM_APPLY_RMSNORM_SG: &str = r#"
@group(0) @binding(0) var<storage, read> y4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> post: array<f32>;
@group(0) @binding(2) var<storage, read> w4: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> x4: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;
var<workgroup> wpart: array<f32, 8>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_id) sgi: u32) {
    let n4 = p[0].x / 4u;
    let streams = p[0].z;
    let row = wg.x + wg.y * 65535u;
    if (row >= p[0].w) { return; }
    let r = row / streams;
    let st = row % streams;
    let scale = post[row];
    let at = row * n4;
    let yat = r * n4;
    let wat = st * n4;
    var s = vec4<f32>(0.0);
    for (var i = li; i < n4; i += 256u) {
        let v = x4[at + i] + scale * y4[yat + i];
        x4[at + i] = v;
        s += v * v;
    }
    let ws = subgroupAdd(s.x + s.y + s.z + s.w);
    if (lane == 0u) { wpart[sgi] = ws; }
    workgroupBarrier();
    let total = ((wpart[0] + wpart[1]) + (wpart[2] + wpart[3])) + ((wpart[4] + wpart[5]) + (wpart[6] + wpart[7]));
    let inv = 1.0 / sqrt(total / f32(p[0].x) + bitcast<f32>(p[0].y));
    for (var i = li; i < n4; i += 256u) { out[at + i] = x4[at + i] * inv * w4[wat + i]; }
}
"#;

/// `x += y`, then each row of `x` RMS-normed into `out` with `w` (`[n]`, one for every row), rows a multiple of 4
/// long: a residual's add and the next norm in one dispatch. `p[0]`: n, the bits of eps.
pub(in crate::chain) const ADD_RMSNORM_ROWS4: &str = r#"
@group(0) @binding(0) var<storage, read> yv: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> w4: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> x4: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> out: array<vec4<f32>>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;
var<workgroup> part: array<f32, 256>;
var<workgroup> lead: array<f32, 16>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n4 = p[0].x / 4u;
    let row = wg.x + wg.y * 65535u;
    if (row >= p[0].z) { return; }
    let at = row * n4;
    var s = vec4<f32>(0.0);
    for (var i = li; i < n4; i += 256u) {
        let v = x4[at + i] + yv[at + i];
        x4[at + i] = v;
        s += v * v;
    }
    part[li] = s.x + s.y + s.z + s.w;
    workgroupBarrier();
    // the threads' sums in sixteens, then the sixteens by one thread: three barriers, where a tree of halvings took
    // eight (a Flash-Next reply has 16,000 of these norms, 4 us each with the tree). Every thread adding the
    // sixteens for itself was 4,096 reads a row: a prompt's rows by the thousand were the slower for it (the 27B's
    // 15.6K tokens 7.0 to 7.6 s where 6.3 to 6.5).
    if (li < 16u) {
        var t = 0.0;
        for (var j = 0u; j < 16u; j++) { t += part[li * 16u + j]; }
        lead[li] = t;
    }
    workgroupBarrier();
    if (li == 0u) {
        var total = 0.0;
        for (var j = 0u; j < 16u; j++) { total += lead[j]; }
        lead[0] = total;
    }
    workgroupBarrier();
    let inv = 1.0 / sqrt(lead[0] / f32(p[0].x) + bitcast<f32>(p[0].y));
    for (var i = li; i < n4; i += 256u) { out[at + i] = x4[at + i] * inv * w4[i]; }
}
"#;

/// `y[i] += w[p[0].y] * x[i]` for `i < p[0].x`: a weighted sum's term, its weight read from the device.
pub(in crate::chain) const AXPY_AT: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    if (i < p[0].x) { y[i] = y[i] + bitcast<f32>(w[p[0].y]) * x[i]; }
}
"#;

/// `y += x` over `p[0].x` elements.
pub(in crate::chain) const ADD: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    if (i < p[0].x) { y[i] = y[i] + x[i]; }
}
"#;

/// Inkling-2 cross-pass gated control blend over `p[0].x` elements:
/// `out[i] = (1.0 - tanh(forget[i])) * cur[p[0].y + i] + tanh(gain[i]) * msg[p[0].z + i]`.
pub(in crate::chain) const CONTROL_BLEND: &str = r#"
@group(0) @binding(0) var<storage, read> cur: array<f32>;
@group(0) @binding(1) var<storage, read> msg: array<f32>;
@group(0) @binding(2) var<storage, read> gain: array<f32>;
@group(0) @binding(3) var<storage, read> forget: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    if (i >= p[0].x) { return; }
    let g = tanh(clamp(gain[i], -20.0, 20.0));
    let f = tanh(clamp(forget[i], -20.0, 20.0));
    out[i] = (1.0 - f) * cur[p[0].y + i] + g * msg[p[0].z + i];
}
"#;

/// `y[r] = silu(x[r][..ff]) * x[r][ff..]` for each of `p[0].y` rows, `ff = p[0].x`.
pub(in crate::chain) const SILU_MUL_SPLIT: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    let ff = p[0].x;
    if (i < ff * p[0].y) {
        let r = i / ff;
        let j = i % ff;
        let g = x[r * 2u * ff + j];
        y[i] = (g / (1.0 + exp(-g))) * x[r * 2u * ff + ff + j];
    }
}
"#;

/// Vectorized `vec4<f32>` [`SILU_MUL_SPLIT`] on a 2D grid (`ff % 4 == 0`, `rows <= 65535`):
/// eliminates per-element integer division/modulo and widens loads/stores 4x. `p[0]`: `ff / 4`, `rows`.
pub(in crate::chain) const SILU_MUL_SPLIT4: &str = r#"
@group(0) @binding(0) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> y4: array<vec4<f32>>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let ff4 = p[0].x;
    let j = id.x;
    let r = id.y;
    if (j >= ff4 || r >= p[0].y) { return; }
    let g = x4[r * 2u * ff4 + j];
    y4[r * ff4 + j] = (g / (vec4<f32>(1.0) + exp(-g))) * x4[r * 2u * ff4 + ff4 + j];
}
"#;

/// Fused SwiGLU (`silu(x[..ff]) * x[ff..]`) writing directly into tiled FP16 `X_F16_TILED` layout
/// (`padded` rows a multiple of 128, `ff` a multiple of 32): each 256-thread workgroup covers 1 step
/// (32 columns = 8 `vec4`s) × 32 rows so every global store is a contiguous 2,048-byte coalesced write
/// and padding rows `rows..padded` are zeroed inline. `p[0]`: `[ff / 4, rows, padded, 0]`.
pub(in crate::chain) const SILU_MUL_SPLIT_X16_ROWS4: &str = r#"
@group(0) @binding(0) var<storage, read> x4: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> q2: array<vec2<u32>>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let ff4 = p[0].x;
    let rows = p[0].y;
    let padded = p[0].z;
    let dr = li >> 3u;
    let j4 = li & 7u;
    let r = wg.y * 32u + dr;
    let dst = (wg.x * padded + r) * 8u + j4;
    if (r >= rows) {
        q2[dst] = vec2<u32>(0u, 0u);
        return;
    }
    let j = wg.x * 8u + j4;
    let row_base = r * 2u * ff4;
    let g = x4[row_base + j];
    let v = (g / (vec4<f32>(1.0) + exp(-g))) * x4[row_base + ff4 + j];
    q2[dst] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
}
"#;

/// `y[r] = gelu_approx(x[r][..ff]) * x[r][ff..]` (the tanh approximation, as the CPU's) for each of `p[0].y` rows.
pub(in crate::chain) const GELU_MUL_SPLIT: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    let ff = p[0].x;
    if (i < ff * p[0].y) {
        let r = i / ff;
        let j = i % ff;
        let g = x[r * 2u * ff + j];
        let inner = 0.7978845608028654 * (g + 0.044715 * g * g * g);
        y[i] = 0.5 * g * (1.0 + tanh(clamp(inner, -15.0, 15.0))) * x[r * 2u * ff + ff + j];
    }
}
"#;

/// [`ChainRecorder::sample_top_k`]: one workgroup. The `k`-th largest logit is found exactly by a radix select over
/// the logits' order-preserving keys (a byte a pass, from the top: each pass's histogram of the keys that match what is
/// found so far, and the byte where the count from the top reaches what is still needed); the logits above it are
/// candidates, and of those equal to it the ones of the lowest indices (a scan of each thread's equals: a thread holds
/// a contiguous run of indices) up to `k`. Of the candidates, the one of the largest `logit / temperature + Gumbel
/// noise` is drawn (the first of equals): exactly a draw from their softmax at the temperature. The noise is a uniform
/// draw of the PCG hash of (seed, draw number, place, index). `p[0]`: from, n, k, temperature's bits; `p[1]`: seed, at.
pub(in crate::chain) const SAMPLE_TOP_K: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> draws: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> scan: array<u32, 256>;
var<workgroup> found: array<u32, 2>;
var<workgroup> bv: array<f32, 256>;
var<workgroup> bi: array<u32, 256>;

// larger float, larger key; NaN maps to 0u (below -inf) so it never beats finite logits
fn key(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return 0u;
    }
    return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
    let start = p[0].x;
    let n = p[0].y;
    let k = min(max(p[0].z, 1u), n);
    let temperature = bitcast<f32>(p[0].w);
    let seed = p[1].x;
    let at = p[1].y;
    let draw = bitcast<u32>(draws[0]);
    let per = (n + 255u) / 256u;
    let lo = min(t * per, n);
    let hi = min(lo + per, n);
    // the k-th largest key, a byte at a time from the top
    var prefix = 0u;
    var mask = 0u;
    var need = k;
    for (var round = 0u; round < 4u; round++) {
        let sh = 24u - 8u * round;
        atomicStore(&hist[t], 0u);
        workgroupBarrier();
        for (var i = lo; i < hi; i++) {
            let kk = key(x[start + i]);
            if ((kk & mask) == prefix) {
                atomicAdd(&hist[(kk >> sh) & 255u], 1u);
            }
        }
        workgroupBarrier();
        if (t == 0u) {
            var acc = 0u;
            var b = 255u;
            loop {
                let c = atomicLoad(&hist[b]);
                if (acc + c >= need || b == 0u) {
                    break;
                }
                acc += c;
                b -= 1u;
            }
            found[0] = b;
            found[1] = need - acc;
        }
        workgroupBarrier();
        prefix |= found[0] << sh;
        mask |= 255u << sh;
        need = found[1];
        workgroupBarrier();
    }
    // of the keys equal to the k-th largest, `need` are taken: those of the lowest indices
    var eq = 0u;
    for (var i = lo; i < hi; i++) {
        if (key(x[start + i]) == prefix) {
            eq++;
        }
    }
    scan[t] = eq;
    workgroupBarrier();
    for (var off = 1u; off < 256u; off *= 2u) {
        var add = 0u;
        if (t >= off) {
            add = scan[t - off];
        }
        workgroupBarrier();
        scan[t] += add;
        workgroupBarrier();
    }
    var taken = scan[t] - eq;
    let greedy = temperature <= 0.0 || k == 1u;
    var best = -3.4e38;
    var bidx = 0xffffffffu;
    for (var i = lo; i < hi; i++) {
        let raw = x[start + i];
        let kk = key(raw);
        var candidate = kk > prefix;
        if (kk == prefix) {
            candidate = taken < need;
            taken++;
        }
        if (candidate) {
            let v = select(raw, bitcast<f32>(0xff800000u), kk == 0u);
            var s = v;
            if (!greedy) {
                let h = pcg(seed ^ pcg(draw ^ pcg(at ^ pcg(i))));
                let u = (f32(h >> 8u) + 0.5) / 16777216.0;
                s = v / temperature - log(-log(u));
            }
            if (s > best || bidx == 0xffffffffu) {
                best = s;
                bidx = i;
            }
        }
    }
    bv[t] = best;
    bi[t] = bidx;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (t < st) {
            let v2 = bv[t + st];
            let i2 = bi[t + st];
            if (i2 != 0xffffffffu && (bi[t] == 0xffffffffu || v2 > bv[t] || (v2 == bv[t] && i2 < bi[t]))) {
                bv[t] = v2;
                bi[t] = i2;
            }
        }
        workgroupBarrier();
    }
    if (t == 0u) {
        out[at] = bitcast<f32>(bi[0]);
    }
}
"#;

/// [`ChainRecorder::argmax_rows`]'s first pass over rows of `p[0].x` logits (a row a line of the grid's second axis):
/// a workgroup 4,096 of a row's, a thread 16 (its largest, the first of equals, and the sum of exponentials against it
/// as it goes), then the threads' combined, the lower index of equals taken; row `r`'s workgroup `g`'s largest, its
/// index in the row (as bits) and its sum to `parts[4 (r p[0].y + g)..]` (`p[0].y` the workgroups a row).
///
/// One workgroup took them all at first, 970 of a vocabulary's 248,320 a thread one after another with an
/// exponential each: 160 us a draft, a sixth of what a draft costs.
pub(in crate::chain) const ARGMAX_SOFTMAX_PARTS: &str = r#"
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(6) var<storage, read_write> parts: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> mv: array<f32, 256>;
var<workgroup> mi: array<u32, 256>;
var<workgroup> ms: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let n = p[0].x;
    let row = wg.y;
    var m = -3.4e38;
    var idx = 0xffffffffu;
    var s = 0.0;
    for (var j = 0u; j < 16u; j++) {
        let i = wg.x * 4096u + j * 256u + t;
        if (i < n) {
            let v = x[row * n + i];
            if ((bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u) {
                continue;
            }
            if (idx == 0xffffffffu) {
                m = v;
                idx = i;
                s = 1.0;
            } else if (v > m) {
                s = s * exp(m - v) + 1.0;
                m = v;
                idx = i;
            } else if (v == m) {
                s += 1.0;
            } else {
                s += exp(v - m);
            }
        }
    }
    mv[t] = m;
    mi[t] = idx;
    ms[t] = s;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (t < st) {
            let i1 = mi[t];
            let i2 = mi[t + st];
            if (i2 != 0xffffffffu) {
                let m2 = mv[t + st];
                let s2 = ms[t + st];
                if (i1 == 0xffffffffu) {
                    mv[t] = m2;
                    mi[t] = i2;
                    ms[t] = s2;
                } else {
                    let m1 = mv[t];
                    let s1 = ms[t];
                    if (m2 > m1) {
                        mv[t] = m2;
                        mi[t] = i2;
                        ms[t] = s1 * exp(m1 - m2) + s2;
                    } else if (m2 == m1) {
                        mi[t] = min(i1, i2);
                        ms[t] = s1 + s2;
                    } else {
                        ms[t] = s1 + s2 * exp(m2 - m1);
                    }
                }
            }
        }
        workgroupBarrier();
    }
    if (t == 0u) {
        let at = 4u * (row * p[0].y + wg.x);
        parts[at] = mv[0];
        parts[at + 1u] = bitcast<f32>(mi[0]);
        parts[at + 2u] = ms[0];
    }
}
"#;

/// [`ChainRecorder::argmax_rows`]'s second pass: a row's `p[0].x` parts ([`ARGMAX_SOFTMAX_PARTS`]'s) combined the same
/// way, a workgroup a row `r`: the largest's index (as bits), the largest and the sum to `out[4 r..]`.
pub(in crate::chain) const ARGMAX_SOFTMAX: &str = r#"
@group(0) @binding(0) var<storage, read> parts: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> mv: array<f32, 256>;
var<workgroup> mi: array<u32, 256>;
var<workgroup> ms: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let count = p[0].x;
    let row = wg.x;
    var m = -3.4e38;
    var idx = 0xffffffffu;
    var s = 0.0;
    for (var g = t; g < count; g += 256u) {
        let at = 4u * (row * count + g);
        let i2 = bitcast<u32>(parts[at + 1u]);
        if (i2 == 0xffffffffu) {
            continue;
        }
        let m2 = parts[at];
        let s2 = parts[at + 2u];
        if (idx == 0xffffffffu) {
            m = m2;
            idx = i2;
            s = s2;
        } else if (m2 > m) {
            s = s * exp(m - m2) + s2;
            m = m2;
            idx = i2;
        } else if (m2 == m) {
            s += s2;
            idx = min(idx, i2);
        } else {
            s += s2 * exp(m2 - m);
        }
    }
    mv[t] = m;
    mi[t] = idx;
    ms[t] = s;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (t < st) {
            let i1 = mi[t];
            let i2 = mi[t + st];
            if (i2 != 0xffffffffu) {
                let m2 = mv[t + st];
                let s2 = ms[t + st];
                if (i1 == 0xffffffffu) {
                    mv[t] = m2;
                    mi[t] = i2;
                    ms[t] = s2;
                } else {
                    let m1 = mv[t];
                    let s1 = ms[t];
                    if (m2 > m1) {
                        mv[t] = m2;
                        mi[t] = i2;
                        ms[t] = s1 * exp(m1 - m2) + s2;
                    } else if (m2 == m1) {
                        mi[t] = min(i1, i2);
                        ms[t] = s1 + s2;
                    } else {
                        ms[t] = s1 + s2 * exp(m2 - m1);
                    }
                }
            }
        }
        workgroupBarrier();
    }
    if (t == 0u) {
        if (mi[0] == 0xffffffffu) {
            out[4u * row] = bitcast<f32>(0u);
            out[4u * row + 1u] = mv[0];
            out[4u * row + 2u] = 0.0;
        } else {
            out[4u * row] = bitcast<f32>(mi[0]);
            out[4u * row + 1u] = mv[0];
            out[4u * row + 2u] = ms[0];
        }
    }
}
"#;

/// `y[p[0].y + i] = x[p[0].z + i]` for `i < p[0].x`.
pub(in crate::chain) const COPY: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    if (i < p[0].x) { y[p[0].y + i] = x[p[0].z + i]; }
}
"#;

/// `y[r * p[1].x + p[0].y + i] = bf16(x[r * p[1].y + p[0].z + i])` for `i < p[0].x` of each of `p[0].w` rows: columns
/// of each row copied, rounded to bf16 (to nearest even at bit 16, as the host's `to_bf16` of a number).
pub(in crate::chain) const COPY_COLS_BF16: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let width = p[0].x;
    let i = id.x + id.y * 16776960u;
    if (i < width * p[0].w) {
        let r = i / width;
        let b = bitcast<u32>(x[r * p[1].y + p[0].z + i % width]);
        y[r * p[1].x + p[0].y + i % width] = bitcast<f32>((b + 0x7fffu + ((b >> 16u) & 1u)) & 0xffff0000u);
    }
}
"#;

/// `y[r * p[0].x + i] = x[r * p[0].z + p[0].w + i]` for `r < p[0].y` rows of `p[0].x`: columns of each row.
pub(in crate::chain) const COPY_COLS: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let width = p[0].x;
    let i = id.x + id.y * 16776960u;
    if (i < width * p[0].y) { y[i] = x[(i / width) * p[0].z + p[0].w + i % width]; }
}
"#;

/// `y[i] = gelu(x[i])` for `i < p[0].x`, the tanh approximation (as [`GELU_MUL_SPLIT`]'s).
/// [`GELU`] exactly: `x (1 + erf(x / sqrt 2)) / 2`, erf as Abramowitz and Stegun's 7.1.26 (within 1.5e-7).
pub(in crate::chain) const GELU_ERF: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    if (i < p[0].x) {
        let g = x[i];
        let z = abs(g) * 0.7071067811865476;
        let t = 1.0 / (1.0 + 0.3275911 * z);
        let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        let erf = sign(g) * (1.0 - poly * exp(-z * z));
        y[i] = 0.5 * g * (1.0 + erf);
    }
}
"#;

pub(in crate::chain) const QUICK_GELU: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    if (i < p[0].x) {
        let g = x[i];
        y[i] = g / (1.0 + exp(-1.702 * g));
    }
}
"#;

/// Pass 1 of SAM 2D decomposed relative-position attention: computes unscaled dot products
/// `bias_h[(local_bh * hw + q) * h + ky] = dot(Q[b, q, head], rel_h[qy + (h - 1) - ky])` and
/// `bias_w[(local_bh * hw + q) * w + kx] = dot(Q[b, q, head], rel_w[qx + (w - 1) - kx])`.
/// `head_dim` is 64 (`SAM ViT-B/L/H`). `p[0]`: (h, w, heads, bh_start), `p[1]`: (chunk_bh, 0, 0, 0).
pub(in crate::chain) const SAM_REL_BIAS_64: &str = r#"
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> rel_h: array<f32>;
@group(0) @binding(2) var<storage, read> rel_w: array<f32>;
@group(0) @binding(6) var<storage, read_write> bias_h: array<f32>;
@group(0) @binding(7) var<storage, read_write> bias_w: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let h = p[0].x;
    let w = p[0].y;
    let heads = p[0].z;
    let bh_start = p[0].w;
    let chunk_bh = p[1].x;
    let hw = h * w;
    let stride = h + w;
    let total = chunk_bh * hw * stride;
    let idx = id.x + id.y * (65535u * 64u);
    if (idx >= total) { return; }
    let local_bh = idx / (hw * stride);
    let rem = idx - local_bh * (hw * stride);
    let q_idx = rem / stride;
    let axis = rem - q_idx * stride;
    let bh = bh_start + local_bh;
    let b = bh / heads;
    let head = bh - b * heads;
    let q_base = ((b * hw + q_idx) * 3u * heads + head) * 64u;
    var acc = 0.0;
    if (axis < h) {
        let qy = q_idx / w;
        let r_base = (qy + h - 1u - axis) * 64u;
        for (var d = 0u; d < 64u; d++) {
            acc += qkv[q_base + d] * rel_h[r_base + d];
        }
        bias_h[(local_bh * hw + q_idx) * h + axis] = acc;
    } else {
        let kx = axis - h;
        let qx = q_idx % w;
        let r_base = (qx + w - 1u - kx) * 64u;
        for (var d = 0u; d < 64u; d++) {
            acc += qkv[q_base + d] * rel_w[r_base + d];
        }
        bias_w[(local_bh * hw + q_idx) * w + kx] = acc;
    }
}
"#;

/// Pass 2 of SAM 2D decomposed relative-position attention (`head_dim = 64`): online softmax over
/// tiles of 32 keys with 8 KB shared memory (`kv_tile` reused for K then V).
/// `p[0]`: (h, w, heads, bh_start), `p[1]`: (bitcast<u32>(scale), 0, 0, 0).
pub(in crate::chain) const SAM_REL_ATTN_64: &str = r#"
@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read> bias_h: array<f32>;
@group(0) @binding(2) var<storage, read> bias_w: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> kv_tile: array<vec4<f32>, 512>;

@compute @workgroup_size(32)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let h = p[0].x;
    let w = p[0].y;
    let heads = p[0].z;
    let bh_start = p[0].w;
    let scale = bitcast<f32>(p[1].x);
    let hw = h * w;
    let local_bh = wg.y;
    let bh = bh_start + local_bh;
    let b = bh / heads;
    let head = bh - b * heads;
    let q_idx = wg.x * 32u + tid;
    let valid_q = q_idx < hw;

    var q_reg: array<vec4<f32>, 16>;
    var acc: array<vec4<f32>, 16>;
    for (var c = 0u; c < 16u; c++) {
        acc[c] = vec4<f32>(0.0);
        q_reg[c] = vec4<f32>(0.0);
    }
    if (valid_q) {
        let qb = ((b * hw + q_idx) * 3u * heads + head) * 64u;
        for (var c = 0u; c < 16u; c++) {
            let d = qb + c * 4u;
            q_reg[c] = vec4<f32>(qkv[d], qkv[d + 1u], qkv[d + 2u], qkv[d + 3u]);
        }
    }

    let bh_off = (local_bh * hw + q_idx) * h;
    let bw_off = (local_bh * hw + q_idx) * w;
    var m = bitcast<f32>(0xff800000u);
    var l = 0.0;
    var scores: array<f32, 32>;

    for (var k_base = 0u; k_base < hw; k_base += 32u) {
        let k_load = k_base + tid;
        if (k_load < hw) {
            let kb = (((b * hw + k_load) * 3u + 1u) * heads + head) * 64u;
            for (var c = 0u; c < 16u; c++) {
                let d = kb + c * 4u;
                kv_tile[tid * 16u + c] = vec4<f32>(qkv[d], qkv[d + 1u], qkv[d + 2u], qkv[d + 3u]);
            }
        }
        workgroupBarrier();
        let tile_n = min(32u, hw - k_base);
        if (valid_q) {
            var m_tile = bitcast<f32>(0xff800000u);
            for (var t = 0u; t < tile_n; t++) {
                var s = 0.0;
                let tb = t * 16u;
                for (var c = 0u; c < 16u; c++) {
                    s += dot(q_reg[c], kv_tile[tb + c]);
                }
                let ki = k_base + t;
                let ky = ki / w;
                let kx = ki - ky * w;
                s = s * scale + bias_h[bh_off + ky] + bias_w[bw_off + kx];
                scores[t] = s;
                m_tile = max(m_tile, s);
            }
            let m_new = max(m, m_tile);
            let alpha = select(0.0, exp(m - m_new), l > 0.0);
            l *= alpha;
            for (var c = 0u; c < 16u; c++) {
                acc[c] *= alpha;
            }
            for (var t = 0u; t < tile_n; t++) {
                let pr = exp(scores[t] - m_new);
                scores[t] = pr;
                l += pr;
            }
            m = m_new;
        }
        workgroupBarrier();
        if (k_load < hw) {
            let vb = (((b * hw + k_load) * 3u + 2u) * heads + head) * 64u;
            for (var c = 0u; c < 16u; c++) {
                let d = vb + c * 4u;
                kv_tile[tid * 16u + c] = vec4<f32>(qkv[d], qkv[d + 1u], qkv[d + 2u], qkv[d + 3u]);
            }
        }
        workgroupBarrier();
        if (valid_q) {
            for (var t = 0u; t < tile_n; t++) {
                let pr = scores[t];
                let tb = t * 16u;
                for (var c = 0u; c < 16u; c++) {
                    acc[c] += pr * kv_tile[tb + c];
                }
            }
        }
        workgroupBarrier();
    }

    if (valid_q) {
        let inv = select(0.0, 1.0 / l, l > 0.0);
        let ob = ((b * hw + q_idx) * heads + head) * 64u;
        for (var c = 0u; c < 16u; c++) {
            let v = acc[c] * inv;
            let d = ob + c * 4u;
            out[d] = v.x;
            out[d + 1u] = v.y;
            out[d + 2u] = v.z;
            out[d + 3u] = v.w;
        }
    }
}
"#;

pub(in crate::chain) const GELU: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    if (i < p[0].x) {
        let g = x[i];
        let inner = 0.7978845608028654 * (g + 0.044715 * g * g * g);
        y[i] = 0.5 * g * (1.0 + tanh(clamp(inner, -15.0, 15.0)));
    }
}
"#;

/// [`GELU`] without a tanh: `x (1 + tanh(u)) / 2` is `x / (1 + e^(-2u))`.
pub(in crate::chain) const GELU_LOGISTIC: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    if (i < p[0].x) {
        let g = x[i];
        let inner = 0.7978845608028654 * (g + 0.044715 * g * g * g);
        y[i] = g / (1.0 + exp(clamp(-2.0 * inner, -80.0, 80.0)));
    }
}
"#;

/// `y[i] = w[i] * sigmoid(x[i])` for `i < p[0].x` (`w` the values, `x` the gate), as the CPU's mul_sigmoid.
pub(in crate::chain) const MUL_SIGMOID: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    if (i < p[0].x) { y[i] = bitcast<f32>(w[i]) * (1.0 / (1.0 + exp(-x[i]))); }
}
"#;

/// `y[i] = silu(w[i]) * x[i]` for `i < p[0].x` (`w` the gate, `x` the up projection).
pub(in crate::chain) const SILU_MUL: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    if (i < p[0].x) {
        let g = bitcast<f32>(w[i]);
        y[i] = (g / (1.0 + exp(-g))) * x[i];
    }
}
"#;
