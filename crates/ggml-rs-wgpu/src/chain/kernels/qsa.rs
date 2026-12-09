//! QSA's kernels (Qwen3.8-Flash-Next's sparse attention): the pooled block keys, their scores, the selection, the mask and the attention over what was kept.

/// [`QSA_SCORES`] for `heads` index heads (1 to 8) of a width a multiple of 4: each block's pooled key read once, a
/// vec4 at a time, for every head's sum (a sum a load a head: a prompt's chunk of 512 over 3,584 blocks, 4 heads of
/// 128, 8 ms a layer).
pub(in crate::chain) fn qsa_scores4(heads: usize) -> String {
    let each = |f: &dyn Fn(usize) -> String| (0..heads).map(f).collect::<String>();
    let total = (0..heads).map(|h| format!("max(a{h}.x + a{h}.y + a{h}.z + a{h}.w, 0.0)")).collect::<Vec<_>>().join(" + ");
    QSA_SCORES4
        .replace("HEADS", &heads.to_string())
        .replace("SUMS\n", &each(&|h| format!("        var a{h} = vec4<f32>(0.0);\n")))
        .replace("STEPS\n", &each(&|h| format!("            a{h} += qs[{h}u * d4 + i] * v;\n")))
        .replace("TOTAL", &total)
}

/// Subgroup-coalesced QSA block scores: 32 lanes collaborate per block `j` (`8` blocks per 256-thread workgroup),
/// issuing 100% coalesced `vec4<f32>` loads across `pooled[j * d4 + lane]` and tiling `rtile` query rows (1 or 4)
/// so prefill reads each pooled key once across `rtile` queries.
pub(in crate::chain) fn qsa_scores4_sg(heads: usize, rtile: usize) -> String {
    let mut body = String::new();
    for rt in 0..rtile {
        body.push_str(&format!("    let r{rt} = rbase + {rt}u;\n"));
        body.push_str(&format!("    let vis{rt} = r{rt} < rows && j < (first + r{rt} + 1u) / ratio;\n"));
        for h in 0..heads {
            body.push_str(&format!("    var d{rt}_{h} = 0.0;\n"));
        }
    }
    let any_vis = (0..rtile).map(|rt| format!("vis{rt}")).collect::<Vec<_>>().join(" || ");
    body.push_str(&format!("    if ({any_vis}) {{\n"));
    body.push_str("        for (var i = lane; i < d4; i += 32u) {\n");
    body.push_str("            let v = pooled[j * d4 + i];\n");
    for rt in 0..rtile {
        for h in 0..heads {
            body.push_str(&format!("            d{rt}_{h} += dot(qs[({rt}u * {heads}u + {h}u) * d4 + i], v);\n"));
        }
    }
    body.push_str("        }\n");
    body.push_str("    }\n");
    for rt in 0..rtile {
        for h in 0..heads {
            body.push_str(&format!("    let s{rt}_{h} = subgroupAdd(d{rt}_{h});\n"));
        }
        let sum_expr = (0..heads).map(|h| format!("max(s{rt}_{h}, 0.0)")).collect::<Vec<_>>().join(" + ");
        body.push_str(&format!(
            "    if (lane == 0u && r{rt} < rows) {{ scores[r{rt} * nb + j] = select(neg_inf, ({sum_expr}) * scale, vis{rt}); }}\n"
        ));
    }
    let qs_cap = rtile * heads * 64;
    QSA_SCORES4_SG
        .replace("HEADS", &heads.to_string())
        .replace("RTILE", &rtile.to_string())
        .replace("QSCAP", &qs_cap.to_string())
        .replace("BODY\n", &body)
}

pub(in crate::chain) const QSA_SCORES4_SG: &str = r#"
@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> pooled: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> scores: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> qs: array<vec4<f32>, QSCAP>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let rows = p[0].x;
    let d4 = p[0].z / 4u;
    let nb = p[0].w;
    let first = p[1].x;
    let ratio = p[1].y;
    let scale = bitcast<f32>(p[1].z);
    let rbase = wg.y * RTILEu;
    let hd4 = HEADSu * d4;
    let rcount = min(RTILEu, rows - rbase);
    let total_q = rcount * hd4;
    for (var i = li; i < total_q; i += 256u) {
        qs[i] = q[rbase * hd4 + i];
    }
    workgroupBarrier();
    let sg = li / 32u;
    let lane = li % 32u;
    let j = wg.x * 8u + sg;
    if (j >= nb) { return; }
    let neg_inf = bitcast<f32>(0xff800000u);
BODY
}
"#;

pub(in crate::chain) const QSA_SCORES4: &str = r#"
@group(0) @binding(0) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> pooled: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> scores: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> qs: array<vec4<f32>, 512>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let d4 = p[0].z / 4u;
    let nb = p[0].w;
    let first = p[1].x;
    let ratio = p[1].y;
    let scale = bitcast<f32>(p[1].z);
    let r = wg.y;
    let hd4 = HEADSu * d4;
    for (var i = li; i < hd4; i += 256u) { qs[i] = q[r * hd4 + i]; }
    workgroupBarrier();
    let j = wg.x * 256u + li;
    if (j >= nb) { return; }
    var total = bitcast<f32>(0xff800000u);
    if (j < (first + r + 1u) / ratio) {
SUMS
        for (var i = 0u; i < d4; i++) {
            let v = pooled[j * d4 + i];
STEPS
        }
        total = (TOTAL) * scale;
    }
    scores[r * nb + j] = total;
}
"#;

/// QSA's kept blocks of each query (`list`: `keep` a query, ascending, its first `min(visible, keep)` its own) as a
/// bitmask (`mask`: `p[0].z` words a query), a thread a word: its blocks found in the list by bisection. `p[0]`: the
/// queries, keep, words a query, the first query's position; `p[1].x`: the positions a block.
pub(in crate::chain) const QSA_MASK: &str = r#"
@group(0) @binding(0) var<storage, read> list: array<u32>;
@group(0) @binding(6) var<storage, read_write> mask: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let rows = p[0].x;
    let keep = p[0].y;
    let mw = p[0].z;
    let first = p[0].w;
    let ratio = p[1].x;
    let i = id.x + id.y * 65535u * 256u;
    if (i >= rows * mw) { return; }
    let r = i / mw;
    let w = i % mw;
    let count = min((first + r + 1u) / ratio, keep);
    let base = r * keep;
    // the first kept block at or past 32 w
    var lo = 0u;
    var hi = count;
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (list[base + mid] < 32u * w) { lo = mid + 1u; } else { hi = mid; }
    }
    var bits = 0u;
    for (var j = lo; j < count; j++) {
        let b = list[base + j];
        if (b >= 32u * w + 32u) { break; }
        bits |= 1u << (b - 32u * w);
    }
    mask[i] = bits;
}
"#;

/// QSA's pooled block keys: `pooled[b, i]` the mean of `raw` rows `b ratio ..`, each `/ ratio` added in turn (as
/// `Backend::qsa_pool`), a workgroup a block. `p[0]`: blocks, ratio, d (at most 256).
pub(in crate::chain) const QSA_POOL: &str = r#"
@group(0) @binding(0) var<storage, read> raw: array<f32>;
@group(0) @binding(6) var<storage, read_write> pooled: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let blocks = p[0].x;
    let ratio = p[0].y;
    let d = p[0].z;
    let b = wg.x + wg.y * 65535u;
    if (b >= blocks || i >= d) { return; }
    var acc = 0.0;
    for (var c = 0u; c < ratio; c++) { acc += raw[(b * ratio + c) * d + i] / f32(ratio); }
    pooled[b * d + i] = acc;
}
"#;

/// Fused incremental QSA block key pooling + RMSNorm (`w`) + partial NeoX RoPE (`table`) for blocks
/// `[from_block, from_block + count)`. Matches `qsa_pool` -> `rmsnorm_rows` -> `rope_partial_rows`.
/// `p[0]`: from_block, count, ratio, d (<= 256); `p[1]`: rot (even, <= d), eps_bits.
pub(in crate::chain) const QSA_POOL_NORM_ROPE: &str = r#"
@group(0) @binding(0) var<storage, read> raw: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> table: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> tmp: array<f32, 256>;
var<workgroup> ss: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) i: u32) {
    let from_b = p[0].x;
    let count = p[0].y;
    let ratio = p[0].z;
    let d = p[0].w;
    let rot = p[1].x;
    let eps = bitcast<f32>(p[1].y);
    let idx = wg.x + wg.y * 65535u;
    if (idx >= count) { return; }
    let b = from_b + idx;
    var acc = 0.0;
    if (i < d) {
        for (var c = 0u; c < ratio; c++) {
            acc += raw[(b * ratio + c) * d + i] / f32(ratio);
        }
    }
    ss[i] = acc * acc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (i < s) { ss[i] += ss[i + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(ss[0] / f32(d) + eps);
    if (i < d) {
        tmp[i] = acc * inv * w[i];
    }
    workgroupBarrier();
    let half = rot / 2u;
    let base = b * d;
    if (i < half) {
        let tr = b * rot + 2u * i;
        let sn = table[tr];
        let cs = table[tr + 1u];
        let a = tmp[i];
        let bv = tmp[i + half];
        out[base + i] = a * cs - bv * sn;
        out[base + i + half] = a * sn + bv * cs;
    } else if (i >= rot && i < d) {
        out[base + i] = tmp[i];
    }
}
"#;

/// QSA's block scores, a thread a (block, query): `scale * sum over the heads of relu(q[r, h] . pooled[j])` for the
/// blocks the query sees whole, `-inf` past them. `p[0]`: rows, heads, d, nb; `p[1]`: first, ratio, scale.
pub(in crate::chain) const QSA_SCORES: &str = r#"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> pooled: array<f32>;
@group(0) @binding(6) var<storage, read_write> scores: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> qs: array<f32, 2048>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let heads = p[0].y;
    let d = p[0].z;
    let nb = p[0].w;
    let first = p[1].x;
    let ratio = p[1].y;
    let scale = bitcast<f32>(p[1].z);
    let r = wg.y;
    let hd = heads * d;
    for (var i = li; i < hd; i += 256u) { qs[i] = q[r * hd + i]; }
    workgroupBarrier();
    let j = wg.x * 256u + li;
    if (j >= nb) { return; }
    var total = bitcast<f32>(0xff800000u);
    if (j < (first + r + 1u) / ratio) {
        var sum = 0.0;
        for (var h = 0u; h < heads; h++) {
            var dot = 0.0;
            for (var i = 0u; i < d; i++) { dot += qs[h * d + i] * pooled[j * d + i]; }
            sum += max(dot, 0.0);
        }
        total = sum * scale;
    }
    scores[r * nb + j] = total;
}
"#;

/// QSA's selection, a workgroup a query: the blocks it sees whole sorted (bitonic, in the workgroup's memory) by score,
/// the larger first and the lower block of equals, the first `keep` marked and written in ascending order (all of them
/// where it sees no more). `p[0]`: rows, nb (at most 4096), first, ratio; `p[1]`: keep.
pub(in crate::chain) const QSA_SELECT: &str = r#"
@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(6) var<storage, read_write> list: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> keys: array<u32, 4096>;
var<workgroup> ids: array<u32, 4096>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let nb = p[0].y;
    let first = p[0].z;
    let ratio = p[0].w;
    let keep = p[1].x;
    let r = wg.x;
    let visible = min((first + r + 1u) / ratio, nb);
    let count = min(visible, keep);
    var n = 1u;
    while (n < visible) { n *= 2u; }
    // a larger score a larger key (positive scores' sign bit set, negative ones' bits flipped)
    for (var i = t; i < n; i += 256u) {
        if (i < visible) {
            let u = bitcast<u32>(scores[r * nb + i]);
            keys[i] = select(u | 0x80000000u, ~u, (u >> 31u) == 1u);
            ids[i] = i;
        } else {
            keys[i] = 0u;
            ids[i] = 0xffffffffu;
        }
    }
    workgroupBarrier();
    if (visible > keep) {
        for (var size = 2u; size <= n; size *= 2u) {
            for (var stride = size / 2u; stride > 0u; stride /= 2u) {
                for (var i = t; i < n / 2u; i += 256u) {
                    let a = 2u * stride * (i / stride) + i % stride;
                    let b = a + stride;
                    let ka = keys[a];
                    let kb = keys[b];
                    let ia = ids[a];
                    let ib = ids[b];
                    let before = ka > kb || (ka == kb && ia < ib);
                    if (before != ((a & size) == 0u)) {
                        keys[a] = kb;
                        keys[b] = ka;
                        ids[a] = ib;
                        ids[b] = ia;
                    }
                }
                workgroupBarrier();
            }
        }
    }
    // the kept blocks flagged (keys reused), then their places in ascending order (each thread's run of blocks
    // counted, the runs' counts summed in ids, reused)
    for (var i = t; i < visible; i += 256u) { keys[i] = 0u; }
    workgroupBarrier();
    for (var i = t; i < count; i += 256u) {
        if (visible > keep) { keys[ids[i]] = 1u; } else { keys[i] = 1u; }
    }
    workgroupBarrier();
    let per = (visible + 255u) / 256u;
    let lo = t * per;
    let hi = min(lo + per, visible);
    var mine = 0u;
    for (var i = lo; i < hi; i++) { mine += keys[i]; }
    ids[t] = mine;
    workgroupBarrier();
    if (t == 0u) {
        var at = 0u;
        for (var w = 0u; w < 256u; w++) {
            let c = ids[w];
            ids[w] = at;
            at += c;
        }
    }
    workgroupBarrier();
    var slot = ids[t];
    for (var i = lo; i < hi; i++) {
        if (keys[i] == 1u) {
            list[r * keep + slot] = i;
            slot += 1u;
        }
    }
}
"#;

/// [`QSA_SELECT`] for more blocks than a workgroup's memory holds to sort (past 4096: positions past 16,384 of 4), a
/// workgroup a query still, and the same blocks in the same order: nothing is sorted. The `keep`-th largest key is
/// found a bit at a time from the top (the largest value that `keep` keys or more are at least: 32 counts of the
/// blocks the query sees, each thread its own run of them), then every block above it is kept, and of the blocks
/// equal to it the lowest, as many as are still wanted; a thread writes its run's in ascending order from the count
/// of those kept before its run. Its memory is two counts a thread. `p[0]`: rows, nb, first, ratio; `p[1]`: keep.
///
/// Without it a prompt's rows past position 16,384, and every token decoded there, left the chained run for the
/// host's path: Flash-Next's 17,619-token prompt took 338 s where its first 15,792 tokens took 80.
pub(in crate::chain) const QSA_SELECT_WIDE: &str = r#"
@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(6) var<storage, read_write> list: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> part: array<u32, 256>;
var<workgroup> same: array<u32, 256>;
var<workgroup> found: array<u32, 2>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let nb = p[0].y;
    let first = p[0].z;
    let ratio = p[0].w;
    let keep = p[1].x;
    let r = wg.x;
    let visible = min((first + r + 1u) / ratio, nb);
    // each thread a run of the blocks the query sees, in order
    let per = (visible + 255u) / 256u;
    let lo = min(t * per, visible);
    let hi = min(lo + per, visible);
    if (visible > keep) {
        if (t == 0u) { found[0] = 0u; }
        workgroupBarrier();
        // a larger score a larger key (positive scores' sign bit set, negative ones' bits flipped)
        for (var bit = 32u; bit > 0u; bit--) {
            let wanted = found[0] | (1u << (bit - 1u));
            var mine = 0u;
            for (var i = lo; i < hi; i++) {
                let u = bitcast<u32>(scores[r * nb + i]);
                let key = select(u | 0x80000000u, ~u, (u >> 31u) == 1u);
                if (key >= wanted) { mine += 1u; }
            }
            part[t] = mine;
            workgroupBarrier();
            if (t == 0u) {
                var all = 0u;
                for (var w = 0u; w < 256u; w++) { all += part[w]; }
                if (all >= keep) { found[0] = wanted; }
            }
            workgroupBarrier();
        }
        let least = found[0];
        // the blocks above it and the blocks equal to it, a run; then how many of each come before a run, and how
        // many of the equals are still wanted
        var above = 0u;
        var equal = 0u;
        for (var i = lo; i < hi; i++) {
            let u = bitcast<u32>(scores[r * nb + i]);
            let key = select(u | 0x80000000u, ~u, (u >> 31u) == 1u);
            if (key > least) { above += 1u; } else if (key == least) { equal += 1u; }
        }
        part[t] = above;
        same[t] = equal;
        workgroupBarrier();
        if (t == 0u) {
            var a = 0u;
            var e = 0u;
            for (var w = 0u; w < 256u; w++) {
                let ca = part[w];
                let ce = same[w];
                part[w] = a;
                same[w] = e;
                a += ca;
                e += ce;
            }
            found[1] = keep - a;
        }
        workgroupBarrier();
        let wanted_equals = found[1];
        var before = same[t];
        var slot = part[t] + min(before, wanted_equals);
        for (var i = lo; i < hi; i++) {
            let u = bitcast<u32>(scores[r * nb + i]);
            let key = select(u | 0x80000000u, ~u, (u >> 31u) == 1u);
            if (key > least) {
                list[r * keep + slot] = i;
                slot += 1u;
            } else if (key == least) {
                if (before < wanted_equals) {
                    list[r * keep + slot] = i;
                    slot += 1u;
                }
                before += 1u;
            }
        }
    } else {
        // (it sees no more than are kept: all of them)
        for (var i = lo; i < hi; i++) { list[r * keep + i] = i; }
    }
}
"#;

/// [`QSA_SELECT`] for a step's query or a check's few, of few blocks (`p[0].y` at most [`QSA_RANKED`]): each block
/// placed by how many come before it (a larger score, or as large at a lower block) and kept where fewer than `keep`
/// do, where the sort took a round and a barrier for every stride of every size (36 for 256 blocks, 23 us a query's
/// selection at 4,096 positions). The same blocks, written the same way. It is the shorter wait and the more work
/// (every block against every other: 65,536 comparisons for 256 blocks, where the sort makes 4,600 exchanges), so a
/// prompt's hundreds of queries are sorted. `p` as [`QSA_SELECT`]'s.
pub(in crate::chain) const QSA_SELECT_RANKED: &str = r#"
@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(6) var<storage, read_write> list: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> keys: array<u32, 1024>;
var<workgroup> kept: array<u32, 1024>;
var<workgroup> runs: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let nb = p[0].y;
    let first = p[0].z;
    let ratio = p[0].w;
    let keep = p[1].x;
    let r = wg.x;
    let visible = min((first + r + 1u) / ratio, nb);
    // a larger score a larger key (positive scores' sign bit set, negative ones' bits flipped)
    for (var i = t; i < visible; i += 256u) {
        let u = bitcast<u32>(scores[r * nb + i]);
        keys[i] = select(u | 0x80000000u, ~u, (u >> 31u) == 1u);
    }
    workgroupBarrier();
    for (var i = t; i < visible; i += 256u) {
        var take = 1u;
        if (visible > keep) {
            let k = keys[i];
            var before = 0u;
            for (var j = 0u; j < visible; j++) {
                let o = keys[j];
                before += select(0u, 1u, o > k || (o == k && j < i));
            }
            take = select(0u, 1u, before < keep);
        }
        kept[i] = take;
    }
    workgroupBarrier();
    // their places in ascending order (each thread's run of blocks counted, the runs' counts summed)
    let per = (visible + 255u) / 256u;
    let lo = t * per;
    let hi = min(lo + per, visible);
    var mine = 0u;
    for (var i = lo; i < hi; i++) { mine += kept[i]; }
    runs[t] = mine;
    workgroupBarrier();
    if (t == 0u) {
        var at = 0u;
        for (var w = 0u; w < 256u; w++) {
            let c = runs[w];
            runs[w] = at;
            at += c;
        }
    }
    workgroupBarrier();
    var slot = runs[t];
    for (var i = lo; i < hi; i++) {
        if (kept[i] == 1u) {
            list[r * keep + slot] = i;
            slot += 1u;
        }
    }
}
"#;

/// 4-pass 256-bin radix histogram top-`keep` selection using `enable subgroups` parallel prefix sums.
/// Replaces both the 78-barrier bitonic sort (`QSA_SELECT`, 1025..=4096 blocks) and the 32-pass bitwise
/// scan (`QSA_SELECT_WIDE`, >4096 blocks) with exact bit-for-bit identical ascending output (ties broken
/// by lowest block index). `p[0]`: rows, nb, first, ratio; `p[1]`: keep.
pub(in crate::chain) const QSA_SELECT_RADIX: &str = r#"
@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(6) var<storage, read_write> list: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> hist: array<atomic<u32>, 256>;
var<workgroup> warp_a: array<u32, 8>;
var<workgroup> warp_e: array<u32, 8>;
var<workgroup> st: array<u32, 4>;

fn sort_key(f: f32) -> u32 {
    let u = bitcast<u32>(f);
    return select(u | 0x80000000u, ~u, (u >> 31u) == 1u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let nb = p[0].y;
    let first = p[0].z;
    let ratio = p[0].w;
    let keep = p[1].x;
    let r = wg.x;
    let visible = min((first + r + 1u) / ratio, nb);
    let per = (visible + 255u) / 256u;
    let lo = min(t * per, visible);
    let hi = min(lo + per, visible);
    if (visible <= keep) {
        for (var i = lo; i < hi; i++) { list[r * keep + i] = i; }
        return;
    }
    let sg = t / 32u;
    let lane = t % 32u;
    let row_base = r * nb;
    if (t == 0u) {
        st[0] = 0u;
        st[1] = keep;
    }
    workgroupBarrier();
    for (var pass_idx = 0u; pass_idx < 4u; pass_idx++) {
        let shift = 24u - pass_idx * 8u;
        let mask_hi = select(0xffffffffu << (shift + 8u), 0u, pass_idx == 0u);
        let pref = st[0];
        let rem = st[1];
        atomicStore(&hist[t], 0u);
        workgroupBarrier();
        for (var i = t; i < visible; i += 256u) {
            let key = sort_key(scores[row_base + i]);
            if ((key & mask_hi) == pref) {
                atomicAdd(&hist[(key >> shift) & 0xffu], 1u);
            }
        }
        workgroupBarrier();
        let c = atomicLoad(&hist[255u - t]);
        let inc = subgroupInclusiveAdd(c);
        if (lane == 31u) { warp_a[sg] = inc; }
        workgroupBarrier();
        if (sg == 0u) {
            let wv = select(0u, warp_a[lane], lane < 8u);
            let wp = subgroupExclusiveAdd(wv);
            if (lane < 8u) { warp_a[lane] = wp; }
        }
        workgroupBarrier();
        let total_inc = inc + warp_a[sg];
        let total_exc = total_inc - c;
        if (total_exc < rem && total_inc >= rem) {
            let bucket = 255u - t;
            st[0] = pref | (bucket << shift);
            st[1] = rem - total_exc;
        }
        workgroupBarrier();
    }
    let least = st[0];
    var above = 0u;
    var equal = 0u;
    for (var i = lo; i < hi; i++) {
        let key = sort_key(scores[row_base + i]);
        if (key > least) { above += 1u; } else if (key == least) { equal += 1u; }
    }
    let exc_a = subgroupExclusiveAdd(above);
    let exc_e = subgroupExclusiveAdd(equal);
    if (lane == 31u) {
        warp_a[sg] = exc_a + above;
        warp_e[sg] = exc_e + equal;
    }
    workgroupBarrier();
    if (sg == 0u) {
        let wa = select(0u, warp_a[lane], lane < 8u);
        let we = select(0u, warp_e[lane], lane < 8u);
        let pa = subgroupExclusiveAdd(wa);
        let pe = subgroupExclusiveAdd(we);
        if (lane == 7u) { st[2] = keep - (pa + wa); }
        if (lane < 8u) {
            warp_a[lane] = pa;
            warp_e[lane] = pe;
        }
    }
    workgroupBarrier();
    let wanted_equals = st[2];
    var before = exc_e + warp_e[sg];
    var slot = (exc_a + warp_a[sg]) + min(before, wanted_equals);
    let out_base = r * keep;
    for (var i = lo; i < hi; i++) {
        let key = sort_key(scores[row_base + i]);
        if (key > least) {
            list[out_base + slot] = i;
            slot += 1u;
        } else if (key == least) {
            if (before < wanted_equals) {
                list[out_base + slot] = i;
                slot += 1u;
            }
            before += 1u;
        }
    }
}
"#;

/// The most blocks [`QSA_SELECT_RANKED`] takes (16,384 positions of 16): past them a thread's comparisons are more
/// than the sort's rounds.
pub(in crate::chain) const QSA_RANKED: usize = 1024;

/// The blocks [`QSA_SELECT`] sorts at most (its keys and indices fill a workgroup's memory: 32 KB); more go by
/// [`QSA_SELECT_WIDE`].
pub(in crate::chain) const QSA_SORTED: usize = 4096;

/// QSA's attention part, [`ATTENTION_PART4`]'s sums over a query's entries in turn: its kept blocks' positions (from
/// `list`, ascending) then its tail block's, a workgroup a (head, run of 256 entries, query), the runs' parts as
/// [`ATTENTION_ROWS_PART`] lays them out (for [`ATTENTION_ROWS_JOIN`]), the grid's third axis the queries. `p[0]`: n_h,
/// n_kv, hd, first; `p[1]`: ratio, runs, scale, keep.
pub(in crate::chain) const QSA_ATTENTION_PART: &str = r#"
@group(0) @binding(0) var<storage, read> kv4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> q4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> list: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;
var<workgroup> qs: array<vec4<f32>, 128>;
var<workgroup> sc: array<f32, 256>;
var<workgroup> at: array<u32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n_h = p[0].x;
    let n_kv = p[0].y;
    let hd = p[0].z;
    let first = p[0].w;
    let ratio = p[1].x;
    let runs = p[1].y;
    let scale = bitcast<f32>(p[1].z);
    let keep = p[1].w;
    let rows = nwg.z;
    let h = wg.x;
    let run = wg.y;
    let r = wg.z;
    let pos = first + r;
    let visible = (pos + 1u) / ratio;
    let count = min(visible, keep);
    let entries = count * ratio + (pos + 1u - visible * ratio);
    let kh = h / (n_h / n_kv);
    let hd4 = hd / 4u;
    let kvd4 = n_kv * hd4;
    let row4 = 2u * kvd4;
    if (li < hd4) {
        qs[li] = q4[(r * n_h + h) * hd4 + li];
    }
    let start = run * 256u;
    let end = min(start + 256u, entries);
    let e = start + li;
    // the entry's position: a kept block's, or the tail's
    var t = 0u;
    if (e < count * ratio) {
        t = list[r * keep + e / ratio] * ratio + e % ratio;
    } else {
        t = visible * ratio + (e - count * ratio);
    }
    at[li] = t;
    workgroupBarrier();
    var s = -3.4e38;
    if (e < end) {
        let kb = t * row4 + kh * hd4;
        var a = vec4<f32>(0.0);
        for (var d = 0u; d < hd4; d++) { a += qs[d] * kv4[kb + d]; }
        s = (a.x + a.y + a.z + a.w) * scale;
    }
    red[li] = s;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) { red[li] = max(red[li], red[li + st]); }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();
    var ex = 0.0;
    if (e < end) { ex = exp(s - m); }
    sc[li] = ex;
    red[li] = ex;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let l = red[0];
    let unit = (r * n_h + h) * runs + run;
    let part = rows * n_h * hd + unit * hd;
    var n = 0u;
    if (end > start) { n = end - start; }
    for (var d4 = li; d4 < hd4; d4 += 256u) {
        var a0 = vec4<f32>(0.0);
        var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0);
        var a3 = vec4<f32>(0.0);
        let vb = kvd4 + kh * hd4 + d4;
        var i = 0u;
        for (; i + 4u <= n; i += 4u) {
            a0 += sc[i] * kv4[vb + at[i] * row4];
            a1 += sc[i + 1u] * kv4[vb + at[i + 1u] * row4];
            a2 += sc[i + 2u] * kv4[vb + at[i + 2u] * row4];
            a3 += sc[i + 3u] * kv4[vb + at[i + 3u] * row4];
        }
        for (; i < n; i++) { a0 += sc[i] * kv4[vb + at[i] * row4]; }
        let o = (a0 + a1) + (a2 + a3);
        y[part + d4 * 4u] = o.x;
        y[part + d4 * 4u + 1u] = o.y;
        y[part + d4 * 4u + 2u] = o.z;
        y[part + d4 * 4u + 3u] = o.w;
    }
    if (li == 0u) {
        let ml = rows * n_h * hd + rows * n_h * runs * hd + unit * 2u;
        y[ml] = m;
        y[ml + 1u] = select(0.0, l, n > 0u);
    }
}
"#;
