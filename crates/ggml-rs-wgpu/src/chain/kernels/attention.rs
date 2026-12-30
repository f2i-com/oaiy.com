//! Attention without tensor cores: RoPE and the cache's store, a prompt's rows (in runs of positions, or tiled), a step's one query (its parts, by head or by a KV head's group, over f32 or f16 halves).

/// RoPE in place on `y` (`[p[0].w rows, p[0].x heads, p[0].y head_dim]`), on the first `rot` (`p[1].x`, 0: all) of
/// each head: row `r`'s pair `k` by the sine `w[r * rot + 2k]` and cosine `w[r * rot + 2k + 1]` (made on the host, as
/// the CPU's rope makes them), the pairs `(2k, 2k + 1)` or with `p[0].z` `(k, k + rot / 2)`.
pub(in crate::chain) const ROPE: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let heads = p[0].x;
    let hd = p[0].y;
    var rot = p[1].x;
    if (rot == 0u) { rot = hd; }
    let half = rot / 2u;
    let i = id.x + id.y * 16776960u;
    if (i >= p[0].w * heads * half) { return; }
    let r = i / (heads * half);
    let h = (i / half) % heads;
    let k = i % half;
    // (each head its own table where `p[1].y` is set: LTX's split rotary)
    var tr = r * rot;
    if (p[1].y != 0u) { tr = (r * heads + h) * rot; }
    let s = bitcast<f32>(w[tr + 2u * k]);
    let c = bitcast<f32>(w[tr + 2u * k + 1u]);
    let base = (r * heads + h) * hd;
    var ia = base + 2u * k;
    var ib = ia + 1u;
    if (p[0].z != 0u) {
        ia = base + k;
        ib = ia + half;
    }
    let a = y[ia];
    let b = y[ib];
    y[ia] = a * c - b * s;
    y[ib] = a * s + b * c;
}
"#;

/// `p[1].x` rows of `p[0].x` from `x` into `y`'s rows from `p[0].y`, each `p[0].z` long, at `p[0].w` in it.
pub(in crate::chain) const STORE_ROWS: &str = r#"
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    let len = p[0].x;
    if (i < len * p[1].x) {
        let r = i / len;
        y[(p[0].y + r) * p[0].z + p[0].w + i % len] = x[i];
    }
}
"#;

/// A prompt's attention over positions split in runs of 256, a workgroup a (query head `h`, run, query `s`): as
/// [`ATTENTION_PART`] for query `s` at position `past + s`, over positions up to its own and (with a window) its last
/// `window`; a run past them writes nothing to add. `y`: the output `[rows, n_h, hd]`, then each (query, head, run)'s
/// `hd` weighted values, then its `m` and `l`. `p[0]`: `n_h`, `n_kv`, `hd`, `past`; `p[1]`: the window (0: none), the
/// runs, the bits of the scale, the rows.
pub(in crate::chain) const ATTENTION_ROWS_PART: &str = r#"
var<workgroup> sc: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n_h = p[0].x;
    let n_kv = p[0].y;
    let hd = p[0].z;
    let past = p[0].w;
    let window = p[1].x;
    let runs = p[1].y;
    let scale = bitcast<f32>(p[1].z);
    let rows = p[1].w;
    let h = wg.x;
    let run = wg.y;
    let s = wg.z;
    let kh = h / (n_h / n_kv);
    let kvd = n_kv * hd;
    let row = 2u * kvd;
    let hi = past + s + 1u;
    var lo = 0u;
    if (window != 0u && hi > window) { lo = hi - window; }
    let start = run * 256u;
    let end = min(start + 256u, hi);
    let qb = (s * n_h + h) * hd;
    let t = start + li;
    let live = t >= lo && t < end;
    var sv = -3.4e38;
    if (live) {
        let kb = t * row + kh * hd;
        var d0 = 0.0;
        for (var d = 0u; d < hd; d++) { d0 += x[qb + d] * bitcast<f32>(w[kb + d]); }
        sv = d0 * scale;
    }
    red[li] = sv;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) { red[li] = max(red[li], red[li + st]); }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();
    var e = 0.0;
    if (live) { e = exp(sv - m); }
    sc[li] = e;
    red[li] = e;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let l = red[0];
    let unit = (s * n_h + h) * runs + run;
    let part = rows * n_h * hd + unit * hd;
    var n = 0u;
    if (end > start) { n = end - start; }
    for (var d = li; d < hd; d += 256u) {
        var acc = 0.0;
        for (var i = 0u; i < n; i++) { acc += sc[i] * bitcast<f32>(w[(start + i) * row + kvd + kh * hd + d]); }
        y[part + d] = acc;
    }
    if (li == 0u) {
        let ml = rows * n_h * hd + rows * n_h * runs * hd + unit * 2u;
        y[ml] = m;
        y[ml + 1u] = l;
    }
}
"#;

/// [`ATTENTION_ROWS_PART`] for a head size a multiple of 4 (at most 512), as [`ATTENTION_PART4`] is a step's: the
/// query in the workgroup's memory, each key a vec4 at a time, each value column's products in four running sums.
/// The same parts, largest and sum for the join. (A check of four drafted rows over 15,888 positions of 24 heads of
/// 256: its sixteen layers' parts 39 ms with a sum a load.)
pub(in crate::chain) const ATTENTION_ROWS_PART4: &str = r#"
@group(0) @binding(0) var<storage, read> kv4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> q4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;
var<workgroup> qs: array<vec4<f32>, 128>;
var<workgroup> sc: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n_h = p[0].x;
    let n_kv = p[0].y;
    let hd = p[0].z;
    let past = p[0].w;
    let window = p[1].x;
    let runs = p[1].y;
    let scale = bitcast<f32>(p[1].z);
    let rows = p[1].w;
    let h = wg.x;
    let run = wg.y;
    let s = wg.z;
    let kh = h / (n_h / n_kv);
    let hd4 = hd / 4u;
    let kvd4 = n_kv * hd4;
    let row4 = 2u * kvd4;
    if (li < hd4) {
        qs[li] = q4[(s * n_h + h) * hd4 + li];
    }
    workgroupBarrier();
    let hi = past + s + 1u;
    var lo = 0u;
    if (window != 0u && hi > window) { lo = hi - window; }
    let start = run * 256u;
    let end = min(start + 256u, hi);
    let t = start + li;
    let live = t >= lo && t < end;
    var sv = -3.4e38;
    if (live) {
        let kb = t * row4 + kh * hd4;
        var a = vec4<f32>(0.0);
        for (var d = 0u; d < hd4; d++) { a += qs[d] * kv4[kb + d]; }
        sv = (a.x + a.y + a.z + a.w) * scale;
    }
    red[li] = sv;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) { red[li] = max(red[li], red[li + st]); }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();
    var e = 0.0;
    if (live) { e = exp(sv - m); }
    sc[li] = e;
    red[li] = e;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let l = red[0];
    let unit = (s * n_h + h) * runs + run;
    let part = rows * n_h * hd + unit * hd;
    var n = 0u;
    if (end > start) { n = end - start; }
    for (var d4 = li; d4 < hd4; d4 += 256u) {
        var a0 = vec4<f32>(0.0);
        var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0);
        var a3 = vec4<f32>(0.0);
        let vb = start * row4 + kvd4 + kh * hd4 + d4;
        var i = 0u;
        for (; i + 4u <= n; i += 4u) {
            a0 += sc[i] * kv4[vb + i * row4];
            a1 += sc[i + 1u] * kv4[vb + (i + 1u) * row4];
            a2 += sc[i + 2u] * kv4[vb + (i + 2u) * row4];
            a3 += sc[i + 3u] * kv4[vb + (i + 3u) * row4];
        }
        for (; i < n; i++) { a0 += sc[i] * kv4[vb + i * row4]; }
        let o = (a0 + a1) + (a2 + a3);
        y[part + d4 * 4u] = o.x;
        y[part + d4 * 4u + 1u] = o.y;
        y[part + d4 * 4u + 2u] = o.z;
        y[part + d4 * 4u + 3u] = o.w;
    }
    if (li == 0u) {
        let ml = rows * n_h * hd + rows * n_h * runs * hd + unit * 2u;
        y[ml] = m;
        y[ml + 1u] = l;
    }
}
"#;

/// A prompt's attention in one pass, a workgroup a (head, tile of queries) ([`attention_tiled`]'s kernel, its sizes
/// put in): the keys and values a block at a time through workgroup memory (the block's keys, then its values, rows
/// padded a vec4 against bank conflicts), each query's softmax online (a thread a query keeps its running largest
/// score and sum; the scores, then weights, a block's `[key][query]`), each thread a few queries by four of the head's
/// dims of the output. No parts and no join: the output `[rows, n_h, hd]` alone. Within WebGPU's portable limits
/// (16 KB of workgroup memory, 256 invocations). `p[0]`: `n_h`, `n_kv`, `past`, the dispatch's rows; `p[1]`: `kv_len`,
/// the scale's bits, the dispatch's first row among the queries, its mask (bit 0: none, every query over every
/// position; above it a window, 0 none). A query `r` of the dispatch is at position `past + first + r`.
pub(in crate::chain) const ATTENTION_TILED: &str = r#"
@group(0) @binding(0) var<storage, read> kv4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> q4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y4: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;

const HD4: u32 = HD4_u;
const TQ: u32 = TQ_u;
const TK: u32 = TK_u;
const KS: u32 = HD4_u + 1u;

var<workgroup> kt: array<vec4<f32>, KT_LEN>;
// the block's scores, then weights, `[key][query]`, read four queries at a time. Scalars, not vec4s: a thread a query
// writes its own, and WGSL lets a write to one component of a vector in memory write the whole vector (Metal does),
// so four threads writing one would race
var<workgroup> pt: array<f32, PT_LEN>;
var<workgroup> al: array<f32, TQ_u>;

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n_h = p[0].x;
    let n_kv = p[0].y;
    let past = p[0].z;
    let rows = p[0].w;
    let kv_len = p[1].x;
    let scale = bitcast<f32>(p[1].y);
    let first = p[1].z;
    let full = (p[1].w & 1u) == 1u;
    let window = p[1].w >> 1u;
    let h = wg.x;
    let q0 = wg.y * TQ;
    let kh = h / (n_h / n_kv);
    let row4 = 2u * n_kv * HD4;
    // the tile's first and last queries' positions, and the keys they see
    let lo_pos = past + first + q0;
    let hi_pos = past + first + min(q0 + TQ, rows) - 1u;
    var hi = kv_len;
    var lo = 0u;
    if (!full) {
        hi = min(kv_len, hi_pos + 1u);
        if (window != 0u && lo_pos + 1u > window) { lo = lo_pos + 1u - window; }
    }
    let kb0 = lo / TK;
    let kb1 = (hi + TK - 1u) / TK;
    // the scores': key `sj` of a block, queries `sg * QPT ..` of the tile (a row past the dispatch's reads its last)
    let sj = li % TK;
    let sg = li / TK;
QB
    // the values': dims `4 vl ..`, queries `vg * QO ..`
    let vl = li % HD4;
    let vg = li / HD4;
    let vq4 = vg * (QO_u / 4u);
OACC
    var m = -3.0e38;
    var l = 0.0;
    for (var kb = kb0; kb < kb1; kb++) {
STAGE_K
        workgroupBarrier();
SCORES
        workgroupBarrier();
        // the weights, a thread a query; the block's values in its keys' place meanwhile
        if (li < TQ) {
            var mb = -3.0e38;
            for (var j = 0u; j < TK; j++) { mb = max(mb, pt[j * TQ + li]); }
            let mn = max(m, mb);
            let a = exp(m - mn);
            var sum = 0.0;
            for (var j = 0u; j < TK; j++) {
                let s = pt[j * TQ + li];
                var e = 0.0;
                if (s > -1.0e38) { e = exp(s - mn); }
                pt[j * TQ + li] = e;
                sum += e;
            }
            l = l * a + sum;
            m = mn;
            al[li] = a;
        }
STAGE_V
        workgroupBarrier();
VALUES
        workgroupBarrier();
    }
    if (li < TQ) { al[li] = select(0.0, 1.0 / l, l > 0.0); }
    workgroupBarrier();
STORE
}
"#;

/// A tiled attention's tile for a head `hd` wide ([`ATTENTION_TILED`]): its queries, its keys and its threads (each
/// thread a query's score or a few, and a few queries' sums of a vec4 of the head: 64 queries by 16 keys at 64 and 128,
/// 32 by 8 at 256 and 512, 32 by 12 on 384 threads at 384, the single head of Qwen Image's VAE's attention).
pub(in crate::chain) fn attention_tile(hd: usize) -> (usize, usize, usize) {
    match hd {
        256 | 512 => (32, 8, 256),
        384 => (32, 12, 384),
        _ => (64, 16, 256),
    }
}

/// [`ATTENTION_TILED`] for a head `hd` wide (64, 128, 256, 384 or 512): its tile [`attention_tile`]'s, the per-thread
/// parts unrolled (named, so registers: a thread's array indexed in a loop goes to memory).
pub(in crate::chain) fn attention_tiled(hd: usize) -> String {
    assert!(matches!(hd, 64 | 128 | 256 | 384 | 512), "a tiled attention's head {hd} wide");
    let hd4 = hd / 4;
    let (tq, tk, threads) = attention_tile(hd);
    let qpt = tq * tk / threads;
    let qo = tq * hd4 / threads;
    let staged = tk * hd4 / threads;
    assert!(qpt * threads == tq * tk && qo * threads == tq * hd4 && staged * threads == tk * hd4 && qo % 4 == 0, "a tiled attention's tile at {hd}");
    let qb: String = (0..qpt).map(|i| format!("    let qb{i} = ((first + min(q0 + sg * {qpt}u + {i}u, rows - 1u)) * n_h + h) * HD4;\n")).collect();
    let oacc: String = (0..qo).map(|i| format!("    var o{i} = vec4<f32>();\n")).collect();
    let stage = |ofs: &str| -> String {
        (0..staged)
            .map(|e| {
                format!(
                    "        {{\n            let i = li + {e}u * {threads}u;\n            let t = kb * TK + i / HD4;\n            var v = vec4<f32>();\n            if (t < kv_len) {{ v = kv4[t * row4 + {ofs} + i % HD4]; }}\n            kt[(i / HD4) * KS + i % HD4] = v;\n        }}\n"
                )
            })
            .collect()
    };
    let mut scores = String::new();
    for i in 0..qpt {
        scores += &format!("        var s{i} = 0.0;\n");
    }
    scores += "        for (var d = 0u; d < HD4; d++) {\n            let k = kt[sj * KS + d];\n";
    for i in 0..qpt {
        scores += &format!("            s{i} += dot(q4[qb{i} + d], k);\n");
    }
    scores += "        }\n        let kp = kb * TK + sj;\n";
    for i in 0..qpt {
        scores += &format!(
            "        var w{i} = -3.0e38;\n        {{\n            let pos = past + first + q0 + sg * {qpt}u + {i}u;\n            var ok = kp < kv_len;\n            if (!full) {{ ok = ok && kp <= pos && (window == 0u || kp + window > pos); }}\n            if (ok) {{ w{i} = s{i} * scale; }}\n        }}\n"
        );
    }
    if qpt == 4 {
        scores += "        pt[sj * TQ + 4u * sg] = w0;\n        pt[sj * TQ + 4u * sg + 1u] = w1;\n        pt[sj * TQ + 4u * sg + 2u] = w2;\n        pt[sj * TQ + 4u * sg + 3u] = w3;\n";
    } else {
        assert_eq!(qpt, 1);
        scores += "        pt[sj * TQ + sg] = w0;\n";
    }
    let mut values = String::new();
    for i in 0..qo {
        values += &format!("        o{i} *= al[vg * {qo}u + {i}u];\n");
    }
    values += "        for (var j = 0u; j < TK; j++) {\n            let v = kt[j * KS + vl];\n";
    for c in 0..qo / 4 {
        values += &format!("            let p{c} = vec4<f32>(pt[j * TQ + 4u * (vq4 + {c}u)], pt[j * TQ + 4u * (vq4 + {c}u) + 1u], pt[j * TQ + 4u * (vq4 + {c}u) + 2u], pt[j * TQ + 4u * (vq4 + {c}u) + 3u]);\n");
        for (e, comp) in ["x", "y", "z", "w"].iter().enumerate() {
            values += &format!("            o{} += p{c}.{comp} * v;\n", 4 * c + e);
        }
    }
    values += "        }\n";
    let store: String = (0..qo)
        .map(|i| format!("    {{\n        let r = q0 + vg * {qo}u + {i}u;\n        if (r < rows) {{ y4[((first + r) * n_h + h) * HD4 + vl] = o{i} * al[vg * {qo}u + {i}u]; }}\n    }}\n"))
        .collect();
    ATTENTION_TILED
        .replace("THREADS", &threads.to_string())
        .replace("HD4_u", &format!("{hd4}u"))
        .replace("TQ_u", &format!("{tq}u"))
        .replace("TK_u", &format!("{tk}u"))
        .replace("QO_u", &format!("{qo}u"))
        .replace("KT_LEN", &(tk * (hd4 + 1)).to_string())
        .replace("PT_LEN", &(tk * tq).to_string())
        .replace("QB\n", &qb)
        .replace("OACC\n", &oacc)
        .replace("STAGE_K\n", &stage("kh * HD4"))
        .replace("STAGE_V\n", &stage("(n_kv + kh) * HD4"))
        .replace("SCORES\n", &scores)
        .replace("VALUES\n", &values)
        .replace("STORE\n", &store)
}

/// Whether a prompt's attention of `rows` queries without tensor cores is tiled ([`ATTENTION_TILED`]): heads 64, 128,
/// 256, 384 or 512 wide, two tiles of queries or more (fewer, a check of drafts' few rows over a long cache, would be a workgroup a
/// head going through all of it alone: the runs' kernel spreads the positions over the GPU).
pub(crate) fn attention_tiled_for(rows: usize, head_dim: usize) -> bool {
    matches!(head_dim, 64 | 128 | 256 | 384 | 512) && rows >= 2 * attention_tile(head_dim).0
}

/// The out of [`Recorder::attention_rows_runs`]: the output `[rows, n_h, head_dim]`, then each (query, head, run)'s
/// weighted values, its largest score and its sum.
pub(crate) fn attention_runs_out_len(rows: usize, n_h: usize, head_dim: usize, kv_len: usize) -> usize {
    rows * n_h * head_dim + rows * n_h * kv_len.div_ceil(SPLIT).max(1) * (head_dim + 2)
}

/// The most work (FLOPs) one dispatch of a prompt's attention without tensor cores takes on: its queries in chunks
/// past it (a dispatch's own time under the OS's limit on a submission, Windows' 2 s, however slow the GPU).
pub(in crate::chain) const ATTENTION_DISPATCH_FLOPS: f64 = (1u64 << 37) as f64;

/// The runs of [`ATTENTION_ROWS_PART`] put together, a workgroup a (head, query): [`JOIN_RUNS`] of query `wg.y` of
/// `p[1].w`. `p` as for the parts.
pub(in crate::chain) static ATTENTION_ROWS_JOIN: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| JOIN_RUNS.replace("ROWS
", "    let rows = p[1].w;
    let s = wg.y;
"));

/// Subgroup-reduced [`ATTENTION_ROWS_JOIN`] (2 barriers for `m` and `l` instead of 17).
pub(in crate::chain) static ATTENTION_ROWS_JOIN_SG: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| JOIN_RUNS_SG.replace("ROWS
", "    let rows = p[1].w;
    let s = wg.y;
"));

/// Positions a workgroup of [`ATTENTION_PART`] takes.
pub(in crate::chain) const SPLIT: usize = 256;

/// One query's attention over positions split in runs of 256, a workgroup a (query head `h`, run): its scores, their
/// largest `m`, the sum `l` of their exponentials after `m`, and the exponentials' weighted values, into the scratch
/// after the output. `w` the layer's cache (row `t`: K `[n_kv, hd]` then V), `x` the query `[n_h, hd]`, `y` the output
/// `[n_h, hd]` then each (head, run)'s `hd` weighted values and then its `m` and `l`. `p[0]`: `n_h`, `n_kv`, `hd`, the
/// positions' end; `p[1]`: their start, the runs, the bits of the scale. (A workgroup a head walked every position on
/// one thread a dimension: 37 ms of a 3B Llama's decode step at 2,000 positions.)
pub(in crate::chain) const ATTENTION_PART: &str = r#"
var<workgroup> sc: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n_h = p[0].x;
    let n_kv = p[0].y;
    let hd = p[0].z;
    let hi = p[0].w;
    let lo = p[1].x;
    let runs = p[1].y;
    let scale = bitcast<f32>(p[1].z);
    let h = wg.x;
    let run = wg.y;
    let kh = h / (n_h / n_kv);
    let kvd = n_kv * hd;
    let row = 2u * kvd;
    let start = lo + run * 256u;
    let end = min(start + 256u, hi);
    let t = start + li;
    var s = -3.4e38;
    if (t < end) {
        let kb = t * row + kh * hd;
        var d0 = 0.0;
        for (var d = 0u; d < hd; d++) { d0 += x[h * hd + d] * bitcast<f32>(w[kb + d]); }
        s = d0 * scale;
    }
    red[li] = s;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) { red[li] = max(red[li], red[li + st]); }
        workgroupBarrier();
    }
    let m = red[0];
    workgroupBarrier();
    var e = 0.0;
    if (t < end) { e = exp(s - m); }
    sc[li] = e;
    red[li] = e;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let l = red[0];
    let part = n_h * hd + (h * runs + run) * hd;
    var n = 0u;
    if (end > start) { n = end - start; }
    for (var d = li; d < hd; d += 256u) {
        var acc = 0.0;
        for (var i = 0u; i < n; i++) { acc += sc[i] * bitcast<f32>(w[(start + i) * row + kvd + kh * hd + d]); }
        y[part + d] = acc;
    }
    if (li == 0u) {
        let ml = n_h * hd + n_h * runs * hd + (h * runs + run) * 2u;
        y[ml] = m;
        y[ml + 1u] = l;
    }
}
"#;

/// [`ATTENTION_PART`] for a head size a multiple of 4 (at most 512): the query in the workgroup's memory, each key read
/// a vec4 at a time with four running sums, and each value column's products in four running sums (a run's positions
/// in fours), where every load waited on the sum before it. The same parts and largest and sum as it leaves for the
/// join.
pub(in crate::chain) const ATTENTION_PART4: &str = r#"
@group(0) @binding(0) var<storage, read> kv4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> q4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;
var<workgroup> qs: array<vec4<f32>, 128>;
var<workgroup> sc: array<f32, 256>;
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n_h = p[0].x;
    let n_kv = p[0].y;
    let hd = p[0].z;
    let hi = p[0].w;
    let lo = p[1].x;
    let runs = p[1].y;
    let scale = bitcast<f32>(p[1].z);
    let h = wg.x;
    let run = wg.y;
    let kh = h / (n_h / n_kv);
    let hd4 = hd / 4u;
    let kvd4 = n_kv * hd4;
    let row4 = 2u * kvd4;
    if (li < hd4) {
        qs[li] = q4[h * hd4 + li];
    }
    workgroupBarrier();
    let start = lo + run * 256u;
    let end = min(start + 256u, hi);
    let t = start + li;
    var s = -3.4e38;
    if (t < end) {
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
    var e = 0.0;
    if (t < end) { e = exp(s - m); }
    sc[li] = e;
    red[li] = e;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    let l = red[0];
    let part = n_h * hd + (h * runs + run) * hd;
    var n = 0u;
    if (end > start) { n = end - start; }
    // a value column a thread (its 4 columns where the head is wider than 256 columns' threads... 4 at a time)
    for (var d4 = li; d4 < hd4; d4 += 256u) {
        var a0 = vec4<f32>(0.0);
        var a1 = vec4<f32>(0.0);
        var a2 = vec4<f32>(0.0);
        var a3 = vec4<f32>(0.0);
        let vb = start * row4 + kvd4 + kh * hd4 + d4;
        var i = 0u;
        for (; i + 4u <= n; i += 4u) {
            a0 += sc[i] * kv4[vb + i * row4];
            a1 += sc[i + 1u] * kv4[vb + (i + 1u) * row4];
            a2 += sc[i + 2u] * kv4[vb + (i + 2u) * row4];
            a3 += sc[i + 3u] * kv4[vb + (i + 3u) * row4];
        }
        for (; i < n; i++) { a0 += sc[i] * kv4[vb + i * row4]; }
        let o = (a0 + a1) + (a2 + a3);
        y[part + d4 * 4u] = o.x;
        y[part + d4 * 4u + 1u] = o.y;
        y[part + d4 * 4u + 2u] = o.z;
        y[part + d4 * 4u + 3u] = o.w;
    }
    if (li == 0u) {
        let ml = n_h * hd + n_h * runs * hd + (h * runs + run) * 2u;
        y[ml] = m;
        y[ml + 1u] = l;
    }
}
"#;

/// The runs of [`ATTENTION_PART`] put together, a workgroup a head: [`JOIN_RUNS`] of one row. `p` as for the parts.
pub(in crate::chain) static ATTENTION_JOIN: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| JOIN_RUNS.replace("ROWS
", "    let rows = 1u;
    let s = 0u;
"));

/// Subgroup-reduced [`ATTENTION_JOIN`] (2 barriers for `m` and `l` instead of 17).
pub(in crate::chain) static ATTENTION_JOIN_SG: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| JOIN_RUNS_SG.replace("ROWS
", "    let rows = 1u;
    let s = 0u;
"));

const JOIN_RUNS_SG: &str = r#"
var<workgroup> wmax: array<f32, 8>;
var<workgroup> wsum: array<f32, 8>;
var<workgroup> sums: array<vec4<f32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(subgroup_invocation_id) lane: u32, @builtin(subgroup_id) sgi: u32) {
    let n_h = p[0].x;
    let hd = p[0].z;
    let runs = p[1].y;
ROWS
    let h = wg.x;
    let first = (s * n_h + h) * runs;
    let ml = rows * n_h * hd + rows * n_h * runs * hd + first * 2u;
    var m = -3.4e38;
    for (var r = li; r < runs; r += 256u) {
        if (y[ml + r * 2u + 1u] > 0.0) { m = max(m, y[ml + r * 2u]); }
    }
    let wm = subgroupMax(m);
    if (lane == 0u) { wmax[sgi] = wm; }
    workgroupBarrier();
    m = max(max(max(wmax[0], wmax[1]), max(wmax[2], wmax[3])), max(max(wmax[4], wmax[5]), max(wmax[6], wmax[7])));
    var l = 0.0;
    for (var r = li; r < runs; r += 256u) {
        let lr = y[ml + r * 2u + 1u];
        if (lr > 0.0) { l += exp(y[ml + r * 2u] - m) * lr; }
    }
    let wl = subgroupAdd(l);
    if (lane == 0u) { wsum[sgi] = wl; }
    workgroupBarrier();
    l = ((wsum[0] + wsum[1]) + (wsum[2] + wsum[3])) + ((wsum[4] + wsum[5]) + (wsum[6] + wsum[7]));
    let cols = (hd + 3u) / 4u;
    let span = min(cols, 256u);
    let slices = 256u / span;
    let sl = li / span;
    for (var c0 = 0u; c0 < cols; c0 += span) {
        let c = c0 + li % span;
        var acc = vec4<f32>(0.0);
        if (sl < slices && c < cols) {
            for (var r = sl; r < runs; r += slices) {
                let lr = y[ml + r * 2u + 1u];
                if (lr > 0.0) {
                    let at = rows * n_h * hd + (first + r) * hd + c * 4u;
                    acc += exp(y[ml + r * 2u] - m) * vec4<f32>(y[at], y[at + 1u], y[at + 2u], y[at + 3u]);
                }
            }
        }
        sums[li] = acc;
        workgroupBarrier();
        if (sl == 0u && c < cols) {
            for (var o = 1u; o < slices; o++) { acc += sums[o * span + c - c0]; }
            let v = acc / l;
            let at = (s * n_h + h) * hd + c * 4u;
            y[at] = v.x;
            if (c * 4u + 1u < hd) { y[at + 1u] = v.y; }
            if (c * 4u + 2u < hd) { y[at + 2u] = v.z; }
            if (c * 4u + 3u < hd) { y[at + 3u] = v.w; }
        }
        workgroupBarrier();
    }
}
"#;

/// The runs of a head's parts put together (its query's, `s` of `rows`): each run's values rescaled from its largest
/// to the head's, over the sum of the rescaled sums; a run with nothing (`l` 0) adds nothing. The largest and the sum
/// each thread's share of the runs, then the workgroup's; the values a thread a column of four and a slice of the
/// runs, the slices' sums added by the first. A thread a column walked every run three times in turn: a step's join
/// over 15,500 positions (61 runs, 56 heads of 128) 19 us a layer on an RTX 5090, 1.0 ms of its 52 layers'. `p` as for
/// the parts (heads, KV heads, width; runs `p[1].y`).
const JOIN_RUNS: &str = r#"
var<workgroup> red: array<f32, 256>;
var<workgroup> sums: array<vec4<f32>, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n_h = p[0].x;
    let hd = p[0].z;
    let runs = p[1].y;
ROWS
    let h = wg.x;
    let first = (s * n_h + h) * runs;
    let ml = rows * n_h * hd + rows * n_h * runs * hd + first * 2u;
    var m = -3.4e38;
    for (var r = li; r < runs; r += 256u) {
        if (y[ml + r * 2u + 1u] > 0.0) { m = max(m, y[ml + r * 2u]); }
    }
    red[li] = m;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) { red[li] = max(red[li], red[li + st]); }
        workgroupBarrier();
    }
    m = red[0];
    workgroupBarrier();
    var l = 0.0;
    for (var r = li; r < runs; r += 256u) {
        let lr = y[ml + r * 2u + 1u];
        if (lr > 0.0) { l += exp(y[ml + r * 2u] - m) * lr; }
    }
    red[li] = l;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) { red[li] += red[li + st]; }
        workgroupBarrier();
    }
    l = red[0];
    // (a column's four values read whole, the last column's past the head the next run's or the largest's: not stored)
    let cols = (hd + 3u) / 4u;
    let span = min(cols, 256u);
    let slices = 256u / span;
    let sl = li / span;
    for (var c0 = 0u; c0 < cols; c0 += span) {
        let c = c0 + li % span;
        var acc = vec4<f32>(0.0);
        if (sl < slices && c < cols) {
            for (var r = sl; r < runs; r += slices) {
                let lr = y[ml + r * 2u + 1u];
                if (lr > 0.0) {
                    let at = rows * n_h * hd + (first + r) * hd + c * 4u;
                    acc += exp(y[ml + r * 2u] - m) * vec4<f32>(y[at], y[at + 1u], y[at + 2u], y[at + 3u]);
                }
            }
        }
        sums[li] = acc;
        workgroupBarrier();
        if (sl == 0u && c < cols) {
            for (var o = 1u; o < slices; o++) { acc += sums[o * span + c - c0]; }
            let v = acc / l;
            let at = (s * n_h + h) * hd + c * 4u;
            y[at] = v.x;
            if (c * 4u + 1u < hd) { y[at + 1u] = v.y; }
            if (c * 4u + 2u < hd) { y[at + 2u] = v.z; }
            if (c * 4u + 3u < hd) { y[at + 3u] = v.w; }
        }
        workgroupBarrier();
    }
}
"#;

/// [`ATTENTION_PART4`] for a KV head's whole group of query heads at once, or a whole share of them
/// (`attention_part_group`'s kernel before the group's size is put in), a workgroup a (group, run): each key and each
/// value read once for the group's heads,
/// where a workgroup a query head read them a head each (the 27B's six heads a KV head: at 15,888 positions a step's
/// sixteen layers' parts read the cache's 2 GB six times over, 4.3 ms of its 16.8). The scores a thread a key, a sum a
/// head; the softmaxes together, a head a vec4's component; the values a thread a column of four over a share of the
/// run's keys (256 threads: as many shares as the head's quarter goes into them), the shares' sums put together
/// through the workgroup's memory. The same parts, largest and sum a head for the join.
pub(in crate::chain) const ATTENTION_PART_GROUP: &str = r#"
@group(0) @binding(0) var<storage, read> kv4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> q4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;
// the group's queries [head][hd / 4]; then each key's scores, then weights, as they are reduced (two vec4s a key);
// then the shares' sums but the first's [(share - 1) * hd / 4 + column][head]
var<workgroup> buf: array<vec4<f32>, 1152>;
// each key's weights, a head a component (two vec4s a key)
var<workgroup> sc: array<vec4<f32>, 512>;
const G: u32 = GROUPu;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n_h = p[0].x;
    let n_kv = p[0].y;
    let hd = p[0].z;
    let hi = p[0].w;
    let lo = p[1].x;
    let runs = p[1].y;
    let scale = bitcast<f32>(p[1].z);
    // the group of query heads (a KV head's, or a whole share of them) and its KV head
    let grp = wg.x;
    let kh = grp * G / (n_h / n_kv);
    let run = wg.y;
    let hd4 = hd / 4u;
    let kvd4 = n_kv * hd4;
    let row4 = 2u * kvd4;
    for (var i = li; i < G * hd4; i += 256u) { buf[i] = q4[grp * G * hd4 + i]; }
    workgroupBarrier();
    let start = lo + run * 256u;
    let end = min(start + 256u, hi);
    let t = start + li;
    let live = t < end;
    var s0 = vec4<f32>(-3.4e38);
    var s1 = vec4<f32>(-3.4e38);
    if (live) {
        let kb = t * row4 + kh * hd4;
SCORE_SUMS
        for (var d = 0u; d < hd4; d++) {
            let k = kv4[kb + d];
SCORE_STEPS
        }
SCORES
    }
    workgroupBarrier();
    buf[2u * li] = s0;
    buf[2u * li + 1u] = s1;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) {
            buf[2u * li] = max(buf[2u * li], buf[2u * (li + st)]);
            buf[2u * li + 1u] = max(buf[2u * li + 1u], buf[2u * (li + st) + 1u]);
        }
        workgroupBarrier();
    }
    let m0 = buf[0];
    let m1 = buf[1];
    workgroupBarrier();
    var e0 = vec4<f32>(0.0);
    var e1 = vec4<f32>(0.0);
    if (live) {
        e0 = exp(s0 - m0);
        e1 = exp(s1 - m1);
    }
    sc[2u * li] = e0;
    sc[2u * li + 1u] = e1;
    buf[2u * li] = e0;
    buf[2u * li + 1u] = e1;
    workgroupBarrier();
    for (var st = 128u; st > 0u; st /= 2u) {
        if (li < st) {
            buf[2u * li] += buf[2u * (li + st)];
            buf[2u * li + 1u] += buf[2u * (li + st) + 1u];
        }
        workgroupBarrier();
    }
    let l0 = buf[0];
    let l1 = buf[1];
    workgroupBarrier();
    // the thread's column of four and its share of the run's keys
    let d4 = li % hd4;
    let share = li / hd4;
    var n = 0u;
    if (end > start) { n = end - start; }
    let first = share * hd4;
    let last = min(first + hd4, n);
    let vb = start * row4 + kvd4 + kh * hd4 + d4;
VALUE_SUMS
    for (var i = first; i < last; i++) {
        let v = kv4[vb + i * row4];
        let w0 = sc[2u * i];
        let w1 = sc[2u * i + 1u];
VALUE_STEPS
    }
    if (share > 0u) {
        let at = ((share - 1u) * hd4 + d4) * G;
SHARE_STORES
    }
    workgroupBarrier();
    if (share == 0u) {
        for (var o = 1u; o < 256u / hd4; o++) {
            let at = ((o - 1u) * hd4 + d4) * G;
SHARE_ADDS
        }
STORES
    }
    if (li == 0u) {
LARGEST_AND_SUMS
    }
}
"#;

/// [`ATTENTION_PART_GROUP`] for groups of `g` query heads a KV head (2 to 8).
pub(in crate::chain) fn attention_part_group(g: usize) -> String {
    let c = |i: usize| ["x", "y", "z", "w"][i % 4];
    let each = |f: &dyn Fn(usize) -> String| (0..g).map(f).collect::<String>();
    let scores = (0..2)
        .map(|v| {
            let parts: Vec<String> = (0..4).map(|i| if 4 * v + i < g { format!("(a{0}.x + a{0}.y + a{0}.z + a{0}.w) * scale", 4 * v + i) } else { "-3.4e38".into() }).collect();
            format!("        s{v} = vec4<f32>({});\n", parts.join(", "))
        })
        .collect::<String>();
    ATTENTION_PART_GROUP
        .replace("GROUP", &g.to_string())
        .replace("SCORE_SUMS\n", &each(&|i| format!("        var a{i} = vec4<f32>(0.0);\n")))
        .replace("SCORE_STEPS\n", &each(&|i| format!("            a{i} += buf[{i}u * hd4 + d] * k;\n")))
        .replace("SCORES\n", &scores)
        .replace("VALUE_SUMS\n", &each(&|i| format!("    var v{i} = vec4<f32>(0.0);\n")))
        .replace("VALUE_STEPS\n", &each(&|i| format!("        v{i} += w{}.{} * v;\n", i / 4, c(i))))
        .replace("SHARE_STORES\n", &each(&|i| format!("        buf[at + {i}u] = v{i};\n")))
        .replace("SHARE_ADDS\n", &each(&|i| format!("            v{i} += buf[at + {i}u];\n")))
        .replace(
            "STORES\n",
            &each(&|i| format!("        {{\n            let at = n_h * hd + ((grp * G + {i}u) * runs + run) * hd + d4 * 4u;\n            y[at] = v{i}.x;\n            y[at + 1u] = v{i}.y;\n            y[at + 2u] = v{i}.z;\n            y[at + 3u] = v{i}.w;\n        }}\n")),
        )
        .replace(
            "LARGEST_AND_SUMS\n",
            &each(&|i| format!("        {{\n            let ml = n_h * hd + n_h * runs * hd + ((grp * G + {i}u) * runs + run) * 2u;\n            y[ml] = m{}.{};\n            y[ml + 1u] = l{}.{};\n        }}\n", i / 4, c(i), i / 4, c(i))),
        )
}

/// [`attention_part_group`] of a KV head's whole group of `g` query heads `head_dim` wide whose shares' sums are more
/// than its workgroup memory's 1,152 vec4s hold ([`attention_group_for`]), that memory grown to hold them
/// ([`attention_group_wide_for`]): Nanbeige4.3's seven query heads of 128 a KV head (seven is a share of none), 1,568
/// vec4s and 33 KB with the weights, of an RTX 5090's 48. A workgroup a query head read the cache seven times over:
/// 5.3 ms of a 22.6 ms step at 2,500 to 4,800 positions.
pub(in crate::chain) fn attention_part_group_wide(g: usize, head_dim: usize) -> String {
    let s = attention_part_group(g);
    let old = "var<workgroup> buf: array<vec4<f32>, 1152>;";
    assert_eq!(s.matches(old).count(), 1, "the grouped parts' workgroup memory");
    s.replace(old, &format!("var<workgroup> buf: array<vec4<f32>, {}>;", attention_group_buf(g, head_dim)))
}

/// The vec4s of workgroup memory [`ATTENTION_PART_GROUP`]'s `buf` takes for `g` query heads `head_dim` wide: the
/// group's queries, a run's scores (two a key), or its shares' sums but the first's, the most of them.
pub(in crate::chain) fn attention_group_buf(g: usize, head_dim: usize) -> usize {
    (g * head_dim / 4).max(512).max(g * (256 - head_dim / 4))
}

/// Whether [`attention_part_group_wide`] takes a KV head's whole group of `per_kv` query heads `head_dim` wide, where
/// [`attention_group_of`] takes none: 2 to 8 of them, the head 64, 128 or 256 wide, its memory (`buf` and the weights'
/// 512 vec4s) within the workgroup's.
pub(in crate::chain) fn attention_group_wide_for(per_kv: usize, head_dim: usize, workgroup_bytes: u32) -> bool {
    matches!(head_dim, 64 | 128 | 256) && (2..=8).contains(&per_kv) && 16 * (attention_group_buf(per_kv, head_dim) + 512) <= workgroup_bytes as usize
}

/// [`attention_part_group`] over a cache held as f16 halves ([`HALVE`]'s): each key and value a vec4 of f16, half the
/// bytes (a step's parts over 15,888 positions read 130 MB a layer at half the card's bandwidth).
pub(in crate::chain) fn attention_part_group_halved(g: usize) -> String {
    halved_of(attention_part_group(g))
}

/// A group's parts over an f32 cache (`f32s`: [`attention_part_group`]'s or one made from it) over the cache held as
/// f16 halves: its two reads of the cache's vec4s read vec4s of halves.
fn halved_of(f32s: String) -> String {
    let halved = f32s
        .replace("var<storage, read> kv4: array<vec4<f32>>;", "var<storage, read> kv4: array<vec4<f16>>;")
        .replace("let k = kv4[kb + d];", "let k = vec4<f32>(kv4[kb + d]);")
        .replace("let v = kv4[vb + i * row4];", "let v = vec4<f32>(kv4[vb + i * row4]);");
    assert_eq!(halved.matches("f16").count(), 1, "the halves' kernel's reads");
    assert_eq!(halved.matches("vec4<f32>(kv4[").count(), 2, "the halves' kernel's reads");
    format!("enable f16;\n{halved}")
}

/// [`attention_part_group_halved`] with each key read by the lanes of a subgroup together, for a device whose subgroups
/// are 32 lanes (`Gpu::subgroups32`) and a head `hd` wide (64, 128 or 256): 32 lanes a key (16 for a head 64 wide), each
/// lane two vec4s of it side by side with the others', the key's scores their sums (`subgroupShuffleXor`), 4 keys a
/// lane at once, staged for the softmax; the run's largest and sum by subgroups; the values 4 rows loaded before their
/// sums (each share's every key, those past the run weighing none). A thread a key read a key's row alone (a
/// subgroup's loads 32 rows `2 n_kv hd` halves apart) and waited on each value row at its sum: Qwen3.5 9B's step over
/// 20,000 positions (16 heads of 256 on 4) on an NVIDIA A2 at 1,200 MHz, its parts and their join, took 1,347 us a
/// layer (61 GB/s of its cache) and now 673 (122); over 7,000, 501 and now 268; over 60,000, 3,819 and now 1,901
/// (`measure_step_attention`). 16 lanes a key (fewer shuffles) and 8 ran slower: the shuffles were not what held it.
pub(in crate::chain) fn attention_part_group_lanes(g: usize, hd: usize) -> String {
    attention_part_group_lanes_by(g, hd, (hd / 4).min(32), 4)
}

/// [`attention_part_group_lanes`] with `lanes` lanes a key (each `hd / 4 / lanes` of its vec4s, the lanes' side by side),
/// `unroll` keys a lane at a time.
pub(in crate::chain) fn attention_part_group_lanes_by(g: usize, hd: usize, lanes: usize, unroll: usize) -> String {
    lanes_of(attention_part_group_halved(g), g, hd, lanes, unroll)
}

/// [`attention_part_group_wide`] (over an f32 cache) with each key read by the lanes of a subgroup together, as
/// [`attention_part_group_lanes`] reads the halves: a thread a key read its key's row alone, a subgroup's loads 32 rows
/// 8 KB apart (Nanbeige4.3's 8 KV heads of 128), its parts 0.21 ms a layer over 22,600 positions (870 GB/s of the
/// cache's 185 MB) on an RTX 5090.
pub(in crate::chain) fn attention_part_group_wide_lanes(g: usize, hd: usize) -> String {
    lanes_of(attention_part_group_wide(g, hd), g, hd, (hd / 4).min(32), 4)
}

/// [`attention_part_group_wide`] for a few queries' rows (a check of drafts), the grid's third axis the rows: row `r`'s
/// query (at `past + r`) over the positions to its own, the last `window` of them where it has one, the parts laid out
/// as [`ATTENTION_ROWS_PART`]'s for [`ATTENTION_ROWS_JOIN`] (`p` as theirs: heads, KV heads, width, `past`; window, runs,
/// scale, rows), each key read by a subgroup's lanes together with `lanes`. A workgroup a (head, run, row) read the
/// cache once for each of a check's query heads and rows: Nanbeige4.3's check of 8 rows over 22,600 positions 2.4 ms a
/// layer, a step of the 8 tokens 0.21.
pub(in crate::chain) fn attention_rows_part_group_wide(g: usize, hd: usize, lanes: bool, halves: bool) -> String {
    let swap = |s: String, old: &str, new: &str, times: usize| {
        assert_eq!(s.matches(old).count(), times, "the rows' grouped parts: {old}");
        s.replace(old, new)
    };
    let s = attention_part_group_wide(g, hd);
    // (the rows the grid's first axis, its KV heads and runs the others: a run's rows read its keys and values at once,
    // so all but the first find them in the card's cache)
    let s = swap(s, "    let grp = wg.x;\n", "    let grp = wg.y;\n", 1);
    let s = swap(s, "    let run = wg.y;\n", "    let run = wg.z;\n", 1);
    let s = swap(s, "fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {", "fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) li: u32) {", 1);
    let s = swap(
        s,
        "    let hi = p[0].w;\n    let lo = p[1].x;\n",
        "    // the row's query at `past + r`: the positions to its own, the last `window` of them where it has one\n    let rows = nwg.x;\n    let r = wg.x;\n    let hi = p[0].w + r + 1u;\n    var lo = 0u;\n    if (p[1].x > 0u && hi > p[1].x) { lo = hi - p[1].x; }\n",
        1,
    );
    let s = swap(s, "buf[i] = q4[grp * G * hd4 + i];", "buf[i] = q4[(r * n_h + grp * G) * hd4 + i];", 1);
    let s = swap(s, "let ml = n_h * hd + n_h * runs * hd + ((grp * G + ", "let ml = rows * n_h * hd + rows * n_h * runs * hd + ((r * n_h + grp * G + ", g);
    let s = swap(s, "let at = n_h * hd + ((grp * G + ", "let at = rows * n_h * hd + ((r * n_h + grp * G + ", g);
    // (over the cache's f16 halves where it is held so: a check's rows of a dense model whose cache is)
    let s = if halves { halved_of(s) } else { s };
    if lanes {
        lanes_of(s, g, hd, (hd / 4).min(32), 4)
    } else {
        s
    }
}

/// [`attention_part_group_wide`] over the cache held as f16 halves, each key read by a subgroup's lanes together with
/// `lanes`: a step's attention of a group the shares do not take (seven heads of 128) over half the bytes.
pub(in crate::chain) fn attention_part_group_wide_halved(g: usize, hd: usize, lanes: bool) -> String {
    let s = halved_of(attention_part_group_wide(g, hd));
    if lanes {
        lanes_of(s, g, hd, (hd / 4).min(32), 4)
    } else {
        s
    }
}

/// A group's parts (`halved`: [`attention_part_group_halved`]'s or an f32 one's, whose reads are its `vec4<f32>(...)`
/// alike) with each key read by `lanes` lanes of a subgroup together, `unroll` keys a lane at a time.
fn lanes_of(halved: String, g: usize, hd: usize, lanes: usize, unroll: usize) -> String {
    assert!(matches!(hd, 64 | 128 | 256) && (2..=8).contains(&g) && matches!(lanes, 8 | 16 | 32) && hd / 4 >= lanes && matches!(unroll, 1 | 2 | 4), "the lanes' attention's heads");
    let from = halved.find("    let t = start + li;\n").expect("the scores' start");
    let to = halved.find("    workgroupBarrier();\n    buf[2u * li] = s0;").expect("the scores' end");
    let per = 32 / lanes;
    let parts = hd / 4 / lanes;
    let c = |i: usize| ["x", "y", "z", "w"][i % 4];
    let mut scores = String::from("    var s0 = vec4<f32>(-3.4e38);\n    var s1 = vec4<f32>(-3.4e38);\n    if (start < end) {\n");
    scores += &format!("        // the lane's part of a key ({lanes} lanes a key, its vec4s `sub`, `sub + {lanes}`, ...: a load's lanes side by side) and its\n        // key of the subgroup's {per}, and the queries' vec4s of that part\n        let lane = li % 32u;\n        let sub = lane % {lanes}u;\n        let kk = lane / {lanes}u;\n");
    for i in 0..g {
        for k in 0..parts {
            scores += &format!("        let q{i}_{k} = buf[{i}u * hd4 + {}u + sub];\n", k * lanes);
        }
    }
    // (the run's 256 keys: the 8 subgroups' `per` at a time, `unroll` such turns a pass)
    scores += &format!("        for (var j = 0u; j < 256u; j += {}u) {{\n", 8 * per * unroll);
    for u in 0..unroll {
        scores += &format!("            let key{u} = j + {}u + (li / 32u) * {per}u + kk;\n            let tk{u} = start + key{u};\n            let kb{u} = min(tk{u}, end - 1u) * row4 + kh * hd4 + sub;\n", u * 8 * per);
        for k in 0..parts {
            scores += &format!("            let k{u}_{k} = vec4<f32>(kv4[kb{u} + {}u]);\n", k * lanes);
        }
    }
    let groups = g.div_ceil(4);
    for u in 0..unroll {
        for v in 0..groups {
            let sums: Vec<String> = (0..4).map(|i| if 4 * v + i < g { (0..parts).map(|k| format!("dot(q{}_{k}, k{u}_{k})", 4 * v + i)).collect::<Vec<_>>().join(" + ") } else { "0.0".into() }).collect();
            scores += &format!("            var r{u}_{v} = vec4<f32>({});\n", sums.join(", "));
        }
    }
    let mut m = lanes / 2;
    while m > 0 {
        for u in 0..unroll {
            for v in 0..groups {
                scores += &format!("            r{u}_{v} += subgroupShuffleXor(r{u}_{v}, {m}u);\n");
            }
        }
        m /= 2;
    }
    scores += "            if (sub == 0u) {\n";
    for u in 0..unroll {
        for v in 0..2 {
            let parts: Vec<String> = (0..4).map(|i| if 4 * v + i < g { format!("r{u}_{}.{} * scale", v, c(i)) } else { "-3.4e38".into() }).collect();
            scores += &format!("                sc[2u * key{u} + {v}u] = select(vec4<f32>(-3.4e38), vec4<f32>({}), tk{u} < end);\n", parts.join(", "));
        }
    }
    scores += "            }\n        }\n        workgroupBarrier();\n        s0 = sc[2u * li];\n        s1 = sc[2u * li + 1u];\n    }\n    let t = start + li;\n    let live = start < end && t < end;\n";
    let rest = &halved[to..];
    // the run's largest and sum a head by subgroups (each subgroup's, then the 8 subgroups' in turn) where the
    // workgroup's halving steps took a barrier each, 16 of them
    let max_tree = "    workgroupBarrier();\n    buf[2u * li] = s0;\n    buf[2u * li + 1u] = s1;\n    workgroupBarrier();\n    for (var st = 128u; st > 0u; st /= 2u) {\n        if (li < st) {\n            buf[2u * li] = max(buf[2u * li], buf[2u * (li + st)]);\n            buf[2u * li + 1u] = max(buf[2u * li + 1u], buf[2u * (li + st) + 1u]);\n        }\n        workgroupBarrier();\n    }\n    let m0 = buf[0];\n    let m1 = buf[1];\n    workgroupBarrier();\n";
    let max_lanes = "    let wm0 = subgroupMax(s0);\n    let wm1 = subgroupMax(s1);\n    if (li % 32u == 0u) {\n        buf[2u * (li / 32u)] = wm0;\n        buf[2u * (li / 32u) + 1u] = wm1;\n    }\n    workgroupBarrier();\n    var m0 = buf[0];\n    var m1 = buf[1];\n    for (var w = 1u; w < 8u; w++) {\n        m0 = max(m0, buf[2u * w]);\n        m1 = max(m1, buf[2u * w + 1u]);\n    }\n    workgroupBarrier();\n";
    let sum_tree = "    buf[2u * li] = e0;\n    buf[2u * li + 1u] = e1;\n    workgroupBarrier();\n    for (var st = 128u; st > 0u; st /= 2u) {\n        if (li < st) {\n            buf[2u * li] += buf[2u * (li + st)];\n            buf[2u * li + 1u] += buf[2u * (li + st) + 1u];\n        }\n        workgroupBarrier();\n    }\n    let l0 = buf[0];\n    let l1 = buf[1];\n    workgroupBarrier();\n";
    let sum_lanes = "    let wl0 = subgroupAdd(e0);\n    let wl1 = subgroupAdd(e1);\n    if (li % 32u == 0u) {\n        buf[2u * (li / 32u)] = wl0;\n        buf[2u * (li / 32u) + 1u] = wl1;\n    }\n    workgroupBarrier();\n    var l0 = buf[0];\n    var l1 = buf[1];\n    for (var w = 1u; w < 8u; w++) {\n        l0 += buf[2u * w];\n        l1 += buf[2u * w + 1u];\n    }\n    workgroupBarrier();\n";
    assert!(rest.contains(max_tree) && rest.contains(sum_tree), "the part's reductions");
    let rest = rest.replace(max_tree, max_lanes).replace(sum_tree, sum_lanes);
    // the values: the share's every key (those past the run's end weigh none: their rows the run's last), 4 rows
    // loaded before their sums, where a row's load was waited on at its sum
    let values_from = rest.find("    let vb = start * row4 + kvd4 + kh * hd4 + d4;\n").expect("the values' start");
    let values_to = rest.find("    if (share > 0u) {").expect("the values' end");
    let mut values = (0..g).map(|i| format!("    var v{i} = vec4<f32>(0.0);\n")).collect::<String>();
    values += "    if (start < end) {\n        let vb = kvd4 + kh * hd4 + d4;\n        let lastp = end - 1u;\n";
    values += "        for (var i = first; i < first + hd4; i += 4u) {\n";
    for u in 0..4 {
        values += &format!("            let vr{u} = vec4<f32>(kv4[min(start + i + {u}u, lastp) * row4 + vb]);\n");
    }
    for u in 0..4 {
        values += &format!("            let w{u}a = sc[2u * (i + {u}u)];\n            let w{u}b = sc[2u * (i + {u}u) + 1u];\n");
    }
    for i in 0..g {
        let (h, comp) = (["a", "b"][i / 4], c(i));
        values += &format!("            v{i} += w0{h}.{comp} * vr0 + w1{h}.{comp} * vr1 + w2{h}.{comp} * vr2 + w3{h}.{comp} * vr3;\n");
    }
    values += "        }\n    }\n";
    let rest = format!("{}{}{}", &rest[..values_from], values, &rest[values_to..]);
    format!("{}{}{}", &halved[..from], scores, rest)
}

/// `p[0].y` pairs of `x2`'s values from pair `p[0].x` as f16, a pair a word of `q` at the same place: a cache's rows
/// as the halves [`attention_part_group_halved`] reads.
pub(in crate::chain) const HALVE: &str = r#"
@group(0) @binding(0) var<storage, read> unused: array<u32>;
@group(0) @binding(1) var<storage, read> x2: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> q: array<u32>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 256u;
    if (i >= p[0].y) { return; }
    let j = p[0].x + i;
    q[j] = pack2x16float(x2[j]);
}
"#;

/// Unpack `p[0].z` pairs of f16 halves from `q[p[0].x + i]` into f32 `x2[p[0].y + i]`.
pub(in crate::chain) const UNHALVE: &str = r#"
@group(0) @binding(0) var<storage, read> unused: array<u32>;
@group(0) @binding(1) var<storage, read> q: array<u32>;
@group(0) @binding(2) var<storage, read_write> x2: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 256u;
    if (i >= p[0].z) { return; }
    x2[p[0].y + i] = unpack2x16float(q[p[0].x + i]);
}
"#;

/// [`STORE_ROWS`] into a cache held as f16 halves ([`HALVE`]'s): `p[1].x` rows of `p[0].x` pairs of `x2`'s values, each
/// into row `p[0].y + r` of `p[0].z` pairs from pair `p[0].w`, two halves a word. A cache whose only copy is its halves
/// takes its new rows so.
pub(in crate::chain) const STORE_ROWS_HALVED: &str = r#"
@group(0) @binding(0) var<storage, read> unused: array<u32>;
@group(0) @binding(1) var<storage, read> x2: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> q: array<u32>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 256u;
    let len = p[0].x;
    if (i >= len * p[1].x) { return; }
    let r = i / len;
    q[(p[0].y + r) * p[0].z + p[0].w + i % len] = pack2x16float(x2[i]);
}
"#;

/// [`STORE_ROWS_HALVED`] with each value rounded to the nearest half first, ties to even. WGSL leaves
/// `pack2x16float`'s rounding to the adapter, and Windows' software one cuts towards zero; a value that is a half
/// already packs as itself on any. (Under 2^-14 the halves are 2^-24 apart; above, the 13 bits an f32 has more are
/// rounded off, a carry going on into the exponent as it should.)
pub(in crate::chain) fn store_rows_halved_nearest() -> String {
    let swap = |s: &str, old: &str, new: &str| {
        assert_eq!(s.matches(old).count(), 1, "the halves' store: {old}");
        s.replace(old, new)
    };
    let s = swap(STORE_ROWS_HALVED, "pack2x16float(x2[i])", "pack2x16float(nearest(x2[i]))");
    swap(
        &s,
        "@compute",
        r#"fn nearest(v: vec2<f32>) -> vec2<f32> {
    let u = bitcast<vec2<u32>>(v);
    let normal = bitcast<vec2<f32>>((u + 0xfffu + ((u >> vec2<u32>(13u)) & vec2<u32>(1u))) & vec2<u32>(0xffffe000u));
    let small = round(v * 16777216.0) / 16777216.0;
    return select(normal, small, abs(v) < vec2<f32>(0.00006103515625));
}

@compute"#,
    )
}

/// [`attention_part_group`] for QSA's entries ([`QSA_ATTENTION_PART`]'s: a query's kept blocks' positions from `list`,
/// then its tail block's), the grid's third axis the queries, the parts laid out as [`ATTENTION_ROWS_PART`]'s for
/// [`ATTENTION_ROWS_JOIN`]: the same sums as the step's kernel over the same entries, so a query that keeps every
/// block gets the dense attention's bits. `p` as [`QSA_ATTENTION_PART`]'s. (Flash-Next past its dense span: 24 query
/// heads over 2 KV heads of 256, some 2,100 entries a query; a workgroup a head read each key and value twelve times
/// over, 74 us a layer for a step's row and 163 for a check's four.)
pub(in crate::chain) fn qsa_attention_part_group(g: usize) -> String {
    let swap = |s: String, old: &str, new: &str, times: usize| {
        assert_eq!(s.matches(old).count(), times, "QSA's grouped parts: {old}");
        s.replace(old, new)
    };
    let s = attention_part_group(g);
    let s = swap(
        s,
        "@group(0) @binding(2) var<storage, read_write> y: array<f32>;\n@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;\n",
        "@group(0) @binding(2) var<storage, read> list: array<u32>;\n@group(0) @binding(6) var<storage, read_write> y: array<f32>;\n@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;\n// each of the run's entries' position\nvar<workgroup> place: array<u32, 256>;\n",
        1,
    );
    let s = swap(s, "fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {", "fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_index) li: u32) {", 1);
    let s = swap(
        s,
        "    let hi = p[0].w;\n    let lo = p[1].x;\n",
        "    let ratio = p[1].x;\n    let keep = p[1].w;\n    let rows = nwg.z;\n    let r = wg.z;\n    let pos = p[0].w + r;\n    let visible = (pos + 1u) / ratio;\n    let count = min(visible, keep);\n    let entries = count * ratio + (pos + 1u - visible * ratio);\n",
        1,
    );
    let s = swap(s, "buf[i] = q4[grp * G * hd4 + i];", "buf[i] = q4[(r * n_h + grp * G) * hd4 + i];", 1);
    let s = swap(
        s,
        "    let start = lo + run * 256u;\n    let end = min(start + 256u, hi);\n    let t = start + li;\n    let live = t < end;\n",
        "    let start = run * 256u;\n    let end = min(start + 256u, entries);\n    let e = start + li;\n    let live = e < end;\n    // the entry's position: a kept block's, or the tail's\n    var t = 0u;\n    if (e < count * ratio) {\n        t = list[r * keep + e / ratio] * ratio + e % ratio;\n    } else {\n        t = visible * ratio + (e - count * ratio);\n    }\n    place[li] = t;\n",
        1,
    );
    let s = swap(s, "    let vb = start * row4 + kvd4 + kh * hd4 + d4;\n", "    let vb = kvd4 + kh * hd4 + d4;\n", 1);
    let s = swap(s, "let v = kv4[vb + i * row4];", "let v = kv4[vb + place[i] * row4];", 1);
    let s = swap(s, "let ml = n_h * hd + n_h * runs * hd + ((grp * G + ", "let ml = rows * n_h * hd + rows * n_h * runs * hd + ((r * n_h + grp * G + ", g);
    swap(s, "let at = n_h * hd + ((grp * G + ", "let at = rows * n_h * hd + ((r * n_h + grp * G + ", g)
}

/// The query heads [`ATTENTION_PART_GROUP`] takes at once of `per_kv` a KV head, `head_dim` wide: all of them, else
/// the largest whole share of them it has room for (Flash-Next's 12 of 256 in two sixes); None where none
/// ([`attention_group_for`]). `spare`: workgroup memory the kernel's variant takes besides (QSA's entries' positions).
pub(in crate::chain) fn attention_group_of(per_kv: usize, head_dim: usize, workgroup_bytes: u32, spare: u32) -> Option<usize> {
    (2..=per_kv.min(8)).rev().find(|g| per_kv % g == 0 && attention_group_for(*g, head_dim, workgroup_bytes.saturating_sub(spare)))
}

/// Whether a step's attention parts take a KV head's group of `g` query heads of `head_dim` at once
/// ([`ATTENTION_PART_GROUP`]): 2 to 8 of them, the head 64, 128 or 256 wide, the shares' sums within the kernel's
/// memory (26.6 KB of the workgroup's, where a device allows it).
pub(in crate::chain) fn attention_group_for(g: usize, head_dim: usize, workgroup_bytes: u32) -> bool {
    matches!(head_dim, 64 | 128 | 256) && (2..=8).contains(&g) && g * (256 - head_dim / 4) <= 1152 && workgroup_bytes >= 26_624
}

/// [`SOFTMAX_ROWS_SUMS`] of a causal attention's scores ([`Recorder::attention_rows_wide`]'s with `causal`): row `r`
/// (the query at `p[1].x + r`) over the positions to its own, the last `p[1].y` of them where that is not 0, the rest
/// of its `n` weights 0. `p[0]`: `n`, the positions there are, the rows, the scale's bits.
pub(in crate::chain) const SOFTMAX_ROWS_CAUSAL: &str = r#"
@group(0) @binding(6) var<storage, read_write> x: array<f32>;
@group(0) @binding(7) var<storage, read_write> sums: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;
var<workgroup> part: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n = p[0].x;
    let valid = p[0].y;
    let rows = p[0].z;
    let scale = bitcast<f32>(p[0].w);
    let window = p[1].y;
    let row = wg.x + wg.y * 65535u;
    if (row >= rows) { return; }
    // the row's query's position, and the positions it sees: to its own, the last `window` of them where it has one
    let pos = p[1].x + row;
    let hi = min(valid, pos + 1u);
    var lo = 0u;
    if (window > 0u && pos + 1u > window) { lo = pos + 1u - window; }
    let at = row * n;
    var m = -3.4e38;
    for (var i = lo + li; i < hi; i += 256u) { m = max(m, x[at + i] * scale); }
    part[li] = m;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) { part[li] = max(part[li], part[li + s]); }
        workgroupBarrier();
    }
    let top = part[0];
    workgroupBarrier();
    var t = 0.0;
    for (var i = li; i < n; i += 256u) {
        var e = 0.0;
        if (i >= lo && i < hi) { e = exp(x[at + i] * scale - top); }
        x[at + i] = e;
        t += e;
    }
    part[li] = t;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) { part[li] += part[li + s]; }
        workgroupBarrier();
    }
    if (li == 0u) { sums[row] = part[0]; }
}
"#;

/// [`Recorder::attention_rows_wide`]'s weights: each of `rows` rows of `n` scores (its first `valid` a key's, the rest
/// padding) times `scale`, less the row's largest, through exp (the largest weight 1: f16's range, for the values'
/// matmul), in place, padding's weights 0, and the row's sum into `sums`.
pub(in crate::chain) const SOFTMAX_ROWS_SUMS: &str = r#"
@group(0) @binding(6) var<storage, read_write> x: array<f32>;
@group(0) @binding(7) var<storage, read_write> sums: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;
var<workgroup> part: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n = p[0].x;
    let valid = p[0].y;
    let rows = p[0].z;
    let scale = bitcast<f32>(p[0].w);
    let row = wg.x + wg.y * 65535u;
    if (row >= rows) { return; }
    let at = row * n;
    var m = -3.4e38;
    for (var i = li; i < valid; i += 256u) { m = max(m, x[at + i] * scale); }
    part[li] = m;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) { part[li] = max(part[li], part[li + s]); }
        workgroupBarrier();
    }
    let top = part[0];
    workgroupBarrier();
    var t = 0.0;
    for (var i = li; i < n; i += 256u) {
        var e = 0.0;
        if (i < valid) { e = exp(x[at + i] * scale - top); }
        x[at + i] = e;
        t += e;
    }
    part[li] = t;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (li < s) { part[li] += part[li + s]; }
        workgroupBarrier();
    }
    if (li == 0u) { sums[row] = part[0]; }
}
"#;

/// Rows `r0 ..` of `src` (`n` of them, `stride` apart), their columns `at .. at + width`, as rows `out` long (zeros
/// past `width`): f32 (`half` 0), or f16 two a word (`half` 1, `out` even), the rows past `n` to `padded` zeros. An f16
/// matmul's weights or its rows for [`Recorder::attention_rows_wide`] (a head padded to 16's).
pub(in crate::chain) const SLICE_ROWS: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

// column `c` of row `r` (zero past the rows and the columns)
fn at_rc(r: u32, c: u32) -> f32 {
    if (r >= p[0].x || c >= p[0].w) { return 0.0; }
    return src[(p[1].x + r) * p[0].y + p[0].z + c];
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let half = p[1].y;
    let padded = p[1].z;
    let out = p[1].w;
    let i = id.x + id.y * nw.x * 256u;
    if (half == 1u) {
        let w2 = out / 2u;
        if (i >= padded * w2) { return; }
        let r = i / w2;
        let c = (i % w2) * 2u;
        dst[i] = pack2x16float(vec2<f32>(at_rc(r, c), at_rc(r, c + 1u)));
    } else {
        if (i >= padded * out) { return; }
        dst[i] = bitcast<u32>(at_rc(i / out, i % out));
    }
}
"#;

/// `src`'s rows (`n` of them, `stride` apart), their columns `at .. at + width`, transposed into f16 rows `padded` long
/// (two a word, the columns past `n` zeros): the values as an f16 matmul's weights for [`Recorder::attention_rows_wide`].
pub(in crate::chain) const TRANSPOSE_F16: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(6) var<storage, read_write> dst: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let n = p[0].x;
    let stride = p[0].y;
    let at = p[0].z;
    let width = p[0].w;
    let half = p[1].x / 2u;
    let i = id.x + id.y * nw.x * 256u;
    if (i >= width * half) { return; }
    let c = i / half;
    let r = (i % half) * 2u;
    var v = vec2<f32>(0.0);
    if (r < n) { v.x = src[r * stride + at + c]; }
    if (r + 1u < n) { v.y = src[(r + 1u) * stride + at + c]; }
    dst[i] = pack2x16float(v);
}
"#;

/// `o`'s rows (`rows` of `width`) over their sums, into `y`'s rows `r0 ..` (`stride` apart) at column `at`.
pub(in crate::chain) const DIVIDE_ROWS_INTO: &str = r#"
@group(0) @binding(0) var<storage, read> o: array<f32>;
@group(0) @binding(1) var<storage, read> sums: array<f32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let rows = p[0].x;
    let width = p[0].y;
    let stride = p[0].z;
    let at = p[0].w;
    let r0 = p[1].x;
    let i = id.x + id.y * nw.x * 256u;
    if (i >= rows * width) { return; }
    let r = i / width;
    y[(r0 + r) * stride + at + i % width] = o[i] / sums[r];
}
"#;
