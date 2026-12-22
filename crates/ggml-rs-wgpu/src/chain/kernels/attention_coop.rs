//! A prompt's (and a diffusion's) attention on the tensor cores: the causal kernels, the full ones and QSA's masked ones, each made for its head's width.

/// A prompt's causal attention on the tensor cores ([`attention_coop`]'s kernel before its head's width is put in), a
/// workgroup of 4 subgroups a (head `h`, 32 queries), the keys 32 at a time: each block's scores `q . k` (f16 into
/// f32), a subgroup's 16 queries by 16 keys, stored for the softmax; a first pass over the blocks finds each query's
/// largest score and its sum (a thread a query's 8 keys of a block, its 4 threads' joined), the second its weights
/// (as f16) and the values they weigh, a subgroup's 16 queries by half the head. `q16`: the queries `[rows, n_h, hd]`
/// as f16 (padded to 32 rows), `kv16` the cache's rows as f16 (padded to 32 positions); `y` the output `[rows, n_h,
/// hd]` (the padding's rows past it, in what is scratch).
pub(in crate::chain) const ATTENTION_COOP: &str = r#"enable f16;
enable wgpu_cooperative_matrix;
struct Params { n_h: u32, n_kv: u32, past: u32, rows: u32, kv_len: u32, scale: u32, _pad0: u32, _pad1: u32, }
@group(0) @binding(0) var<storage, read> kv16: array<f16>;
@group(0) @binding(1) var<storage, read> q16: array<f16>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

const HD: u32 = HEAD_DIMu;
// a block's scores [query][key] and its weights the same way as f16 (8 vec4s a query); each thread's largest score
// and sum, for its query's 4 threads to join
var<workgroup> s_sh: array<f32, 1024>;
var<workgroup> p_sh: array<vec4<f16>, 256>;
var<workgroup> m_sh: array<f32, 128>;
var<workgroup> l_sh: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let q0 = wg.y * 32u;
    let sg = li / 32u;
    // the subgroup's 16 queries, and its 16 keys of a block's scores (its half of the head's values)
    let rg = sg / 2u;
    let half = sg % 2u;
    let kh = h / (p.n_h / p.n_kv);
    let kvd = p.n_kv * HD;
    let row = 2u * kvd;
    let qs = p.n_h * HD;
    let scale = bitcast<f32>(p.scale);
    // the thread's query of the 32 and its 8 keys of a block
    let tr = li / 4u;
    let tc = (li % 4u) * 8u;
    let qpos = p.past + q0 + tr;
    // the blocks the last query sees
    let hi = min(p.kv_len, p.past + q0 + 32u);
    let blocks = (hi + 31u) / 32u;
    var m = -3.4e38;
    var l = 0.0;
    for (var kb = 0u; kb < blocks; kb++) {
SCORES
        for (var j = 0u; j < 8u; j++) {
            let kp = kb * 32u + tc + j;
            if (kp <= qpos && kp < p.kv_len) {
                let sv = s_sh[tr * 32u + tc + j] * scale;
                if (sv > m) {
                    l = l * exp(m - sv) + 1.0;
                    m = sv;
                } else {
                    l += exp(sv - m);
                }
            }
        }
        workgroupBarrier();
    }
    m_sh[li] = m;
    l_sh[li] = l;
    workgroupBarrier();
    let r4 = tr * 4u;
    let mq = max(max(m_sh[r4], m_sh[r4 + 1u]), max(m_sh[r4 + 2u], m_sh[r4 + 3u]));
    var lq = 0.0;
    for (var i = 0u; i < 4u; i++) {
        if (l_sh[r4 + i] > 0.0) { lq += l_sh[r4 + i] * exp(m_sh[r4 + i] - mq); }
    }
    let inv = 1.0 / lq;
DECLARE_O
    for (var kb = 0u; kb < blocks; kb++) {
SCORES
        var e = array<f32, 8>();
        for (var j = 0u; j < 8u; j++) {
            let kp = kb * 32u + tc + j;
            if (kp <= qpos && kp < p.kv_len) { e[j] = exp(s_sh[tr * 32u + tc + j] * scale - mq) * inv; }
        }
        let pi = (tr * 32u + tc) / 4u;
        p_sh[pi] = vec4<f16>(vec4<f32>(e[0], e[1], e[2], e[3]));
        p_sh[pi + 1u] = vec4<f16>(vec4<f32>(e[4], e[5], e[6], e[7]));
        workgroupBarrier();
        for (var kk = 0u; kk < 32u; kk += 16u) {
            let ia = (rg * 512u + kk) / 4u;
            let s8 = 8u;
            let a = coopLoadT<coop_mat16x16<f16, A>>(&p_sh[ia], s8);
VALUES
        }
        workgroupBarrier();
    }
STORES
}
"#;

/// [`ATTENTION_COOP`]'s block of scores: the subgroup's 16 queries by 16 keys over the head (every index and stride a
/// `let` of its own, for naga's SPIR-V), stored for the softmax.
pub(in crate::chain) const ATTENTION_COOP_SCORES: &str = r#"        {
            var acc = coop_mat16x16<f32, C>();
            for (var dd = 0u; dd < HD; dd += 16u) {
                let ia = (q0 + rg * 16u) * qs + h * HD + dd;
                let ib = (kb * 32u + half * 16u) * row + kh * HD + dd;
                let a = coopLoadT<coop_mat16x16<f16, A>>(&q16[ia], qs);
                let b = coopLoad<coop_mat16x16<f16, B>>(&kv16[ib], row);
                acc = coopMultiplyAdd(a, b, acc);
            }
            let io = rg * 512u + half * 16u;
            let s32 = 32u;
            coopStoreT(acc, &s_sh[io], s32);
        }
        workgroupBarrier();
"#;

/// [`ATTENTION_COOP`] for a head `hd` wide (a multiple of 32, to 256): a subgroup's half of it `hd / 32` fragments.
pub(in crate::chain) fn attention_coop(hd: usize) -> String {
    let frags = hd / 32;
    let declare: String = (0..frags).map(|f| format!("    var o{f} = coop_mat16x16<f32, C>();\n")).collect();
    let values: String = (0..frags)
        .map(|f| format!("            {{\n                let ib = (kb * 32u + kk) * row + kvd + kh * HD + half * (HD / 2u) + {f}u * 16u;\n                let b = coopLoadT<coop_mat16x16<f16, B>>(&kv16[ib], row);\n                o{f} = coopMultiplyAdd(a, b, o{f});\n            }}\n"))
        .collect();
    let stores: String = (0..frags)
        .map(|f| format!("    {{\n        let io = (q0 + rg * 16u) * qs + h * HD + half * (HD / 2u) + {f}u * 16u;\n        coopStoreT(o{f}, &y[io], qs);\n    }}\n"))
        .collect();
    ATTENTION_COOP
        .replace("HEAD_DIM", &hd.to_string())
        .replace("SCORES\n", ATTENTION_COOP_SCORES)
        .replace("DECLARE_O\n", &declare)
        .replace("VALUES\n", &values)
        .replace("STORES\n", &stores)
}

/// [`attention_coop`]'s attention with the keys 128 a block (`attention_coop_wide`'s kernel before its head's width is
/// put in): a workgroup of 4 subgroups a (head `h`, 32 queries) still. A block's scores a subgroup's 32 queries by 32
/// keys, four sums at once (a step of the head two loads of queries and two of keys for four multiplies, where the
/// 32-key kernel's one sum took two loads a multiply and went a multiply after another); its softmax a thread a
/// query's 32 keys, four at a time; its values a subgroup's 32 queries by a quarter of the head, a step of 16 keys two
/// loads of weights and the quarter's of values. A fifth of the barriers a key, half the loads. `kv16` padded to 128
/// positions (zeros: a weight of none times a value).
pub(in crate::chain) const ATTENTION_COOP_WIDE: &str = r#"enable f16;
enable wgpu_cooperative_matrix;
struct Params { n_h: u32, n_kv: u32, past: u32, rows: u32, kv_len: u32, scale: u32, _pad0: u32, _pad1: u32, }
@group(0) @binding(0) var<storage, read> kv16: array<f16>;
@group(0) @binding(1) var<storage, read> q16: array<f16>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

const HD: u32 = HEAD_DIMu;
// a block's scores [query][key] (32 by 128) and its weights the same way as f16 (32 vec4s a query); each thread's
// largest score and sum, for its query's 4 threads to join
var<workgroup> s_sh: array<f32, 4096>;
var<workgroup> p_sh: array<vec4<f16>, 1024>;
var<workgroup> m_sh: array<f32, 128>;
var<workgroup> l_sh: array<f32, 128>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let q0 = wg.y * 32u;
    let sg = li / 32u;
    let kh = h / (p.n_h / p.n_kv);
    let kvd = p.n_kv * HD;
    let row = 2u * kvd;
    let qs = p.n_h * HD;
    let scale = bitcast<f32>(p.scale);
    // the thread's query of the 32 and its 32 keys of a block
    let tr = li / 4u;
    let tc = (li % 4u) * 32u;
    let sb = tr * 128u + tc;
LIMIT
    let blocks = (hi + 127u) / 128u;
    let none = vec4<f32>(-3.4e38);
    var m = -3.4e38;
    var l = 0.0;
    for (var kb = 0u; kb < blocks; kb++) {
SCORES
        // the block's largest of the thread's 32, then its sum against the largest so far
        var bm = none;
        for (var j = 0u; j < 32u; j += 4u) {
            let kp = vec4<u32>(kb * 128u + tc + j) + vec4<u32>(0u, 1u, 2u, 3u);
            let sv = vec4<f32>(s_sh[sb + j], s_sh[sb + j + 1u], s_sh[sb + j + 2u], s_sh[sb + j + 3u]) * scale;
            bm = max(bm, select(none, sv, (kp <= vec4<u32>(qpos)) & (kp < vec4<u32>(p.kv_len))));
        }
        let top = max(m, max(max(bm.x, bm.y), max(bm.z, bm.w)));
        var add = vec4<f32>(0.0);
        for (var j = 0u; j < 32u; j += 4u) {
            let kp = vec4<u32>(kb * 128u + tc + j) + vec4<u32>(0u, 1u, 2u, 3u);
            let sv = vec4<f32>(s_sh[sb + j], s_sh[sb + j + 1u], s_sh[sb + j + 2u], s_sh[sb + j + 3u]) * scale;
            add += select(vec4<f32>(0.0), exp(sv - vec4<f32>(top)), (kp <= vec4<u32>(qpos)) & (kp < vec4<u32>(p.kv_len)));
        }
        l = l * exp(m - top) + add.x + add.y + add.z + add.w;
        m = top;
        workgroupBarrier();
    }
    m_sh[li] = m;
    l_sh[li] = l;
    workgroupBarrier();
    let r4 = tr * 4u;
    let mq = max(max(m_sh[r4], m_sh[r4 + 1u]), max(m_sh[r4 + 2u], m_sh[r4 + 3u]));
    var lq = 0.0;
    for (var i = 0u; i < 4u; i++) {
        if (l_sh[r4 + i] > 0.0) { lq += l_sh[r4 + i] * exp(m_sh[r4 + i] - mq); }
    }
    let inv = 1.0 / lq;
DECLARE_O
    for (var kb = 0u; kb < blocks; kb++) {
SCORES
        for (var j = 0u; j < 32u; j += 4u) {
            let kp = vec4<u32>(kb * 128u + tc + j) + vec4<u32>(0u, 1u, 2u, 3u);
            let sv = vec4<f32>(s_sh[sb + j], s_sh[sb + j + 1u], s_sh[sb + j + 2u], s_sh[sb + j + 3u]) * scale;
            let e = select(vec4<f32>(0.0), exp(sv - vec4<f32>(mq)) * inv, (kp <= vec4<u32>(qpos)) & (kp < vec4<u32>(p.kv_len)));
            p_sh[(sb + j) / 4u] = vec4<f16>(e);
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 128u; kk += 16u) {
            let ia0 = kk / 4u;
            let ia1 = (2048u + kk) / 4u;
            let s32 = 32u;
            let pa = coopLoadT<coop_mat16x16<f16, A>>(&p_sh[ia0], s32);
            let pb = coopLoadT<coop_mat16x16<f16, A>>(&p_sh[ia1], s32);
VALUES
        }
        workgroupBarrier();
    }
STORES
}
"#;

/// [`ATTENTION_COOP_WIDE`]'s block of scores: the subgroup's 32 queries by its 32 keys of the block over the head, four
/// sums (every index and stride a `let` of its own, for naga's SPIR-V), stored for the softmax.
pub(in crate::chain) const ATTENTION_COOP_WIDE_SCORES: &str = r#"        {
            var a00 = coop_mat16x16<f32, C>();
            var a01 = coop_mat16x16<f32, C>();
            var a10 = coop_mat16x16<f32, C>();
            var a11 = coop_mat16x16<f32, C>();
            for (var dd = 0u; dd < HD; dd += 16u) {
                let iq0 = q0 * qs + h * HD + dd;
                let iq1 = (q0 + 16u) * qs + h * HD + dd;
                let ik0 = (kb * 128u + sg * 32u) * row + kh * HD + dd;
                let ik1 = (kb * 128u + sg * 32u + 16u) * row + kh * HD + dd;
                let qa = coopLoadT<coop_mat16x16<f16, A>>(&q16[iq0], qs);
                let qb = coopLoadT<coop_mat16x16<f16, A>>(&q16[iq1], qs);
                let ka = coopLoad<coop_mat16x16<f16, B>>(&kv16[ik0], row);
                let kc = coopLoad<coop_mat16x16<f16, B>>(&kv16[ik1], row);
                a00 = coopMultiplyAdd(qa, ka, a00);
                a01 = coopMultiplyAdd(qa, kc, a01);
                a10 = coopMultiplyAdd(qb, ka, a10);
                a11 = coopMultiplyAdd(qb, kc, a11);
            }
            let io00 = sg * 32u;
            let io01 = sg * 32u + 16u;
            let io10 = 2048u + sg * 32u;
            let io11 = 2048u + sg * 32u + 16u;
            let s128 = 128u;
            coopStoreT(a00, &s_sh[io00], s128);
            coopStoreT(a01, &s_sh[io01], s128);
            coopStoreT(a10, &s_sh[io10], s128);
            coopStoreT(a11, &s_sh[io11], s128);
        }
        workgroupBarrier();
"#;

/// [`ATTENTION_COOP_WIDE`] for a head `hd` wide (64, 128 or 256: a subgroup's quarter of it `hd / 64` fragments), every
/// query over every position with `full` (no causal mask).
pub(in crate::chain) fn attention_coop_wide(hd: usize, full: bool) -> String {
    let frags = hd / 64;
    let declare: String = (0..2).flat_map(|q| (0..frags).map(move |f| format!("    var o{q}_{f} = coop_mat16x16<f32, C>();\n"))).collect();
    let values: String = (0..frags)
        .map(|f| {
            format!(
                "            {{\n                let ib = (kb * 128u + kk) * row + kvd + kh * HD + sg * (HD / 4u) + {f}u * 16u;\n                let vb = coopLoadT<coop_mat16x16<f16, B>>(&kv16[ib], row);\n                o0_{f} = coopMultiplyAdd(pa, vb, o0_{f});\n                o1_{f} = coopMultiplyAdd(pb, vb, o1_{f});\n            }}\n"
            )
        })
        .collect();
    let stores: String = (0..2)
        .flat_map(|q| (0..frags).map(move |f| format!("    {{\n        let io = (q0 + {q}u * 16u) * qs + h * HD + sg * (HD / 4u) + {f}u * 16u;\n        coopStoreT(o{q}_{f}, &y[io], qs);\n    }}\n")))
        .collect();
    let limit = if full {
        "    // every position, the last query's and the first's alike\n    let qpos = p.kv_len;\n    let hi = p.kv_len;"
    } else {
        "    let qpos = p.past + q0 + tr;\n    // the blocks the last query sees\n    let hi = min(p.kv_len, p.past + q0 + 32u);"
    };
    ATTENTION_COOP_WIDE
        .replace("HEAD_DIM", &hd.to_string())
        .replace("LIMIT", limit)
        .replace("SCORES\n", ATTENTION_COOP_WIDE_SCORES)
        .replace("DECLARE_O\n", &declare)
        .replace("VALUES\n", &values)
        .replace("STORES\n", &stores)
}

/// A prompt's (or a diffusion's) attention on the tensor cores in one pass over the keys (`attention_coop_one`'s
/// kernel before its head's width is put in): [`ATTENTION_COOP_WIDE`]'s blocks of 128 keys, each block's scores made
/// once. A query's weights are `exp(score - c)` against a reference `c` of its own, its first block's largest score:
/// a later block's largest more than 8 past it makes that the reference, and the query's sums so far (its row of the
/// values' sums, and its weights' sum) are scaled down to it. The tensor cores' sums cannot be scaled a row each
/// where they are, so a workgroup with such a query stores its sums to the output, scales the rows there and loads
/// them back (rare: a block where some query's largest score grew by more than 8); at the end the sums are stored and
/// each row divided by its weights' sum the same way. The scores twice was 8.1 of a layer's 18.5 ms (2,048 queries
/// over 15,360 positions), the exponentials none of it.
pub(in crate::chain) const ATTENTION_COOP_ONE: &str = r#"enable f16;
enable wgpu_cooperative_matrix;
struct Params { n_h: u32, n_kv: u32, past: u32, rows: u32, kv_len: u32, scale: u32, _pad0: u32, _pad1: u32, }
@group(0) @binding(0) var<storage, read> kv16: array<f16>;
@group(0) @binding(1) var<storage, read> q16: array<f16>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

const HD: u32 = HEAD_DIMu;
// a block's scores [query][key] (32 by 128, 32 vec4s a query: a thread's 32 of them 8 loads) and its weights the same
// way as f16; each thread's largest score of the block (then, at the end, its sum), and whether some query's
// reference moves at this block (set by a thread that sees it, cleared by the first once the sums are scaled)
var<workgroup> s_sh: array<vec4<f32>, 1024>;
var<workgroup> p_sh: array<vec4<f16>, 1024>;
var<workgroup> m_sh: array<f32, 128>;
// (the flag is four words, not one: after the arrays, a lone u32 had NVIDIA's Vulkan driver (580, an A2 on Linux)
// lay the workgroup's memory out one way for the tensor cores' loads of `p_sh` and another for the threads' stores, the
// loads 8 bytes early: each query's weights shifted by four, the first query's the scores' last bytes, NaN)
var<workgroup> moved: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let q0 = wg.y * 32u;
    let sg = li / 32u;
    let kh = h / (p.n_h / p.n_kv);
    let qs = p.n_h * HD;
    let scale = bitcast<f32>(p.scale);
    // the cache's f16 copy a fragment at a time ([`crate::shaders::KV_F16_TILED`]): the 16-position blocks a KV head
    // has, and where the values' fragments begin
    let nb = ((p.kv_len + 127u) / 128u) * 8u;
    let voff = p.n_kv * nb * HD * 16u;
    // the thread's query of the 32, its 32 keys of a block, and its quarter of the query's row of the output
    let tr = li / 4u;
    let tc = (li % 4u) * 32u;
    let sb = tr * 128u + tc;
    let r4 = tr * 4u;
    let yb = (q0 + tr) * qs + h * HD + (li % 4u) * (HD / 4u);
LIMIT
    let blocks = (hi + 127u) / 128u;
    let none = vec4<f32>(-3.4e38);
    // the query's reference (none yet) and the thread's keys' weights' sum against it
    var c = -3.4e38;
    var l = 0.0;
DECLARE_O
    for (var kb = 0u; kb < blocks; kb++) {
SCORES
        // the thread's 32 scores of the block (those the query does not see none), and their largest
LOAD_S
        let tm = max(max(bm.x, bm.y), max(bm.z, bm.w));
        m_sh[li] = tm;
        // (a thread whose largest is more than 8 past its query's reference: that reference moves, as below)
        if (c > -1.0e38 && tm > c + 8.0) { moved[0] = 1u; }
        let go = workgroupUniformLoad(&moved[0]);
        // the block's largest for the query: its first is the reference, one more than 8 past the reference the new
        // one, what is summed so far scaled down to it
        let bq = max(max(m_sh[r4], m_sh[r4 + 1u]), max(m_sh[r4 + 2u], m_sh[r4 + 3u]));
        var factor = 1.0;
        if (bq > -1.0e38) {
            if (c < -1.0e38) {
                c = bq;
            } else if (bq > c + 8.0) {
                factor = exp(c - bq);
                c = bq;
            }
        }
        l *= factor;
        if (go != 0u) {
STORES
            storageBarrier();
            workgroupBarrier();
            if (factor != 1.0) {
                for (var d = 0u; d < HD / 4u; d++) { y[yb + d] = y[yb + d] * factor; }
            }
            if (li == 0u) { moved[0] = 0u; }
            storageBarrier();
            workgroupBarrier();
RELOADS
        }
        // (a query that has seen no key yet: no weights)
        let on = select(0.0, 1.0, c > -1.0e38);
        var add = vec4<f32>(0.0);
WEIGHTS
        l += add.x + add.y + add.z + add.w;
        workgroupBarrier();
        for (var kk = 0u; kk < 128u; kk += 16u) {
            let ia0 = kk / 4u;
            let ia1 = (2048u + kk) / 4u;
            let s32 = 32u;
            let pa = coopLoadT<coop_mat16x16<f16, A>>(&p_sh[ia0], s32);
            let pb = coopLoadT<coop_mat16x16<f16, A>>(&p_sh[ia1], s32);
VALUES
        }
        workgroupBarrier();
    }
    // the query's weights' sum (its 4 threads': one reference), and its row over it
    m_sh[li] = l;
    workgroupBarrier();
    let lq = m_sh[r4] + m_sh[r4 + 1u] + m_sh[r4 + 2u] + m_sh[r4 + 3u];
    let inv = 1.0 / max(lq, 1.0e-30);
STORES
    storageBarrier();
    workgroupBarrier();
    for (var d = 0u; d < HD / 4u; d++) { y[yb + d] = y[yb + d] * inv; }
}
"#;

/// [`ATTENTION_COOP_ONE`] for a head `hd` wide (64, 128 or 256), every query over every position with `full`.
pub(in crate::chain) fn attention_coop_one(hd: usize, full: bool) -> String {
    attention_coop_one_of(hd, full, true)
}

/// [`ATTENTION_COOP_ONE`] over a cache of f16 rows as they lie (each position's keys then its values, `kv16` padded to
/// 128 positions with rows whose weights are none: a cache held as halves, read where it is), not its copy a fragment at
/// a time: the keys' and values' fragments loaded as [`ATTENTION_COOP_WIDE`] loads them. A causal attention.
pub(in crate::chain) fn attention_coop_one_rows(hd: usize) -> String {
    attention_coop_one_of(hd, false, false)
}

fn attention_coop_one_of(hd: usize, full: bool, tiled: bool) -> String {
    let frags = hd / 64;
    let declare: String = (0..2).flat_map(|q| (0..frags).map(move |f| format!("    var o{q}_{f} = coop_mat16x16<f32, C>();\n"))).collect();
    let values: String = (0..frags)
        .map(|f| {
            if tiled {
                format!(
                    "            {{\n                let ib = voff + ((kh * nb + kb * 8u + kk / 16u) * (HD / 16u) + sg * (HD / 64u) + {f}u) * 256u;\n                let sv = 16u;\n                let vb = coopLoadT<coop_mat16x16<f16, B>>(&kv16[ib], sv);\n                o0_{f} = coopMultiplyAdd(pa, vb, o0_{f});\n                o1_{f} = coopMultiplyAdd(pb, vb, o1_{f});\n            }}\n"
                )
            } else {
                format!(
                    "            {{\n                let ib = (kb * 128u + kk) * row + kvd + kh * HD + sg * (HD / 4u) + {f}u * 16u;\n                let vb = coopLoadT<coop_mat16x16<f16, B>>(&kv16[ib], row);\n                o0_{f} = coopMultiplyAdd(pa, vb, o0_{f});\n                o1_{f} = coopMultiplyAdd(pb, vb, o1_{f});\n            }}\n"
                )
            }
        })
        .collect();
    // (a subgroup's sums' places in the output: its 32 queries' rows, its quarter of the head)
    let place = |q: usize, f: usize| format!("(q0 + {q}u * 16u) * qs + h * HD + sg * (HD / 4u) + {f}u * 16u");
    let stores: String = (0..2).flat_map(|q| (0..frags).map(move |f| (q, f))).map(|(q, f)| format!("    {{\n        let io = {};\n        coopStoreT(o{q}_{f}, &y[io], qs);\n    }}\n", place(q, f))).collect();
    let reloads: String = (0..2).flat_map(|q| (0..frags).map(move |f| (q, f))).map(|(q, f)| format!("    {{\n        let io = {};\n        o{q}_{f} = coopLoadT<coop_mat16x16<f32, C>>(&y[io], qs);\n    }}\n", place(q, f))).collect();
    // the thread's scores four at a time, each its own name (an array of them would be memory, not registers)
    let load: String = (0..8)
        .map(|j| {
            format!(
                "        let k{j} = vec4<u32>(kb * 128u + tc + {o}u) + vec4<u32>(0u, 1u, 2u, 3u);\n        let v{j} = select(none, s_sh[(sb + {o}u) / 4u] * scale, (k{j} <= vec4<u32>(qpos)) & (k{j} < vec4<u32>(p.kv_len)));\n",
                o = 4 * j
            )
        })
        .chain(std::iter::once(format!("        let bm = {};\n", (1..8).fold("v0".to_string(), |m, j| format!("max({m}, v{j})")))))
        .collect();
    // (a weight as the tensor cores read it, f16, and the sum of those)
    let weights: String = (0..8).map(|j| format!("        let w{j} = vec4<f16>(exp(v{j} - vec4<f32>(c)) * on);\n        p_sh[(sb + {o}u) / 4u] = w{j};\n        add += vec4<f32>(w{j});\n", o = 4 * j)).collect();
    let limit = if full {
        "    // every position, the last query's and the first's alike\n    let qpos = p.kv_len;\n    let hi = p.kv_len;"
    } else {
        "    let qpos = p.past + q0 + tr;\n    // the blocks the last query sees\n    let hi = min(p.kv_len, p.past + q0 + 32u);"
    };
    // (the scores' fragments stored into vec4s: their places and stride in those; the keys' fragments each a run)
    let mut scores = ATTENTION_COOP_WIDE_SCORES.to_string();
    // (the rows as they lie: the keys' fragments as the wide kernel loads them)
    let keys: &[(&str, &str)] = if tiled {
        &[
            ("let ik0 = (kb * 128u + sg * 32u) * row + kh * HD + dd;", "let ik0 = ((kh * nb + kb * 8u + sg * 2u) * (HD / 16u) + dd / 16u) * 256u;"),
            ("let ik1 = (kb * 128u + sg * 32u + 16u) * row + kh * HD + dd;", "let ik1 = ((kh * nb + kb * 8u + sg * 2u + 1u) * (HD / 16u) + dd / 16u) * 256u;"),
            ("let ka = coopLoad<coop_mat16x16<f16, B>>(&kv16[ik0], row);", "let sk = 16u;\n                let ka = coopLoad<coop_mat16x16<f16, B>>(&kv16[ik0], sk);"),
            ("let kc = coopLoad<coop_mat16x16<f16, B>>(&kv16[ik1], row);", "let kc = coopLoad<coop_mat16x16<f16, B>>(&kv16[ik1], sk);"),
        ]
    } else {
        &[]
    };
    for &(scalars, fours) in keys {
        assert_eq!(scores.matches(scalars).count(), 1, "the scores' keys");
        scores = scores.replace(scalars, fours);
    }
    for (scalars, fours) in [("let io00 = sg * 32u;", "let io00 = sg * 8u;"), ("let io01 = sg * 32u + 16u;", "let io01 = sg * 8u + 4u;"), ("let io10 = 2048u + sg * 32u;", "let io10 = 512u + sg * 8u;"), ("let io11 = 2048u + sg * 32u + 16u;", "let io11 = 512u + sg * 8u + 4u;"), ("let s128 = 128u;", "let s128 = 32u;")] {
        assert_eq!(scores.matches(scalars).count(), 1, "the scores' places");
        scores = scores.replace(scalars, fours);
    }
    // (the rows as they lie: a position's row and where its values begin, for the loads above)
    let one = if tiled {
        ATTENTION_COOP_ONE.to_string()
    } else {
        let at = "    let scale = bitcast<f32>(p.scale);\n";
        assert_eq!(ATTENTION_COOP_ONE.matches(at).count(), 1, "the kernel's scale");
        ATTENTION_COOP_ONE.replace(at, &format!("{at}    let kvd = p.n_kv * HD;\n    let row = 2u * kvd;\n"))
    };
    one.replace("HEAD_DIM", &hd.to_string())
        .replace("LIMIT", limit)
        .replace("SCORES\n", &scores)
        .replace("LOAD_S\n", &load)
        .replace("WEIGHTS\n", &weights)
        .replace("DECLARE_O\n", &declare)
        .replace("VALUES\n", &values)
        .replace("RELOADS\n", &reloads)
        .replace("STORES\n", &stores)
}

/// A diffusion's attention (every query over every position) on the tensor cores, its queries 64 a workgroup, each of
/// its 4 subgroups their 16 rows alone (`attention_coop_rows`'s kernel before its head's width is put in): a subgroup's
/// queries' fragments loaded once and kept, each block of 64 keys staged (its keys, then its values, one run of the
/// cache's tiled copy, [`crate::quant::shaders::KV_F16_TILED`]) for the 4 subgroups to read, each subgroup's scores, weights and
/// sums its own. [`ATTENTION_COOP_ONE`] reads a head's keys and values once a 32 queries, each subgroup's fragments
/// straight from memory, and every query's fragments again for each block; this, once a 64, from the workgroup's
/// memory. Its weights' reference is [`ATTENTION_COOP_ONE`]'s (a query's first block's largest score; one more than 8
/// past it the new one, the sums so far scaled down to it through the output). Heads 64 or 128 wide.
pub(in crate::chain) const ATTENTION_COOP_ROWS: &str = r#"enable f16;
enable wgpu_cooperative_matrix;
struct Params { n_h: u32, n_kv: u32, past: u32, rows: u32, kv_len: u32, scale: u32, _pad0: u32, _pad1: u32, }
@group(0) @binding(0) var<storage, read> kv16: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> q16: array<f16>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

const HD: u32 = HEAD_DIMu;
// a head's fragments across its width
const F: u32 = HD / 16u;
// a block's 64 keys staged (then its values in their place): 4 runs of 16 positions, `F` fragments of 64 vec4s each
var<workgroup> kv_sh: array<vec4<f16>, STAGED>;
// each subgroup's scores (16 queries by 64 keys) and weights (as f16), 16 vec4s a query, 256 a subgroup
var<workgroup> s_sh: array<vec4<f32>, 1024>;
var<workgroup> p_sh: array<vec4<f16>, 1024>;
// each thread's largest score of the block (then its sum), and whether some query's reference moves at this block
var<workgroup> m_sh: array<f32, 128>;
// (the flag is four words, not one: after the arrays, a lone u32 had NVIDIA's Vulkan driver (580, an A2 on Linux)
// lay the workgroup's memory out one way for the tensor cores' loads of `p_sh` and another for the threads' stores, the
// loads 8 bytes early: each query's weights shifted by four, the first query's the scores' last bytes, NaN)
var<workgroup> moved: array<u32, 4>;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let q0 = wg.y * 64u;
    let sg = li / 32u;
    let lane = li % 32u;
    let kh = h / (p.n_h / p.n_kv);
    let qs = p.n_h * HD;
    let scale = bitcast<f32>(p.scale);
    // the cache's 16-position blocks a KV head has (its positions padded to 128), and where the values begin (vec4s)
    let nb = ((p.kv_len + 127u) / 128u) * 8u;
    let voff = p.n_kv * nb * F * 64u;
    // the thread's query of its subgroup's 16 (two threads a query), its half of a block's keys, its place in the
    // scores and in the output's row
    let tr = lane / 2u;
    let half = lane % 2u;
    let sb = sg * 256u + tr * 16u + half * 8u;
    let yb = (q0 + sg * 16u + tr) * qs + h * HD + half * (HD / 2u);
    let blocks = (p.kv_len + 63u) / 64u;
    let none = vec4<f32>(-3.4e38);
DECLARE_Q
DECLARE_O
    // the query's reference (none yet) and the thread's keys' weights' sum against it
    var c = -3.4e38;
    var l = 0.0;
    for (var kb = 0u; kb < blocks; kb++) {
        let kbase = (kh * nb + kb * 4u) * F * 64u;
        for (var i = li; i < STAGEDu; i += 128u) { kv_sh[i] = kv16[kbase + i]; }
        workgroupBarrier();
SCORES
        workgroupBarrier();
        // the block's values in the keys' place, as the scores become weights
        for (var i = li; i < STAGEDu; i += 128u) { kv_sh[i] = kv16[voff + kbase + i]; }
LOAD_S
        let tm = max(max(bm.x, bm.y), max(bm.z, bm.w));
        m_sh[li] = tm;
        if (c > -1.0e38 && tm > c + 8.0) { moved[0] = 1u; }
        let go = workgroupUniformLoad(&moved[0]);
        let bq = max(m_sh[li], m_sh[li ^ 1u]);
        var factor = 1.0;
        if (bq > -1.0e38) {
            if (c < -1.0e38) {
                c = bq;
            } else if (bq > c + 8.0) {
                factor = exp(c - bq);
                c = bq;
            }
        }
        l *= factor;
        if (go != 0u) {
STORES
            storageBarrier();
            workgroupBarrier();
            if (factor != 1.0) {
                for (var d = 0u; d < HD / 2u; d++) { y[yb + d] = y[yb + d] * factor; }
            }
            if (li == 0u) { moved[0] = 0u; }
            storageBarrier();
            workgroupBarrier();
RELOADS
        }
        let on = select(0.0, 1.0, c > -1.0e38);
        var add = vec4<f32>(0.0);
WEIGHTS
        l += add.x + add.y + add.z + add.w;
        workgroupBarrier();
VALUES
        workgroupBarrier();
    }
    // the query's weights' sum (its two threads'), and its row over it
    m_sh[li] = l;
    workgroupBarrier();
    let inv = 1.0 / max(m_sh[li] + m_sh[li ^ 1u], 1.0e-30);
STORES
    storageBarrier();
    workgroupBarrier();
    for (var d = 0u; d < HD / 2u; d++) { y[yb + d] = y[yb + d] * inv; }
}
"#;

/// [`ATTENTION_COOP_ROWS`] for a head `hd` wide (64 or 128).
pub(in crate::chain) fn attention_coop_rows(hd: usize) -> String {
    assert!(hd == 64 || hd == 128, "the rows kernel takes heads 64 or 128 wide");
    let f = hd / 16;
    let declare_q: String = (0..f)
        .map(|d| format!("    let qi{d} = (q0 + sg * 16u) * qs + h * HD + {o}u;\n    let qf{d} = coopLoadT<coop_mat16x16<f16, A>>(&q16[qi{d}], qs);\n", o = 16 * d))
        .collect();
    let declare_o: String = (0..f).map(|d| format!("    var o{d} = coop_mat16x16<f32, C>();\n")).collect();
    let mut scores = String::new();
    for j in 0..4 {
        scores += &format!("        var s{j} = coop_mat16x16<f32, C>();\n");
        for d in 0..f {
            scores += &format!("        {{\n            let at = {i}u * 64u;\n            let s4 = 4u;\n            let kf = coopLoad<coop_mat16x16<f16, B>>(&kv_sh[at], s4);\n            s{j} = coopMultiplyAdd(qf{d}, kf, s{j});\n        }}\n", i = j * f + d);
        }
        scores += &format!("        {{\n            let at = sg * 256u + {o}u;\n            let s16 = 16u;\n            coopStoreT(s{j}, &s_sh[at], s16);\n        }}\n", o = 4 * j);
    }
    let load: String = (0..8)
        .map(|j| format!("        let k{j} = vec4<u32>(kb * 64u + half * 32u + {o}u) + vec4<u32>(0u, 1u, 2u, 3u);\n        let v{j} = select(none, s_sh[sb + {j}u] * scale, k{j} < vec4<u32>(p.kv_len));\n", o = 4 * j))
        .chain(std::iter::once(format!("        let bm = {};\n", (1..8).fold("v0".to_string(), |m, j| format!("max({m}, v{j})")))))
        .collect();
    let weights: String = (0..8).map(|j| format!("        let w{j} = vec4<f16>(exp(v{j} - vec4<f32>(c)) * on);\n        p_sh[sb + {j}u] = w{j};\n        add += vec4<f32>(w{j});\n")).collect();
    let mut values = String::new();
    for j in 0..4 {
        values += &format!("        {{\n            let pa = sg * 256u + {o}u;\n            let s16 = 16u;\n            let pf = coopLoadT<coop_mat16x16<f16, A>>(&p_sh[pa], s16);\n", o = 4 * j);
        for d in 0..f {
            values += &format!("            {{\n                let at = {i}u * 64u;\n                let s4 = 4u;\n                let vf = coopLoadT<coop_mat16x16<f16, B>>(&kv_sh[at], s4);\n                o{d} = coopMultiplyAdd(pf, vf, o{d});\n            }}\n", i = j * f + d);
        }
        values += "        }\n";
    }
    let place = |d: usize| format!("(q0 + sg * 16u) * qs + h * HD + {}u", 16 * d);
    let stores: String = (0..f).map(|d| format!("    {{\n        let io = {};\n        coopStoreT(o{d}, &y[io], qs);\n    }}\n", place(d))).collect();
    let reloads: String = (0..f).map(|d| format!("    {{\n        let io = {};\n        o{d} = coopLoadT<coop_mat16x16<f32, C>>(&y[io], qs);\n    }}\n", place(d))).collect();
    let staged = 4 * f * 64;
    ATTENTION_COOP_ROWS
        .replace("HEAD_DIM", &hd.to_string())
        .replace("STAGED", &staged.to_string())
        .replace("DECLARE_Q\n", &declare_q)
        .replace("DECLARE_O\n", &declare_o)
        .replace("SCORES\n", &scores)
        .replace("LOAD_S\n", &load)
        .replace("WEIGHTS\n", &weights)
        .replace("VALUES\n", &values)
        .replace("RELOADS\n", &reloads)
        .replace("STORES\n", &stores)
}

/// [`attention_coop`] with no causal mask: every query over all `kv_len` positions.
pub(in crate::chain) fn attention_coop_full(hd: usize) -> String {
    let causal = "    let qpos = p.past + q0 + tr;\n    // the blocks the last query sees\n    let hi = min(p.kv_len, p.past + q0 + 32u);\n";
    let src = attention_coop(hd);
    assert_eq!(src.matches(causal).count(), 1, "the causal limit");
    src.replace(causal, "    // every position, the last query's and the first's alike\n    let qpos = p.kv_len;\n    let hi = p.kv_len;\n")
}

/// [`ATTENTION_COOP`] for QSA's queries past its dense span ([`ChainRecorder::qsa_attention`] of a prompt's rows): every
/// position up to the query's own on the tensor cores, those of a block the query did not keep left out (its blocks
/// of `p._pad0` positions, a bit each in `mask`, `p._pad1` words a query: its incomplete tail block's always in).
pub(in crate::chain) fn attention_coop_masked(hd: usize) -> String {
    attention_coop(hd)
        .replace("@group(0) @binding(2) var<storage, read_write> y: array<f32>;", "@group(0) @binding(2) var<storage, read> mask: array<u32>;\n@group(0) @binding(6) var<storage, read_write> y: array<f32>;")
        .replace("@group(0) @binding(3) var<uniform> p: Params;", "@group(0) @binding(8) var<uniform> p: Params;\n\n// whether query `row` (at `qpos`) attends to position `kp`: its tail block's, or a block it kept\nfn kept(row: u32, qpos: u32, kp: u32) -> bool {\n    if (row >= p.rows) { return false; }\n    let b = kp / p._pad0;\n    if (b >= (qpos + 1u) / p._pad0) { return true; }\n    return ((mask[row * p._pad1 + b / 32u] >> (b % 32u)) & 1u) == 1u;\n}")
        .replace("if (kp <= qpos && kp < p.kv_len) {", "if (kp <= qpos && kp < p.kv_len && kept(q0 + tr, qpos, kp)) {")
}

/// [`attention_coop_masked`] in one pass over the keys, 128 of them a block ([`attention_coop_one`] with the mask: a
/// query's keys of a block it did not keep count for nothing, as those past it; its reference is its first block
/// with a key it attends to). A prompt's chunk of 512 at 14,336 positions (24 heads of 256 over 2 KV heads): its
/// twelve layers' 81 ms with the scores twice and the keys 32 a block.
pub(in crate::chain) fn attention_coop_one_masked(hd: usize) -> String {
    let mut src = attention_coop_one(hd, false)
        .replace("@group(0) @binding(2) var<storage, read_write> y: array<f32>;", "@group(0) @binding(2) var<storage, read> mask: array<u32>;\n@group(0) @binding(6) var<storage, read_write> y: array<f32>;")
        .replace("@group(0) @binding(3) var<uniform> p: Params;", "@group(0) @binding(8) var<uniform> p: Params;\n\n// whether query `row` (at `qpos`) attends to position `kp`: its tail block's, or a block it kept\nfn kept(row: u32, qpos: u32, kp: u32) -> bool {\n    if (row >= p.rows) { return false; }\n    let b = kp / p._pad0;\n    if (b >= (qpos + 1u) / p._pad0) { return true; }\n    return ((mask[row * p._pad1 + b / 32u] >> (b % 32u)) & 1u) == 1u;\n}");
    assert!(src.contains("fn kept(") && src.contains("binding(6) var<storage, read_write> y"), "the mask's bindings");
    for j in 0..8 {
        let seen = format!("(k{j} <= vec4<u32>(qpos)) & (k{j} < vec4<u32>(p.kv_len))");
        assert_eq!(src.matches(&seen).count(), 1, "the keys a query sees");
        src = src.replace(&seen, &format!("{seen} & vec4<bool>(kept(q0 + tr, qpos, k{j}.x), kept(q0 + tr, qpos, k{j}.y), kept(q0 + tr, qpos, k{j}.z), kept(q0 + tr, qpos, k{j}.w))"));
    }
    src
}

/// A prompt's causal attention on the tensor cores over a cache of f16 rows read where they lie, FlashAttention's way
/// ([`attention_coop_grouped`]'s kernel before its head's width and group are put in): a workgroup of 8 subgroups a
/// (KV head, `P` positions) for all `G` of that KV head's query heads (64 rows: `G` heads by `P` positions), the keys
/// 32 a block, each block's keys and values staged once in the workgroup's memory for every head of the group (the
/// next block's loaded into registers as this one is multiplied). [`ATTENTION_COOP_ONE`] read each head's keys and
/// values as fragments from memory, a (head, 32 positions) a workgroup: the same keys `G` times over and, a fragment's
/// loads waited on in turn, at some 1.9 TFLOPS on an NVIDIA A2 (Qwen3.5 9B's 16 heads of 256 on 4, 1,024 queries
/// after 3,072). A subgroup's rows are a head's 16 positions; with its pair it makes their scores (each half the
/// block's keys) and sums their weights' values (each half the head). Its weights' reference is
/// [`ATTENTION_COOP_ONE`]'s (a query's first block's largest score; one more than 8 past it the new one, the sums so far
/// scaled down to it through the output).
pub(in crate::chain) const ATTENTION_COOP_GROUPED: &str = r#"enable f16;
enable wgpu_cooperative_matrix;
// (`window`: the positions a query sees, the last so many to its own, 0 every one; `dup`: the virtual KV heads a
// cache's KV head is, 8 query heads on one taken as two of 4, 0 or 1 none)
struct Params { n_h: u32, n_kv: u32, past: u32, rows: u32, kv_len: u32, scale: u32, window: u32, dup: u32, }
@group(0) @binding(0) var<storage, read> kv4: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> q16: array<f16>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

const HD: u32 = HEAD_DIMu;
// the query heads a KV head has, and the positions a workgroup takes (64 rows)
const G: u32 = GROUPu;
const P: u32 = 64u / G;
// a block's keys and values [key][d] as vec4s, a key's row KS4 apart (8 halves past the head: a fragment's rows a load
// in banks of their own)
const KS4: u32 = HD / 4u + 2u;
var<workgroup> kt: array<vec4<f16>, 32u * KS4>;
var<workgroup> vt: array<vec4<f16>, 32u * KS4>;
// the block's scores [row][key] and its weights as f16, 9 vec4s a row (past the block's 8: a fragment's rows in banks
// of their own, 2.5% of the kernel's time), each thread's largest score (then its sum), and whether some row's
// reference moves at this block
var<workgroup> s_sh: array<vec4<f32>, 576>;
var<workgroup> p_sh: array<vec4<f16>, 576>;
var<workgroup> m_sh: array<f32, 256>;
// (four words, as ATTENTION_COOP_ONE's flag: a lone u32 after the arrays moved NVIDIA's layout of them)
var<workgroup> moved: array<u32, 4>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let q0 = wg.x * P;
    let kh = wg.y;
    let sg = li / 32u;
    let qs = p.n_h * HD;
    let scale = bitcast<f32>(p.scale);
    // a position's row of the cache in vec4s (its keys, then its values `kvd4` on), the KV head's keys in it
    let dup = max(p.dup, 1u);
    let row4 = (p.n_kv / dup) * HD / 2u;
    let kvd4 = (p.n_kv / dup) * HD / 4u;
    let kho4 = (kh / dup) * HD / 4u;
    // the subgroup's rows: row group rg (a head's 16 positions), and its half of the block's keys and of the head
    let rg = sg / 2u;
    let half = sg % 2u;
    let sh = kh * G + rg / (P / 16u);
    let sp = q0 + (rg % (P / 16u)) * 16u;
    // the thread's row of the 64 (its head and position), its 8 keys of a block, its quarter of the row's output
    let tr = li / 4u;
    let tq = li % 4u;
    let th = kh * G + (tr / 16u) / (P / 16u);
    let tpos = q0 + ((tr / 16u) % (P / 16u)) * 16u + tr % 16u;
    let qpos = p.past + tpos;
    // the first position the thread's query sees (its window's), and the first block any of the workgroup's does
    let qlo = select(0u, qpos + 1u - p.window, p.window > 0u && qpos + 1u > p.window);
    let kb0 = select(0u, p.past + q0 + 1u - p.window, p.window > 0u && p.past + q0 + 1u > p.window) / 32u;
    let r4 = tr * 4u;
    let yb = tpos * qs + th * HD + tq * (HD / 4u);
    // the blocks the last position sees
    let hi = min(p.kv_len, p.past + q0 + P);
    let blocks = (hi + 31u) / 32u;
    let none = vec4<f32>(-3.4e38);
    // the thread's share of staging a block: 8 of its keys' vec4s, 8 of its values' (`KV4` a key's vec4s)
    let ke = li % (HD / 4u);
    let kr = li / (HD / 4u);
DECLARE_Q
DECLARE_O
DECLARE_STAGE
    var c = -3.4e38;
    var l = 0.0;
    // the first block staged
    {
        let kb = kb0;
STAGE_LOAD_K
STAGE_LOAD_V
STAGE_STORE_K
STAGE_STORE_V
    }
    workgroupBarrier();
    for (var kb = kb0; kb < blocks; kb++) {
        // the next block's loads (the last's own again past the end), in flight as this one is multiplied
        {
            let kb = min(kb + 1u, blocks - 1u);
STAGE_LOAD_K
STAGE_LOAD_V
        }
SCORES
        workgroupBarrier();
        // the next block's keys in this one's place (its scores made), the block's weights
STAGE_STORE_K
SOFTMAX
        workgroupBarrier();
VALUES
        workgroupBarrier();
        // the next block's values in this one's place
STAGE_STORE_V
    }
    // the row's weights' sum (its 4 threads'), and its output over it
    m_sh[li] = l;
    workgroupBarrier();
    let lq = m_sh[r4] + m_sh[r4 + 1u] + m_sh[r4 + 2u] + m_sh[r4 + 3u];
    let inv = 1.0 / max(lq, 1.0e-30);
STORES
    storageBarrier();
    workgroupBarrier();
    for (var d = 0u; d < HD / 4u; d++) { y[yb + d] = y[yb + d] * inv; }
}
"#;

/// [`ATTENTION_COOP_GROUPED`]'s softmax of block `kb`'s scores (staged in `s_sh`): a thread its row's 8 of them, the
/// row's reference moved where its largest grew by more than 8 (the sums so far scaled through the output), its
/// weights (f16) into `p_sh` and their sum into `l`.
const ATTENTION_COOP_GROUPED_SOFTMAX: &str = r#"        let k0 = vec4<u32>(kb * 32u + tq * 8u) + vec4<u32>(0u, 1u, 2u, 3u);
        let k1 = k0 + vec4<u32>(4u);
        let v0 = select(none, s_sh[tr * 9u + tq * 2u] * scale, (k0 <= vec4<u32>(qpos)) & (k0 < vec4<u32>(p.kv_len)) & (k0 >= vec4<u32>(qlo)));
        let v1 = select(none, s_sh[tr * 9u + tq * 2u + 1u] * scale, (k1 <= vec4<u32>(qpos)) & (k1 < vec4<u32>(p.kv_len)) & (k1 >= vec4<u32>(qlo)));
        let bm = max(v0, v1);
        let tm = max(max(bm.x, bm.y), max(bm.z, bm.w));
        m_sh[li] = tm;
        if (c > -1.0e38 && tm > c + 8.0) { moved[0] = 1u; }
        let go = workgroupUniformLoad(&moved[0]);
        let bq = max(max(m_sh[r4], m_sh[r4 + 1u]), max(m_sh[r4 + 2u], m_sh[r4 + 3u]));
        var factor = 1.0;
        if (bq > -1.0e38) {
            if (c < -1.0e38) {
                c = bq;
            } else if (bq > c + 8.0) {
                factor = exp(c - bq);
                c = bq;
            }
        }
        l *= factor;
        if (go != 0u) {
STORES
            storageBarrier();
            workgroupBarrier();
            if (factor != 1.0) {
                for (var d = 0u; d < HD / 4u; d++) { y[yb + d] = y[yb + d] * factor; }
            }
            if (li == 0u) { moved[0] = 0u; }
            storageBarrier();
            workgroupBarrier();
RELOADS
        }
        let on = select(0.0, 1.0, c > -1.0e38);
        let w0 = vec4<f16>(exp(v0 - vec4<f32>(c)) * on);
        let w1 = vec4<f16>(exp(v1 - vec4<f32>(c)) * on);
        p_sh[tr * 9u + tq * 2u] = w0;
        p_sh[tr * 9u + tq * 2u + 1u] = w1;
        let add = vec4<f32>(w0) + vec4<f32>(w1);
        l += add.x + add.y + add.z + add.w;
"#;

/// [`ATTENTION_COOP_GROUPED`] for a head `hd` wide (64, 128 or 256) and `g` query heads a KV head (1, 2 or 4).
pub(in crate::chain) fn attention_coop_grouped(hd: usize, g: usize) -> String {
    assert!(matches!(hd, 64 | 128 | 256) && matches!(g, 1 | 2 | 4), "the grouped attention's heads");
    let (q, o) = (hd / 16, hd / 32);
    let declare_q: String = (0..q).map(|d| format!("    let qi{d} = sp * qs + sh * HD + {}u;\n    let qf{d} = coopLoadT<coop_mat16x16<f16, A>>(&q16[qi{d}], qs);\n", 16 * d)).collect();
    let declare_o: String = (0..o).map(|f| format!("    var o{f} = coop_mat16x16<f32, C>();\n")).collect();
    // a block's keys and values: 32 keys of HD / 4 vec4s each, `per` vec4s of each a thread (256 threads)
    let per = 32 * hd / 4 / 256;
    let declare_stage: String = (0..per).map(|i| format!("    var sk{i} = vec4<f16>();\n    var sv{i} = vec4<f16>();\n")).collect();
    let stage = |reg: &str, off: &str| -> String {
        (0..per).map(|i| format!("        {{\n            let at = (kb * 32u + kr + {}u) * row4 + kho4 + ke{off};\n            {reg}{i} = kv4[at];\n        }}\n", i * 256 / (hd / 4))).collect()
    };
    let store = |buf: &str, reg: &str| -> String { (0..per).map(|i| format!("        {buf}[(kr + {}u) * KS4 + ke] = {reg}{i};\n", i * 256 / (hd / 4))).collect() };
    // the subgroup's 16 rows' scores of its half of the staged keys, stored for the softmax
    let mut scores = String::from("    {\n        var acc = coop_mat16x16<f32, C>();\n");
    for d in 0..q {
        scores += &format!("        {{\n            let ik = half * 16u * KS4 + {}u;\n            let ks = KS4;\n            let kf = coopLoad<coop_mat16x16<f16, B>>(&kt[ik], ks);\n            acc = coopMultiplyAdd(qf{d}, kf, acc);\n        }}\n", 4 * d);
    }
    scores += "        let io = rg * 144u + half * 4u;\n        let s9 = 9u;\n        coopStoreT(acc, &s_sh[io], s9);\n    }\n";
    // the subgroup's 16 rows' sums of its half of the head: the staged weights times the staged values
    let mut values = String::new();
    for kk in [0usize, 16] {
        values += &format!("    {{\n        let ia = rg * 144u + {}u;\n        let s9 = 9u;\n        let pa = coopLoadT<coop_mat16x16<f16, A>>(&p_sh[ia], s9);\n", kk / 4);
        for f in 0..o {
            values += &format!("        {{\n            let iv = {}u * KS4 + half * (HD / 8u) + {}u;\n            let vs = KS4;\n            let vb = coopLoadT<coop_mat16x16<f16, B>>(&vt[iv], vs);\n            o{f} = coopMultiplyAdd(pa, vb, o{f});\n        }}\n", kk, 4 * f);
        }
        values += "    }\n";
    }
    let place = |f: usize| format!("sp * qs + sh * HD + half * (HD / 2u) + {}u", 16 * f);
    let stores: String = (0..o).map(|f| format!("    {{\n        let io = {};\n        coopStoreT(o{f}, &y[io], qs);\n    }}\n", place(f))).collect();
    let reloads: String = (0..o).map(|f| format!("    {{\n        let io = {};\n        o{f} = coopLoadT<coop_mat16x16<f32, C>>(&y[io], qs);\n    }}\n", place(f))).collect();
    ATTENTION_COOP_GROUPED
        .replace("HEAD_DIM", &hd.to_string())
        .replace("GROUP", &g.to_string())
        .replace("DECLARE_Q\n", &declare_q)
        .replace("DECLARE_O\n", &declare_o)
        .replace("DECLARE_STAGE\n", &declare_stage)
        .replace("SOFTMAX\n", ATTENTION_COOP_GROUPED_SOFTMAX)
        .replace("STAGE_LOAD_K\n", &stage("sk", ""))
        .replace("STAGE_LOAD_V\n", &stage("sv", " + kvd4"))
        .replace("STAGE_STORE_K\n", &store("kt", "sk"))
        .replace("STAGE_STORE_V\n", &store("vt", "sv"))
        .replace("SCORES\n", &scores)
        .replace("VALUES\n", &values)
        .replace("RELOADS\n", &reloads)
        .replace("STORES\n", &stores)
}

/// A few causal rows' attention (a check of drafts) on the tensor cores over a cache held as f16 halves, a workgroup a
/// (KV head, run of [`SPLIT`] positions): the rows' queries of the KV head's group of `G` query heads together, `rows *
/// G` to 64 of them (row `i` of the tile query `i / G`'s head `i % G` of the group), each block of the run's keys and
/// values staged once for all of them (the next block's loaded as this one's are multiplied). One pass over the run's
/// keys, [`ATTENTION_COOP_GROUPED`]'s way: a row's weights (f16) by the largest score of its first block with a key,
/// moved where a block's is more than 8 past it, the sums so far scaled to it (each fragment through the workgroup's
/// memory: rare); a row's largest and sum its 4 lanes' by shuffles (a device whose subgroups are 32 lanes). Nanbeige4.3's
/// check of 4 rows over 15,500 positions 2.75 ms of its 52 layers' on an RTX 5090, of 8 rows 3.1 (two
/// passes, the first each row's largest, read the keys twice: 3.2 ms). The parts and their largest and sum laid out as [`ATTENTION_ROWS_PART`]'s for [`ATTENTION_ROWS_JOIN`]; a query's row
/// with no position in the run its sum 0. `p` as [`attention_rows_part_group_wide`]'s: heads, KV heads, width, `past`;
/// window (none), runs, scale, rows. A workgroup a (row, KV head, run) on the CUDA cores read the run's cache once for
/// each of a check's rows: the check of 4 rows over 15,500 positions 7.0 ms, of 8 rows 12.7, where a step's took 2.45.
const ATTENTION_COOP_RUNS: &str = r#"enable f16;
enable wgpu_cooperative_matrix;
@group(0) @binding(0) var<storage, read> kv4: array<vec4<f16>>;
@group(0) @binding(1) var<storage, read> q4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: array<vec4<u32>, 2>;

const HD: u32 = HEAD_DIMu;
const G: u32 = GROUPu;
// a staged row's vec4s (8 halves past the head: a fragment's rows a load in banks of their own)
const KS4: u32 = HD / 4u + 2u;
// the tile's queries as f16 (64 rows), then a block's keys (rows 0 to 32) and its values (32 to 64)
var<workgroup> st: array<vec4<f16>, 64u * KS4>;
// a block's scores [row][key] and its weights, 9 vec4s a row; a fragment of the values' sums at a time at the end
var<workgroup> s_sh: array<vec4<f32>, 576>;
var<workgroup> p_sh: array<vec4<f16>, 576>;
// a row's scale where its reference moves, and whether one does (four words, as ATTENTION_COOP_ONE's flag). (A row's
// largest and sum its 4 lanes' by shuffles: 1 KB more for them, and with the kilobyte NVIDIA keeps a workgroup two of
// them were past an SM's 64)
var<workgroup> fac: array<f32, 64>;
var<workgroup> moved: array<u32, 4>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n_h = p[0].x;
    let n_kv = p[0].y;
    let past = p[0].w;
    let runs = p[1].y;
    let scale = bitcast<f32>(p[1].z);
    let rows = p[1].w;
    let kh = wg.x;
    let run = wg.y;
    let kv_len = past + rows;
    let valid = rows * G;
    let hd4 = HD / 4u;
    // a position's row of the cache in vec4s (its keys, then its values `kvd4` on), the KV head's in it
    let row4 = n_kv * HD / 2u;
    let kvd4 = n_kv * HD / 4u;
    let kho4 = kh * hd4;
    // the subgroup's 16 rows of the tile (rg) and its half of a block's keys, then of the head
    let sg = li / 32u;
    let rg = sg / 2u;
    let half = sg % 2u;
    // the queries as f16 (the tile's rows past `valid` zeros)
    for (var e = li; e < 64u * hd4; e += 256u) {
        let i = e / hd4;
        let d = e % hd4;
        var v = vec4<f16>(0.0);
        if (i < valid) {
            v = vec4<f16>(q4[((i / G) * n_h + kh * G + i % G) * hd4 + d]);
        }
        st[i * KS4 + d] = v;
    }
    workgroupBarrier();
DECLARE_Q
    workgroupBarrier();
    // the run's keys and its blocks of 32; the thread's row of the tile, its 8 keys of a block and its query's position
    let k0 = run * 256u;
    let blocks = (min(k0 + 256u, kv_len) - k0 + 31u) / 32u;
    let tr = li / 4u;
    let tq = li % 4u;
    let tpos = vec4<u32>(past + tr / G);
    let live = vec4<bool>(tr < valid);
    let none = vec4<f32>(-3.4e38);
    let ke = li % hd4;
    let kr = li / hd4;
DECLARE_STAGE
DECLARE_O
    // the row's reference (its first block with a key's largest score, moved past one 8 more), and its weights' sum
    var c = -3.4e38;
    var l = 0.0;
    {
        let kb = 0u;
LOAD_K
LOAD_V
STORE_K
STORE_V
    }
    workgroupBarrier();
    for (var kb = 0u; kb < blocks; kb++) {
        {
            let kb = min(kb + 1u, blocks - 1u);
LOAD_K
LOAD_V
        }
SCORES
        workgroupBarrier();
STORE_K
        let kp0 = vec4<u32>(k0 + kb * 32u + tq * 8u) + vec4<u32>(0u, 1u, 2u, 3u);
        let kp1 = kp0 + vec4<u32>(4u);
        let v0 = select(none, s_sh[tr * 9u + tq * 2u] * scale, (kp0 <= tpos) & live);
        let v1 = select(none, s_sh[tr * 9u + tq * 2u + 1u] * scale, (kp1 <= tpos) & live);
        let bm = max(v0, v1);
        var bq = max(max(bm.x, bm.y), max(bm.z, bm.w));
        bq = max(bq, subgroupShuffleXor(bq, 1u));
        bq = max(bq, subgroupShuffleXor(bq, 2u));
        var factor = 1.0;
        if (bq > -1.0e38) {
            if (c < -1.0e38) {
                c = bq;
            } else if (bq > c + 8.0) {
                factor = exp(c - bq);
                c = bq;
            }
        }
        if (factor != 1.0) { moved[0] = 1u; }
        if (tq == 0u) { fac[tr] = factor; }
        let go = workgroupUniformLoad(&moved[0]);
        l *= factor;
        if (go != 0u) {
RESCALE
            if (li == 0u) { moved[0] = 0u; }
            workgroupBarrier();
        }
        let on = select(0.0, 1.0, c > -1.0e38);
        let w0 = vec4<f16>(exp(v0 - vec4<f32>(c)) * on);
        let w1 = vec4<f16>(exp(v1 - vec4<f32>(c)) * on);
        p_sh[tr * 9u + tq * 2u] = w0;
        p_sh[tr * 9u + tq * 2u + 1u] = w1;
        let add = vec4<f32>(w0) + vec4<f32>(w1);
        l += add.x + add.y + add.z + add.w;
        workgroupBarrier();
VALUES
        workgroupBarrier();
STORE_V
    }
    let m = c;
    var lsum = l + subgroupShuffleXor(l, 1u);
    lsum += subgroupShuffleXor(lsum, 2u);
    if (tq == 0u && tr < valid) {
        let ml = rows * n_h * HD + rows * n_h * runs * HD + (((tr / G) * n_h + kh * G + tr % G) * runs + run) * 2u;
        y[ml] = m;
        y[ml + 1u] = lsum;
    }
    // the values' sums, a fragment of each subgroup's at a time through the workgroup's memory, each row to its part
STORES
}
"#;

/// [`ATTENTION_COOP_RUNS`] for a head `hd` wide (64 or 128) and `g` query heads a KV head (2 to 8).
pub(in crate::chain) fn attention_coop_runs(hd: usize, g: usize) -> String {
    assert!(matches!(hd, 64 | 128) && (2..=8).contains(&g), "the runs' attention on the tensor cores: its heads");
    let (q, o) = (hd / 16, hd / 32);
    let declare_q: String = (0..q).map(|d| format!("    let qi{d} = rg * 16u * KS4 + {}u;\n    let qs{d} = KS4;\n    let qf{d} = coopLoadT<coop_mat16x16<f16, A>>(&st[qi{d}], qs{d});\n", 4 * d)).collect();
    let declare_o: String = (0..o).map(|f| format!("    var o{f} = coop_mat16x16<f32, C>();\n")).collect();
    // a block's 32 keys (or values) of HD / 4 vec4s, 256 threads, each `per` of them into registers then staged; a key
    // past the cache's length its last one's (weighing none)
    let per = 32 * hd / 4 / 256;
    let declare_stage: String = (0..per).map(|i| format!("    var sk{i} = vec4<f16>();\n    var sv{i} = vec4<f16>();\n")).collect();
    let load = |reg: &str, off: &str| -> String {
        (0..per).map(|i| format!("        {{\n            let kp = min(k0 + kb * 32u + kr + {}u, kv_len - 1u);\n            {reg}{i} = kv4[kp * row4 + kho4 + ke{off}];\n        }}\n", i * 256 / (hd / 4))).collect()
    };
    let store = |reg: &str, rows: &str| -> String { (0..per).map(|i| format!("        st[({rows}kr + {}u) * KS4 + ke] = {reg}{i};\n", i * 256 / (hd / 4))).collect() };
    let mut scores = String::from("        {\n            var acc = coop_mat16x16<f32, C>();\n");
    for d in 0..q {
        scores += &format!("            {{\n                let ik = half * 16u * KS4 + {}u;\n                let ks = KS4;\n                let kf = coopLoad<coop_mat16x16<f16, B>>(&st[ik], ks);\n                acc = coopMultiplyAdd(qf{d}, kf, acc);\n            }}\n", 4 * d);
    }
    scores += "            let io = rg * 144u + half * 4u;\n            let s9 = 9u;\n            coopStoreT(acc, &s_sh[io], s9);\n        }\n";
    let mut values = String::new();
    for kk in [0usize, 16] {
        values += &format!("        {{\n            let ia = rg * 144u + {}u;\n            let s9 = 9u;\n            let pa = coopLoadT<coop_mat16x16<f16, A>>(&p_sh[ia], s9);\n", kk / 4);
        for f in 0..o {
            values += &format!("            {{\n                let iv = {}u * KS4 + half * (HD / 8u) + {}u;\n                let vs = KS4;\n                let vb = coopLoadT<coop_mat16x16<f16, B>>(&st[iv], vs);\n                o{f} = coopMultiplyAdd(pa, vb, o{f});\n            }}\n", 32 + kk, 4 * f);
        }
        values += "        }\n";
    }
    // a moved reference's rows of each subgroup's sums scaled, a fragment of each at a time through the workgroup's memory
    let rescale: String = (0..o)
        .map(|f| format!("            workgroupBarrier();\n            {{\n                let io = sg * 64u;\n                let s4 = 4u;\n                coopStoreT(o{f}, &s_sh[io], s4);\n            }}\n            workgroupBarrier();\n            for (var e = li; e < 512u; e += 256u) {{\n                s_sh[e] = s_sh[e] * fac[(e / 128u) * 16u + (e % 64u) / 4u];\n            }}\n            workgroupBarrier();\n            {{\n                let io = sg * 64u;\n                let s4 = 4u;\n                o{f} = coopLoadT<coop_mat16x16<f32, C>>(&s_sh[io], s4);\n            }}\n"))
        .collect();
    let stores: String = (0..o)
        .map(|f| {
            format!(
                "    workgroupBarrier();\n    {{\n        let io = sg * 64u;\n        let s4 = 4u;\n        coopStoreT(o{f}, &s_sh[io], s4);\n    }}\n    workgroupBarrier();\n    for (var e = li; e < 512u; e += 256u) {{\n        let i = (e / 128u) * 16u + (e % 64u) / 4u;\n        if (i < valid) {{\n            let at = rows * n_h * HD + (((i / G) * n_h + kh * G + i % G) * runs + run) * HD + ((e / 64u) % 2u) * (HD / 2u) + {}u + (e % 4u) * 4u;\n            let v = s_sh[e];\n            y[at] = v.x;\n            y[at + 1u] = v.y;\n            y[at + 2u] = v.z;\n            y[at + 3u] = v.w;\n        }}\n    }}\n",
                16 * f
            )
        })
        .collect();
    ATTENTION_COOP_RUNS
        .replace("HEAD_DIM", &hd.to_string())
        .replace("GROUP", &g.to_string())
        .replace("DECLARE_Q\n", &declare_q)
        .replace("DECLARE_O\n", &declare_o)
        .replace("DECLARE_STAGE\n", &declare_stage)
        .replace("LOAD_K\n", &load("sk", ""))
        .replace("LOAD_V\n", &load("sv", " + kvd4"))
        .replace("STORE_K\n", &store("sk", ""))
        .replace("STORE_V\n", &store("sv", "32u + "))
        .replace("SCORES\n", &scores)
        .replace("VALUES\n", &values)
        .replace("RESCALE\n", &rescale)
        .replace("STORES\n", &stores)
}

/// High-throughput full (non-causal, no-window) grouped FlashAttention for `head_dim = 128` on
/// 32-lane subgroup tensor-core GPUs (e.g. Vidu-S3 DiT video attention):
/// - **64-key blocks** with dual `kt`/`vt` staging (overlapping next K/V loads with MMAs)
/// - **L2-friendly `(q_tile, kv_head)` grid** so all query tiles for a KV head share cached KV rows
/// - **FP16 tensor-core accumulation** for BOTH `Q K^T` scores and `P V` values (2x tensor-core peak on Blackwell/Ada),
///   folding `P V` FP16 accumulators into FP32 every 8 blocks (512 keys) and whenever any row's log2 softmax reference
///   shifts by `> 4.5` (`2^4.5 = 22.6`, preventing slow global rescales while staying well below `f16::MAX = 65504`)
/// - **Base-2 `exp2` softmax** (`scale2 = scale * LOG2E`) with interior-block bounds-mask fast path
/// - **Subgroup shuffles** (`subgroupShuffleXor`) replace `m_sh` shared memory.
pub(in crate::chain) const ATTENTION_COOP_GROUPED_FULL64: &str = r#"diagnostic(off, derivative_uniformity);
enable f16;
enable wgpu_cooperative_matrix;
struct Params { n_h: u32, n_kv: u32, past: u32, rows: u32, kv_len: u32, scale: u32, window: u32, dup: u32, }
BINDINGS

const HD: u32 = 128u;
const G: u32 = GROUPu;
const P: u32 = 64u / G;
const KS4: u32 = 34u;
const SS4: u32 = 18u;
var<workgroup> kt: array<vec4<f16>, 64u * KS4>;
var<workgroup> vt: array<vec4<f16>, 64u * KS4>;
var<workgroup> sp: array<vec4<f16>, 64u * SS4>;
var<workgroup> moved: array<u32, 4>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let q0 = wg.x * P;
    let kh = wg.y;
    let sg = li / 32u;
    let qs = p.n_h * HD;
    let scale2 = bitcast<f32>(p.scale) * 1.4426950408889634;
    let dup = max(p.dup, 1u);
    let row4 = (p.n_kv / dup) * 64u;
    let kvd4 = (p.n_kv / dup) * 32u;
    let kho4 = (kh / dup) * 32u;
    let rg = sg / 2u;
    let half = sg % 2u;
    let sh = kh * G + rg / (P / 16u);
    let sp_row = q0 + (rg % (P / 16u)) * 16u;
    let tr = li / 4u;
    let tq = li % 4u;
    let th = kh * G + (tr / 16u) / (P / 16u);
    let tpos = q0 + ((tr / 16u) % (P / 16u)) * 16u + tr % 16u;
    let yb = tpos * qs + th * HD + tq * 32u;
    let blocks = (p.kv_len + 63u) / 64u;
    let none = vec4<f32>(-1.0e30);
    let ke = li % 32u;
    let kr = li / 32u;
    let sb = tr * SS4 + tq * 4u;
DECLARE_Q
    var o0 = coop_mat16x16<f32, C>();
    var o1 = coop_mat16x16<f32, C>();
    var o2 = coop_mat16x16<f32, C>();
    var o3 = coop_mat16x16<f32, C>();
    var h0 = coop_mat16x16<f16, C>();
    var h1 = coop_mat16x16<f16, C>();
    var h2 = coop_mat16x16<f16, C>();
    var h3 = coop_mat16x16<f16, C>();
    var s0 = vec4<f16>();
    var s1 = vec4<f16>();
    var s2 = vec4<f16>();
    var s3 = vec4<f16>();
    var s4 = vec4<f16>();
    var s5 = vec4<f16>();
    var s6 = vec4<f16>();
    var s7 = vec4<f16>();
    var c = -3.4e38;
    var l = 0.0;
    if (li == 0u) { moved[0] = 0u; }
    if (li < 64u) {
        let col = li / 4u;
        var v = vec4<f16>(0.0h);
        if (col / 4u == li % 4u) { v[col % 4u] = 1.0h; }
        sp[li] = v;
    }
    {
        let kb = 0u;
STAGE_LOAD_K
STAGE_STORE_K
STAGE_LOAD_V
STAGE_STORE_V
    }
    workgroupBarrier();
    let i0 = 0u;
    let s4i = 4u;
    let ident = coopLoad<coop_mat16x16<f16, B>>(&sp[i0], s4i);
    workgroupBarrier();
    for (var w0 = 0u; w0 < blocks; w0 += 4u) {
    let w1 = min(w0 + 4u, blocks);
    for (var kb = w0; kb < w1; kb++) {
        {
            let kb = min(kb + 1u, blocks - 1u);
STAGE_LOAD_K
        }
SCORES
        workgroupBarrier();
STAGE_STORE_K
        var v0 = vec4<f32>(sp[sb]) * scale2;
        var v1 = vec4<f32>(sp[sb + 1u]) * scale2;
        var v2 = vec4<f32>(sp[sb + 2u]) * scale2;
        var v3 = vec4<f32>(sp[sb + 3u]) * scale2;
        if (kb + 1u == blocks) {
            let k0 = vec4<u32>(kb * 64u + tq * 16u) + vec4<u32>(0u, 1u, 2u, 3u);
            let lim = vec4<u32>(p.kv_len);
            v0 = select(none, v0, k0 < lim);
            v1 = select(none, v1, k0 + vec4<u32>(4u) < lim);
            v2 = select(none, v2, k0 + vec4<u32>(8u) < lim);
            v3 = select(none, v3, k0 + vec4<u32>(12u) < lim);
        }
        let bm = max(max(v0, v1), max(v2, v3));
        let tm = max(max(bm.x, bm.y), max(bm.z, bm.w));
        var bq = max(tm, subgroupShuffleXor(tm, 1u));
        bq = max(bq, subgroupShuffleXor(bq, 2u));
        if (tq == 0u && c > -1.0e29 && bq > c + 4.0) { moved[0] = 1u; }
        workgroupBarrier();
        let go = moved[0];
        var factor = 1.0;
        if (bq > -1.0e29) {
            if (c < -1.0e29) {
                c = bq;
            } else if (bq > c + 4.0) {
                factor = exp2(c - bq);
                c = bq;
            }
        }
        l *= factor;
        if (go != 0u) {
FOLD_H
STORES
            storageBarrier();
            workgroupBarrier();
            if (factor != 1.0) {
                for (var d = 0u; d < 32u; d++) { y[yb + d] = y[yb + d] * factor; }
            }
            if (li == 0u) { moved[0] = 0u; }
            storageBarrier();
            workgroupBarrier();
RELOADS
        }
        let on = select(0.0, 1.0, c > -1.0e29);
        // Scale softmax weights down by 2^-5 = 1/32 inside FP16 `sp`/`h0..h3` (cancels identically
        // in `o / l`), keeping max weight <= 0.5 even at `bq = c + 4.0` so `h0..h3` can never overflow f16::MAX.
        let cv = vec4<f32>(c + 5.0);
        let w0v = vec4<f16>(exp2(v0 - cv) * on);
        let w1v = vec4<f16>(exp2(v1 - cv) * on);
        let w2v = vec4<f16>(exp2(v2 - cv) * on);
        let w3v = vec4<f16>(exp2(v3 - cv) * on);
        sp[sb] = w0v;
        sp[sb + 1u] = w1v;
        sp[sb + 2u] = w2v;
        sp[sb + 3u] = w3v;
        let add = (vec4<f32>(w0v) + vec4<f32>(w1v)) + (vec4<f32>(w2v) + vec4<f32>(w3v));
        l += add.x + add.y + add.z + add.w;
        workgroupBarrier();
        {
            let kb = min(kb + 1u, blocks - 1u);
STAGE_LOAD_V
        }
VALUES
        workgroupBarrier();
STAGE_STORE_V
    }
FOLD_H
    }
    var lq = l + subgroupShuffleXor(l, 1u);
    lq = lq + subgroupShuffleXor(lq, 2u);
    let inv = 1.0 / max(lq, 1.0e-30);
STORES
    storageBarrier();
    workgroupBarrier();
EPILOGUE
}
"#;

fn attention_coop_grouped_full64_impl(g: usize, x16_out: bool) -> String {
    assert!(matches!(g, 1 | 2 | 4), "full64 grouped attention takes g in 1|2|4");
    let bindings = if x16_out {
        "@group(0) @binding(0) var<storage, read> kv4: array<vec4<f16>>;\n\
@group(0) @binding(1) var<storage, read> q16: array<f16>;\n\
@group(0) @binding(6) var<storage, read_write> y: array<f32>;\n\
@group(0) @binding(7) var<storage, read_write> out_x16: array<vec2<u32>>;\n\
@group(0) @binding(8) var<uniform> p: Params;"
    } else {
        "@group(0) @binding(0) var<storage, read> kv4: array<vec4<f16>>;\n\
@group(0) @binding(1) var<storage, read> q16: array<f16>;\n\
@group(0) @binding(2) var<storage, read_write> y: array<f32>;\n\
@group(0) @binding(3) var<uniform> p: Params;"
    };
    let epilogue = if x16_out {
        "    let padded = ((p.rows + 127u) / 128u) * 128u;\n\
    let step_s = th * 4u + tq;\n\
    let qbase = (step_s * padded + tpos) * 8u;\n\
    if (tpos < p.rows) {\n\
        for (var d4 = 0u; d4 < 8u; d4++) {\n\
            let d = yb + d4 * 4u;\n\
            let v = vec4<f32>(y[d], y[d + 1u], y[d + 2u], y[d + 3u]) * inv;\n\
            out_x16[qbase + d4] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));\n\
        }\n\
    } else if (tpos < padded) {\n\
        for (var d4 = 0u; d4 < 8u; d4++) {\n\
            out_x16[qbase + d4] = vec2<u32>(0u, 0u);\n\
        }\n\
    }"
    } else {
        "    for (var d = 0u; d < 32u; d++) { y[yb + d] = y[yb + d] * inv; }"
    };
    let declare_q: String = (0..8)
        .map(|d| format!("    let qi{d} = sp_row * qs + sh * HD + {}u;\n    let qf{d} = coopLoadT<coop_mat16x16<f16, A>>(&q16[qi{d}], qs);\n", 16 * d))
        .collect();
    let stage = |off: &str| -> String {
        (0..8)
            .map(|i| format!("        {{\n            let at = (kb * 64u + kr + {}u) * row4 + kho4 + ke{off};\n            s{i} = kv4[at];\n        }}\n", i * 8))
            .collect()
    };
    let store = |buf: &str| -> String {
        (0..8).map(|i| format!("        {buf}[(kr + {}u) * KS4 + ke] = s{i};\n", i * 8)).collect()
    };
    let mut scores = String::from("        {\n            var acc0 = coop_mat16x16<f16, C>();\n            var acc1 = coop_mat16x16<f16, C>();\n");
    for d in 0..8 {
        scores += &format!(
            "            {{\n                let ks = KS4;\n                let ik0 = (half * 32u) * KS4 + {}u;\n                let ik1 = (half * 32u + 16u) * KS4 + {}u;\n                let kf0 = coopLoad<coop_mat16x16<f16, B>>(&kt[ik0], ks);\n                let kf1 = coopLoad<coop_mat16x16<f16, B>>(&kt[ik1], ks);\n                acc0 = coopMultiplyAdd(qf{d}, kf0, acc0);\n                acc1 = coopMultiplyAdd(qf{d}, kf1, acc1);\n            }}\n",
            4 * d,
            4 * d
        );
    }
    scores += "            let io0 = rg * 288u + half * 8u;\n            let io1 = io0 + 4u;\n            let s18 = SS4;\n            coopStoreT(acc0, &sp[io0], s18);\n            coopStoreT(acc1, &sp[io1], s18);\n        }\n";

    let mut values = String::new();
    for kk in [0usize, 16, 32, 48] {
        values += &format!(
            "        {{\n            let ia = rg * 288u + {}u;\n            let s18 = SS4;\n            let pa = coopLoadT<coop_mat16x16<f16, A>>(&sp[ia], s18);\n",
            kk / 4
        );
        for f in 0..4 {
            values += &format!(
                "            {{\n                let iv = {kk}u * KS4 + half * 16u + {}u;\n                let vs = KS4;\n                let vb = coopLoadT<coop_mat16x16<f16, B>>(&vt[iv], vs);\n                h{f} = coopMultiplyAdd(pa, vb, h{f});\n            }}\n",
                4 * f
            );
        }
        values += "        }\n";
    }

    let fold_h = r#"        {
            let fw0 = sg * 128u;
            let fw1 = fw0 + 64u;
            let s4f = 4u;
            coopStoreT(h0, &sp[fw0], s4f);
            coopStoreT(h1, &sp[fw1], s4f);
            workgroupBarrier();
            let g0 = coopLoadT<coop_mat16x16<f16, A>>(&sp[fw0], s4f);
            o0 = coopMultiplyAdd(g0, ident, o0);
            let g1 = coopLoadT<coop_mat16x16<f16, A>>(&sp[fw1], s4f);
            o1 = coopMultiplyAdd(g1, ident, o1);
            workgroupBarrier();
            coopStoreT(h2, &sp[fw0], s4f);
            coopStoreT(h3, &sp[fw1], s4f);
            workgroupBarrier();
            let g2 = coopLoadT<coop_mat16x16<f16, A>>(&sp[fw0], s4f);
            o2 = coopMultiplyAdd(g2, ident, o2);
            let g3 = coopLoadT<coop_mat16x16<f16, A>>(&sp[fw1], s4f);
            o3 = coopMultiplyAdd(g3, ident, o3);
            workgroupBarrier();
            h0 = coop_mat16x16<f16, C>();
            h1 = coop_mat16x16<f16, C>();
            h2 = coop_mat16x16<f16, C>();
            h3 = coop_mat16x16<f16, C>();
        }
"#;

    let place = |f: usize| format!("sp_row * qs + sh * HD + half * 64u + {}u", 16 * f);
    let stores: String = (0..4)
        .map(|f| format!("        {{\n            let io = {};\n            coopStoreT(o{f}, &y[io], qs);\n        }}\n", place(f)))
        .collect();
    let reloads: String = (0..4)
        .map(|f| format!("        {{\n            let io = {};\n            o{f} = coopLoadT<coop_mat16x16<f32, C>>(&y[io], qs);\n        }}\n", place(f)))
        .collect();

    ATTENTION_COOP_GROUPED_FULL64
        .replace("BINDINGS", bindings)
        .replace("EPILOGUE", epilogue)
        .replace("GROUP", &g.to_string())
        .replace("DECLARE_Q\n", &declare_q)
        .replace("STAGE_LOAD_K\n", &stage(""))
        .replace("STAGE_LOAD_V\n", &stage(" + kvd4"))
        .replace("STAGE_STORE_K\n", &store("kt"))
        .replace("STAGE_STORE_V\n", &store("vt"))
        .replace("SCORES\n", &scores)
        .replace("VALUES\n", &values)
        .replace("FOLD_H\n", fold_h)
        .replace("STORES\n", &stores)
        .replace("RELOADS\n", &reloads)
}

/// [`ATTENTION_COOP_GROUPED_FULL64`] for `head_dim = 128` and `g` query heads per KV head (1, 2 or 4).
pub(in crate::chain) fn attention_coop_grouped_full64(g: usize) -> String {
    attention_coop_grouped_full64_impl(g, false)
}

/// [`ATTENTION_COOP_GROUPED_FULL64`] writing normalized outputs directly into tiled FP16 `X_F16_TILED`
/// layout (`binding(7)`) via `dispatch_wide` (using `binding(6)` `y` as FP32 staging with zero scaled write-back).
pub(in crate::chain) fn attention_coop_grouped_full64_x16(g: usize) -> String {
    attention_coop_grouped_full64_impl(g, true)
}
