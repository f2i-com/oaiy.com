//! The experts' kernels: a quant type's decode (`Kind`), and with it the matmul of a check's few rows and of a
//! prompt's blocks by tensor cores, the SwiGLU between, and the forms that read a card's cache of experts.

use super::*;

/// A weight type the GPU's kernels decode: its rows' layout there and its `w8`.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    F16,
    BF16,
    Q2_0,
    IQ4_NL,
    IQ4_XS,
    Q8_0,
    IQ2_S,
    IQ2_XXS,
    IQ2_XS,
    IQ1_M,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
}

impl Kind {
    pub(super) fn of(t: GgmlType) -> Option<Kind> {
        match t {
            GgmlType::F16 => Some(Kind::F16),
            GgmlType::BF16 => Some(Kind::BF16),
            GgmlType::Q2_0 => Some(Kind::Q2_0),
            GgmlType::IQ4_NL => Some(Kind::IQ4_NL),
            GgmlType::IQ4_XS => Some(Kind::IQ4_XS),
            GgmlType::Q8_0 => Some(Kind::Q8_0),
            GgmlType::IQ2_S => Some(Kind::IQ2_S),
            GgmlType::IQ2_XXS => Some(Kind::IQ2_XXS),
            GgmlType::IQ2_XS => Some(Kind::IQ2_XS),
            GgmlType::IQ1_M => Some(Kind::IQ1_M),
            GgmlType::Q2_K => Some(Kind::Q2_K),
            GgmlType::Q3_K => Some(Kind::Q3_K),
            GgmlType::Q4_K => Some(Kind::Q4_K),
            GgmlType::Q5_K => Some(Kind::Q5_K),
            GgmlType::Q6_K => Some(Kind::Q6_K),
            _ => None,
        }
    }

    pub(super) fn tag(self) -> &'static str {
        match self {
            Kind::F16 => "f16",
            Kind::BF16 => "bf16",
            Kind::Q2_0 => "q2_0",
            Kind::IQ4_NL => "iq4_nl",
            Kind::IQ4_XS => "iq4_xs",
            Kind::Q8_0 => "q8_0",
            Kind::IQ2_S => "iq2_s",
            Kind::IQ2_XXS => "iq2_xxs",
            Kind::IQ2_XS => "iq2_xs",
            Kind::IQ1_M => "iq1_m",
            Kind::Q2_K => "q2_k",
            Kind::Q3_K => "q3_k",
            Kind::Q4_K => "q4_k",
            Kind::Q5_K => "q5_k",
            Kind::Q6_K => "q6_k",
        }
    }

    /// A grid type's (or a K-quant's) block of 256 weights: its bytes in the GGUF, and the words it takes here (padded
    /// to whole ones).
    fn block(self) -> Option<(usize, usize)> {
        match self {
            Kind::F16 | Kind::BF16 | Kind::Q2_0 | Kind::IQ4_NL | Kind::Q8_0 => None,
            Kind::IQ4_XS => Some((136, 34)),
            Kind::IQ2_S => Some((82, 21)),
            Kind::IQ2_XXS => Some((66, 17)),
            Kind::IQ2_XS => Some((74, 19)),
            Kind::IQ1_M => Some((56, 14)),
            Kind::Q2_K => Some((84, 21)),
            Kind::Q3_K => Some((110, 28)),
            Kind::Q4_K => Some((144, 36)),
            Kind::Q5_K => Some((176, 44)),
            Kind::Q6_K => Some((210, 53)),
        }
    }

    /// Whether a row of `k` weights is whole blocks of the type.
    pub(super) fn fits(self, k: usize) -> bool {
        let blk = match self {
            Kind::Q2_0 => 64,
            Kind::F16 | Kind::BF16 | Kind::IQ4_NL | Kind::Q8_0 => 32,
            _ => 256,
        };
        k % blk == 0
    }

    /// The words a row of `k` weights takes on the GPU.
    pub(super) fn row_words(self, k: usize) -> usize {
        match self {
            // F16 / BF16: 32 weights = 16 words (2 values packed per u32)
            Kind::F16 | Kind::BF16 => (k / 32) * 16,
            // Q2_0: a word 16 weights' codes, then a word two blocks' scales
            Kind::Q2_0 => k / 16 + (k / 64).div_ceil(2),
            // IQ4_NL: 32 weights = 1 word f16 scale + 4 words of nibbles
            Kind::IQ4_NL => (k / 32) * 5,
            // Q8_0: 32 weights = 1 word f16 scale + 8 words of signed int8
            Kind::Q8_0 => (k / 32) * 9,
            _ => k / 256 * self.block().expect("256-weight super-block").1,
        }
    }

    /// These blocks are already GPU words in GGUF order. Slot uploads can copy whole matrix ranges, even
    /// when a worker's share starts in the middle of a row. Keep the word conversion on big-endian hosts.
    pub(super) fn verbatim(self) -> bool {
        cfg!(target_endian = "little")
            && matches!(self, Kind::F16 | Kind::BF16 | Kind::IQ1_M | Kind::IQ4_XS | Kind::Q2_K | Kind::Q4_K | Kind::Q5_K)
    }

    /// A row's blocks (`src`, `k` weights as the GGUF has them) as the GPU holds it (`dst`, [`Self::row_words`] long).
    pub(super) fn pack_row(self, src: &[u8], k: usize, dst: &mut [u32]) {
        if self.verbatim() {
            bytemuck::cast_slice_mut(dst).copy_from_slice(src);
            return;
        }
        // Q3_K only needs two bytes of padding after its f16 scale. Fixed-width copies avoid rebuilding
        // each of a DeepSeek projection's 46,080 blocks a word at a time.
        if cfg!(target_endian = "little") && self == Kind::Q3_K {
            let bytes: &mut [u8] = bytemuck::cast_slice_mut(dst);
            for (block, out) in src.chunks_exact(110).zip(bytes.chunks_exact_mut(112)) {
                out[..110].copy_from_slice(block);
                out[110..].fill(0);
            }
            return;
        }
        let le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        match self {
            Kind::F16 | Kind::BF16 => {
                for (c, o) in src.chunks_exact(4).zip(dst.iter_mut()) {
                    *o = le(c);
                }
            }
            Kind::Q2_0 => {
                let kw = k / 16;
                dst[kw..].fill(0);
                for (b, block) in src.chunks_exact(18).enumerate() {
                    for (i, c) in block[2..].chunks_exact(4).enumerate() {
                        dst[4 * b + i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                    dst[kw + b / 2] |= (u16::from_le_bytes([block[0], block[1]]) as u32) << (16 * (b % 2));
                }
            }
            Kind::IQ4_NL => {
                for (block, out) in src.chunks_exact(18).zip(dst.chunks_exact_mut(5)) {
                    out[0] = u16::from_le_bytes([block[0], block[1]]) as u32;
                    for i in 0..4 {
                        out[1 + i] = le(&block[2 + 4 * i..]);
                    }
                }
            }
            Kind::Q8_0 => {
                for (block, out) in src.chunks_exact(34).zip(dst.chunks_exact_mut(9)) {
                    out[0] = u16::from_le_bytes([block[0], block[1]]) as u32;
                    for i in 0..8 {
                        out[1 + i] = le(&block[2 + 4 * i..]);
                    }
                }
            }
            _ => {
                let (bytes, words) = self.block().expect("256-weight super-block");
                for (block, out) in src.chunks_exact(bytes).zip(dst.chunks_exact_mut(words)) {
                    match self {
                        // the GGUF's: the scale (f16), 32 index bytes, 32 sign bytes, 8 bytes of the indices' high
                        // bits, 8 of scales; here the eight 32s' index words, their sign words, the high bits', the
                        // scales', the scale
                        Kind::IQ2_S => {
                            for s in 0..8 {
                                out[s] = le(&block[2 + 4 * s..]);
                                out[8 + s] = le(&block[34 + 4 * s..]);
                            }
                            (out[16], out[17], out[18], out[19]) = (le(&block[66..]), le(&block[70..]), le(&block[74..]), le(&block[78..]));
                            out[20] = u16::from_le_bytes([block[0], block[1]]) as u32;
                        }
                        // the GGUF's: the scale, then each 32's four index bytes and its word of signs and scale;
                        // here the index words, those words, the scale
                        Kind::IQ2_XXS => {
                            for s in 0..8 {
                                out[s] = le(&block[2 + 8 * s..]);
                                out[8 + s] = le(&block[6 + 8 * s..]);
                            }
                            out[16] = u16::from_le_bytes([block[0], block[1]]) as u32;
                        }
                        // the GGUF's: the scale, the 32 groups' u16 (a grid index under a sign pattern), a byte of
                        // scales a 32; here those words as they lie (a 32's four groups two words), the scales' two
                        // words, the scale
                        Kind::IQ2_XS => {
                            for w in 0..18 {
                                out[w] = le(&block[2 + 4 * w..]);
                            }
                            out[18] = u16::from_le_bytes([block[0], block[1]]) as u32;
                        }
                        // IQ1_M and the K-quants keep their little-endian layout. Only Q3_K and Q6_K need padding
                        // after their trailing f16 scale to start the next block on a word boundary.
                        _ => {
                            for (o, c) in out.iter_mut().zip(block.chunks(4)) {
                                let mut w = [0u8; 4];
                                w[..c.len()].copy_from_slice(c);
                                *o = u32::from_le_bytes(w);
                            }
                        }
                    }
                }
            }
        }
    }

    /// A grid type's grid: ggml's, and whether its bytes are int8 (IQ1's -1, 0 and 1; the others' are magnitudes).
    pub(super) fn grid(self) -> Option<(&'static [u64], bool)> {
        use ggml_quants::iq_tables as t;
        match self {
            Kind::F16 | Kind::BF16 | Kind::Q2_0 | Kind::IQ4_NL | Kind::IQ4_XS | Kind::Q8_0
            | Kind::Q2_K | Kind::Q3_K | Kind::Q4_K | Kind::Q5_K | Kind::Q6_K => None,
            Kind::IQ2_S => Some((&t::IQ2S_GRID, false)),
            Kind::IQ2_XXS => Some((&t::IQ2XXS_GRID, false)),
            Kind::IQ2_XS => Some((&t::IQ2XS_GRID, false)),
            Kind::IQ1_M => Some((&t::IQ1S_GRID, true)),
        }
    }

    /// The table a grid type's kernels read (its storage buffer's words): the grid's entries, a word each
    /// ([`grid_codes`]).
    pub(super) fn table(self) -> Option<Vec<u32>> {
        self.grid().map(|(g, signed)| grid_codes(g, signed).0)
    }

    /// The type's decoder. Q2_0 / IQ4_NL / Q8_0: `fn w8(rb: u32, kt: u32, hf: u32, kw: u32) -> array<f32, 8>`, weights
    /// `16 kt + 8 hf ..` (eight of them) of the row whose words start at `rb` of `words`, a row of `16 kw` weights. A
    /// grid type: `fn sub_of(bw: u32, sub: u32) -> Sub`, what the 32 weights `32 sub ..` of the block at `bw` share, and
    /// `fn grp(h: Sub, l: u32) -> array<f32, 8>`, its group `l` of four; `BLOCK_WORDS`; and the grid's binding.
    fn wgsl(self) -> String {
        match self {
            Kind::F16 => return W8_F16.to_string(),
            Kind::BF16 => return W8_BF16.to_string(),
            Kind::IQ4_NL => return W8_IQ4_NL.to_string(),
            Kind::IQ4_XS => return format!("{I8_AND_IQ4_HELPERS}{SUB_IQ4_XS}"),
            Kind::Q8_0 => return W8_Q8_0.to_string(),
            Kind::Q2_K => return SUB_Q2_K.to_string(),
            Kind::Q3_K => return SUB_Q3_K.to_string(),
            Kind::Q4_K => return SUB_Q4_K.to_string(),
            Kind::Q5_K => return SUB_Q5_K.to_string(),
            Kind::Q6_K => return SUB_Q6_K.to_string(),
            _ => {}
        }
        let Some((grid, signed)) = self.grid() else { return W8_Q2_0.to_string() };
        let helpers = GRID_HELPERS.replace("LEVELS", &levels_wgsl(grid_codes(grid, signed).1));
        match self {
            Kind::IQ2_S => format!("{helpers}{GRID_MAGS}{SUB_IQ2_S}"),
            Kind::IQ2_XXS => format!("{helpers}{GRID_MAGS}{SUB_IQ2_XXS}"),
            Kind::IQ2_XS => format!("{helpers}{GRID_MAGS}{SUB_IQ2_XS}"),
            _ => format!("{helpers}{SUB_IQ1_M}"),
        }
    }
}

/// A grid's entries as the kernels read them: two bits a weight, eight weights a word (weight `j` its bits `2 j`),
/// each one of the grid's values, which are four at most (returned in order: a code is its value's place among them;
/// the last repeated where they are fewer). `signed`: the grid's bytes are int8.
pub(super) fn grid_codes(grid: &[u64], signed: bool) -> (Vec<u32>, [f32; 4]) {
    let value = |b: u8| if signed { b as i8 as f32 } else { b as f32 };
    let mut seen: Vec<u8> = grid.iter().flat_map(|e| e.to_le_bytes()).collect();
    seen.sort_unstable_by(|a, b| value(*a).total_cmp(&value(*b)));
    seen.dedup();
    assert!(seen.len() <= 4, "a grid of {} values: two bits a weight hold four", seen.len());
    let code = |b: &u8| seen.iter().position(|s| s == b).expect("a value of the grid's") as u32;
    let codes = grid.iter().map(|e| e.to_le_bytes().iter().enumerate().fold(0u32, |w, (j, b)| w | code(b) << (2 * j))).collect();
    let mut levels = [value(*seen.last().expect("a grid has values")); 4];
    for (l, b) in levels.iter_mut().zip(&seen) {
        *l = value(*b);
    }
    (codes, levels)
}

/// A grid's values from their codes `c` (a `vec4<f32>` of them), as WGSL: `l0 + c (a + b c)` where that gives each
/// value exactly in f32 (ggml's grids: 8, 25, 43 and 62 are `8 + c (16.5 + c / 2)`, IQ1's -1, 0 and 1 `c - 1`), two
/// multiply-adds a weight; else by comparing (five steps a weight, which was a third of the few-row kernel's time).
fn levels_wgsl(l: [f32; 4]) -> String {
    let b = (l[2] - 2.0 * l[1] + l[0]) / 2.0;
    let a = l[1] - l[0] - b;
    if (0..4).all(|c| l[0] + c as f32 * (a + b * c as f32) == l[c]) {
        format!("vec4<f32>({:?}) + c * (vec4<f32>({a:?}) + {b:?} * c)", l[0])
    } else {
        format!("select(select(vec4<f32>({:?}), vec4<f32>({:?}), c == vec4<f32>(1.0)), select(vec4<f32>({:?}), vec4<f32>({:?}), c == vec4<f32>(3.0)), c >= vec4<f32>(2.0))", l[0], l[1], l[2], l[3])
    }
}

/// What the grid types' decoders share: the grid's buffer, what a 32 of a block's weights share, and a grid entry's
/// values (`LEVELS` the grid's four from a code, written in by [`Kind::wgsl`]: [`levels_wgsl`]).
const GRID_HELPERS: &str = r#"
@group(0) @binding(4) var<storage, read> grid: array<u32>;

// what a block's 32 weights share: their four groups' grid indices' low bytes, their signs, the scale of each half
// (groups 0 and 1, 2 and 3), and the type's own bits
struct Sub {
    idx: u32,
    sg: u32,
    s0: f32,
    s1: f32,
    x: u32,
}

// four of a grid entry's weights: two bits each (`e` shifted by `sh`), a weight one of the grid's four values
fn levels(e: u32, sh: vec4<u32>) -> vec4<f32> {
    let c = vec4<f32>((vec4<u32>(e) >> sh) & vec4<u32>(3u));
    return LEVELS;
}
"#;

/// A group's eight weights of the types whose grids are magnitudes (IQ2_S, IQ2_XXS).
const GRID_MAGS: &str = r#"
// a group's eight weights: its grid entry's values, each times `s`, negative where its bit of `signs` is set
// (a sign is its bit moved into the float's own: the product negated, exactly)
fn mags(e: u32, signs: u32, s: f32) -> array<f32, 8> {
    let m0 = bitcast<vec4<u32>>(s * levels(e, vec4<u32>(0u, 2u, 4u, 6u)));
    let m1 = bitcast<vec4<u32>>(s * levels(e, vec4<u32>(8u, 10u, 12u, 14u)));
    let v0 = bitcast<vec4<f32>>(m0 ^ ((vec4<u32>(signs) << vec4<u32>(31u, 30u, 29u, 28u)) & vec4<u32>(0x80000000u)));
    let v1 = bitcast<vec4<f32>>(m1 ^ ((vec4<u32>(signs) << vec4<u32>(27u, 26u, 25u, 24u)) & vec4<u32>(0x80000000u)));
    return array<f32, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}
"#;

const SUB_IQ2_S: &str = r#"
// IQ2_S, a block 21 words here: the eight 32s' index words (a group's grid index's low byte each), their sign words
// (a byte a group), two words of the indices' high bits (a byte a 32: two bits a group), two of scales (a byte a 32:
// a nibble for each half), and the block's f16 scale.
const BLOCK_WORDS: u32 = 21u;
fn sub_of(bw: u32, sub: u32) -> Sub {
    let sh = 8u * (sub % 4u);
    let sc = (words[bw + 18u + sub / 4u] >> sh) & 255u;
    let d = unpack2x16float(words[bw + 20u]).x;
    return Sub(words[bw + sub], words[bw + 8u + sub], d * (0.5 + f32(sc & 15u)) * 0.25, d * (0.5 + f32(sc >> 4u)) * 0.25, (words[bw + 16u + sub / 4u] >> sh) & 255u);
}
fn grp(h: Sub, l: u32) -> array<f32, 8> {
    let i = ((h.idx >> (8u * l)) & 255u) | ((h.x << (8u - 2u * l)) & 0x300u);
    return mags(grid[i], (h.sg >> (8u * l)) & 255u, select(h.s0, h.s1, l >= 2u));
}
"#;

const SUB_IQ2_XXS: &str = r#"
// IQ2_XXS, a block 17 words here: the eight 32s' index words (a group's grid index each), then for each 32 a word of
// its groups' sign patterns (seven bits each: a group's eighth sign makes its negatives even) under the 32's scale in
// its top four bits, and the block's f16 scale.
const BLOCK_WORDS: u32 = 17u;
fn sub_of(bw: u32, sub: u32) -> Sub {
    let aux = words[bw + 8u + sub];
    let s = unpack2x16float(words[bw + 16u]).x * (0.5 + f32(aux >> 28u)) * 0.25;
    return Sub(words[bw + sub], aux, s, s, 0u);
}
fn grp(h: Sub, l: u32) -> array<f32, 8> {
    let s7 = (h.sg >> (7u * l)) & 127u;
    return mags(grid[(h.idx >> (8u * l)) & 255u], s7 | ((countOneBits(s7) & 1u) << 7u), h.s0);
}
"#;

const SUB_IQ2_XS: &str = r#"
// IQ2_XS, a block 19 words here: sixteen words of the 32 groups' u16 (a 9-bit grid index under a 7-bit sign pattern
// whose eighth sign makes its negatives even; a 32's four groups two words), two words of scales (a byte a 32: a
// nibble for each half), and the block's f16 scale.
const BLOCK_WORDS: u32 = 19u;
fn sub_of(bw: u32, sub: u32) -> Sub {
    let sc = (words[bw + 16u + sub / 4u] >> (8u * (sub % 4u))) & 255u;
    let d = unpack2x16float(words[bw + 18u]).x;
    return Sub(words[bw + 2u * sub], words[bw + 2u * sub + 1u], d * (0.5 + f32(sc & 15u)) * 0.25, d * (0.5 + f32(sc >> 4u)) * 0.25, 0u);
}
fn grp(h: Sub, l: u32) -> array<f32, 8> {
    let q = (select(h.idx, h.sg, l >= 2u) >> (16u * (l % 2u))) & 0xffffu;
    let s7 = q >> 9u;
    return mags(grid[q & 511u], s7 | ((countOneBits(s7) & 1u) << 7u), select(h.s0, h.s1, l >= 2u));
}
"#;

const SUB_IQ1_M: &str = r#"
// IQ1_M, a block 14 words (the GGUF's 56 bytes as they lie): the eight 32s' index words (a group's grid index's low
// byte each), four words of the indices' high bits and the offsets' signs (a nibble a group), and four 16-bit words:
// twelve bits of scales each (three for each 16 weights) under a nibble of the block's f16 scale. A weight is its grid
// value (-1, 0 or 1) plus or minus an eighth, times its scale.
const BLOCK_WORDS: u32 = 14u;
fn sub_of(bw: u32, sub: u32) -> Sub {
    let s0 = words[bw + 12u] & 0xffffu;
    let s1 = words[bw + 12u] >> 16u;
    let s2 = words[bw + 13u] & 0xffffu;
    let s3 = words[bw + 13u] >> 16u;
    let d = unpack2x16float((s0 >> 12u) | ((s1 >> 8u) & 0x00f0u) | ((s2 >> 4u) & 0x0f00u) | (s3 & 0xf000u)).x;
    let pair = sub / 2u;
    let sc = select(select(s0, s1, pair == 1u), select(s2, s3, pair == 3u), pair >= 2u) >> (6u * (sub % 2u));
    return Sub(words[bw + sub], 0u, d * f32(2u * (sc & 7u) + 1u), d * f32(2u * ((sc >> 3u) & 7u) + 1u), (words[bw + 8u + sub / 2u] >> (16u * (sub % 2u))) & 0xffffu);
}
fn grp(h: Sub, l: u32) -> array<f32, 8> {
    let hn = (h.x >> (4u * l)) & 15u;
    let e = grid[((h.idx >> (8u * l)) & 255u) | ((hn & 7u) << 8u)];
    let delta = select(0.125, -0.125, (hn & 8u) != 0u);
    let dl = select(h.s0, h.s1, l >= 2u);
    let v0 = dl * (levels(e, vec4<u32>(0u, 2u, 4u, 6u)) + delta);
    let v1 = dl * (levels(e, vec4<u32>(8u, 10u, 12u, 14u)) + delta);
    return array<f32, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}
"#;

const SUB_Q2_K: &str = r#"
// Q2_K stores one scale/min byte per 16 weights, then two groups of 32 bytes with four 2-bit codes
// per byte. The last word holds the f16 multipliers for the scales and mins.
const BLOCK_WORDS: u32 = 21u;
struct Sub {
    q: u32,
    sh: u32,
    sm0: vec2<f32>,
    sm1: vec2<f32>,
}
fn sub_of(bw: u32, sub: u32) -> Sub {
    let sc = words[bw + sub / 2u] >> (16u * (sub % 2u));
    let dm = unpack2x16float(words[bw + 20u]);
    let sm0 = dm * vec2<f32>(f32(sc & 15u), f32((sc >> 4u) & 15u));
    let sm1 = dm * vec2<f32>(f32((sc >> 8u) & 15u), f32((sc >> 12u) & 15u));
    return Sub(bw + 4u + 8u * (sub / 4u), 2u * (sub % 4u), sm0, sm1);
}
fn grp(h: Sub, l: u32) -> array<f32, 8> {
    let sm = select(h.sm0, h.sm1, l >= 2u);
    let sh = vec4<u32>(0u, 8u, 16u, 24u);
    let q0 = vec4<f32>((vec4<u32>(words[h.q + 2u * l] >> h.sh) >> sh) & vec4<u32>(3u));
    let q1 = vec4<f32>((vec4<u32>(words[h.q + 2u * l + 1u] >> h.sh) >> sh) & vec4<u32>(3u));
    let v0 = sm.x * q0 - sm.y;
    let v1 = sm.x * q1 - sm.y;
    return array<f32, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}
"#;

const SUB_Q3_K: &str = r#"
// Q3_K prefixes the two-bit codes with a 32-byte high-bit mask. The sixteen scales are six-bit
// integers biased by 32, with their low nibbles in words 24 and 25 and the high bits in word 26.
const BLOCK_WORDS: u32 = 28u;
struct Sub {
    q: u32,
    mask: u32,
    sub: u32,
    s0: f32,
    s1: f32,
}
fn sub_of(bw: u32, sub: u32) -> Sub {
    let shift = 16u * (sub % 2u);
    let lo = words[bw + 24u + (sub / 2u) % 2u] >> (shift + 4u * (sub / 4u));
    let hi = words[bw + 26u] >> (shift + 2u * (sub / 2u));
    let sc = (lo & 0x0f0fu) | ((hi & 0x0303u) << 4u);
    let d = unpack2x16float(words[bw + 27u]).x;
    return Sub(bw + 8u + 8u * (sub / 4u), bw, sub, d * (f32(sc & 255u) - 32.0), d * (f32(sc >> 8u) - 32.0));
}
fn q3_codes(h: Sub, i: u32) -> vec4<f32> {
    let lo = (words[h.q + i] >> (2u * (h.sub % 4u))) & 0x03030303u;
    let hi = (words[h.mask + i] >> h.sub) & 0x01010101u;
    let q = lo | (hi << 2u);
    return vec4<f32>((vec4<u32>(q) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(7u)) - 4.0;
}
fn grp(h: Sub, l: u32) -> array<f32, 8> {
    let s = select(h.s0, h.s1, l >= 2u);
    let v0 = s * q3_codes(h, 2u * l);
    let v1 = s * q3_codes(h, 2u * l + 1u);
    return array<f32, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}
"#;

const SUB_Q4_K: &str = r#"
// Q4_K, a block 36 words (the GGUF's 144 bytes as they lie): its f16 scale and scale of the mins, twelve bytes of the
// eight 32s' six-bit scales and mins (ggml's `get_scale_min_k4`), then 128 bytes of nibbles, 32 bytes a pair of 32s (the
// first's weights their low nibbles, the second's their high). A weight is its nibble times its 32's scale, less its
// 32's min.
const BLOCK_WORDS: u32 = 36u;
struct Sub {
    q: u32,
    sh: u32,
    s: f32,
    m: f32,
}
fn kbyte(bw: u32, i: u32) -> u32 {
    return (words[bw + i / 4u] >> (8u * (i % 4u))) & 255u;
}
fn sub_of(bw: u32, sub: u32) -> Sub {
    let dm = unpack2x16float(words[bw]);
    var sc = 0u;
    var mn = 0u;
    if (sub < 4u) {
        sc = kbyte(bw, 4u + sub) & 63u;
        mn = kbyte(bw, 8u + sub) & 63u;
    } else {
        sc = (kbyte(bw, 8u + sub) & 15u) | ((kbyte(bw, sub) >> 6u) << 4u);
        mn = (kbyte(bw, 8u + sub) >> 4u) | ((kbyte(bw, 4u + sub) >> 6u) << 4u);
    }
    return Sub(bw + 4u + 8u * (sub / 2u), 4u * (sub % 2u), dm.x * f32(sc), dm.y * f32(mn));
}
fn grp(h: Sub, l: u32) -> array<f32, 8> {
    let sh = vec4<u32>(0u, 8u, 16u, 24u);
    let q0 = vec4<f32>((vec4<u32>(words[h.q + 2u * l] >> h.sh) >> sh) & vec4<u32>(15u));
    let q1 = vec4<f32>((vec4<u32>(words[h.q + 2u * l + 1u] >> h.sh) >> sh) & vec4<u32>(15u));
    let v0 = h.s * q0 - h.m;
    let v1 = h.s * q1 - h.m;
    return array<f32, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}
"#;

const SUB_Q5_K: &str = r#"
// Q5_K, a block 44 words (the GGUF's 176 bytes as they lie): its f16 scale and scale of the mins, twelve bytes of the
// eight 32s' six-bit scales and mins (ggml's `get_scale_min_k4`), 32 bytes of the weights' fifth bits (a 32's its bit
// `sub` of each), then 128 bytes of nibbles, 32 bytes a pair of 32s (the first's weights their low nibbles, the
// second's their high). A weight is its nibble and fifth bit times its 32's scale, less its 32's min.
const BLOCK_WORDS: u32 = 44u;
struct Sub {
    q: u32,
    sh: u32,
    s: f32,
    m: f32,
    h: u32,
    hb: u32,
}
fn kbyte(bw: u32, i: u32) -> u32 {
    return (words[bw + i / 4u] >> (8u * (i % 4u))) & 255u;
}
fn sub_of(bw: u32, sub: u32) -> Sub {
    let dm = unpack2x16float(words[bw]);
    var sc = 0u;
    var mn = 0u;
    if (sub < 4u) {
        sc = kbyte(bw, 4u + sub) & 63u;
        mn = kbyte(bw, 8u + sub) & 63u;
    } else {
        sc = (kbyte(bw, 8u + sub) & 15u) | ((kbyte(bw, sub) >> 6u) << 4u);
        mn = (kbyte(bw, 8u + sub) >> 4u) | ((kbyte(bw, 4u + sub) >> 6u) << 4u);
    }
    return Sub(bw + 12u + 8u * (sub / 2u), 4u * (sub % 2u), dm.x * f32(sc), dm.y * f32(mn), bw + 4u, sub);
}
fn grp(h: Sub, l: u32) -> array<f32, 8> {
    let sh = vec4<u32>(0u, 8u, 16u, 24u);
    let q0 = (vec4<u32>(words[h.q + 2u * l] >> h.sh) >> sh) & vec4<u32>(15u);
    let q1 = (vec4<u32>(words[h.q + 2u * l + 1u] >> h.sh) >> sh) & vec4<u32>(15u);
    let b0 = (vec4<u32>(words[h.h + 2u * l] >> h.hb) >> sh) & vec4<u32>(1u);
    let b1 = (vec4<u32>(words[h.h + 2u * l + 1u] >> h.hb) >> sh) & vec4<u32>(1u);
    let v0 = h.s * vec4<f32>(q0 | (b0 << vec4<u32>(4u))) - h.m;
    let v1 = h.s * vec4<f32>(q1 | (b1 << vec4<u32>(4u))) - h.m;
    return array<f32, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}
"#;

const SUB_Q6_K: &str = r#"
// Q6_K, a block 53 words (the GGUF's 210 bytes as they lie, and two of padding): 128 bytes of low nibbles, 64 of the
// weights' high two bits, sixteen int8 scales (one a 16 weights), its f16 scale. Of a half (128 weights) its 32 `p`:
// the low nibbles of bytes 32 (p % 2) .. of the half's 64 (p < 2) or their high ones, the high bits the half's 32 bytes'
// bits 2 p; a weight its six bits less 32, times its 16's scale.
const BLOCK_WORDS: u32 = 53u;
struct Sub {
    ql: u32,
    qh: u32,
    sh: u32,
    hs: u32,
    s0: f32,
    s1: f32,
}
fn sub_of(bw: u32, sub: u32) -> Sub {
    let n = sub / 4u;
    let p = sub % 4u;
    let d = unpack2x16float(words[bw + 52u]).x;
    let at = 8u * n + 2u * p;
    let sw = words[bw + 48u + at / 4u];
    let b = 8u * (at % 4u);
    let s0 = f32(bitcast<i32>(sw << (24u - b)) >> 24u);
    let s1 = f32(bitcast<i32>(sw << (16u - b)) >> 24u);
    return Sub(bw + 16u * n + 8u * (p % 2u), bw + 32u + 8u * n, 4u * (p / 2u), 2u * p, d * s0, d * s1);
}
fn grp(h: Sub, l: u32) -> array<f32, 8> {
    let sh = vec4<u32>(0u, 8u, 16u, 24u);
    let lo0 = (vec4<u32>(words[h.ql + 2u * l] >> h.sh) >> sh) & vec4<u32>(15u);
    let lo1 = (vec4<u32>(words[h.ql + 2u * l + 1u] >> h.sh) >> sh) & vec4<u32>(15u);
    let hi0 = (vec4<u32>(words[h.qh + 2u * l] >> h.hs) >> sh) & vec4<u32>(3u);
    let hi1 = (vec4<u32>(words[h.qh + 2u * l + 1u] >> h.hs) >> sh) & vec4<u32>(3u);
    let s = select(h.s0, h.s1, l >= 2u);
    let v0 = s * (vec4<f32>(lo0 | (hi0 << vec4<u32>(4u))) - 32.0);
    let v1 = s * (vec4<f32>(lo1 | (hi1 << vec4<u32>(4u))) - 32.0);
    return array<f32, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}
"#;

const W8_Q2_0: &str = r#"
// Q2_0: a row's codes (16 weights a word, weight i its bits 2 i: -1, 0, 1 or 2 times its block's scale), then its
// blocks' scales (64 weights a block), f16, two a word.
fn w8(rb: u32, kt: u32, hf: u32, kw: u32) -> array<f32, 8> {
    let bits = words[rb + kt] >> (16u * hf);
    let d2 = unpack2x16float(words[rb + kw + kt / 8u]);
    let d = select(d2.x, d2.y, ((kt >> 2u) & 1u) == 1u);
    return array<f32, 8>(
        (f32(bits & 3u) - 1.0) * d,
        (f32((bits >> 2u) & 3u) - 1.0) * d,
        (f32((bits >> 4u) & 3u) - 1.0) * d,
        (f32((bits >> 6u) & 3u) - 1.0) * d,
        (f32((bits >> 8u) & 3u) - 1.0) * d,
        (f32((bits >> 10u) & 3u) - 1.0) * d,
        (f32((bits >> 12u) & 3u) - 1.0) * d,
        (f32((bits >> 14u) & 3u) - 1.0) * d
    );
}
"#;

const I8_AND_IQ4_HELPERS: &str = r#"
fn i8x4_f4(w: u32) -> vec4<f32> {
    let s = bitcast<vec4<i32>>(vec4<u32>(w) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u);
    return vec4<f32>(s);
}
fn iq4_byte(k: u32) -> u32 {
    let w01 = select(0xbfad9881u, 0xf6eaddcfu, (k & 4u) != 0u);
    let w23 = select(0x26190d01u, 0x71594535u, (k & 4u) != 0u);
    let ww = select(w01, w23, (k & 8u) != 0u);
    return (ww >> ((k & 3u) * 8u)) & 0xffu;
}
fn iq4_pack(q: u32) -> u32 {
    return iq4_byte(q & 15u)
        | (iq4_byte((q >> 8u) & 15u) << 8u)
        | (iq4_byte((q >> 16u) & 15u) << 16u)
        | (iq4_byte((q >> 24u) & 15u) << 24u);
}
fn iq4_f4(q: u32) -> vec4<f32> {
    return i8x4_f4(iq4_pack(q));
}
"#;

const W8_IQ4_NL: &str = r#"
// IQ4_NL: 32 weights per 5-word block (1 f16 scale word + 4 words of nibbles; low nibbles 0..15, high nibbles 16..31).
fn i8x4_f4(w: u32) -> vec4<f32> {
    let s = bitcast<vec4<i32>>(vec4<u32>(w) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u);
    return vec4<f32>(s);
}
fn iq4_byte(k: u32) -> u32 {
    let w01 = select(0xbfad9881u, 0xf6eaddcfu, (k & 4u) != 0u);
    let w23 = select(0x26190d01u, 0x71594535u, (k & 4u) != 0u);
    let ww = select(w01, w23, (k & 8u) != 0u);
    return (ww >> ((k & 3u) * 8u)) & 0xffu;
}
fn iq4_f4(q: u32) -> vec4<f32> {
    let packed = iq4_byte(q & 15u)
        | (iq4_byte((q >> 8u) & 15u) << 8u)
        | (iq4_byte((q >> 16u) & 15u) << 16u)
        | (iq4_byte((q >> 24u) & 15u) << 24u);
    return i8x4_f4(packed);
}
fn w8(rb: u32, kt: u32, hf: u32, kw: u32) -> array<f32, 8> {
    let bw = rb + (kt / 2u) * 5u;
    let d = unpack2x16float(words[bw]).x;
    let sh = 4u * (kt % 2u);
    let at = bw + 1u + 2u * hf;
    let v0 = d * iq4_f4((words[at] >> sh) & 0x0f0f0f0fu);
    let v1 = d * iq4_f4((words[at + 1u] >> sh) & 0x0f0f0f0fu);
    return array<f32, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}
"#;

const SUB_IQ4_XS: &str = r#"
// IQ4_XS, a block of 34 words (136 bytes as the GGUF holds them): word 0 holds f16 d (low 16) and scales_h (high 16,
// 2 high bits per sub-block), word 1 holds scales_l (4 low bits per sub-block, little-endian nibbles), words 2..34
// hold 128 bytes of KVALUES_IQ4NL indices (4 words per 32-weight sub-block: low nibbles 0..15, high nibbles 16..31).
const BLOCK_WORDS: u32 = 34u;
struct Sub {
    q: u32,
    s: f32,
}
fn sub_of(bw: u32, sub: u32) -> Sub {
    let w0 = words[bw];
    let d = unpack2x16float(w0).x;
    let lo4 = (words[bw + 1u] >> (4u * sub)) & 15u;
    let hi2 = ((w0 >> (16u + 2u * sub)) & 3u) << 4u;
    return Sub(bw + 2u + 4u * sub, d * (f32(lo4 | hi2) - 32.0));
}
fn grp(h: Sub, l: u32) -> array<f32, 8> {
    let at = h.q + 2u * (l & 1u);
    let sh = 4u * (l >> 1u);
    let v0 = h.s * iq4_f4((words[at] >> sh) & 0x0f0f0f0fu);
    let v1 = h.s * iq4_f4((words[at + 1u] >> sh) & 0x0f0f0f0fu);
    return array<f32, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}
"#;

const W8_F16: &str = r#"
// F16: 32 weights per 16-word block (2 IEEE f16 values per u32).
fn w8(rb: u32, kt: u32, hf: u32, kw: u32) -> array<f32, 8> {
    let at = rb + kt * 8u + hf * 4u;
    let a = unpack2x16float(words[at]);
    let b = unpack2x16float(words[at + 1u]);
    let c = unpack2x16float(words[at + 2u]);
    let d = unpack2x16float(words[at + 3u]);
    return array<f32, 8>(a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y);
}
"#;

const W8_BF16: &str = r#"
// BF16: 32 weights per 16-word block (2 bfloat16 values per u32).
fn bf16x2(w: u32) -> vec2<f32> {
    return vec2<f32>(bitcast<f32>(w << 16u), bitcast<f32>(w & 0xffff0000u));
}
fn w8(rb: u32, kt: u32, hf: u32, kw: u32) -> array<f32, 8> {
    let at = rb + kt * 8u + hf * 4u;
    let a = bf16x2(words[at]);
    let b = bf16x2(words[at + 1u]);
    let c = bf16x2(words[at + 2u]);
    let d = bf16x2(words[at + 3u]);
    return array<f32, 8>(a.x, a.y, b.x, b.y, c.x, c.y, d.x, d.y);
}
"#;

const W8_Q8_0: &str = r#"
// Q8_0: 32 weights per 9-word block (1 f16 scale word + 8 words of signed int8 bytes).
fn i8x4_f4(w: u32) -> vec4<f32> {
    let s = bitcast<vec4<i32>>(vec4<u32>(w) << vec4<u32>(24u, 16u, 8u, 0u)) >> vec4<u32>(24u);
    return vec4<f32>(s);
}
fn w8(rb: u32, kt: u32, hf: u32, kw: u32) -> array<f32, 8> {
    let bw = rb + (kt / 2u) * 9u;
    let d = unpack2x16float(words[bw]).x;
    let at = bw + 1u + 4u * (kt % 2u) + 2u * hf;
    let v0 = d * i8x4_f4(words[at]);
    let v1 = d * i8x4_f4(words[at + 1u]);
    return array<f32, 8>(v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w);
}
"#;

/// Lanes an output row is shared out to in [`few_source`]'s kernel, for rows of `k` weights: 8, 16 or 32, some five
/// words (80 weights) a lane or more. A lane's work must outweigh what every thread does whatever its share (its
/// jobs' numbers, the barrier, its part in the sum): the experts' down projection is 640 wide, 40 words, and 32 lanes
/// of it had a word or two each.
///
/// A grid type's lanes take a group of eight weights at a turn, ten such a lane or more (the same 80 weights; 64 and
/// 128 lanes of Flash-Next's 2,560 were slower: a check's four rows 1.78 ms a step's layers with 64 where 1.53).
pub(super) fn few_lanes(kind: Kind, k: usize) -> usize {
    if matches!(kind, Kind::F16 | Kind::BF16 | Kind::IQ4_NL | Kind::Q8_0) {
        return (k / 160).next_power_of_two().clamp(8, 32);
    }
    let turn = if kind.block().is_some() { 8 } else { 16 };
    (k / turn / (80 / turn)).next_power_of_two().clamp(8, 32)
}

/// The few rows' kernels' job `i` of a block of `rows`: its number (`j{i}`, the block's own where the order is the
/// identity), whether it is one (`on{i}`: and, where `skip`, its matrix is not `u32::MAX`), where its input row starts
/// (`xb{i}`), its sum (`a{i}`).
fn job_ids(i: usize, rows: usize, skip: bool) -> String {
    let on = if skip { format!("j{i} != 0xffffffffu && jobs[2u * select(j{i}, 0u, j{i} == 0xffffffffu)] != 0xffffffffu") } else { format!("j{i} != 0xffffffffu") };
    format!("    var j{i} = blk;\n    if (!identity) {{ j{i} = order[blk * {rows}u + {i}u]; }}\n    let on{i} = {on};\n    let xb{i} = jobs[2u * select(j{i}, 0u, !on{i}) + 1u] * (k / 4u);\n    var a{i} = 0.0;\n")
}

/// The matmul of blocks of `rows` (1 to [`FEW_MAX`]) jobs of one matrix, in f32: a workgroup a block's `256 / lanes`
/// output rows, `lanes` threads a row ([`few_lanes`]), each taking a word (16 weights) in every `lanes` of the row, so
/// the threads of a row read side by side; a word's weights decoded once for the block's rows as four vectors, x four
/// at a load, the row's sum the lanes' behind a barrier. A block's jobs come from `order` (its unused places
/// `0xffffffff`, a block with none ends at once), or with `p[0].w` block `b` is job `b` alone (a step's jobs, no
/// order). Job `j`'s sums to `y[j * n..]`. `p[0]`: n, k, words a row, whether the order is the identity; `p[1]`: words
/// a matrix, the pass's first block.
///
/// The first kernel gave an output row to 16 threads by sixteenths of its width, each decoding eight weights at a
/// call into an array and reading x one at a time: a Flash-Next layer's ten experts for a step's one row took 77 us
/// (1.3 TFLOPS), and this one 0.049 with 32 lanes for every width.
/// Subgroup reduction of `a0` across `lanes` (8, 16, or 32) lanes of the same 32-lane subgroup (zero shared memory,
/// zero workgroup barriers). Must execute uniformly across every lane in the subgroup.
fn sg_reduce_a0(lanes: usize) -> &'static str {
    match lanes {
        8 => "    a0 += subgroupShuffleXor(a0, 1u);\n    a0 += subgroupShuffleXor(a0, 2u);\n    a0 += subgroupShuffleXor(a0, 4u);\n",
        16 => "    a0 += subgroupShuffleXor(a0, 1u);\n    a0 += subgroupShuffleXor(a0, 2u);\n    a0 += subgroupShuffleXor(a0, 4u);\n    a0 += subgroupShuffleXor(a0, 8u);\n",
        32 => "    a0 = subgroupAdd(a0);\n",
        _ => unreachable!("lanes must be 8, 16, or 32"),
    }
}

fn few_source(kind: Kind, rows: usize, lanes: usize, skip: bool, subgroups: bool) -> String {
    assert!((1..=FEW_MAX).contains(&rows), "a block of 1 to {FEW_MAX} rows");
    assert!(matches!(lanes, 8 | 16 | 32), "8, 16 or 32 lanes a row");
    if matches!(kind, Kind::F16 | Kind::BF16 | Kind::IQ4_NL | Kind::Q8_0) {
        return few_source_32(kind, rows, lanes, skip, subgroups);
    }
    if kind != Kind::Q2_0 {
        return few_source_grid(kind, rows, lanes, skip, subgroups);
    }
    let each = |f: &dyn Fn(usize) -> String| (0..rows).map(f).collect::<String>();
    let mode_xr = if rows == 1 {
        "    let down_gu = p[0].w == 2u;\n    let xb0 = select(jobs[2u * select(j0, 0u, !on0) + 1u], blk, down_gu) * (k / 4u);\n"
    } else {
        ""
    };
    let ids = if rows == 1 {
        let on = if skip { "j0 != 0xffffffffu && jobs[2u * select(j0, 0u, j0 == 0xffffffffu)] != 0xffffffffu" } else { "j0 != 0xffffffffu" };
        format!("    var j0 = blk;\n    if (!identity) {{ j0 = order[blk]; }}\n    let on0 = {on};\n{mode_xr}    var a0 = 0.0;\n")
    } else {
        each(&|i| job_ids(i, rows, skip))
    };
    let rb_eff = if rows == 1 {
        "    var rb_eff = rb;\n    if (down_gu) { rb_eff = (jobs[4u * blk] >> 1u) * p[1].x + min(row, n - 1u) * rw; }\n"
    } else {
        "    let rb_eff = rb;\n"
    };
    let sums = each(&|i| {
        format!("            if (on{i}) {{ a{i} += d * (dot(c0, x[xb{i} + at]) + dot(c1, x[xb{i} + at + 1u]) + dot(c2, x[xb{i} + at + 2u]) + dot(c3, x[xb{i} + at + 3u])); }}\n")
    });
    let use_sg = rows == 1 && subgroups;
    let red_decl = if use_sg { String::new() } else { format!("// each thread's sums, [output row][lane][row of x]\nvar<workgroup> red: array<f32, {}>;\n", 256 * rows) };
    let epilogue = if use_sg {
        format!("{}    if (live && lane == 0u) {{\n        y[j0 * n + row] = a0;\n    }}\n", sg_reduce_a0(lanes))
    } else {
        let store = each(&|i| format!("    red[t * {rows}u + {i}u] = a{i};\n"));
        let out = each(&|i| format!("        if (lane == {i}u && on{i}) {{\n            var s = 0.0;\n            for (var q = 0u; q < {lanes}u; q++) {{ s += red[(t - {i}u + q) * {rows}u + {i}u]; }}\n            y[j{i} * n + row] = s;\n        }}\n"));
        format!("{store}    workgroupBarrier();\n    if (live) {{\n{out}    }}\n")
    };
    format!(
        r#"
@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> jobs: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

{red_decl}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let n = p[0].x;
    let k = p[0].y;
    let rw = p[0].z;
    let identity = p[0].w != 0u;
    let blk = p[1].y + wg.z;
    let slot = t / {lanes}u;
    let lane = t % {lanes}u;
{ids}    let row = (wg.x + wg.y * 65535u) * {per}u + slot;
    let live = on0 && row < n;
    let rb = jobs[2u * select(j0, 0u, !on0)] * p[1].x + min(row, n - 1u) * rw;
{rb_eff}    let kw = k / 16u;
    if (live) {{
        for (var wi = lane; wi < kw; wi += {lanes}u) {{
            // Q2_0: a word 16 weights' codes (weight i its bits 2 i: -1, 0, 1 or 2 times its block's scale), a block
            // 64 weights, the blocks' scales f16 after the codes, two a word
            let w = vec4<u32>(words[rb_eff + wi]);
            let d2 = unpack2x16float(words[rb_eff + kw + wi / 8u]);
            let d = select(d2.x, d2.y, ((wi >> 2u) & 1u) == 1u);
            let c0 = vec4<f32>((w >> vec4<u32>(0u, 2u, 4u, 6u)) & vec4<u32>(3u)) - 1.0;
            let c1 = vec4<f32>((w >> vec4<u32>(8u, 10u, 12u, 14u)) & vec4<u32>(3u)) - 1.0;
            let c2 = vec4<f32>((w >> vec4<u32>(16u, 18u, 20u, 22u)) & vec4<u32>(3u)) - 1.0;
            let c3 = vec4<f32>((w >> vec4<u32>(24u, 26u, 28u, 30u)) & vec4<u32>(3u)) - 1.0;
            let at = wi * 4u;
{sums}        }}
    }}
{epilogue}}}
"#,
        per = 256 / lanes,
    )
}

/// [`few_source`] for 32-weight block types (`IQ4_NL` = 5 words/block, `Q8_0` = 9 words/block): each lane decodes one
/// full 32-weight block per iteration into eight `vec4<f32>` vectors and accumulates across all rows in the block.
fn few_source_32(kind: Kind, rows: usize, lanes: usize, skip: bool, subgroups: bool) -> String {
    let each = |f: &dyn Fn(usize) -> String| (0..rows).map(f).collect::<String>();
    let mode_xr = if rows == 1 {
        "    let down_gu = p[0].w == 2u;\n    let xb0 = select(jobs[2u * select(j0, 0u, !on0) + 1u], blk, down_gu) * (k / 4u);\n"
    } else {
        ""
    };
    let ids = if rows == 1 {
        let on = if skip { "j0 != 0xffffffffu && jobs[2u * select(j0, 0u, j0 == 0xffffffffu)] != 0xffffffffu" } else { "j0 != 0xffffffffu" };
        format!("    var j0 = blk;\n    if (!identity) {{ j0 = order[blk]; }}\n    let on0 = {on};\n{mode_xr}    var a0 = 0.0;\n")
    } else {
        each(&|i| job_ids(i, rows, skip))
    };
    let rb_eff = if rows == 1 {
        "    var rb_eff = rb;\n    if (down_gu) { rb_eff = (jobs[4u * blk] >> 1u) * p[1].x + min(row, n - 1u) * rw; }\n"
    } else {
        "    let rb_eff = rb;\n"
    };
    let sums = each(&|i| {
        format!(
            "            if (on{i}) {{ a{i} += d * (dot(c0, x[xb{i} + at]) + dot(c1, x[xb{i} + at + 1u]) + dot(c2, x[xb{i} + at + 2u]) + dot(c3, x[xb{i} + at + 3u]) + dot(c4, x[xb{i} + at + 4u]) + dot(c5, x[xb{i} + at + 5u]) + dot(c6, x[xb{i} + at + 6u]) + dot(c7, x[xb{i} + at + 7u])); }}\n"
        )
    });
    let use_sg = rows == 1 && subgroups;
    let red_decl = if use_sg { String::new() } else { format!("var<workgroup> red: array<f32, {}>;\n", 256 * rows) };
    let epilogue = if use_sg {
        format!("{}    if (live && lane == 0u) {{\n        y[j0 * n + row] = a0;\n    }}\n", sg_reduce_a0(lanes))
    } else {
        let store = each(&|i| format!("    red[t * {rows}u + {i}u] = a{i};\n"));
        let out = each(&|i| {
            format!("        if (lane == {i}u && on{i}) {{\n            var s = 0.0;\n            for (var q = 0u; q < {lanes}u; q++) {{ s += red[(t - {i}u + q) * {rows}u + {i}u]; }}\n            y[j{i} * n + row] = s;\n        }}\n")
        });
        format!("{store}    workgroupBarrier();\n    if (live) {{\n{out}    }}\n")
    };
    let use_iq4_lut = kind == Kind::IQ4_NL && rows > 1;
    let lut_decl = if use_iq4_lut {
        "var<workgroup> iq4_lut: array<f32, 16>;\n"
    } else {
        ""
    };
    let lut_init = if use_iq4_lut {
        "    if (t < 16u) { iq4_lut[t] = f32(bitcast<i32>(iq4_byte(t) << 24u) >> 24u); }\n    workgroupBarrier();\n"
    } else {
        ""
    };
    let lut_fn = if use_iq4_lut {
        "fn iq4_lut_f4(q: u32) -> vec4<f32> {\n    return vec4<f32>(iq4_lut[q & 15u], iq4_lut[(q >> 8u) & 15u], iq4_lut[(q >> 16u) & 15u], iq4_lut[(q >> 24u) & 15u]);\n}\n"
    } else {
        ""
    };
    let decode_block = match kind {
        Kind::IQ4_NL if use_iq4_lut => r#"            let bw = rb_eff + bi * 5u;
            let d = unpack2x16float(words[bw]).x;
            let w0 = words[bw + 1u];
            let w1 = words[bw + 2u];
            let w2 = words[bw + 3u];
            let w3 = words[bw + 4u];
            let c0 = iq4_lut_f4(w0 & 0x0f0f0f0fu);
            let c1 = iq4_lut_f4(w1 & 0x0f0f0f0fu);
            let c2 = iq4_lut_f4(w2 & 0x0f0f0f0fu);
            let c3 = iq4_lut_f4(w3 & 0x0f0f0f0fu);
            let c4 = iq4_lut_f4((w0 >> 4u) & 0x0f0f0f0fu);
            let c5 = iq4_lut_f4((w1 >> 4u) & 0x0f0f0f0fu);
            let c6 = iq4_lut_f4((w2 >> 4u) & 0x0f0f0f0fu);
            let c7 = iq4_lut_f4((w3 >> 4u) & 0x0f0f0f0fu);"#,
        Kind::IQ4_NL => r#"            let bw = rb_eff + bi * 5u;
            let d = unpack2x16float(words[bw]).x;
            let w0 = words[bw + 1u];
            let w1 = words[bw + 2u];
            let w2 = words[bw + 3u];
            let w3 = words[bw + 4u];
            let c0 = iq4_f4(w0 & 0x0f0f0f0fu);
            let c1 = iq4_f4(w1 & 0x0f0f0f0fu);
            let c2 = iq4_f4(w2 & 0x0f0f0f0fu);
            let c3 = iq4_f4(w3 & 0x0f0f0f0fu);
            let c4 = iq4_f4((w0 >> 4u) & 0x0f0f0f0fu);
            let c5 = iq4_f4((w1 >> 4u) & 0x0f0f0f0fu);
            let c6 = iq4_f4((w2 >> 4u) & 0x0f0f0f0fu);
            let c7 = iq4_f4((w3 >> 4u) & 0x0f0f0f0fu);"#,
        Kind::Q8_0 => r#"            let bw = rb_eff + bi * 9u;
            let d = unpack2x16float(words[bw]).x;
            let c0 = i8x4_f4(words[bw + 1u]);
            let c1 = i8x4_f4(words[bw + 2u]);
            let c2 = i8x4_f4(words[bw + 3u]);
            let c3 = i8x4_f4(words[bw + 4u]);
            let c4 = i8x4_f4(words[bw + 5u]);
            let c5 = i8x4_f4(words[bw + 6u]);
            let c6 = i8x4_f4(words[bw + 7u]);
            let c7 = i8x4_f4(words[bw + 8u]);"#,
        Kind::F16 => r#"            let bw = rb_eff + bi * 16u;
            let d = 1.0;
            let c0 = vec4<f32>(unpack2x16float(words[bw]), unpack2x16float(words[bw + 1u]));
            let c1 = vec4<f32>(unpack2x16float(words[bw + 2u]), unpack2x16float(words[bw + 3u]));
            let c2 = vec4<f32>(unpack2x16float(words[bw + 4u]), unpack2x16float(words[bw + 5u]));
            let c3 = vec4<f32>(unpack2x16float(words[bw + 6u]), unpack2x16float(words[bw + 7u]));
            let c4 = vec4<f32>(unpack2x16float(words[bw + 8u]), unpack2x16float(words[bw + 9u]));
            let c5 = vec4<f32>(unpack2x16float(words[bw + 10u]), unpack2x16float(words[bw + 11u]));
            let c6 = vec4<f32>(unpack2x16float(words[bw + 12u]), unpack2x16float(words[bw + 13u]));
            let c7 = vec4<f32>(unpack2x16float(words[bw + 14u]), unpack2x16float(words[bw + 15u]));"#,
        Kind::BF16 => r#"            let bw = rb_eff + bi * 16u;
            let d = 1.0;
            let b0 = words[bw]; let b1 = words[bw + 1u];
            let b2 = words[bw + 2u]; let b3 = words[bw + 3u];
            let b4 = words[bw + 4u]; let b5 = words[bw + 5u];
            let b6 = words[bw + 6u]; let b7 = words[bw + 7u];
            let b8 = words[bw + 8u]; let b9 = words[bw + 9u];
            let b10 = words[bw + 10u]; let b11 = words[bw + 11u];
            let b12 = words[bw + 12u]; let b13 = words[bw + 13u];
            let b14 = words[bw + 14u]; let b15 = words[bw + 15u];
            let c0 = vec4<f32>(bitcast<f32>(b0 << 16u), bitcast<f32>(b0 & 0xffff0000u), bitcast<f32>(b1 << 16u), bitcast<f32>(b1 & 0xffff0000u));
            let c1 = vec4<f32>(bitcast<f32>(b2 << 16u), bitcast<f32>(b2 & 0xffff0000u), bitcast<f32>(b3 << 16u), bitcast<f32>(b3 & 0xffff0000u));
            let c2 = vec4<f32>(bitcast<f32>(b4 << 16u), bitcast<f32>(b4 & 0xffff0000u), bitcast<f32>(b5 << 16u), bitcast<f32>(b5 & 0xffff0000u));
            let c3 = vec4<f32>(bitcast<f32>(b6 << 16u), bitcast<f32>(b6 & 0xffff0000u), bitcast<f32>(b7 << 16u), bitcast<f32>(b7 & 0xffff0000u));
            let c4 = vec4<f32>(bitcast<f32>(b8 << 16u), bitcast<f32>(b8 & 0xffff0000u), bitcast<f32>(b9 << 16u), bitcast<f32>(b9 & 0xffff0000u));
            let c5 = vec4<f32>(bitcast<f32>(b10 << 16u), bitcast<f32>(b10 & 0xffff0000u), bitcast<f32>(b11 << 16u), bitcast<f32>(b11 & 0xffff0000u));
            let c6 = vec4<f32>(bitcast<f32>(b12 << 16u), bitcast<f32>(b12 & 0xffff0000u), bitcast<f32>(b13 << 16u), bitcast<f32>(b13 & 0xffff0000u));
            let c7 = vec4<f32>(bitcast<f32>(b14 << 16u), bitcast<f32>(b14 & 0xffff0000u), bitcast<f32>(b15 << 16u), bitcast<f32>(b15 & 0xffff0000u));"#,
        _ => unreachable!("few_source_32 called for non-32-block kind"),
    };
    format!(
        r#"
@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> jobs: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

{red_decl}{lut_decl}{helpers}{lut_fn}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
{lut_init}    let n = p[0].x;
    let k = p[0].y;
    let rw = p[0].z;
    let identity = p[0].w != 0u;
    let blk = p[1].y + wg.z;
    let slot = t / {lanes}u;
    let lane = t % {lanes}u;
{ids}    let row = (wg.x + wg.y * 65535u) * {per}u + slot;
    let live = on0 && row < n;
    let rb = jobs[2u * select(j0, 0u, !on0)] * p[1].x + min(row, n - 1u) * rw;
{rb_eff}    let nblocks = k / 32u;
    if (live) {{
        for (var bi = lane; bi < nblocks; bi += {lanes}u) {{
{decode_block}
            let at = bi * 8u;
{sums}        }}
    }}
{epilogue}}}
"#,
        per = 256 / lanes,
        helpers = I8_AND_IQ4_HELPERS,
    )
}

/// Single-row (`rows == 1`) DP4A `dot4I8Packed` kernel for `IQ4_NL` and `Q8_0` MoE experts on devices with 32-lane
/// subgroups and native packed int8 dot products: reads pre-quantized Q8_0 activations (`x8` at binding 1, scales at
/// `vec4` index `p[1].z`), uses hardware `dot4I8Packed` directly (zero f32 weight dequantization), and reduces across
/// `lanes` via `subgroupShuffleXor`/`subgroupAdd` with zero workgroup memory and zero barriers.
/// `p[0].w == 2u` reads down-pass `(mat = jobs[4*blk] >> 1, xr = blk)` directly from `jobs_gu`.
fn few_source_32_q8(kind: Kind, lanes: usize, skip: bool) -> String {
    assert!(matches!(kind, Kind::IQ4_NL | Kind::Q8_0), "few_source_32_q8 only supports IQ4_NL and Q8_0");
    assert!(matches!(lanes, 8 | 16 | 32), "8, 16 or 32 lanes a row");
    let on = if skip {
        "j0 != 0xffffffffu && jobs[2u * select(j0, 0u, j0 == 0xffffffffu)] != 0xffffffffu"
    } else {
        "j0 != 0xffffffffu"
    };
    let dot_block = match kind {
        Kind::IQ4_NL => r#"            let bw = rb_eff + bi * 5u;
            let dw = unpack2x16float(words[bw]).x;
            let w0 = words[bw + 1u];
            let w1 = words[bw + 2u];
            let w2 = words[bw + 3u];
            let w3 = words[bw + 4u];
            let dp = dot4I8Packed(iq4_pack(w0 & 0x0f0f0f0fu), xlo.x)
                + dot4I8Packed(iq4_pack(w1 & 0x0f0f0f0fu), xlo.y)
                + dot4I8Packed(iq4_pack(w2 & 0x0f0f0f0fu), xlo.z)
                + dot4I8Packed(iq4_pack(w3 & 0x0f0f0f0fu), xlo.w)
                + dot4I8Packed(iq4_pack((w0 >> 4u) & 0x0f0f0f0fu), xhi.x)
                + dot4I8Packed(iq4_pack((w1 >> 4u) & 0x0f0f0f0fu), xhi.y)
                + dot4I8Packed(iq4_pack((w2 >> 4u) & 0x0f0f0f0fu), xhi.z)
                + dot4I8Packed(iq4_pack((w3 >> 4u) & 0x0f0f0f0fu), xhi.w);
            a0 += dw * dx * f32(dp);"#,
        Kind::Q8_0 => r#"            let bw = rb_eff + bi * 9u;
            let dw = unpack2x16float(words[bw]).x;
            let dp = dot4I8Packed(words[bw + 1u], xlo.x)
                + dot4I8Packed(words[bw + 2u], xlo.y)
                + dot4I8Packed(words[bw + 3u], xlo.z)
                + dot4I8Packed(words[bw + 4u], xlo.w)
                + dot4I8Packed(words[bw + 5u], xhi.x)
                + dot4I8Packed(words[bw + 6u], xhi.y)
                + dot4I8Packed(words[bw + 7u], xhi.z)
                + dot4I8Packed(words[bw + 8u], xhi.w);
            a0 += dw * dx * f32(dp);"#,
        _ => unreachable!(),
    };
    let helpers = if kind == Kind::IQ4_NL { I8_AND_IQ4_HELPERS } else { "" };
    format!(
        r#"
@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var<storage, read> x8: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> jobs: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;
{helpers}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let n = p[0].x;
    let k = p[0].y;
    let rw = p[0].z;
    let down_gu = p[0].w == 2u;
    let identity = p[0].w != 0u;
    let blk = p[1].y + wg.z;
    let xs_at = p[1].z;
    let slot = t / {lanes}u;
    let lane = t % {lanes}u;
    var j0 = blk;
    if (!identity) {{ j0 = order[blk]; }}
    let on0 = {on};
    let xr = select(jobs[2u * select(j0, 0u, !on0) + 1u], blk, down_gu);
    var a0 = 0.0;
    let row = (wg.x + wg.y * 65535u) * {per}u + slot;
    let live = on0 && row < n;
    let rb = jobs[2u * select(j0, 0u, !on0)] * p[1].x + min(row, n - 1u) * rw;
    var rb_eff = rb;
    if (down_gu) {{ rb_eff = (jobs[4u * blk] >> 1u) * p[1].x + min(row, n - 1u) * rw; }}
    let k32 = k / 32u;
    let k16 = k / 16u;
    if (live) {{
        for (var bi = lane; bi < k32; bi += {lanes}u) {{
            let xlo = x8[xr * k16 + bi * 2u];
            let xhi = x8[xr * k16 + bi * 2u + 1u];
            let dx = bitcast<vec4<f32>>(x8[xs_at + xr * k32 + bi]).x;
{dot_block}
        }}
    }}
{sg_red}    if (live && lane == 0u) {{
        y[j0 * n + row] = a0;
    }}
}}
"#,
        per = 256 / lanes,
        sg_red = sg_reduce_a0(lanes),
    )
}

/// Fused single-token (`rows == 1`, `ff % 32 == 0`, non-cached) `gate + up + SiTU/SwiGLU + Q8_0 quantize`
/// DP4A kernel for `IQ4_NL` / `Q8_0` MoE experts:
/// * Each workgroup computes one 32-element Q8_0 output block (`32` rows × `8` lanes = `256` threads)
///   for one routed expert (`wg.z`), loading `x8` ONCE for BOTH `gate` (`2*e`) and `up` (`2*e + 1`).
/// * Reduces `ag` and `au` via `subgroupShuffleXor` (0 barriers), computes `SiTU` or `SwiGLU` in registers,
///   then quantizes the 32 activations straight into `q` (binding 6, `QUANT_Q8_LANES` layout) with 1 barrier.
/// * Eliminates `quant-moe-situ-q8` / `quant-moe-swiglu-q8` dispatch AND all `out_gu` global traffic!
/// `p[0]`: ff, hidden, rw, mwords; `p[1]`: xs_at_in, xs_at_out, beta_bits, lbeta_bits.
fn few_source_32_q8_gu_act(kind: Kind, situ: bool) -> String {
    assert!(matches!(kind, Kind::IQ4_NL | Kind::Q8_0), "few_source_32_q8_gu_act only supports IQ4_NL and Q8_0");
    let dot_pair = match kind {
        Kind::IQ4_NL => r#"        let bg = rb_g + bi * 5u;
        let dg = unpack2x16float(words[bg]).x;
        let g0 = words[bg + 1u];
        let g1 = words[bg + 2u];
        let g2 = words[bg + 3u];
        let g3 = words[bg + 4u];
        let dpg = dot4I8Packed(iq4_pack(g0 & 0x0f0f0f0fu), xlo.x)
            + dot4I8Packed(iq4_pack(g1 & 0x0f0f0f0fu), xlo.y)
            + dot4I8Packed(iq4_pack(g2 & 0x0f0f0f0fu), xlo.z)
            + dot4I8Packed(iq4_pack(g3 & 0x0f0f0f0fu), xlo.w)
            + dot4I8Packed(iq4_pack((g0 >> 4u) & 0x0f0f0f0fu), xhi.x)
            + dot4I8Packed(iq4_pack((g1 >> 4u) & 0x0f0f0f0fu), xhi.y)
            + dot4I8Packed(iq4_pack((g2 >> 4u) & 0x0f0f0f0fu), xhi.z)
            + dot4I8Packed(iq4_pack((g3 >> 4u) & 0x0f0f0f0fu), xhi.w);
        ag += dg * dx * f32(dpg);

        let bu = rb_u + bi * 5u;
        let du = unpack2x16float(words[bu]).x;
        let u0 = words[bu + 1u];
        let u1 = words[bu + 2u];
        let u2 = words[bu + 3u];
        let u3 = words[bu + 4u];
        let dpu = dot4I8Packed(iq4_pack(u0 & 0x0f0f0f0fu), xlo.x)
            + dot4I8Packed(iq4_pack(u1 & 0x0f0f0f0fu), xlo.y)
            + dot4I8Packed(iq4_pack(u2 & 0x0f0f0f0fu), xlo.z)
            + dot4I8Packed(iq4_pack(u3 & 0x0f0f0f0fu), xlo.w)
            + dot4I8Packed(iq4_pack((u0 >> 4u) & 0x0f0f0f0fu), xhi.x)
            + dot4I8Packed(iq4_pack((u1 >> 4u) & 0x0f0f0f0fu), xhi.y)
            + dot4I8Packed(iq4_pack((u2 >> 4u) & 0x0f0f0f0fu), xhi.z)
            + dot4I8Packed(iq4_pack((u3 >> 4u) & 0x0f0f0f0fu), xhi.w);
        au += du * dx * f32(dpu);"#,
        Kind::Q8_0 => r#"        let bg = rb_g + bi * 9u;
        let dg = unpack2x16float(words[bg]).x;
        let dpg = dot4I8Packed(words[bg + 1u], xlo.x)
            + dot4I8Packed(words[bg + 2u], xlo.y)
            + dot4I8Packed(words[bg + 3u], xlo.z)
            + dot4I8Packed(words[bg + 4u], xlo.w)
            + dot4I8Packed(words[bg + 5u], xhi.x)
            + dot4I8Packed(words[bg + 6u], xhi.y)
            + dot4I8Packed(words[bg + 7u], xhi.z)
            + dot4I8Packed(words[bg + 8u], xhi.w);
        ag += dg * dx * f32(dpg);

        let bu = rb_u + bi * 9u;
        let du = unpack2x16float(words[bu]).x;
        let dpu = dot4I8Packed(words[bu + 1u], xlo.x)
            + dot4I8Packed(words[bu + 2u], xlo.y)
            + dot4I8Packed(words[bu + 3u], xlo.z)
            + dot4I8Packed(words[bu + 4u], xlo.w)
            + dot4I8Packed(words[bu + 5u], xhi.x)
            + dot4I8Packed(words[bu + 6u], xhi.y)
            + dot4I8Packed(words[bu + 7u], xhi.z)
            + dot4I8Packed(words[bu + 8u], xhi.w);
        au += du * dx * f32(dpu);"#,
        _ => unreachable!(),
    };
    let act_expr = if situ {
        r#"        let beta = bitcast<f32>(p[1].z);
        let lbeta = bitcast<f32>(p[1].w);
        let g_cap = beta * tanh(clamp(ag / beta, -20.0, 20.0));
        let sig = 1.0 / (1.0 + exp(-ag));
        let u_cap = lbeta * tanh(clamp(au / lbeta, -20.0, 20.0));
        act[slot] = g_cap * sig * u_cap;"#
    } else {
        "        act[slot] = (ag / (1.0 + exp(-ag))) * au;"
    };
    let helpers = if kind == Kind::IQ4_NL { I8_AND_IQ4_HELPERS } else { "" };
    format!(
        r#"
@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var<storage, read> x8: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> jobs: array<u32>;
@group(0) @binding(6) var<storage, read_write> q: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

var<workgroup> act: array<f32, 32>;
{helpers}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let ff = p[0].x;
    let k = p[0].y;
    let rw = p[0].z;
    let mwords = p[0].w;
    let xs_in = p[1].x;
    let xs_out = p[1].y;
    let pair = wg.z;
    let g_mat = jobs[4u * pair];
    let u_mat = jobs[4u * pair + 2u];
    let xr = jobs[4u * pair + 1u];
    let slot = t / 8u;
    let lane = t % 8u;
    let row = wg.x * 32u + slot;
    let rb_g = g_mat * mwords + row * rw;
    let rb_u = u_mat * mwords + row * rw;
    let k32 = k / 32u;
    let k16 = k / 16u;
    var ag = 0.0;
    var au = 0.0;
    for (var bi = lane; bi < k32; bi += 8u) {{
        let xlo = x8[xr * k16 + bi * 2u];
        let xhi = x8[xr * k16 + bi * 2u + 1u];
        let dx = bitcast<vec4<f32>>(x8[xs_in + xr * k32 + bi]).x;
{dot_pair}
    }}
    ag += subgroupShuffleXor(ag, 1u);
    ag += subgroupShuffleXor(ag, 2u);
    ag += subgroupShuffleXor(ag, 4u);
    au += subgroupShuffleXor(au, 1u);
    au += subgroupShuffleXor(au, 2u);
    au += subgroupShuffleXor(au, 4u);
    if (lane == 0u) {{
{act_expr}
    }}
    workgroupBarrier();
    // All 8 warps execute the subgroup ops uniformly; only warp 0 writes the 32-element Q8_0 block.
    let l = t & 31u;
    let v = act[l];
    var amax = abs(v);
    amax = max(amax, subgroupShuffleXor(amax, 1u));
    amax = max(amax, subgroupShuffleXor(amax, 2u));
    amax = max(amax, subgroupShuffleXor(amax, 4u));
    amax = max(amax, subgroupShuffleXor(amax, 8u));
    amax = max(amax, subgroupShuffleXor(amax, 16u));
    let d = amax / 127.0;
    let inv = select(0.0, 1.0 / d, d > 0.0);
    let qv = clamp(i32(round(v * inv)), -127, 127);
    let qb = bitcast<u32>(qv) & 0xffu;
    let b1 = subgroupShuffleXor(qb, 1u);
    let q01 = qb | (b1 << 8u);
    let q23 = subgroupShuffleXor(q01, 2u);
    let packed = q01 | (q23 << 16u);
    var hs = qv;
    hs += subgroupShuffleXor(hs, 1u);
    hs += subgroupShuffleXor(hs, 2u);
    hs += subgroupShuffleXor(hs, 4u);
    hs += subgroupShuffleXor(hs, 8u);
    let other = subgroupShuffleXor(hs, 16u);
    if (t < 32u) {{
        let b_out = pair * (ff / 32u) + wg.x;
        if ((l & 3u) == 0u) {{
            q[b_out * 8u + (l >> 2u)] = packed;
        }}
        if (l == 0u) {{
            let at = (xs_out + b_out) * 4u;
            q[at] = bitcast<u32>(d);
            q[at + 1u] = bitcast<u32>(d * f32(hs));
            q[at + 2u] = bitcast<u32>(d * f32(other));
            q[at + 3u] = 0u;
        }}
    }}
}}
"#
    )
}

/// [`few_source`] for a grid type: laid out the same, a lane taking a group of eight weights in every `lanes` of the
/// row (one grid entry, decoded once for the block's rows), x two fours at a load. What a group's decoding costs does
/// not show in this kernel's time: a Flash-Next layer's twenty IQ2_S matrices for a step's row take 18 us whether a
/// group is seven loads (bytes off words' edges, a grid entry two words) or six with less arithmetic, as now. A lane
/// taking 32 weights at a turn (their fields read once, their four groups written out one after another) was slower
/// for every count of lanes tried, 25 us and a check's four rows 86 where 45: the loop's body four times as long. A
/// thread taking two or four output rows of a step's one row, x loaded once for them, was no faster either:
/// DeepSeek-V4.1's six experts' gate and up (5120 to 2304, IQ1_M) 46 and 51 us a pass where 45.
fn few_source_grid(kind: Kind, rows: usize, lanes: usize, skip: bool, subgroups: bool) -> String {
    let each = |f: &dyn Fn(usize) -> String| (0..rows).map(f).collect::<String>();
    let mode_xr = if rows == 1 {
        "    let down_gu = p[0].w == 2u;\n    let xb0 = select(jobs[2u * select(j0, 0u, !on0) + 1u], blk, down_gu) * (k / 4u);\n"
    } else {
        ""
    };
    let ids = if rows == 1 {
        let on = if skip { "j0 != 0xffffffffu && jobs[2u * select(j0, 0u, j0 == 0xffffffffu)] != 0xffffffffu" } else { "j0 != 0xffffffffu" };
        format!("    var j0 = blk;\n    if (!identity) {{ j0 = order[blk]; }}\n    let on0 = {on};\n{mode_xr}    var a0 = 0.0;\n")
    } else {
        each(&|i| job_ids(i, rows, skip))
    };
    let rb_eff = if rows == 1 {
        "    var rb_eff = rb;\n    if (down_gu) { rb_eff = (jobs[4u * blk] >> 1u) * p[1].x + min(row, n - 1u) * rw; }\n"
    } else {
        "    let rb_eff = rb;\n"
    };
    let sums = each(&|i| format!("            if (on{i}) {{ a{i} += dot(c0, x[xb{i} + at]) + dot(c1, x[xb{i} + at + 1u]); }}\n"));
    let use_sg = rows == 1 && subgroups;
    let red_decl = if use_sg { String::new() } else { format!("// each thread's sums, [output row][lane][row of x]\nvar<workgroup> red: array<f32, {}>;\n", 256 * rows) };
    let epilogue = if use_sg {
        format!("{}    if (live && lane == 0u) {{\n        y[j0 * n + row] = a0;\n    }}\n", sg_reduce_a0(lanes))
    } else {
        let store = each(&|i| format!("    red[t * {rows}u + {i}u] = a{i};\n"));
        let out = each(&|i| format!("        if (lane == {i}u && on{i}) {{\n            var s = 0.0;\n            for (var q = 0u; q < {lanes}u; q++) {{ s += red[(t - {i}u + q) * {rows}u + {i}u]; }}\n            y[j{i} * n + row] = s;\n        }}\n"));
        format!("{store}    workgroupBarrier();\n    if (live) {{\n{out}    }}\n")
    };
    format!(
        r#"
@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> jobs: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

{red_decl}{decoder}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let n = p[0].x;
    let k = p[0].y;
    let rw = p[0].z;
    let identity = p[0].w != 0u;
    let blk = p[1].y + wg.z;
    let slot = t / {lanes}u;
    let lane = t % {lanes}u;
{ids}    let row = (wg.x + wg.y * 65535u) * {per}u + slot;
    let live = on0 && row < n;
    let rb = jobs[2u * select(j0, 0u, !on0)] * p[1].x + min(row, n - 1u) * rw;
{rb_eff}    if (live) {{
        for (var gi = lane; gi < k / 8u; gi += {lanes}u) {{
            let g = gi % 32u;
            let v = grp(sub_of(rb_eff + (gi / 32u) * BLOCK_WORDS, g / 4u), g % 4u);
            let c0 = vec4<f32>(v[0], v[1], v[2], v[3]);
            let c1 = vec4<f32>(v[4], v[5], v[6], v[7]);
            let at = gi * 2u;
{sums}        }}
    }}
{epilogue}}}
"#,
        per = 256 / lanes,
        decoder = kind.wgsl(),
    )
}

/// [`few_source`]'s matmul on the tensor cores (WGSL's cooperative matrices, f16 into f32), for blocks of `rows` (16,
/// 32, 64 or 128) jobs of one matrix, as [`crate::exl3::g_coop`] is laid out: a workgroup 8 tile columns (128
/// outputs) of a block, `k` 16 at a time; each step a lane decodes eight weights of its warp's 16 outputs into the
/// workgroup's memory as f16 (a Q2_0 weight is one exactly) and the block's inputs beside them (rounded to f16), the
/// next step's loaded as this one's are multiplied; each warp its 16 outputs by the block's rows. `p` as
/// [`few_source`]'s (no identity order). A grid type's lane reads its 32's fields once for the two steps its groups
/// are in, and a group is one load of the grid (it read the fields a group, bytes off words' edges, and a grid entry
/// of two words: seven loads where Q2_0 takes two, and a Flash-Next layer's IQ2_S experts were 4.9 ms of a prompt's
/// 512 rows; they are 1.8).
fn coop_source(kind: Kind, rows: usize, bf16_input: bool) -> String {
    assert!(matches!(rows, 16 | 32 | 64 | 128), "a block of 16, 32, 64 or 128 rows");
    // the decoder's state, the first step's eight weights and a later step `kn`'s
    let (state, first, next) = if kind.block().is_some() {
        ("    var h = sub_of(rb, 0u);\n", "var v = grp(h, hf);", "if (kn % 2u == 0u) { h = sub_of(rb + (kn / 16u) * BLOCK_WORDS, (kn / 2u) % 8u); }\n        var v = grp(h, 2u * (kn % 2u) + hf);")
    } else {
        ("", "var v = w8(rb, kn, hf, kw);", "var v = w8(rb, kn, hf, kw);")
    };
    let f = rows / 16;
    let pairs = rows * 8;
    let each = |g: &dyn Fn(usize) -> String| (0..f).map(g).collect::<String>();
    let decl = each(&|i| format!("    var c{i} = coop_mat16x16<f32, C>();\n"));
    let mma = each(&|i| format!("        {{\n            let bf = coopLoad<coop_mat16x16<f16, B>>(&xt[curx + {}u * S2], s2);\n            c{i} = coopMultiplyAdd(af, bf, c{i});\n        }}\n", i * 16));
    let out = each(&|i| {
        format!(
            "    {{\n        let so = warp * 256u;\n        coopStore(c{i}, &stage[so], 16u);\n        workgroupBarrier();\n        for (var e = l; e < 256u; e += 32u) {{\n            let id = ids[{}u + e / 16u];\n            if (id != 0xffffffffu && live) {{ y[id * n + tc * 16u + e % 16u] = stage[so + e]; }}\n        }}\n        workgroupBarrier();\n    }}\n",
            i * 16
        )
    });
    // the inputs a thread loads a step: pairs `t + 256 i` of the block's rows by 16 of k
    // A packed input only omits zero low halves. Recover the exact f32 pair before the
    // same conversion to f16 as the ordinary cooperative kernel.
    let (input, load) = if bf16_input {
        ("u32", "bitcast<vec2<f32>>(vec2<u32>(xpair << 16u, xpair & 0xffff0000u))")
    } else {
        ("vec2<f32>", "xpair")
    };
    let per = pairs.div_ceil(256);
    let xdecl: String = (0..per).map(|i| format!("    var xp{i} = vec2<f32>(0.0);\n")).collect();
    let xload: String = (0..per)
        .map(|i| format!("        {{\n            let q = t + {}u;\n            if (q < {pairs}u) {{\n                xp{i} = vec2<f32>(0.0);\n                if (ids[q / 8u] != 0xffffffffu) {{ let xpair = x2[(xb[q / 8u] + kn * 16u) / 2u + q % 8u]; xp{i} = {load}; }}\n            }}\n        }}\n", 256 * i))
        .collect();
    let xstore: String = (0..per).map(|i| format!("        {{\n            let q = t + {}u;\n            if (q < {pairs}u) {{ xt[nbx + (q / 8u) * S2 + q % 8u] = vec2<f16>(xp{i}); }}\n        }}\n", 256 * i)).collect();
    let wstore = "        wt[nbw + wo] = vec2<f16>(f16(v[0]), f16(v[1]));\n        wt[nbw + wo + 1u] = vec2<f16>(f16(v[2]), f16(v[3]));\n        wt[nbw + wo + 2u] = vec2<f16>(f16(v[4]), f16(v[5]));\n        wt[nbw + wo + 3u] = vec2<f16>(f16(v[6]), f16(v[7]));\n";
    format!(
        r#"enable f16;
enable wgpu_cooperative_matrix;
@group(0) @binding(0) var<storage, read> words: array<u32>;
@group(0) @binding(1) var<storage, read> x2: array<{input}>;
@group(0) @binding(2) var<storage, read> jobs: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;
@group(0) @binding(6) var<storage, read_write> y: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

// a row's stride in the tiles, as f16 pairs: 16 of k and 8 against bank conflicts
const S2: u32 = 12u;
// two steps' weights [output][k] and inputs [row][k]
var<workgroup> wt: array<vec2<f16>, {wt_len}>;
var<workgroup> xt: array<vec2<f16>, {xt_len}>;
var<workgroup> stage: array<f32, 2048>;
// the block's jobs, and where each one's input row starts
var<workgroup> ids: array<u32, {rows}>;
var<workgroup> xb: array<u32, {rows}>;
{w8}
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {{
    let n = p[0].x;
    let k = p[0].y;
    let rw = p[0].z;
    let ntiles = n / 16u;
    let blk = p[1].y + wg.z;
    if (t < {rows}u) {{
        let id = order[blk * {rows}u + t];
        var at = 0u;
        if (id != 0xffffffffu) {{ at = jobs[2u * id + 1u] * k; }}
        ids[t] = id;
        xb[t] = at;
    }}
    workgroupBarrier();
    // a block the order left unused (a GPU's grouping sizes the grid for the most blocks it could fill)
    let head = workgroupUniformLoad(&ids[0]);
    if (head == 0xffffffffu) {{
        return;
    }}
    let warp = t / 32u;
    let l = t % 32u;
    // the warp's tile column (past the matrix: the last, its sums not stored); the lane's output of its 16 and half
    // of the step's 16 weights
    let tc = wg.x * 8u + warp;
    let live = tc < ntiles;
    let o = l / 2u;
    let hf = l % 2u;
    let rb = jobs[2u * head] * p[1].x + (min(tc, ntiles - 1u) * 16u + o) * rw;
    let kw = k / 16u;
    let wo = (warp * 16u + o) * S2 + hf * 4u;
    let s2 = S2;
{decl}{xdecl}{state}    // the first step's
    {{
        let kn = 0u;
        {first}
{xload}        let nbw = 0u;
        let nbx = 0u;
{wstore}{xstore}    }}
    workgroupBarrier();
    for (var kt = 0u; kt < kw; kt++) {{
        // the next step (the last's own again, into the buffer no one reads after): loaded before this one's are
        // multiplied, stored after
        let kn = min(kt + 1u, kw - 1u);
        {next}
{xload}        let curx = (kt % 2u) * {half_xt}u;
        let af = coopLoadT<coop_mat16x16<f16, A>>(&wt[(kt % 2u) * {half_wt}u + warp * 16u * S2], s2);
{mma}        let nbw = ((kt + 1u) % 2u) * {half_wt}u;
        let nbx = ((kt + 1u) % 2u) * {half_xt}u;
{wstore}{xstore}        workgroupBarrier();
    }}
{out}}}
"#,
        wt_len = 2 * 128 * 12,
        xt_len = 2 * rows * 12,
        half_wt = 128 * 12,
        half_xt = rows * 12,
        w8 = kind.wgsl(),
    )
}

/// Each pair's SwiGLU, as its down projection reads it: `act[j] = silu(y[2 j]) * y[2 j + 1]`, rows of `p[0].x`,
/// `p[0].y` pairs.
pub(super) const SWIGLU_PAIRS: &str = r#"
@group(0) @binding(0) var<storage, read> y: array<f32>;
@group(0) @binding(6) var<storage, read_write> act: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    let ff = p[0].x;
    if (i >= p[0].y * ff) { return; }
    let pair = i / ff;
    let c = i % ff;
    let g = y[2u * pair * ff + c];
    act[i] = (g / (1.0 + exp(-g))) * y[(2u * pair + 1u) * ff + c];
}
"#;

/// Each pair's Inkling-2 SiTU activation (`Inkling2SoftcappedSwiGLU`), as its down projection reads it:
/// `act[j] = (beta * tanh(g / beta)) * sigmoid(g) * (linear_beta * tanh(u / linear_beta))`.
/// `p[0]`: ff, pairs, beta bits, linear_beta bits.
pub(super) const SITU_PAIRS: &str = r#"
@group(0) @binding(0) var<storage, read> y: array<f32>;
@group(0) @binding(6) var<storage, read_write> act: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 16776960u;
    let ff = p[0].x;
    if (i >= p[0].y * ff) { return; }
    let pair = i / ff;
    let c = i % ff;
    let g = y[2u * pair * ff + c];
    let u = y[(2u * pair + 1u) * ff + c];
    let beta = bitcast<f32>(p[0].z);
    let lbeta = bitcast<f32>(p[0].w);
    let g_cap = beta * tanh(clamp(g / beta, -20.0, 20.0));
    let sig = 1.0 / (1.0 + exp(-g));
    let u_cap = lbeta * tanh(clamp(u / lbeta, -20.0, 20.0));
    act[i] = g_cap * sig * u_cap;
}
"#;

/// Fused SwiGLU + Q8_0 quantization (`QUANT_Q8_LANES` layout) for single-token `rows == 1` routed MoE:
/// 8 lanes per 32-element block, writes packed int8 bytes and scales directly into `q` (binding 6) so
/// `down` (`few_source_32_q8`) consumes it with zero extra quantization dispatch.
/// `p[0]`: ff, pairs, xs_at, 0.
pub(super) const SWIGLU_PAIRS_Q8: &str = r#"
@group(0) @binding(0) var<storage, read> y4: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> q: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let ff = p[0].x;
    let pairs = p[0].y;
    let xs_at = p[0].z;
    let b_per_pair = ff / 32u;
    let blocks = pairs * b_per_pair;
    let t = id.x + id.y * 65535u * 256u;
    let b = t / 8u;
    let part = t % 8u;
    let bb = min(b, blocks - 1u);
    let pair = bb / b_per_pair;
    let blk = bb % b_per_pair;
    let ff4 = ff / 4u;
    let g = y4[2u * pair * ff4 + blk * 8u + part];
    let u = y4[(2u * pair + 1u) * ff4 + blk * 8u + part];
    let v = (g / (vec4<f32>(1.0) + exp(-g))) * u;
    var amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    amax = max(amax, subgroupShuffleXor(amax, 1u));
    amax = max(amax, subgroupShuffleXor(amax, 2u));
    amax = max(amax, subgroupShuffleXor(amax, 4u));
    let d = amax / 127.0;
    let inv = select(0.0, 1.0 / d, d > 0.0);
    let qv = clamp(vec4<i32>(round(v * inv)), vec4<i32>(-127), vec4<i32>(127));
    let qb = bitcast<vec4<u32>>(qv) & vec4<u32>(0xffu);
    var hs = qv.x + qv.y + qv.z + qv.w;
    hs += subgroupShuffleXor(hs, 1u);
    hs += subgroupShuffleXor(hs, 2u);
    let other = subgroupShuffleXor(hs, 4u);
    if (b < blocks) {
        q[b * 8u + part] = qb.x | (qb.y << 8u) | (qb.z << 16u) | (qb.w << 24u);
        if (part == 0u) {
            let at = (xs_at + b) * 4u;
            q[at] = bitcast<u32>(d);
            q[at + 1u] = bitcast<u32>(d * f32(hs));
            q[at + 2u] = bitcast<u32>(d * f32(other));
            q[at + 3u] = 0u;
        }
    }
}
"#;

/// Fused Inkling-2 SiTU activation + Q8_0 quantization (`QUANT_Q8_LANES` layout) for single-token routed MoE:
/// 8 lanes per 32-element block, eliminates both F32 `xh_d` store and separate quantization dispatch.
/// `p[0]`: ff, pairs, beta bits, linear_beta bits; `p[1].x`: xs_at.
pub(super) const SITU_PAIRS_Q8: &str = r#"
@group(0) @binding(0) var<storage, read> y4: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> q: array<u32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let ff = p[0].x;
    let pairs = p[0].y;
    let beta = bitcast<f32>(p[0].z);
    let lbeta = bitcast<f32>(p[0].w);
    let xs_at = p[1].x;
    let b_per_pair = ff / 32u;
    let blocks = pairs * b_per_pair;
    let t = id.x + id.y * 65535u * 256u;
    let b = t / 8u;
    let part = t % 8u;
    let bb = min(b, blocks - 1u);
    let pair = bb / b_per_pair;
    let blk = bb % b_per_pair;
    let ff4 = ff / 4u;
    let g = y4[2u * pair * ff4 + blk * 8u + part];
    let u = y4[(2u * pair + 1u) * ff4 + blk * 8u + part];
    let g_cap = vec4<f32>(beta) * tanh(clamp(g / beta, vec4<f32>(-20.0), vec4<f32>(20.0)));
    let sig = vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-g));
    let u_cap = vec4<f32>(lbeta) * tanh(clamp(u / lbeta, vec4<f32>(-20.0), vec4<f32>(20.0)));
    let v = g_cap * sig * u_cap;
    var amax = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    amax = max(amax, subgroupShuffleXor(amax, 1u));
    amax = max(amax, subgroupShuffleXor(amax, 2u));
    amax = max(amax, subgroupShuffleXor(amax, 4u));
    let d = amax / 127.0;
    let inv = select(0.0, 1.0 / d, d > 0.0);
    let qv = clamp(vec4<i32>(round(v * inv)), vec4<i32>(-127), vec4<i32>(127));
    let qb = bitcast<vec4<u32>>(qv) & vec4<u32>(0xffu);
    var hs = qv.x + qv.y + qv.z + qv.w;
    hs += subgroupShuffleXor(hs, 1u);
    hs += subgroupShuffleXor(hs, 2u);
    let other = subgroupShuffleXor(hs, 4u);
    if (b < blocks) {
        q[b * 8u + part] = qb.x | (qb.y << 8u) | (qb.z << 16u) | (qb.w << 24u);
        if (part == 0u) {
            let at = (xs_at + b) * 4u;
            q[at] = bitcast<u32>(d);
            q[at + 1u] = bitcast<u32>(d * f32(hs));
            q[at + 2u] = bitcast<u32>(d * f32(other));
            q[at + 3u] = 0u;
        }
    }
}
"#;

/// Fused routed-expert weighted sum (no shared expert, `rows == 1`) + static causal short conv +
/// residual add: updates `hist` in place and writes `out[ch] = residual[ch] + static_conv(sum_e w[e]*d[e, ch])`.
/// Eliminates the `moe-wsum-rows` -> `post-conv-add` serial barrier on all 48 Inkling-2 layers.
/// `p[0]`: hidden, top_k, kernel, 0.
pub(super) const WSUM_POST_CONV_ADD: &str = r#"
@group(0) @binding(0) var<storage, read> d: array<f32>;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> conv_w: array<f32>;
@group(0) @binding(3) var<storage, read> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> hist: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform> p: array<vec4<u32>, 2>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let ch = id.x + id.y * 16776960u;
    let h = p[0].x;
    if (ch >= h) { return; }
    let top_k = p[0].y;
    let k = p[0].z;
    var cur_v = 0.0;
    for (var e = 0u; e < top_k; e++) {
        cur_v += d[e * h + ch] * w[e];
    }
    let past = k - 1u;
    var acc = 0.0;
    for (var j = 0u; j < past; j++) {
        acc += hist[j * h + ch] * conv_w[ch * k + j];
    }
    acc += cur_v * conv_w[ch * k + past];
    out[ch] = residual[ch] + (acc + cur_v) * inverseSqrt(f32(k + 1u));
    for (var j = 0u; j + 1u < past; j++) {
        hist[j * h + ch] = hist[(j + 1u) * h + ch];
    }
    if (past > 0u) {
        hist[(past - 1u) * h + ch] = cur_v;
    }
}
"#;

/// A kernel's pipeline name and source, made once (a pipeline is named for good).
/// `mats`: 0 where the card holds every expert of the layer, else the group's matrices an expert, for the kernel that
/// reads an expert the card does not hold from the host's memory, or (`staged`) from where a prompt's were copied
/// ([`cached_source`]).
///
/// `lanes`: the few rows' kernel's lanes a row where not [`few_lanes`]'s (0: those).
///
/// `skip`: the few rows' kernel skips a job whose matrix is `u32::MAX` (its output rows left as they were): a device
/// program's candidates the slots do not hold ([`QuantSlots::record_fused`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel(kind: Kind, coop: bool, rows: usize, k: usize, mats: usize, staged: bool, lanes: usize, skip: bool, subgroups: bool) -> (&'static str, &'static str) {
    kernel_with_input(kind, coop, rows, k, mats, staged, lanes, skip, subgroups, false)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_with_input(kind: Kind, coop: bool, rows: usize, k: usize, mats: usize, staged: bool, lanes: usize, skip: bool, subgroups: bool, bf16_input: bool) -> (&'static str, &'static str) {
    debug_assert!(!bf16_input || coop);
    type Made = ((Kind, bool, usize, usize, usize, bool, bool, bool, bool), (&'static str, &'static str));
    static MADE: Mutex<Vec<Made>> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|p| p.into_inner());
    // (the tensor cores' kernel is one for every width; the few-row one is written for its lanes a row)
    let lanes = if coop { 0 } else if lanes > 0 { lanes } else { few_lanes(kind, k) };
    let skip = skip && !coop;
    let use_sg = !coop && rows == 1 && subgroups;
    let key = (kind, coop, rows, lanes, mats, staged, skip, use_sg, bf16_input);
    if let Some((_, k)) = made.iter().find(|(k, _)| *k == key) {
        return *k;
    }
    let part = if mats > 0 { format!("-{}{mats}", if staged { "staged" } else { "part" }) } else { String::new() };
    let skipping = if skip { "-skipping" } else { "" };
    let sg = if use_sg { "-sg" } else { "" };
    let input = if bf16_input { "-bf16-input" } else { "" };
    let name: &'static str = Box::leak(if coop { format!("quant-moe-{}-coop-{rows}{part}{input}", kind.tag()) } else { format!("quant-moe-{}-few-{rows}-{lanes}{part}{skipping}{sg}", kind.tag()) }.into_boxed_str());
    let source = if coop { coop_source(kind, rows, bf16_input) } else { few_source(kind, rows, lanes, skip, use_sg) };
    let source: &'static str = Box::leak(if mats > 0 { cached_source(source, mats, staged) } else { source }.into_boxed_str());
    made.push((key, (name, source)));
    (name, source)
}

/// Single-row (`rows == 1`) DP4A `dot4I8Packed` MoE kernel (`few_source_32_q8`) for `IQ4_NL` / `Q8_0`.
pub(super) fn kernel_q8(kind: Kind, lanes: usize, mats: usize, staged: bool, skip: bool) -> (&'static str, &'static str) {
    type Made = ((Kind, usize, usize, bool, bool), (&'static str, &'static str));
    static MADE: Mutex<Vec<Made>> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|p| p.into_inner());
    let key = (kind, lanes, mats, staged, skip);
    if let Some((_, k)) = made.iter().find(|(k, _)| *k == key) {
        return *k;
    }
    let part = if mats > 0 { format!("-{}{mats}", if staged { "staged" } else { "part" }) } else { String::new() };
    let skipping = if skip { "-skipping" } else { "" };
    let name: &'static str = Box::leak(format!("quant-moe-{}-q8-1-{lanes}{part}{skipping}", kind.tag()).into_boxed_str());
    let source = few_source_32_q8(kind, lanes, skip);
    let source: &'static str = Box::leak(if mats > 0 { cached_source(source, mats, staged) } else { source }.into_boxed_str());
    made.push((key, (name, source)));
    (name, source)
}

/// Fused single-row (`rows == 1`) `gate + up + SiTU/SwiGLU + Q8_0 quantize` DP4A MoE kernel.
pub(super) fn kernel_q8_gu_act(kind: Kind, situ: bool) -> (&'static str, &'static str) {
    type Made = ((Kind, bool), (&'static str, &'static str));
    static MADE: Mutex<Vec<Made>> = Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|p| p.into_inner());
    let key = (kind, situ);
    if let Some((_, k)) = made.iter().find(|(k, _)| *k == key) {
        return *k;
    }
    let act = if situ { "situ" } else { "swiglu" };
    let name: &'static str = Box::leak(format!("quant-moe-{}-q8-gu-{act}", kind.tag()).into_boxed_str());
    let source: &'static str = Box::leak(few_source_32_q8_gu_act(kind, situ).into_boxed_str());
    made.push((key, (name, source)));
    (name, source)
}

/// [`few_source`]'s or [`coop_source`]'s kernel for a layer a card holds only some of whose experts ([`Cache`]): a
/// job's matrix read from its expert's slot on the card or, where it has none, from the host's memory, which holds
/// every expert's (binding 5: a thread's block is one matrix, so the one or the other for all it reads). `mats`: the
/// group's matrices an expert (2: gate and up; 1: down). The layer's state (binding 7) is each expert's slot, then
/// the pass each was last used in, then the passes so far: the gate and up kernel counts a pass, and the down one,
/// run after it, writes that count for its block's expert (a step's or a check's kernels the steps' and checks'
/// passes; a prompt's, `staged`, the prompts' own, kept after them: [`Cache`]'s state).
///
/// `staged`: binding 5 is the card's scratch, where [`EXPERTS_IN`] put the experts the run uses that the card has no
/// slot for, each at the place the state gives it ([`ADMIT`]). A prompt's kernel (the tensor
/// cores') takes that: it reads a word a thread between barriers, and from the host's memory each such read waits
/// for the bus (Flash-Next's prompt of 4,086 tokens read 16,600 experts so in 15.9 s, 0.95 ms each; a stream
/// brings one in 57 us).
fn cached_source(source: String, mats: usize, staged: bool) -> String {
    let once = |s: String, old: &str, new: String| -> String {
        assert_eq!(s.matches(old).count(), 1, "a kernel's `{old}`");
        s.replace(old, &new)
    };
    let coop = source.contains("jobs[2u * head] * p[1].x");
    let (job, first, expert) = if coop { ("jobs[2u * head]", "t == 0u && wg.x == 0u", "jobs[2u * head]") } else { ("jobs[2u * select(j0, 0u, !on0)]", "t == 0u && wg.x == 0u && wg.y == 0u && on0", "jobs[2u * j0]") };
    let mut s = once(source, &format!("{job} * p[1].x"), format!("mat_at({job}) * p[1].x"));
    // every read of the weights by where they are
    let mut out = String::with_capacity(s.len() + 2048);
    while let Some(at) = s.find("words[") {
        let end = at + s[at..].find(']').expect("an index's end");
        assert!(!s[at + 6..end].contains('['), "a kernel's read of its weights by another read");
        out.push_str(&s[..at]);
        out.push_str("wd(");
        out.push_str(&s[at + 6..end]);
        out.push(')');
        s = s[end + 1..].to_string();
    }
    out.push_str(&s);
    let helpers = format!(
        r#"@group(0) @binding(5) var<storage, read> coldw: array<u32>;
@group(0) @binding(7) var<storage, read_write> state: array<u32>;
// whether this thread's matrix is read from the host's memory (its expert has no slot on the card)
var<private> cold_src: bool;
fn wd(i: u32) -> u32 {{
    if (cold_src) {{
        return coldw[i];
    }}
    return words[i];
}}
// where a job's matrix `m` is: its expert's slot's on the card, or its own in the host's memory (or where the
// run's were copied from there)
fn mat_at(m: u32) -> u32 {{
    let e = m / {mats}u;
    let slot = state[e];
    cold_src = slot == 0xffffffffu;
    return select(slot, {other}, cold_src) * {mats}u + m % {mats}u;
}}
@compute"#,
        other = if staged { "state[3u * p[1].w + 4u + e]" } else { "e" },
    );
    let out = once(out, "@compute", helpers);
    let main = "fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {\n";
    // (a prompt's rows count their own passes and say their own use: the state's fourth word after the steps' and
    // checks' passes, and the experts' words after it)
    let (count, used) = if staged { ("2u * p[1].w + 3u", "2u * p[1].w + 4u") } else { ("2u * p[1].w", "p[1].w") };
    if mats == 2 {
        // a pass counted (the pass's first dispatch's first thread)
        once(out, main, format!("{main}    if (t == 0u && wg.x == 0u && wg.y == 0u && wg.z == 0u && p[1].y == 0u) {{ state[{count}] = state[{count}] + 1u; }}\n"))
    } else {
        // the block's expert used in this pass (one thread a block says so)
        once(out, "    let rb = mat_at(", format!("    if ({first}) {{ state[{used} + {expert}] = state[{count}]; }}\n    let rb = mat_at("))
    }
}
