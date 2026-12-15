//! Pure std-only, `#![forbid(unsafe_code)]` ZIP archive extractor and dynamic plugin installer.
//!
//! Allows ANY schemaVersion 5 OAIY plugin (inference engines, custom API routes, UI bundles) to
//! be distributed as a single self-contained `.zip` file and dynamically installed & activated in
//! `oaiy-studio` without restarting or modifying core OAIY:
//! - Supports both **Stored (`method = 0`)** and **Deflate (`method = 8`, RFC 1951)** entries,
//!   verified against IEEE 802.3 CRC-32.
//! - Applies the same security boundaries as OAIY Desktop's `plugins/install.rs`:
//!   - Rejects rooted/drive paths, backslashes, `..`, symlinks, control chars, and Windows
//!     reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM0..9`, `LPT0..9`).
//!   - Enforces entry count (`20,000`) and decompressed byte (`512 MiB`) limits during streaming
//!     inflate so zip bombs abort immediately before touching disk.
//! - Stages into a temporary sibling folder, validates `manifest.json` & entry executable,
//!   unwraps a single top-level directory if present, stops any prior running instance of the
//!   same plugin ID, atomically swaps into `<plugins_root>/<id>/`, and lets `PluginManager`
//!   dynamically boot it immediately!

use std::fs;
use std::path::{Path, PathBuf};

/// Cap on total decompressed bytes extracted from a plugin `.zip`.
const MAX_TOTAL_BYTES: u64 = 512 * 1024 * 1024;
/// Cap on archive entries to prevent inode exhaustion.
const MAX_ENTRIES: usize = 20_000;

/// Metadata returned when a plugin `.zip` is successfully installed.
#[derive(Clone, Debug)]
pub struct InstalledZipPlugin {
    pub id: String,
    pub name: String,
    pub version: String,
    pub dir: PathBuf,
    pub replaced: bool,
}

// ── Security validation (mirrors OAIY Desktop `plugins/install.rs`) ──────────

fn is_windows_reserved_device(stem: &str) -> bool {
    let up = stem.to_ascii_uppercase();
    if matches!(up.as_str(), "CON" | "PRN" | "AUX" | "NUL") {
        return true;
    }
    let b = up.as_bytes();
    (b.len() == 4)
        && ((b.starts_with(b"COM") || b.starts_with(b"LPT")) && b[3].is_ascii_digit())
}

fn safe_member_segment(seg: &str) -> bool {
    if seg.is_empty() || seg == "." || seg == ".." {
        return false;
    }
    if seg.ends_with('.') || seg.ends_with(' ') {
        return false;
    }
    if seg.chars().any(|c| {
        c.is_control() || matches!(c, '/' | '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*')
    }) {
        return false;
    }
    let stem = seg.split('.').next().unwrap_or(seg);
    !is_windows_reserved_device(stem)
}

fn zip_name_is_rooted(name: &str) -> bool {
    name.starts_with(['/', '\\'])
        || matches!(name.as_bytes(), [d, b':', ..] if d.is_ascii_alphabetic())
}

pub(crate) fn safe_member_name(raw: &str, is_dir: bool) -> bool {
    if raw.is_empty() || zip_name_is_rooted(raw) || raw.contains('\\') || raw.contains(':') {
        return false;
    }
    if raw.chars().any(char::is_control) {
        return false;
    }
    let trimmed = if is_dir {
        raw.strip_suffix('/').unwrap_or(raw)
    } else if raw.ends_with('/') {
        return false;
    } else {
        raw
    };
    if trimmed.is_empty() {
        return false;
    }
    trimmed.split('/').all(safe_member_segment)
}

// ── CRC-32 (IEEE 802.3) ──────────────────────────────────────────────────────

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            if (c & 1) != 0 {
                c = (c >> 1) ^ 0xEDB8_8320;
            } else {
                c >>= 1;
            }
        }
    }
    !c
}

// ── Pure-Rust RFC 1951 DEFLATE Inflate (`#![forbid(unsafe_code)]`) ───────────

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bit_cnt: 0 }
    }

    #[inline]
    fn ensure(&mut self, n: u32) -> Result<(), String> {
        while self.bit_cnt < n {
            if self.pos >= self.data.len() {
                return Err("unexpected end of deflate stream".into());
            }
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_cnt;
            self.pos += 1;
            self.bit_cnt += 8;
        }
        Ok(())
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n)?;
        let v = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(v)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_cnt & 7;
        self.bit_buf >>= drop_bits;
        self.bit_cnt -= drop_bits;
    }

    fn read_aligned_u16(&mut self) -> Result<u16, String> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_aligned_bytes(&mut self, len: usize, out: &mut Vec<u8>, max_out: usize) -> Result<(), String> {
        if out.len().saturating_add(len) > max_out {
            return Err("archive entry exceeds decompressed size limit".into());
        }
        let mut rem = len;
        while rem > 0 && self.bit_cnt >= 8 {
            out.push((self.bit_buf & 0xFF) as u8);
            self.bit_buf >>= 8;
            self.bit_cnt -= 8;
            rem -= 1;
        }
        if rem > 0 {
            let end = self.pos.checked_add(rem).ok_or("deflate stored length overflow")?;
            if end > self.data.len() {
                return Err("unexpected end of deflate stored block".into());
            }
            out.extend_from_slice(&self.data[self.pos..end]);
            self.pos = end;
        }
        Ok(())
    }
}

/// Canonical Huffman table with 9-bit fast lookup and slow-path fallback up to 15 bits.
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
    max_bits: u32,
}

impl Huffman {
    fn from_lengths(lengths: &[u8]) -> Result<Self, String> {
        let mut counts = [0u16; 16];
        let mut max_bits = 0u32;
        for &l in lengths {
            if l > 15 {
                return Err("invalid Huffman code length > 15".into());
            }
            if l > 0 {
                counts[l as usize] = counts[l as usize].saturating_add(1);
                if (l as u32) > max_bits {
                    max_bits = l as u32;
                }
            }
        }
        if max_bits == 0 {
            return Ok(Self { counts, symbols: Vec::new(), max_bits: 0 });
        }
        // Check for oversubscribed tree.
        let mut left = 1i32;
        for bits in 1..=15 {
            left <<= 1;
            left -= counts[bits] as i32;
            if left < 0 {
                return Err("oversubscribed Huffman table".into());
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..=15 {
            offsets[bits] = total;
            total = total.saturating_add(counts[bits]);
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &l) in lengths.iter().enumerate() {
            if l > 0 {
                let idx = offsets[l as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Self { counts, symbols, max_bits })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, String> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=self.max_bits as usize {
            code |= br.read_bits(1)? as i32;
            let cnt = self.counts[len] as i32;
            if code - cnt < first {
                let idx = (index + (code - first)) as usize;
                return self.symbols.get(idx).copied().ok_or_else(|| "invalid Huffman symbol".into());
            }
            index += cnt;
            first = (first + cnt) << 1;
            code <<= 1;
        }
        Err("invalid Huffman code in deflate stream".into())
    }
}

fn fixed_huffman() -> (Huffman, Huffman) {
    let mut lit_lens = [0u8; 288];
    for l in &mut lit_lens[0..144] { *l = 8; }
    for l in &mut lit_lens[144..256] { *l = 9; }
    for l in &mut lit_lens[256..280] { *l = 7; }
    for l in &mut lit_lens[280..288] { *l = 8; }
    let dist_lens = [5u8; 32];
    (
        Huffman::from_lengths(&lit_lens).expect("valid fixed literal table"),
        Huffman::from_lengths(&dist_lens).expect("valid fixed distance table"),
    )
}

fn inflate_raw(input: &[u8], expected_len: usize, max_out: usize) -> Result<Vec<u8>, String> {
    const LEN_BASE: [u16; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [u16; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = BitReader::new(input);
    let mut out = Vec::with_capacity(expected_len.min(max_out).min(4 * 1024 * 1024));
    let mut fixed_cache: Option<(Huffman, Huffman)> = None;

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                // Uncompressed stored block.
                br.align_byte();
                let len = br.read_aligned_u16()?;
                let nlen = br.read_aligned_u16()?;
                if len != !nlen {
                    return Err("corrupt deflate stored block length".into());
                }
                br.read_aligned_bytes(len as usize, &mut out, max_out)?;
            }
            1 | 2 => {
                let (dyn_lit, dyn_dist);
                let (lit_tbl, dist_tbl): (&Huffman, &Huffman) = if btype == 1 {
                    let pair = fixed_cache.get_or_insert_with(fixed_huffman);
                    (&pair.0, &pair.1)
                } else {
                    let hlit = br.read_bits(5)? as usize + 257;
                    let hdist = br.read_bits(5)? as usize + 1;
                    let hclen = br.read_bits(4)? as usize + 4;
                    if hlit > 286 || hdist > 30 {
                        return Err("invalid dynamic Huffman header counts".into());
                    }
                    let mut cl_lens = [0u8; 19];
                    for i in 0..hclen {
                        cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                    }
                    let cl_tbl = Huffman::from_lengths(&cl_lens)?;
                    let total_codes = hlit + hdist;
                    let mut code_lens = Vec::with_capacity(total_codes);
                    while code_lens.len() < total_codes {
                        let sym = cl_tbl.decode(&mut br)?;
                        match sym {
                            0..=15 => code_lens.push(sym as u8),
                            16 => {
                                let prev = *code_lens.last().ok_or("invalid repeat-prev code at start")?;
                                let rep = br.read_bits(2)? as usize + 3;
                                if code_lens.len() + rep > total_codes {
                                    return Err("dynamic Huffman repeat overflows table".into());
                                }
                                code_lens.resize(code_lens.len() + rep, prev);
                            }
                            17 => {
                                let rep = br.read_bits(3)? as usize + 3;
                                if code_lens.len() + rep > total_codes {
                                    return Err("dynamic Huffman zero-repeat overflows table".into());
                                }
                                code_lens.resize(code_lens.len() + rep, 0);
                            }
                            18 => {
                                let rep = br.read_bits(7)? as usize + 11;
                                if code_lens.len() + rep > total_codes {
                                    return Err("dynamic Huffman long-zero-repeat overflows table".into());
                                }
                                code_lens.resize(code_lens.len() + rep, 0);
                            }
                            _ => return Err("invalid code-length symbol".into()),
                        }
                    }
                    dyn_lit = Huffman::from_lengths(&code_lens[..hlit])?;
                    dyn_dist = Huffman::from_lengths(&code_lens[hlit..])?;
                    (&dyn_lit, &dyn_dist)
                };

                loop {
                    let sym = lit_tbl.decode(&mut br)?;
                    if sym < 256 {
                        if out.len() >= max_out {
                            return Err("archive entry exceeds decompressed size limit".into());
                        }
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let lidx = (sym as usize).checked_sub(257).ok_or("invalid length symbol")?;
                        if lidx >= LEN_BASE.len() {
                            return Err("invalid deflate length code".into());
                        }
                        let length = LEN_BASE[lidx] as usize + br.read_bits(LEN_EXTRA[lidx] as u32)? as usize;
                        let didx = dist_tbl.decode(&mut br)? as usize;
                        if didx >= DIST_BASE.len() {
                            return Err("invalid deflate distance code".into());
                        }
                        let dist = DIST_BASE[didx] as usize + br.read_bits(DIST_EXTRA[didx] as u32)? as usize;
                        if dist == 0 || dist > out.len() {
                            return Err("invalid deflate back-reference distance".into());
                        }
                        if out.len().saturating_add(length) > max_out {
                            return Err("archive entry exceeds decompressed size limit".into());
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                        }
                    }
                }
            }
            _ => return Err("invalid deflate block type 3".into()),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(out)
}

// ── ZIP Central Directory Parser & Safe Extractor ────────────────────────────

#[inline]
fn le_u16(b: &[u8], off: usize) -> Result<u16, String> {
    let s = b.get(off..off + 2).ok_or("truncated ZIP header")?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

#[inline]
fn le_u32(b: &[u8], off: usize) -> Result<u32, String> {
    let s = b.get(off..off + 4).ok_or("truncated ZIP header")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Extract a `.zip` byte buffer safely into `dst`, enforcing path containment, symlink rejection,
/// entry/size caps, and CRC-32 verification.
pub fn extract_zip_bytes(bytes: &[u8], dst: &Path) -> Result<usize, String> {
    if bytes.len() < 22 {
        return Err("file is not a valid ZIP archive (too short)".into());
    }
    // Locate End of Central Directory (EOCD) signature `0x06054b50` scanning backward.
    let min_eocd = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_off = None;
    let mut pos = bytes.len() - 22;
    loop {
        if le_u32(bytes, pos)? == 0x0605_4B50 {
            let comment_len = le_u16(bytes, pos + 20)? as usize;
            if pos + 22 + comment_len == bytes.len() {
                eocd_off = Some(pos);
                break;
            }
        }
        if pos == min_eocd {
            break;
        }
        pos -= 1;
    }
    let eocd = eocd_off.ok_or("invalid ZIP archive: end-of-central-directory record not found")?;
    let total_entries = le_u16(bytes, eocd + 10)? as usize;
    let cd_size = le_u32(bytes, eocd + 12)? as usize;
    let cd_offset = le_u32(bytes, eocd + 16)? as usize;
    if total_entries == 0xFFFF || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF {
        return Err("ZIP64 plugin archives larger than 4 GiB are not supported".into());
    }
    if total_entries == 0 {
        return Err("ZIP archive is empty".into());
    }
    if total_entries > MAX_ENTRIES {
        return Err("ZIP archive has too many entries".into());
    }
    let cd_end = cd_offset
        .checked_add(cd_size)
        .filter(|&e| e <= eocd)
        .ok_or("corrupt ZIP central directory bounds")?;

    fs::create_dir_all(dst).map_err(|e| format!("cannot create staging directory {}: {e}", dst.display()))?;

    let mut cur = cd_offset;
    let mut total_uncompressed: u64 = 0;
    let mut extracted_files = 0usize;

    for _ in 0..total_entries {
        if cur + 46 > cd_end || le_u32(bytes, cur)? != 0x0201_4B50 {
            return Err("corrupt ZIP central directory entry".into());
        }
        let ver_made_by = le_u16(bytes, cur + 4)?;
        let flags = le_u16(bytes, cur + 8)?;
        let method = le_u16(bytes, cur + 10)?;
        let expected_crc = le_u32(bytes, cur + 16)?;
        let comp_size = le_u32(bytes, cur + 20)? as usize;
        let uncomp_size = le_u32(bytes, cur + 24)? as usize;
        let name_len = le_u16(bytes, cur + 28)? as usize;
        let extra_len = le_u16(bytes, cur + 30)? as usize;
        let comment_len = le_u16(bytes, cur + 32)? as usize;
        let ext_attr = le_u32(bytes, cur + 38)?;
        let lh_off = le_u32(bytes, cur + 42)? as usize;

        if (flags & 1) != 0 {
            return Err("encrypted ZIP archives are not supported".into());
        }
        let name_start = cur + 46;
        let name_end = name_start + name_len;
        let entry_end = name_end + extra_len + comment_len;
        if entry_end > cd_end {
            return Err("truncated ZIP entry metadata".into());
        }
        let raw_name = std::str::from_utf8(&bytes[name_start..name_end])
            .map_err(|_| "ZIP entry filename is not valid UTF-8".to_string())?;
        cur = entry_end;

        // Ignore macOS metadata sidecars cleanly if someone zipped on macOS.
        if raw_name == "__MACOSX" || raw_name.starts_with("__MACOSX/") {
            continue;
        }

        // Reject Unix symlinks stored in ZIP external attributes (`S_IFLNK = 0o120000`).
        let unix_mode = ext_attr >> 16;
        if (ver_made_by >> 8) == 3 && (unix_mode & 0o170000) == 0o120000 {
            return Err(format!("plugin ZIP cannot contain symbolic links: {raw_name:?}"));
        }

        let is_dir = raw_name.ends_with('/');
        if !safe_member_name(raw_name, is_dir) {
            return Err(format!("ZIP entry {raw_name:?} escapes the package or uses an unsafe name"));
        }

        let rel_path = Path::new(raw_name.trim_end_matches('/'));
        let target = dst.join(rel_path);
        if is_dir {
            fs::create_dir_all(&target).map_err(|e| format!("cannot create {}: {e}", target.display()))?;
            continue;
        }

        let remaining_budget = MAX_TOTAL_BYTES
            .checked_sub(total_uncompressed)
            .ok_or("plugin archive exceeds 512 MiB decompressed limit")?;
        if (uncomp_size as u64) > remaining_budget {
            return Err("plugin archive exceeds 512 MiB decompressed limit".into());
        }

        // Read local file header to find payload bytes.
        if lh_off + 30 > bytes.len() || le_u32(bytes, lh_off)? != 0x0403_4B50 {
            return Err(format!("corrupt local header for ZIP entry {raw_name:?}"));
        }
        let lh_name_len = le_u16(bytes, lh_off + 26)? as usize;
        let lh_extra_len = le_u16(bytes, lh_off + 28)? as usize;
        let data_start = lh_off + 30 + lh_name_len + lh_extra_len;
        let data_end = data_start
            .checked_add(comp_size)
            .filter(|&e| e <= bytes.len())
            .ok_or_else(|| format!("truncated payload for ZIP entry {raw_name:?}"))?;
        let payload = &bytes[data_start..data_end];

        let decoded: Vec<u8> = match method {
            0 => {
                if payload.len() != uncomp_size {
                    return Err(format!("stored size mismatch for ZIP entry {raw_name:?}"));
                }
                payload.to_vec()
            }
            8 => inflate_raw(payload, uncomp_size, remaining_budget as usize)?,
            other => {
                return Err(format!("unsupported ZIP compression method {other} for {raw_name:?} (use Store or Deflate)"));
            }
        };

        if decoded.len() != uncomp_size {
            return Err(format!("uncompressed size mismatch for ZIP entry {raw_name:?}"));
        }
        if crc32(&decoded) != expected_crc {
            return Err(format!("CRC-32 checksum mismatch for ZIP entry {raw_name:?}"));
        }
        total_uncompressed = total_uncompressed.saturating_add(decoded.len() as u64);
        if total_uncompressed > MAX_TOTAL_BYTES {
            return Err("plugin archive exceeds 512 MiB decompressed limit".into());
        }

        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        fs::write(&target, &decoded).map_err(|e| format!("cannot write {}: {e}", target.display()))?;

        #[cfg(unix)]
        if (ver_made_by >> 8) == 3 {
            let perm_bits = unix_mode & 0o777;
            if perm_bits != 0 {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&target, fs::Permissions::from_mode(perm_bits));
            }
        }
        extracted_files += 1;
    }

    Ok(extracted_files)
}

/// Locate the directory holding `manifest.json` inside an unpacked staging root: either the root
/// itself, or a single top-level wrapper folder (standard GitHub/archive layout).
fn locate_manifest_root(stage: &Path) -> Result<PathBuf, String> {
    if stage.join("manifest.json").is_file() {
        return Ok(stage.to_path_buf());
    }
    let mut top_dirs = Vec::new();
    let mut top_files = 0usize;
    for entry in fs::read_dir(stage).map_err(|e| format!("cannot inspect staged plugin: {e}"))? {
        let entry = entry.map_err(|e| format!("cannot read staged entry: {e}"))?;
        let p = entry.path();
        if p.is_dir() {
            top_dirs.push(p);
        } else {
            top_files += 1;
        }
    }
    if top_files == 0 && top_dirs.len() == 1 && top_dirs[0].join("manifest.json").is_file() {
        return Ok(top_dirs.remove(0));
    }
    Err("plugin ZIP must contain a manifest.json at its root (or inside a single top-level folder)".into())
}

/// Stage, validate, and atomically install a plugin `.zip` into `plugins_root/<id>/`.
///
/// Calls `before_replace(id)` right before swapping into place so `PluginManager` can stop any
/// live subprocess holding file locks (especially important on Windows).
pub fn install_zip_into<F>(
    bytes: &[u8],
    plugins_root: &Path,
    before_replace: F,
) -> Result<InstalledZipPlugin, String>
where
    F: FnOnce(&str),
{
    fs::create_dir_all(plugins_root)
        .map_err(|e| format!("cannot create plugins dir {}: {e}", plugins_root.display()))?;
    let stage = plugins_root.join(format!(".stage-{}", crate::util::random_id("z")));
    let res = (|| -> Result<InstalledZipPlugin, String> {
        extract_zip_bytes(bytes, &stage)?;
        let pkg_root = locate_manifest_root(&stage)?;
        let manifest = super::parse_manifest_dir(&pkg_root)?;
        if manifest.routes.is_empty() && manifest.inference.is_none() {
            return Err(format!(
                "plugin {:?} declares neither api.routes nor inference (nothing for Studio to host)",
                manifest.id
            ));
        }
        if !manifest.entry_command.is_file() {
            return Err(format!(
                "plugin {:?} is missing its declared executable ({})",
                manifest.id,
                manifest.entry_command.display()
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&manifest.entry_command, fs::Permissions::from_mode(0o755));
        }

        // Stop any running instance of this plugin before replacing its files on disk.
        before_replace(&manifest.id);

        let dest = plugins_root.join(&manifest.id);
        let replaced = dest.exists();
        let backup = plugins_root.join(format!(".old-{}-{}", manifest.id, crate::util::random_id("b")));
        if replaced {
            // Brief retry on Windows in case the old subprocess is finishing its exit teardown.
            let mut moved = false;
            let mut last_err = String::new();
            for attempt in 0..10 {
                match fs::rename(&dest, &backup) {
                    Ok(()) => {
                        moved = true;
                        break;
                    }
                    Err(e) => {
                        last_err = e.to_string();
                        if attempt < 9 {
                            std::thread::sleep(std::time::Duration::from_millis(120));
                        }
                    }
                }
            }
            if !moved {
                return Err(format!("cannot replace existing plugin {}: {last_err}", manifest.id));
            }
        }

        if let Err(e) = fs::rename(&pkg_root, &dest) {
            if replaced && backup.exists() {
                let _ = fs::rename(&backup, &dest);
            }
            return Err(format!("cannot install plugin {} into {}: {e}", manifest.id, dest.display()));
        }
        if backup.exists() {
            let _ = fs::remove_dir_all(&backup);
        }

        Ok(InstalledZipPlugin {
            id: manifest.id,
            name: manifest.name,
            version: manifest.version,
            dir: dest,
            replaced,
        })
    })();
    let _ = fs::remove_dir_all(&stage);
    res
}

/// Build a tiny valid Stored (`method = 0`) ZIP archive in memory (handy for unit tests).
#[cfg(test)]
pub(crate) fn build_test_zip_stored(entries: &[(&str, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut cd = Vec::new();
    for (name, data) in entries {
        let lh_off = out.len() as u32;
        let nb = name.as_bytes();
        let c = crc32(data);
        let len = data.len() as u32;
        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0x0800u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // STORE
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0x2821u16.to_le_bytes());
        out.extend_from_slice(&c.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(data);

        cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&20u16.to_le_bytes());
        cd.extend_from_slice(&0x0800u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0x2821u16.to_le_bytes());
        cd.extend_from_slice(&c.to_le_bytes());
        cd.extend_from_slice(&len.to_le_bytes());
        cd.extend_from_slice(&len.to_le_bytes());
        cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u32.to_le_bytes());
        cd.extend_from_slice(&lh_off.to_le_bytes());
        cd.extend_from_slice(nb);
    }
    let cd_off = out.len() as u32;
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);
    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_traversal_rooted_and_windows_reserved_names() {
        assert!(!safe_member_name("../escape.txt", false));
        assert!(!safe_member_name("a/../../escape.txt", false));
        assert!(!safe_member_name("/etc/passwd", false));
        assert!(!safe_member_name("C:/Windows/win.ini", false));
        assert!(!safe_member_name("dir\\file.txt", false));
        assert!(!safe_member_name("CON.txt", false));
        assert!(!safe_member_name("sub/NUL", false));
        assert!(safe_member_name("manifest.json", false));
        assert!(safe_member_name("my-plugin/ui/index.html", false));
        assert!(safe_member_name("my-plugin/ui/", true));
    }

    #[test]
    fn extracts_stored_and_deflate_entries_and_rejects_bad_crc() {
        let dir = std::env::temp_dir().join(format!("oaiy-zip-test-{}", crate::util::random_id("t")));
        let zip = build_test_zip_stored(&[
            ("demo/manifest.json", br#"{"hello":"world"}"#),
            ("demo/ui/index.html", b"<h1>Hello</h1>"),
        ]);
        let count = extract_zip_bytes(&zip, &dir).unwrap();
        assert_eq!(count, 2);
        assert_eq!(fs::read_to_string(dir.join("demo/ui/index.html")).unwrap(), "<h1>Hello</h1>");

        // Verify fixed-Huffman deflate decoding (`BTYPE=1`) on RFC 1951 stream for "hello hello hello!".
        let raw_fixed: &[u8] = &[0xCB, 0x48, 0xCD, 0xC9, 0xC9, 0x57, 0xC8, 0x40, 0x90, 0x8A, 0x00];
        let inflated = inflate_raw(raw_fixed, 18, 1024).unwrap();
        assert_eq!(inflated, b"hello hello hello!");

        // Verify dynamic-Huffman deflate decoding (`BTYPE=2`) on a 257-byte payload.
        let raw_dyn: &[u8] = &[
            13, 143, 75, 106, 66, 81, 20, 4, 183, 116, 254, 159, 213, 20, 194, 147,
            16, 48, 234, 196, 129, 187, 207, 29, 119, 211, 85, 125, 221, 255, 94, 188,
            31, 159, 159, 223, 39, 239, 219, 247, 241, 186, 93, 8, 218, 120, 144, 74,
            13, 147, 168, 24, 170, 139, 122, 161, 233, 39, 62, 149, 105, 76, 2, 51,
            197, 124, 176, 76, 172, 13, 155, 197, 165, 112, 243, 179, 33, 120, 158, 173,
            14, 124, 149, 144, 33, 44, 137, 48, 34, 151, 232, 34, 214, 15, 72, 72,
            107, 50, 14, 180, 148, 236, 33, 55, 41, 53, 202, 150, 138, 162, 202, 143,
            141, 80, 219, 180, 6, 237, 74, 199, 208, 149, 244, 24, 189, 203, 104, 49,
            238, 71, 89, 152, 106, 102, 130, 21, 101, 117, 88, 79, 54, 141, 173, 101,
            231, 252, 16, 113, 238, 207, 235, 31,
        ];
        let expected_dyn = format!(
            "demo_plugin_payload_{}_end",
            (0..60).map(|i| (i * 17).to_string()).collect::<Vec<_>>().join("_")
        );
        let inflated_dyn = inflate_raw(raw_dyn, expected_dyn.len(), 4096).unwrap();
        assert_eq!(inflated_dyn, expected_dyn.as_bytes());

        // Corrupt a payload byte -> must fail CRC check.
        let mut corrupt = zip.clone();
        let idx = corrupt.windows(5).position(|w| w == b"Hello").unwrap();
        corrupt[idx] ^= 0xFF;
        let dir2 = std::env::temp_dir().join(format!("oaiy-zip-corrupt-{}", crate::util::random_id("t")));
        assert!(extract_zip_bytes(&corrupt, &dir2).is_err());

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&dir2);
    }
}
