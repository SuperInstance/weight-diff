//! Census-grade dequantization and per-block accumulators (0.3.0).
//!
//! Backs the two opt-in report sections: the **quantized numeric census**
//! (`--numeric`) and **per-block digests** (`--block-digests`). Both ride the
//! existing streaming chunk loop of [`crate::diff`]: one chunk pair in memory
//! at a time, per-block byte compare inside differing chunks only,
//! dequantization of differing blocks only. Nothing here materializes a tensor.
//!
//! Exactness contract: these are *stats-grade* dequantizations — the delta
//! statistics (mean_abs / max_abs / rmse) are accumulated in f64 from per-side
//! f32 block decodes. The block layouts and decode semantics mirror the
//! `block_*` structs of the published GGML quantization formats (the same table
//! [`gguf_mmap::DType`] sizes were compiled from): q4_0/q5_0/q8_0 (32-elem
//! blocks), q4_K/q5_K/q6_K (256-elem super-blocks), plus the plain float types
//! f32/f16/bf16. A dtype outside this set in a differing tensor is reported
//! honestly as *skipped*, never as a silent zero.
//!
//! Provenance note: formats implemented from the published GGUF/GGML
//! specification semantics (concept-level, same sources as `PROVENANCE.md`);
//! no upstream code was translated.

use gguf_mmap::{bf16_to_f32, f16_to_f32, DType, Sha256};

/// Largest block element count among supported dtypes (K-quants: 256).
pub const MAX_BLOCK_ELEMS: usize = 256;

/// `true` when [`dequant_block`] can decode one block of this dtype.
///
/// Supported: f32, f16, bf16, q4_0, q5_0, q8_0, q4_K, q5_K, q6_K.
pub fn census_supported(dt: DType) -> bool {
    matches!(dt.code, 0 | 1 | 30 | 2 | 6 | 8 | 12 | 13 | 14)
}

/// Dequantize exactly one block of `dt` from `bytes` (must be `type_size`
/// bytes long) into `out` (must be `blck_size` elements long).
///
/// Returns `false` (and leaves `out` untouched) when the dtype is not
/// census-supported — the caller must then report the tensor as skipped.
pub fn dequant_block(dt: DType, bytes: &[u8], out: &mut [f32]) -> bool {
    let blck = match dt.blck_size() {
        Some(b) => b as usize,
        None => return false,
    };
    if out.len() < blck || bytes.len() < dt.type_size().unwrap_or(0) as usize {
        return false;
    }
    match dt.code {
        0 => {
            for (o, ch) in out[..blck].iter_mut().zip(bytes.chunks_exact(4)) {
                *o = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        1 => {
            for (o, ch) in out[..blck].iter_mut().zip(bytes.chunks_exact(2)) {
                *o = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        30 => {
            for (o, ch) in out[..blck].iter_mut().zip(bytes.chunks_exact(2)) {
                *o = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        2 => deq_q4_0(bytes, out),
        6 => deq_q5_0(bytes, out),
        8 => deq_q8_0(bytes, out),
        12 => deq_q4_k(bytes, out),
        13 => deq_q5_k(bytes, out),
        14 => deq_q6_k(bytes, out),
        _ => return false,
    }
    true
}

fn half_at(b: &[u8], i: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

/// q4_0: `half d; u8 qs[16]` — 32 elems, 18 B. `x = (nibble - 8) * d`,
/// low nibble of qs[j] -> elem j, high nibble -> elem j+16.
fn deq_q4_0(b: &[u8], out: &mut [f32]) {
    let d = half_at(b, 0);
    let qs = &b[2..18];
    for (j, &q) in qs.iter().enumerate() {
        out[j] = ((q & 0x0F) as i32 - 8) as f32 * d;
        out[j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
    }
}

/// q5_0: `half d; u8 qh[4]; u8 qs[16]` — 32 elems, 22 B. Five bits per elem:
/// nibble from qs plus the 5th bit from qh bit `i` (element `i`); `x = (q - 16) * d`.
fn deq_q5_0(b: &[u8], out: &mut [f32]) {
    let d = half_at(b, 0);
    let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
    let qs = &b[6..22];
    for (j, &q) in qs.iter().enumerate() {
        let lo = ((q & 0x0F) as u32 | (((qh >> j) & 1) << 4)) as i32 - 16;
        let hi = ((q >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16;
        out[j] = lo as f32 * d;
        out[j + 16] = hi as f32 * d;
    }
}

/// q8_0: `half d; i8 qs[32]` — 32 elems, 34 B. `x = qs[i] * d`.
fn deq_q8_0(b: &[u8], out: &mut [f32]) {
    let d = half_at(b, 0);
    for (j, o) in out[..32].iter_mut().enumerate() {
        *o = b[2 + j] as i8 as f32 * d;
    }
}

/// Sub-block scale/min unpack shared by q4_K/q5_K: 8 sub-blocks of 32 elems,
/// 6-bit d-scales and 6-bit m-scales packed into the 12 `scales` bytes.
fn scale_min_k4(j: usize, s: &[u8]) -> (u32, u32) {
    if j < 4 {
        ((s[j] & 63) as u32, (s[j + 4] & 63) as u32)
    } else {
        let d = (s[j + 4] & 0x0F) as u32 | ((s[j - 4] >> 6) as u32) << 4;
        let m = (s[j + 4] >> 4) as u32 | ((s[j] >> 6) as u32) << 4;
        (d, m)
    }
}

/// q4_K: `half d, dmin; u8 scales[12]; u8 qs[128]` — 8 sub-blocks of 32,
/// 144 B. `x = (d*sc) * nibble - (dmin * m)` (sub `2k` = low nibbles of
/// bytes `16k..16k+16`, sub `2k+1` = high nibbles of the same bytes).
fn deq_q4_k(b: &[u8], out: &mut [f32]) {
    let d = half_at(b, 0);
    let min = half_at(b, 2);
    let scales = &b[4..16];
    let qs = &b[16..144];
    for sub in 0..8usize {
        let (sc, m) = scale_min_k4(sub, scales);
        let dd = d * sc as f32;
        let mm = min * m as f32;
        let base_byte = (sub / 2) * 16;
        let o = sub * 32;
        if sub % 2 == 0 {
            for l in 0..32 {
                out[o + l] = dd * (qs[base_byte + l] & 0x0F) as f32 - mm;
            }
        } else {
            for l in 0..32 {
                out[o + l] = dd * (qs[base_byte + l] >> 4) as f32 - mm;
            }
        }
    }
}

/// q5_K: `half d, dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]` — 176 B.
/// Five bits per element (nibble from `qs`, 5th bit from `qh[l]` bit `sub`);
/// `x = (d*sc) * q - (dmin * m)`.
fn deq_q5_k(b: &[u8], out: &mut [f32]) {
    let d = half_at(b, 0);
    let min = half_at(b, 2);
    let scales = &b[4..16];
    let qh = &b[16..48];
    let qs = &b[48..176];
    for sub in 0..8usize {
        let (sc, m) = scale_min_k4(sub, scales);
        let dd = d * sc as f32;
        let mm = min * m as f32;
        let base_byte = (sub / 2) * 16;
        let o = sub * 32;
        let bit = 1u8 << sub;
        if sub % 2 == 0 {
            for l in 0..32 {
                let hi = if qh[l] & bit != 0 { 16 } else { 0 };
                out[o + l] = dd * ((qs[base_byte + l] & 0x0F) as u32 + hi) as f32 - mm;
            }
        } else {
            for l in 0..32 {
                let hi = if qh[l] & bit != 0 { 16 } else { 0 };
                out[o + l] = dd * ((qs[base_byte + l] >> 4) as u32 + hi) as f32 - mm;
            }
        }
    }
}

/// q6_K: `u8 ql[128]; u8 qh[64]; i8 scales[16]; half d` — 210 B.
/// 16 groups of 16 elems inside each 128-elem half; each qh byte carries the
/// two high bits for four elements (`qh[l]`: bits 0-1 elem `l`, 2-3 elem
/// `l+32`, 4-5 elem `l+64`, 6-7 elem `l+96`); `x = d * scales[g] * (q6 - 32)`.
fn deq_q6_k(b: &[u8], out: &mut [f32]) {
    let d = half_at(b, 208);
    let ql = &b[0..128];
    let qh = &b[128..192];
    let sc = &b[192..208];
    for half in 0..2usize {
        let qb = half * 64; // ql base for this 128-element half
        let hb = half * 32; // qh base
        let sb = half * 8; // scales base
        for l in 0..32usize {
            let is = l / 16;
            let hi = qh[hb + l];
            let q1 = (((ql[qb + l] & 0x0F) as u32 | ((hi >> 0) as u32 & 3) << 4) as i32 - 32) as f32;
            let q2 = (((ql[qb + l + 32] & 0x0F) as u32 | ((hi >> 2) as u32 & 3) << 4) as i32 - 32) as f32;
            let q3 = (((ql[qb + l] >> 4) as u32 | ((hi >> 4) as u32 & 3) << 4) as i32 - 32) as f32;
            let q4 = (((ql[qb + l + 32] >> 4) as u32 | ((hi >> 6) as u32 & 3) << 4) as i32 - 32) as f32;
            out[half * 128 + l + 0] = d * sc[sb + is + 0] as f32 * q1;
            out[half * 128 + l + 32] = d * sc[sb + is + 2] as f32 * q2;
            out[half * 128 + l + 64] = d * sc[sb + is + 4] as f32 * q3;
            out[half * 128 + l + 96] = d * sc[sb + is + 6] as f32 * q4;
        }
    }
}

/// Per-tensor quantized numeric census: raw block/byte counts plus dequantized
/// delta statistics accumulated over differing blocks (f64 sums).
#[derive(Clone, Debug)]
pub struct Census {
    /// ggml dtype code the census ran on.
    pub dtype_code: u32,
    /// `false` when the dtype is outside the supported set — counts are still
    /// exact (they need no dequant), stats stay zero and the report lists the
    /// tensor under `skipped` instead of inventing numeric values.
    pub supported: bool,
    /// Quantization blocks (elements for plain float types) in the tensor.
    pub blocks_total: u64,
    /// Blocks whose raw bytes differ between A and B.
    pub blocks_differing: u64,
    /// Raw bytes differing across the tensor (all differing bytes lie inside
    /// differing blocks, so this needs no extra pass).
    pub bytes_differing: u64,
    /// Declared element count (product of dims).
    pub n_elems: u64,
    /// Sum of |delta dequant| over all elements (equal blocks contribute exact 0).
    pub sum_abs: f64,
    /// Sum of delta-dequant squared over all elements.
    pub sum_sq: f64,
    /// Largest absolute delta dequant.
    pub max_abs: f64,
}

impl Census {
    /// Fresh census for a tensor with `blocks_total` blocks and `n_elems` elements.
    pub fn new(dtype_code: u32, supported: bool, blocks_total: u64, n_elems: u64) -> Self {
        Census {
            dtype_code,
            supported,
            blocks_total,
            blocks_differing: 0,
            bytes_differing: 0,
            n_elems,
            sum_abs: 0.0,
            sum_sq: 0.0,
            max_abs: 0.0,
        }
    }

    /// Mean absolute dequantized delta over all tensor elements.
    pub fn mean_abs(&self) -> f64 {
        if self.n_elems == 0 { 0.0 } else { self.sum_abs / self.n_elems as f64 }
    }
    /// Root-mean-square dequantized delta over all tensor elements.
    pub fn rmse(&self) -> f64 {
        if self.n_elems == 0 { 0.0 } else { (self.sum_sq / self.n_elems as f64).sqrt() }
    }

    /// Fold one differing block: count raw bytes, and (when supported) decode
    /// both sides and accumulate the dequantized deltas. `elems` is the number
    /// of *valid* elements this block covers (less than the block size only for
    /// a trailing partial block in a malformed-but-tolerated tensor).
    pub fn feed_block(&mut self, ba: &[u8], bb: &[u8], da: &mut [f32], db: &mut [f32], elems: usize) {
        self.blocks_differing += 1;
        self.bytes_differing += ba.iter().zip(bb.iter()).filter(|(x, y)| x != y).count() as u64;
        if !self.supported {
            return;
        }
        if dequant_block(DType::new(self.dtype_code), ba, da)
            && dequant_block(DType::new(self.dtype_code), bb, db)
        {
            for k in 0..elems {
                let d = da[k] as f64 - db[k] as f64;
                self.sum_abs += d.abs();
                self.sum_sq += d * d;
                let ad = d.abs();
                if ad > self.max_abs {
                    self.max_abs = ad;
                }
            }
        }
    }
}

/// One hashed differing block: absolute block index, byte offset within the
/// tensor data, and the two block SHA-256 hex digests.
#[derive(Clone, Debug)]
pub struct BlockDigest {
    /// Absolute block index within the tensor.
    pub i: u64,
    /// Byte offset of the block within the tensor data.
    pub offset: u64,
    /// SHA-256 (hex) of A's block bytes.
    pub a: String,
    /// SHA-256 (hex) of B's block bytes.
    pub b: String,
}

/// Per-tensor block-digest collection: `entries` holds up to `max` differing
/// blocks (first ones in block order); counts cover the whole tensor.
#[derive(Clone, Debug)]
pub struct BlockDigests {
    /// Block size in bytes for the dtype.
    pub block_bytes: u64,
    /// Total blocks in the tensor.
    pub blocks_total: u64,
    /// Differing blocks found (all of them, even past the cap).
    pub blocks_differing: u64,
    /// Emitted entries (capped); only blocks whose raw bytes differ.
    pub entries: Vec<BlockDigest>,
    /// `true` when more differing blocks existed past the cap.
    pub truncated: bool,
    /// Cap applied.
    pub max: usize,
}

impl BlockDigests {
    /// Fresh collector for a tensor of `blocks_total` blocks of `block_bytes`.
    pub fn new(block_bytes: u64, blocks_total: u64, max: usize) -> Self {
        BlockDigests { block_bytes, blocks_total, blocks_differing: 0, entries: Vec::new(), truncated: false, max }
    }

    /// Record a differing block, hashing both sides until the cap is reached.
    /// Past the cap the count keeps rising but no further SHA work is spent —
    /// which is exactly why this stays opt-in (0.2 deferral note).
    pub fn push(&mut self, i: u64, offset: u64, ba: &[u8], bb: &[u8]) {
        self.blocks_differing += 1;
        if self.entries.len() >= self.max {
            self.truncated = true;
            return;
        }
        self.entries.push(BlockDigest {
            i,
            offset,
            a: Sha256::new().update(ba).finish_hex(),
            b: Sha256::new().update(bb).finish_hex(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_hand_computed() {
        // d = 1.0 (f16 0x3C00), all nibbles 8 -> every element (8-8)*1 = 0
        let mut b = vec![0x00, 0x3C];
        b.extend(std::iter::repeat(0x88).take(16));
        let mut out = [7.0f32; 32];
        assert!(dequant_block(DType::new(2), &b, &mut out));
        assert!(out.iter().all(|&x| x == 0.0));
        // d = 2.0 (f16 0x4000), qs[0] = 0x09: el0 = (9-8)*2 = 2, el16 = (0-8)*2 = -16
        let mut b = vec![0x00, 0x40];
        let mut qs = vec![0x88u8; 16];
        qs[0] = 0x09;
        b.extend(qs);
        let mut out = [0.0f32; 32];
        assert!(dequant_block(DType::new(2), &b, &mut out));
        assert_eq!(out[0], 2.0);
        assert_eq!(out[16], -16.0);
        assert_eq!(out[1], 0.0);
    }

    #[test]
    fn q5_0_hand_computed() {
        // d = 1.0, qs all 0, qh all 0 -> every element 0-16 = -16
        let mut b = vec![0x00, 0x3C]; // f16 1.0
        b.extend([0u8; 4]);
        b.extend(std::iter::repeat(0u8).take(16));
        let mut out = [0.0f32; 32];
        assert!(dequant_block(DType::new(6), &b, &mut out));
        assert!(out.iter().all(|&x| x == -16.0));
        // qh bit 0 -> elem 0 hi-bit set -> 16-16 = 0; qh bit 20 -> elem 20 -> 0
        let mut b2 = b.clone();
        b2[2] |= 0x01; // qh LE byte0 bit0 = qh bit 0
        b2[4] |= 0x10; // byte2 bit4 = qh bit 20
        let mut out2 = [0.0f32; 32];
        assert!(dequant_block(DType::new(6), &b2, &mut out2));
        assert_eq!(out2[0], 0.0);
        assert_eq!(out2[20], 0.0);
        assert_eq!(out2[1], -16.0);
    }

    #[test]
    fn q8_0_hand_computed() {
        let mut b = vec![0x00, 0x3C]; // d = 1.0
        let mut qs = vec![0u8; 32];
        qs[5] = (-3i8) as u8;
        qs[31] = 127;
        b.extend(qs);
        let mut out = [0.0f32; 32];
        assert!(dequant_block(DType::new(8), &b, &mut out));
        assert_eq!(out[5], -3.0);
        assert_eq!(out[31], 127.0);
    }

    #[test]
    fn q4_k_hand_computed() {
        // d = 1.0, dmin = 1.0, scales[0] = 6 -> sub0 sc = 6, m = scales[4]&63 = 0
        let mut b = vec![0x00, 0x3C, 0x00, 0x3C];
        let mut sc = [0u8; 12];
        sc[0] = 6;
        b.extend(sc);
        let mut qs = vec![0u8; 128];
        qs[0] = 0x01; // elem 0 nibble (low) = 1, elem 1 nibble (high) = 0
        b.extend(qs);
        let mut out = [0.0f32; 256];
        assert!(dequant_block(DType::new(12), &b, &mut out));
        assert_eq!(out[0], 6.0); // d*sc*q - dmin*m = 1*6*1 - 1*0
        assert_eq!(out[1], 0.0);
    }

    #[test]
    fn q5_k_and_q6_k_shape_sanity() {
        // q5_K: sub0 sc=1, m=0 -> elem0 = 1*(nibble 5 + 16 qh-bit) = 21
        let mut b = vec![0x00, 0x3C, 0x00, 0x3C];
        let mut sc = [0u8; 12];
        sc[0] = 1;
        b.extend(sc);
        b.extend([1u8; 32]); // qh: elem0 hi-bit set (byte0 bit0)
        b.extend(std::iter::repeat(0x05u8).take(128)); // qs nibble low = 5
        let mut out = [0.0f32; 256];
        assert!(dequant_block(DType::new(13), &b, &mut out));
        assert_eq!(out[0], 21.0);
        // q6_K: d=1, scales all 1, ql=0x11, qh=0 -> elem0 = 1*1*(1-32) = -31,
        // elem 64 = high nibble of ql[0], scale index is+4 (is=0) -> also -31
        let mut b = vec![0x11u8; 128]; // ql
        b.extend([0u8; 64]); // qh (QK_K/4 = 64 bytes)
        b.extend([1i8 as u8; 16]); // scales
        b.extend([0x00, 0x3C]); // d = 1.0 -> total 210
        let mut out = [0.0f32; 256];
        assert!(dequant_block(DType::new(14), &b, &mut out));
        assert_eq!(out[0], -31.0);
        assert_eq!(out[64], -31.0);
        assert_eq!(out[128], -31.0); // second half, ql[64] = 0x11 low nibble, scale is+0
    }

    #[test]
    fn unsupported_dtype_reports_false() {
        let mut out = [0.0f32; 256];
        let b = [0u8; 84];
        assert!(!dequant_block(DType::new(10), &b, &mut out)); // q2_K
        assert!(!census_supported(DType::new(10)));
        assert!(census_supported(DType::new(30)));
    }
}
