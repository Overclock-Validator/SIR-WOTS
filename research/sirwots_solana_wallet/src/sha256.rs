//! FIPS 180-4 SHA-256 + Solana `sol_sha256` syscall abstraction & exact Solana CU meter.
//!
//! On Solana (`--features solana-sbf`), calls Solana's existing native `sol_sha256` syscall
//! (zero new syscalls needed!). On host (`std`), uses an exact FIPS 180-4 SHA-256 implementation
//! and meters exact Solana Compute Units (`85 + total_bytes` per `sol_sha256` call).

use core::sync::atomic::{AtomicU64, Ordering};

/// Exact Agave/Solana `sol_sha256` compute cost formula:
/// `CU = 85 + sum_i max(10, floor(L_i / 2))`
pub const SOL_SHA256_BASE_CU: u64 = 85;
pub const SOL_SHA256_MIN_SLICE_CU: u64 = 10;

static METER_CALLS: AtomicU64 = AtomicU64::new(0);
static METER_BYTES: AtomicU64 = AtomicU64::new(0);
static METER_CUS: AtomicU64 = AtomicU64::new(0);

pub fn reset_cu_meter() {
    METER_CALLS.store(0, Ordering::Relaxed);
    METER_BYTES.store(0, Ordering::Relaxed);
    METER_CUS.store(0, Ordering::Relaxed);
}

pub fn read_cu_meter() -> (u64, u64, u64) {
    (
        METER_CALLS.load(Ordering::Relaxed),
        METER_BYTES.load(Ordering::Relaxed),
        METER_CUS.load(Ordering::Relaxed),
    )
}

#[cfg(feature = "solana-sbf")]
extern "C" {
    fn sol_sha256(vals: *const u8, val_len: u64, hash_result: *mut u8) -> u64;
}

/// Hash a slice of byte slices using Solana's `sol_sha256` syscall semantics.
/// Produces the exact FIPS 180-4 SHA-256 of the concatenation of `slices`.
#[inline]
pub fn sol_sha256_slices(slices: &[&[u8]]) -> [u8; 32] {
    #[cfg(feature = "solana-sbf")]
    {
        let mut out = [0u8; 32];
        unsafe {
            sol_sha256(slices.as_ptr() as *const u8, slices.len() as u64, out.as_mut_ptr());
        }
        return out;
    }

    #[cfg(not(feature = "solana-sbf"))]
    {
        let mut total_bytes = 0u64;
        let mut call_cu = SOL_SHA256_BASE_CU;
        for s in slices {
            let len = s.len() as u64;
            total_bytes += len;
            let slice_cu = (len / 2).max(SOL_SHA256_MIN_SLICE_CU);
            call_cu += slice_cu;
        }
        METER_CALLS.fetch_add(1, Ordering::Relaxed);
        METER_BYTES.fetch_add(total_bytes, Ordering::Relaxed);
        METER_CUS.fetch_add(call_cu, Ordering::Relaxed);
        sha256_slices_ref(slices)
    }
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

#[inline]
fn compress(st: &mut [u32; 8], blk: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes([blk[4 * i], blk[4 * i + 1], blk[4 * i + 2], blk[4 * i + 3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *st;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g; g = f; f = e; e = d.wrapping_add(t1);
        d = c; c = b; b = a; a = t1.wrapping_add(t2);
    }
    st[0] = st[0].wrapping_add(a); st[1] = st[1].wrapping_add(b);
    st[2] = st[2].wrapping_add(c); st[3] = st[3].wrapping_add(d);
    st[4] = st[4].wrapping_add(e); st[5] = st[5].wrapping_add(f);
    st[6] = st[6].wrapping_add(g); st[7] = st[7].wrapping_add(h);
}

pub fn sha256_slices_ref(slices: &[&[u8]]) -> [u8; 32] {
    let mut st = IV;
    let mut buf = [0u8; 64];
    let mut fill = 0usize;
    let mut total_len = 0u64;

    for &slice in slices {
        total_len += slice.len() as u64;
        let mut off = 0usize;
        while off < slice.len() {
            let take = (64 - fill).min(slice.len() - off);
            buf[fill..fill + take].copy_from_slice(&slice[off..off + take]);
            fill += take;
            off += take;
            if fill == 64 {
                compress(&mut st, &buf);
                fill = 0;
            }
        }
    }

    buf[fill] = 0x80;
    fill += 1;
    if fill > 56 {
        for b in &mut buf[fill..64] { *b = 0; }
        compress(&mut st, &buf);
        fill = 0;
    }
    for b in &mut buf[fill..56] { *b = 0; }
    let bitlen = total_len * 8;
    buf[56..64].copy_from_slice(&bitlen.to_be_bytes());
    compress(&mut st, &buf);

    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&st[i].to_be_bytes());
    }
    out
}
