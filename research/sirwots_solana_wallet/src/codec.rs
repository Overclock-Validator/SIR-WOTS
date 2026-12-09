//! Exact `no_std` 4-chain grouped constant-sum decoder for SirWOTS (`L=29, cap=25, R=302`).
//!
//! Designed specifically for Solana sBPF:
//!   - ZERO heap allocations, ZERO runtime initialization (`const fn` tables in `.rodata`)
//!   - Total table size: ~39 KB (fits easily inside a tiny sBPF program binary!)
//!   - Unranking executes only 7 quad steps + 14 pair splits in native `u128` (~2,500 CUs in sBPF).
//!   - Exact injective bijection from `[0, 2^128)` into `{ d ∈ [0..25]^29 | sum(d) == 302 }`.

pub const SIRWOTS_L: usize = 29;
pub const SIRWOTS_CAP: usize = 25;
pub const SIRWOTS_R: usize = 302;
pub const QUAD_MAX_SUM: usize = 4 * SIRWOTS_CAP; // 100
pub const PAIR_MAX_SUM: usize = 2 * SIRWOTS_CAP; // 50

/// Multiplicity of pairs `(a, b) ∈ [0..25]^2` summing to `s ∈ [0..50]`.
pub const PAIR_W: [u32; PAIR_MAX_SUM + 1] = {
    let mut t = [0u32; PAIR_MAX_SUM + 1];
    let mut s = 0;
    while s <= PAIR_MAX_SUM {
        let m = if s < PAIR_MAX_SUM - s { s } else { PAIR_MAX_SUM - s };
        t[s] = (m + 1) as u32;
        s += 1;
    }
    t
};

/// Multiplicity of quads `(a, b, c, d) ∈ [0..25]^4` summing to `qs ∈ [0..100]`.
pub const QUAD_W: [u32; QUAD_MAX_SUM + 1] = {
    let mut t = [0u32; QUAD_MAX_SUM + 1];
    let mut p1 = 0;
    while p1 <= PAIR_MAX_SUM {
        let mut p2 = 0;
        while p2 <= PAIR_MAX_SUM {
            t[p1 + p2] += PAIR_W[p1] * PAIR_W[p2];
            p2 += 1;
        }
        p1 += 1;
    }
    t
};

/// Compile-time DP table `DP_REM[g][s]` for `g ∈ 0..7` remaining groups
/// (group 0 = 1 single chain `[0..25]`; groups 1..6 = 1..6 quads `[0..100]`).
/// Total size: `7 * 303 * 16 B = 33,936 bytes` (~33.1 KiB in `.rodata`!).
pub const DP_REM: [[u128; SIRWOTS_R + 1]; 7] = {
    let mut dp = [[0u128; SIRWOTS_R + 1]; 7];
    // g = 0: last single chain in [0..25]
    let mut s = 0;
    while s <= SIRWOTS_CAP {
        dp[0][s] = 1;
        s += 1;
    }
    // g = 1..6: add one 4-chain quad per level
    let mut g = 1;
    while g < 7 {
        let mut sum = 0;
        while sum <= SIRWOTS_R {
            let mut acc = 0u128;
            let lim = if QUAD_MAX_SUM < sum { QUAD_MAX_SUM } else { sum };
            let mut qs = 0;
            while qs <= lim {
                acc += dp[g - 1][sum - qs] * (QUAD_W[qs] as u128);
                qs += 1;
            }
            dp[g][sum] = acc;
            sum += 1;
        }
        g += 1;
    }
    dp
};

/// Split a quad rank `q_rank ∈ [0, QUAD_W[qs])` into 4 digits `(a, b, c, d) ∈ [0..25]^4` summing to `qs`.
#[inline]
fn unrank_quad(qs: usize, mut q_rank: u32) -> [u8; 4] {
    let p1_min = if qs > PAIR_MAX_SUM { qs - PAIR_MAX_SUM } else { 0 };
    let p1_max = if qs < PAIR_MAX_SUM { qs } else { PAIR_MAX_SUM };
    let mut p1 = p1_min;
    while p1 <= p1_max {
        let p2 = qs - p1;
        let w1 = PAIR_W[p1];
        let w2 = PAIR_W[p2];
        let block = w1 * w2;
        if q_rank >= block {
            q_rank -= block;
            p1 += 1;
        } else {
            let r1 = q_rank / w2;
            let r2 = q_rank % w2;
            let a_min = if p1 > SIRWOTS_CAP { p1 - SIRWOTS_CAP } else { 0 };
            let c_min = if p2 > SIRWOTS_CAP { p2 - SIRWOTS_CAP } else { 0 };
            let a = (a_min as u32 + r1) as u8;
            let b = (p1 as u8) - a;
            let c = (c_min as u32 + r2) as u8;
            let d = (p2 as u8) - c;
            return [a, b, c, d];
        }
    }
    unreachable!()
}

/// Exact injective unranking of a 128-bit digest `r` into 29 digits `d_i ∈ [0..25]` with `sum == 302`.
pub fn unrank_sirwots_29_25_302(digest_16: &[u8; 16]) -> [u8; SIRWOTS_L] {
    let mut r = u128::from_be_bytes(*digest_16);
    let mut rem_s = SIRWOTS_R;
    let mut out = [0u8; SIRWOTS_L];

    // Unrank 7 quads (chains 0..27) using DP_REM[6], DP_REM[5], ..., DP_REM[0]
    for q in 0..7usize {
        let g_rem = 6 - q;
        let max_tail = g_rem * QUAD_MAX_SUM + SIRWOTS_CAP;
        let qs_min = if rem_s > max_tail { rem_s - max_tail } else { 0 };
        let qs_max = if rem_s < QUAD_MAX_SUM { rem_s } else { QUAD_MAX_SUM };

        for qs in qs_min..=qs_max {
            let sub = DP_REM[g_rem][rem_s - qs];
            if sub == 0 {
                continue;
            }
            let w = QUAD_W[qs] as u128;
            let fits_mul = sub <= u128::MAX / w;
            if fits_mul && r >= sub * w {
                r -= sub * w;
            } else {
                // Selected quad sum = qs! Compute q_rank = floor(r / sub), r_next = r % sub
                let q_rank = (r / sub) as u32;
                r %= sub;
                let quad = unrank_quad(qs, q_rank);
                out[4 * q]     = quad[0];
                out[4 * q + 1] = quad[1];
                out[4 * q + 2] = quad[2];
                out[4 * q + 3] = quad[3];
                rem_s -= qs;
                break;
            }
        }
    }

    // Final single chain (index 28) is uniquely determined by rem_s ∈ [0..25]
    out[28] = rem_s as u8;
    out
}
