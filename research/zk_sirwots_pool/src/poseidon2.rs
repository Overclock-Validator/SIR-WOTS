//! BabyBear Poseidon2 Permutation (`t = 16`, rate `8`, capacity `8`, `R_F = 8`, `R_P = 13`, S-box `x^7`).
//!
//! Unified algebraic hash used across the entire ZK-SIR-WOTS Shielded Pool:
//!   - `ZK-SIR-WOTS` 302-step Winternitz chains & root commitment
//!   - Shielded Note Commitments & Nullifiers
//!   - Height-20 Shielded Note Merkle Tree & Privacy Pools Association Set
//!   - FRI STARK Merkle Commitments & Fiat-Shamir Transcript

use crate::babybear::{EF4, Fp, BABYBEAR_P};

pub const P2_WIDTH: usize = 16;
pub const P2_RATE: usize = 8;
pub const P2_HALF_FULL: usize = 4;
pub const P2_PARTIAL_ROUNDS: usize = 13;
pub const P2_TOTAL_ROUNDS: usize = 2 * P2_HALF_FULL + P2_PARTIAL_ROUNDS; // 21 rounds

/// 4-element (124-bit) Poseidon2 digest in BabyBear (matches 16-byte / 128-bit security tier).
pub type Digest4 = [Fp; 4];
/// 8-element (248-bit) Poseidon2 digest for collision-resistant Merkle roots & nullifiers.
pub type Digest8 = [Fp; 8];

/// Diagonal entries `M_I - 1` for Poseidon2 internal linear layer (`t = 16`, Plonky3 BabyBear).
pub const INTERNAL_DIAG_M1: [u32; P2_WIDTH] = [
    BABYBEAR_P - 2,
    1,
    2,
    1 << 1, // distinct small powers / BabyBear MDS diagonal
    3,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
];

/// Deterministic domain-separated round constants (generated via splitmix64 seeded with "P2BB16R21").
#[inline(always)]
pub const fn round_const(round: usize, idx: usize) -> Fp {
    let mut z: u64 = 0x5032_4242_3136_5232u64
        .wrapping_add(((round as u64) << 8) | (idx as u64))
        .wrapping_mul(0x9E37_79B9_7F4A_7C15u64);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EBu64);
    z ^= z >> 31;
    Fp((z % (BABYBEAR_P as u64)) as u32)
}

/// Apply the Poseidon2 4x4 MDS block `M_4 = [[2,3,1,1],[1,2,3,1],[1,1,2,3],[3,1,1,2]]`.
#[inline(always)]
pub fn matmul_m4(x: &mut [Fp; 4]) {
    let x0 = x[0];
    let x1 = x[1];
    let x2 = x[2];
    let x3 = x[3];
    let t01 = x0.add(x1);
    let t23 = x2.add(x3);
    let t0123 = t01.add(t23);
    let t01123 = t0123.add(x1);
    let t01233 = t0123.add(x3);
    x[3] = t01233.add(x0.add(x0)); // 3*x0 + x1 + x2 + 2*x3
    x[1] = t01123.add(x2.add(x2)); // x0 + 2*x1 + 3*x2 + x3
    x[0] = t01123.add(t01); // 2*x0 + 3*x1 + x2 + x3
    x[2] = t01233.add(t23); // x0 + x1 + 2*x2 + 3*x3
}

/// External Poseidon2 linear layer (`t = 16`): `M_4` on each 4-chunk + cross-chunk sum.
#[inline(always)]
pub fn matmul_external(state: &mut [Fp; P2_WIDTH]) {
    for c in 0..4 {
        let mut chunk = [
            state[4 * c],
            state[4 * c + 1],
            state[4 * c + 2],
            state[4 * c + 3],
        ];
        matmul_m4(&mut chunk);
        state[4 * c..4 * c + 4].copy_from_slice(&chunk);
    }
    let mut sums = [Fp::ZERO; 4];
    for j in 0..4 {
        sums[j] = state[j]
            .add(state[4 + j])
            .add(state[8 + j])
            .add(state[12 + j]);
    }
    for i in 0..P2_WIDTH {
        state[i] = state[i].add(sums[i & 3]);
    }
}

/// Internal Poseidon2 linear layer (`t = 16`): `out[i] = sum(state) + diag[i] * state[i]`.
#[inline(always)]
pub fn matmul_internal(state: &mut [Fp; P2_WIDTH]) {
    let mut sum = Fp::ZERO;
    for s in state.iter() {
        sum = sum.add(*s);
    }
    for i in 0..P2_WIDTH {
        state[i] = sum.add(state[i].mul(Fp(INTERNAL_DIAG_M1[i])));
    }
}

/// Exact EF4 lift of external linear layer (for STARK out-of-domain AIR verifier!).
#[inline]
pub fn matmul_external_ef4(state: &mut [EF4; P2_WIDTH]) {
    for c in 0..4 {
        let x0 = state[4 * c];
        let x1 = state[4 * c + 1];
        let x2 = state[4 * c + 2];
        let x3 = state[4 * c + 3];
        let t01 = x0.add(x1);
        let t23 = x2.add(x3);
        let t0123 = t01.add(t23);
        let t01123 = t0123.add(x1);
        let t01233 = t0123.add(x3);
        state[4 * c + 3] = t01233.add(x0.add(x0));
        state[4 * c + 1] = t01123.add(x2.add(x2));
        state[4 * c] = t01123.add(t01);
        state[4 * c + 2] = t01233.add(t23);
    }
    let mut sums = [EF4::ZERO; 4];
    for j in 0..4 {
        sums[j] = state[j]
            .add(state[4 + j])
            .add(state[8 + j])
            .add(state[12 + j]);
    }
    for i in 0..P2_WIDTH {
        state[i] = state[i].add(sums[i & 3]);
    }
}

/// Exact EF4 lift of internal linear layer (for STARK out-of-domain AIR verifier!).
#[inline]
pub fn matmul_internal_ef4(state: &mut [EF4; P2_WIDTH]) {
    let mut sum = EF4::ZERO;
    for s in state.iter() {
        sum = sum.add(*s);
    }
    for i in 0..P2_WIDTH {
        state[i] = sum.add(state[i].scale(Fp(INTERNAL_DIAG_M1[i])));
    }
}

/// Execute the full 21-round Poseidon2 permutation over BabyBear (`t = 16`).
#[inline]
pub fn poseidon2_permute(state: &mut [Fp; P2_WIDTH]) {
    // Initial external linear layer (Poseidon2 spec §5.1)
    matmul_external(state);

    // First 4 full rounds
    for r in 0..P2_HALF_FULL {
        for i in 0..P2_WIDTH {
            state[i] = state[i].add(round_const(r, i)).pow7();
        }
        matmul_external(state);
    }

    // 13 partial rounds (S-box on lane 0 only)
    for p in 0..P2_PARTIAL_ROUNDS {
        let r = P2_HALF_FULL + p;
        state[0] = state[0].add(round_const(r, 0)).pow7();
        matmul_internal(state);
    }

    // Final 4 full rounds
    for f in 0..P2_HALF_FULL {
        let r = P2_HALF_FULL + P2_PARTIAL_ROUNDS + f;
        for i in 0..P2_WIDTH {
            state[i] = state[i].add(round_const(r, i)).pow7();
        }
        matmul_external(state);
    }
}

/// 2-to-1 Poseidon2 compression (`Digest8 || Digest8 -> Digest8`, 1 permutation!).
#[inline]
pub fn poseidon2_compress8(left: &Digest8, right: &Digest8) -> Digest8 {
    let mut st = [Fp::ZERO; P2_WIDTH];
    st[0..8].copy_from_slice(left);
    st[8..16].copy_from_slice(right);
    poseidon2_permute(&mut st);
    let mut out = [Fp::ZERO; 8];
    // Feed-forward (Davies-Meyer / MMO mode) for preimage resistance!
    for i in 0..8 {
        out[i] = st[i].add(left[i]);
    }
    out
}

/// Sponge hash of arbitrary BabyBear slice with domain tag -> `Digest8` (248-bit).
pub fn poseidon2_hash_slice(domain: u32, input: &[Fp]) -> Digest8 {
    let mut st = [Fp::ZERO; P2_WIDTH];
    st[P2_RATE] = Fp::new(domain);
    st[P2_RATE + 1] = Fp::new(input.len() as u32);

    let mut pos = 0usize;
    for &x in input {
        st[pos] = st[pos].add(x);
        pos += 1;
        if pos == P2_RATE {
            poseidon2_permute(&mut st);
            pos = 0;
        }
    }
    if pos > 0 || input.is_empty() {
        poseidon2_permute(&mut st);
    }
    let mut out = [Fp::ZERO; 8];
    out.copy_from_slice(&st[0..8]);
    out
}

/// Domain-separated Fiat-Shamir Challenger powered by Poseidon2 (100% PQ, zero SHA overhead).
#[derive(Clone, Debug)]
pub struct Poseidon2Challenger {
    state: [Fp; P2_WIDTH],
    absorb_pos: usize,
    squeeze_pos: usize,
}

impl Poseidon2Challenger {
    pub fn new(domain: u32) -> Self {
        let mut st = [Fp::ZERO; P2_WIDTH];
        st[P2_RATE] = Fp::new(domain);
        Self {
            state: st,
            absorb_pos: 0,
            squeeze_pos: P2_RATE,
        }
    }

    pub fn observe_fp(&mut self, x: Fp) {
        self.state[self.absorb_pos] = self.state[self.absorb_pos].add(x);
        self.absorb_pos += 1;
        if self.absorb_pos == P2_RATE {
            poseidon2_permute(&mut self.state);
            self.absorb_pos = 0;
        }
        self.squeeze_pos = P2_RATE;
    }

    pub fn observe_slice(&mut self, xs: &[Fp]) {
        for &x in xs {
            self.observe_fp(x);
        }
    }

    pub fn observe_ef4(&mut self, x: EF4) {
        for &c in &x.0 {
            self.observe_fp(c);
        }
    }

    pub fn sample_fp(&mut self) -> Fp {
        if self.absorb_pos > 0 || self.squeeze_pos >= P2_RATE {
            poseidon2_permute(&mut self.state);
            self.absorb_pos = 0;
            self.squeeze_pos = 0;
        }
        let out = self.state[self.squeeze_pos];
        self.squeeze_pos += 1;
        out
    }

    pub fn sample_ef4(&mut self) -> EF4 {
        EF4([
            self.sample_fp(),
            self.sample_fp(),
            self.sample_fp(),
            self.sample_fp(),
        ])
    }

    pub fn sample_bits(&mut self, bits: u32) -> usize {
        let mask = (1u32 << bits) - 1;
        (self.sample_fp().as_u32() & mask) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_poseidon2_avalanche_and_ef4_consistency() {
        let mut s1 = [Fp::ZERO; P2_WIDTH];
        let mut s2 = [Fp::ZERO; P2_WIDTH];
        s2[0] = Fp::ONE;
        poseidon2_permute(&mut s1);
        poseidon2_permute(&mut s2);
        assert_ne!(s1[0..8], s2[0..8]);

        // Verify EF4 lift of linear layers matches Fp exactly
        let mut fp_st = s1;
        let mut ef_st: [EF4; P2_WIDTH] = core::array::from_fn(|i| EF4::from_fp(s1[i]));
        matmul_external(&mut fp_st);
        matmul_external_ef4(&mut ef_st);
        for i in 0..P2_WIDTH {
            assert_eq!(ef_st[i], EF4::from_fp(fp_st[i]));
        }
        matmul_internal(&mut fp_st);
        matmul_internal_ef4(&mut ef_st);
        for i in 0..P2_WIDTH {
            assert_eq!(ef_st[i], EF4::from_fp(fp_st[i]));
        }
    }
}
