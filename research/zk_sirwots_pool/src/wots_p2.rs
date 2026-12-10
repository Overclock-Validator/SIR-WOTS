//! Hardware-Wallet-Safe Poseidon2 `ZK-SIR-WOTS` (`L = 29`, `cap = 25`, `R = 302`).
//!
//! Designed for delegated STARK proving inside a Post-Quantum Shielded Pool:
//!   - **Hardware wallet** (tiny MCU / Secure Enclave) runs ONLY Poseidon2 (<0.1 ms, zero STARKs)
//!     to produce a 480-byte one-time authorization (`salt[4 Fp]` + `29 * 4 Fp` openings).
//!   - Includes **Verify-After-Sign** to defeat hardware fault-injection attacks.
//!   - **Untrusted phone / laptop** receives the 480-byte signature (NEVER seeing the master spend key!)
//!     and proves inside a BabyBear FRI STARK that the 302 Poseidon2 chain steps reconstruct the hidden
//!     note's `pk_root` in the shielded Merkle tree.

use crate::babybear::Fp;
use crate::codec::{unrank_sirwots_29_25_302, SIRWOTS_CAP, SIRWOTS_L};
use crate::poseidon2::{poseidon2_hash_slice, poseidon2_permute, Digest4, Digest8, P2_WIDTH};

pub const DOMAIN_P2_CHAIN: u32 = 0x5032_4348; // "P2CH"
pub const DOMAIN_P2_ROOT: u32 = 0x5032_5254; // "P2RT"
pub const DOMAIN_P2_CHAL: u32 = 0x5032_434C; // "P2CL"
pub const DOMAIN_P2_KEYGEN: u32 = 0x5032_4B47; // "P2KG"
pub const DOMAIN_P2_SALT: u32 = 0x5032_534C; // "P2SL"

/// One-time `ZK-SIR-WOTS` signature produced by the hardware wallet (480 bytes: 4 Fp salt + 29*4 Fp openings).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WotsP2Signature {
    pub salt: Digest4,
    pub openings: [Digest4; SIRWOTS_L],
}

/// Exact single Poseidon2 WOTS chain step (1 permutation, 16-element state):
/// `state = [node[0..4], ctx_id[0..8], chain_idx, step_idx, DOMAIN_P2_CHAIN, 0]` -> `out[0..4]`.
#[inline(always)]
pub fn wots_p2_chain_step(
    ctx_id: &Digest8,
    chain_idx: u32,
    step_idx: u32,
    node: Digest4,
) -> (Digest4, [Fp; P2_WIDTH], [Fp; P2_WIDTH]) {
    let mut st = [Fp::ZERO; P2_WIDTH];
    st[0..4].copy_from_slice(&node);
    st[4..12].copy_from_slice(ctx_id);
    st[12] = Fp::new(chain_idx);
    st[13] = Fp::new(step_idx);
    st[14] = Fp::new(DOMAIN_P2_CHAIN);
    st[15] = Fp::ZERO;
    let init_st = st;
    poseidon2_permute(&mut st);
    // Davies-Meyer feed-forward on lanes 0..4 for preimage resistance
    let out = [
        st[0].add(init_st[0]),
        st[1].add(init_st[1]),
        st[2].add(init_st[2]),
        st[3].add(init_st[3]),
    ];
    (out, init_st, st)
}

/// Compress all 29 chain endpoints + `ctx_id` into the note's 248-bit `pk_root` (`Digest8`).
pub fn wots_p2_commit_endpoints(ctx_id: &Digest8, endpoints: &[Digest4; SIRWOTS_L]) -> Digest8 {
    let mut buf = [Fp::ZERO; 8 + SIRWOTS_L * 4];
    buf[0..8].copy_from_slice(ctx_id);
    for i in 0..SIRWOTS_L {
        buf[8 + i * 4..8 + (i + 1) * 4].copy_from_slice(&endpoints[i]);
    }
    poseidon2_hash_slice(DOMAIN_P2_ROOT, &buf)
}

/// Compute the 128-bit challenge digest and unrank into 29 constant-sum digits (sum = 302).
pub fn wots_p2_challenge_digits(
    ctx_id: &Digest8,
    pk_root: &Digest8,
    salt: &Digest4,
    sighash: &Digest8,
) -> [u8; SIRWOTS_L] {
    let mut buf = [Fp::ZERO; 8 + 8 + 4 + 8];
    buf[0..8].copy_from_slice(ctx_id);
    buf[8..16].copy_from_slice(pk_root);
    buf[16..20].copy_from_slice(salt);
    buf[20..28].copy_from_slice(sighash);
    let h = poseidon2_hash_slice(DOMAIN_P2_CHAL, &buf);
    let mut d16 = [0u8; 16];
    for i in 0..4 {
        d16[i * 4..(i + 1) * 4].copy_from_slice(&h[i].as_u32().to_le_bytes());
    }
    unrank_sirwots_29_25_302(&d16)
}

/// Hardware Wallet keypair for a single shielded note (derived from master seed + note nonce `rho`).
#[derive(Clone, Debug)]
pub struct HardwareWotsNoteKey {
    pub ctx_id: Digest8,
    pub pk_root: Digest8,
    sk_starts: [Digest4; SIRWOTS_L],
    salt_seed: Digest8,
}

impl HardwareWotsNoteKey {
    /// Derive a fresh one-time note spend keypair from `(master_seed, note_rho)`.
    pub fn derive(master_seed: &Digest8, note_rho: &Digest8) -> Self {
        let mut ctx_in = [Fp::ZERO; 16];
        ctx_in[0..8].copy_from_slice(note_rho);
        // Domain-bind context ID to the note's unique rho
        let ctx_id = poseidon2_hash_slice(DOMAIN_P2_KEYGEN, &ctx_in);

        let mut sk_starts = [[Fp::ZERO; 4]; SIRWOTS_L];
        let mut endpoints = [[Fp::ZERO; 4]; SIRWOTS_L];

        let mut kg_in = [Fp::ZERO; 17];
        kg_in[0..8].copy_from_slice(master_seed);
        kg_in[8..16].copy_from_slice(&ctx_id);

        for i in 0..SIRWOTS_L {
            kg_in[16] = Fp::new(i as u32);
            let h = poseidon2_hash_slice(DOMAIN_P2_KEYGEN, &kg_in);
            let mut cur = [h[0], h[1], h[2], h[3]];
            sk_starts[i] = cur;
            for step in 0..SIRWOTS_CAP {
                let (next, _, _) = wots_p2_chain_step(&ctx_id, i as u32, step as u32, cur);
                cur = next;
            }
            endpoints[i] = cur;
        }

        let pk_root = wots_p2_commit_endpoints(&ctx_id, &endpoints);
        let salt_seed = poseidon2_hash_slice(DOMAIN_P2_SALT, &kg_in[0..16]);

        Self {
            ctx_id,
            pk_root,
            sk_starts,
            salt_seed,
        }
    }

    /// Sign a shielded spend `sighash` on the hardware wallet (<0.1 ms, zero STARKs!).
    /// Includes mandatory **Verify-After-Sign** to defeat hardware fault-injection attacks.
    pub fn sign_note_spend(&self, sighash: &Digest8, opt_rand: &Digest4) -> WotsP2Signature {
        // Hedged salt derived from hardware secret + optional randomness + sighash
        let mut salt_in = [Fp::ZERO; 20];
        salt_in[0..8].copy_from_slice(&self.salt_seed);
        salt_in[8..12].copy_from_slice(opt_rand);
        salt_in[12..20].copy_from_slice(sighash);
        let sh = poseidon2_hash_slice(DOMAIN_P2_SALT, &salt_in);
        let salt = [sh[0], sh[1], sh[2], sh[3]];

        let digits = wots_p2_challenge_digits(&self.ctx_id, &self.pk_root, &salt, sighash);

        let mut openings = [[Fp::ZERO; 4]; SIRWOTS_L];
        for i in 0..SIRWOTS_L {
            let reveal_steps = SIRWOTS_CAP - (digits[i] as usize);
            let mut cur = self.sk_starts[i];
            for step in 0..reveal_steps {
                let (next, _, _) = wots_p2_chain_step(&self.ctx_id, i as u32, step as u32, cur);
                cur = next;
            }
            openings[i] = cur;
        }

        let sig = WotsP2Signature { salt, openings };

        // Mandatory Verify-After-Sign (defeats voltage/clock glitch fault injection!)
        assert!(
            verify_wots_p2(&self.ctx_id, &self.pk_root, sighash, &sig),
            "verify-after-sign fault detected!"
        );
        sig
    }
}

/// Direct verification of a `WotsP2Signature` (302 Poseidon2 chain steps).
pub fn verify_wots_p2(
    ctx_id: &Digest8,
    pk_root: &Digest8,
    sighash: &Digest8,
    sig: &WotsP2Signature,
) -> bool {
    let digits = wots_p2_challenge_digits(ctx_id, pk_root, &sig.salt, sighash);
    let mut endpoints = [[Fp::ZERO; 4]; SIRWOTS_L];
    for i in 0..SIRWOTS_L {
        let d = digits[i] as usize;
        let start_step = SIRWOTS_CAP - d;
        let mut cur = sig.openings[i];
        for step in start_step..SIRWOTS_CAP {
            let (next, _, _) = wots_p2_chain_step(ctx_id, i as u32, step as u32, cur);
            cur = next;
        }
        endpoints[i] = cur;
    }
    wots_p2_commit_endpoints(ctx_id, &endpoints) == *pk_root
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wots_p2_sign_and_verify() {
        let seed = [Fp::new(42); 8];
        let rho = [Fp::new(99); 8];
        let key = HardwareWotsNoteKey::derive(&seed, &rho);
        let sighash = [Fp::new(777); 8];
        let sig = key.sign_note_spend(&sighash, &[Fp::new(1); 4]);
        assert!(verify_wots_p2(&key.ctx_id, &key.pk_root, &sighash, &sig));

        // Tampered sighash must fail
        let mut bad_sh = sighash;
        bad_sh[0] = bad_sh[0].add(Fp::ONE);
        assert!(!verify_wots_p2(&key.ctx_id, &key.pk_root, &bad_sh, &sig));
    }
}
