//! Multi-Recovery Post-Quantum Verifier: Height-8 XMSS-SirWOTS (`256` independent cold recoveries).
//!
//! Why XMSS-SirWOTS instead of raw SLH-DSA-128s (`7,856 B`) or SHRINCS (`2,854 B`)?
//!   - A single Solana transaction is capped at `1,232` bytes (UDP MTU).
//!   - `wallet.recovery_epoch` (`u32`) ALREADY exists on-chain and strictly increments `0 -> 1 -> 2 -> ...`
//!     on every recovery — eliminating XMSS leaf-index statefulness with ZERO extra on-chain bytes!
//!   - Each recovery proof is only **770 bytes** (`16 B leaf_pk_root + 498 B SirWOTS auth + 8 × 32 B Merkle path`):
//!       * Fits in ONE single Solana transaction (`770 B << 1,232 B`) — no multi-tx buffer staging!
//!       * Uses ONLY Solana's existing `sol_sha256` syscall (`~35.2K` CUs total).
//!       * Supports **256 independent full wallet recoveries** from one `32 B` `recovery_root`.
//!       * 100% hash-only (FIPS 180-4 SHA-256), zero lattices.

use crate::codec::{unrank_sirwots_29_25_302, SIRWOTS_CAP, SIRWOTS_L};
#[cfg(feature = "std")]
use crate::sha256::sha256_slices_ref;
use crate::sha256::sol_sha256_slices;
use crate::wallet::{
    build_context_64, RecoveryVerifier, CTX_ID_LEN, ROOT_BUF_LEN, STEP_BUF_LEN,
};
use crate::wire::{SirWotsAuth, SIRWOTS_AUTH_LEN};
#[cfg(feature = "std")]
use crate::wire::SIRWOTS_SCHEME_ID;

pub const RECOVERY_TREE_HEIGHT: usize = 8; // 2^8 = 256 independent cold recoveries
pub const RECOVERY_MAX_EPOCHS: u32 = 1u32 << RECOVERY_TREE_HEIGHT;
pub const RECOVERY_LANE_ID: u8 = 0xFF;
pub const DOMAIN_REC_CHAIN: [u8; 4] = *b"MRC1";
pub const DOMAIN_REC_MSG: [u8; 4] = *b"MRM1";
pub const DOMAIN_REC_LEAF: [u8; 4] = *b"MRL1";
pub const DOMAIN_REC_NODE: [u8; 4] = *b"MRN1";

/// Exact wire size of an XMSS-SirWOTS recovery proof:
/// `16 B leaf_pk_root + 498 B SirWOTS auth + 8 × 32 B Merkle siblings = 770 bytes` (fits in 1 Solana tx!).
pub const XMSS_RECOVERY_PROOF_LEN: usize = 16 + SIRWOTS_AUTH_LEN + RECOVERY_TREE_HEIGHT * 32;

#[inline]
fn hash_leaf(leaf_idx: u32, leaf_pk_root: &[u8; 16]) -> [u8; 32] {
    let mut buf = [0u8; 24];
    buf[0..4].copy_from_slice(&DOMAIN_REC_LEAF);
    buf[4..8].copy_from_slice(&leaf_idx.to_be_bytes());
    buf[8..24].copy_from_slice(leaf_pk_root);
    sol_sha256_slices(&[&buf])
}

#[cfg(feature = "std")]
#[inline]
fn hash_leaf_offchain(leaf_idx: u32, leaf_pk_root: &[u8; 16]) -> [u8; 32] {
    let mut buf = [0u8; 24];
    buf[0..4].copy_from_slice(&DOMAIN_REC_LEAF);
    buf[4..8].copy_from_slice(&leaf_idx.to_be_bytes());
    buf[8..24].copy_from_slice(leaf_pk_root);
    sha256_slices_ref(&[&buf])
}

#[inline]
fn hash_node(level: u8, node_idx: u32, left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut buf = [0u8; 73];
    buf[0..4].copy_from_slice(&DOMAIN_REC_NODE);
    buf[4] = level;
    buf[5..9].copy_from_slice(&node_idx.to_be_bytes());
    buf[9..41].copy_from_slice(left);
    buf[41..73].copy_from_slice(right);
    sol_sha256_slices(&[&buf])
}

#[cfg(feature = "std")]
#[inline]
fn hash_node_offchain(level: u8, node_idx: u32, left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut buf = [0u8; 73];
    buf[0..4].copy_from_slice(&DOMAIN_REC_NODE);
    buf[4] = level;
    buf[5..9].copy_from_slice(&node_idx.to_be_bytes());
    buf[9..41].copy_from_slice(left);
    buf[41..73].copy_from_slice(right);
    sha256_slices_ref(&[&buf])
}

/// On-chain `no_std` XMSS-SirWOTS multi-recovery verifier bound to `(network_id, wallet_pda, current_epoch)`.
pub struct XmssSirWotsRecoveryVerifier {
    pub network_id: u32,
    pub wallet_pda: [u8; 32],
    pub current_epoch: u32,
}

impl RecoveryVerifier for XmssSirWotsRecoveryVerifier {
    fn verify_recovery(
        &self,
        recovery_root: &[u8; 32],
        recovery_msg: &[u8; 32],
        proof: &[u8],
    ) -> bool {
        if proof.len() != XMSS_RECOVERY_PROOF_LEN || self.current_epoch >= RECOVERY_MAX_EPOCHS {
            return false;
        }
        let mut leaf_pk_root = [0u8; 16];
        leaf_pk_root.copy_from_slice(&proof[0..16]);

        let auth = match SirWotsAuth::from_bytes(&proof[16..16 + SIRWOTS_AUTH_LEN]) {
            Some(a) if a.lane_id == RECOVERY_LANE_ID => a,
            _ => return false,
        };

        // 1. Verify Merkle authentication path from leaf `current_epoch` to `recovery_root` (8 hashes = ~940 CUs)
        let mut cur = hash_leaf(self.current_epoch, &leaf_pk_root);
        let mut idx = self.current_epoch;
        let path_base = 16 + SIRWOTS_AUTH_LEN;
        for level in 0..RECOVERY_TREE_HEIGHT {
            let mut sib = [0u8; 32];
            let off = path_base + level * 32;
            sib.copy_from_slice(&proof[off..off + 32]);
            let parent_idx = idx >> 1;
            cur = if (idx & 1) == 0 {
                hash_node(level as u8, parent_idx, &cur, &sib)
            } else {
                hash_node(level as u8, parent_idx, &sib, &cur)
            };
            idx = parent_idx;
        }
        if cur != *recovery_root {
            return false;
        }

        // 2. Verify SirWOTS-128 v1 signature under `leaf_pk_root` over `recovery_msg`
        let chal_ctx = build_context_64(
            DOMAIN_REC_MSG,
            self.network_id,
            &self.wallet_pda,
            RECOVERY_LANE_ID as u32,
            self.current_epoch,
            0,
        );
        let mut chal_buf = [0u8; 152];
        chal_buf[0..64].copy_from_slice(&chal_ctx);
        chal_buf[64..80].copy_from_slice(&leaf_pk_root);
        chal_buf[80..96].copy_from_slice(&auth.next_pk);
        chal_buf[96..112].copy_from_slice(&auth.salt);
        chal_buf[112..120].copy_from_slice(&(self.current_epoch as u64).to_be_bytes());
        chal_buf[120..152].copy_from_slice(recovery_msg);
        let chal_full = sol_sha256_slices(&[&chal_buf]);
        let mut digest16 = [0u8; 16];
        digest16.copy_from_slice(&chal_full[0..16]);
        let digits = unrank_sirwots_29_25_302(&digest16);

        let chain_ctx = build_context_64(
            DOMAIN_REC_CHAIN,
            self.network_id,
            &self.wallet_pda,
            RECOVERY_LANE_ID as u32,
            self.current_epoch,
            0,
        );
        let ctx_id = sol_sha256_slices(&[&chain_ctx]);

        let mut root_buf = [0u8; ROOT_BUF_LEN];
        root_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_id);
        let mut step_buf = [0u8; STEP_BUF_LEN];
        step_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_id);

        for i in 0..SIRWOTS_L {
            let d = digits[i] as usize;
            let start_step = SIRWOTS_CAP - d;
            step_buf[CTX_ID_LEN..CTX_ID_LEN + 2].copy_from_slice(&(i as u16).to_be_bytes());
            step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN].copy_from_slice(&auth.openings[i]);
            for s in 0..d {
                let step_idx = (start_step + s) as u16;
                step_buf[CTX_ID_LEN + 2..CTX_ID_LEN + 4].copy_from_slice(&step_idx.to_be_bytes());
                let h = sol_sha256_slices(&[&step_buf]);
                step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN].copy_from_slice(&h[0..16]);
            }
            let off = CTX_ID_LEN + i * 16;
            root_buf[off..off + 16].copy_from_slice(&step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN]);
        }

        let computed_root = sol_sha256_slices(&[&root_buf]);
        computed_root[0..16] == leaf_pk_root
    }
}

/// Off-chain cold recovery keyset generator & prover (derives all 256 leaves from one 32 B cold seed).
#[cfg(feature = "std")]
pub struct ColdXmssRecoverySigner {
    pub cold_seed: [u8; 32],
    pub network_id: u32,
    pub wallet_pda: [u8; 32],
    leaf_roots: std::vec::Vec<[u8; 16]>,
    tree: std::vec::Vec<std::vec::Vec<[u8; 32]>>,
}

#[cfg(feature = "std")]
impl ColdXmssRecoverySigner {
    pub fn generate(cold_seed: [u8; 32], network_id: u32, wallet_pda: [u8; 32]) -> Self {
        let n_leaves = 1usize << RECOVERY_TREE_HEIGHT;
        let mut leaf_roots = std::vec::Vec::with_capacity(n_leaves);
        let mut level0 = std::vec::Vec::with_capacity(n_leaves);
        for e in 0..n_leaves as u32 {
            let (_sk, pk) = Self::derive_leaf_keypair(&cold_seed, network_id, &wallet_pda, e);
            leaf_roots.push(pk);
            level0.push(hash_leaf_offchain(e, &pk));
        }
        let mut tree = std::vec::Vec::with_capacity(RECOVERY_TREE_HEIGHT + 1);
        tree.push(level0);
        for lvl in 0..RECOVERY_TREE_HEIGHT {
            let prev = &tree[lvl];
            let mut next = std::vec::Vec::with_capacity(prev.len() / 2);
            for i in 0..(prev.len() / 2) {
                next.push(hash_node_offchain(lvl as u8, i as u32, &prev[2 * i], &prev[2 * i + 1]));
            }
            tree.push(next);
        }
        Self {
            cold_seed,
            network_id,
            wallet_pda,
            leaf_roots,
            tree,
        }
    }

    pub fn recovery_root(&self) -> [u8; 32] {
        self.tree[RECOVERY_TREE_HEIGHT][0]
    }

    fn derive_leaf_keypair(
        cold_seed: &[u8; 32],
        network_id: u32,
        wallet_pda: &[u8; 32],
        epoch: u32,
    ) -> ([[u8; 16]; SIRWOTS_L], [u8; 16]) {
        let ctx64 = build_context_64(
            DOMAIN_REC_CHAIN,
            network_id,
            wallet_pda,
            RECOVERY_LANE_ID as u32,
            epoch,
            0,
        );
        let ctx_id = sha256_slices_ref(&[&ctx64]);
        let mut sk = [[0u8; 16]; SIRWOTS_L];
        let mut root_buf = [0u8; ROOT_BUF_LEN];
        root_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_id);
        let mut step_buf = [0u8; STEP_BUF_LEN];
        step_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_id);

        for i in 0..SIRWOTS_L {
            let tag = [b'R', b'K', (i >> 8) as u8, (i & 0xff) as u8];
            let s_full = sha256_slices_ref(&[cold_seed, &ctx64, &tag]);
            sk[i].copy_from_slice(&s_full[0..16]);

            step_buf[CTX_ID_LEN..CTX_ID_LEN + 2].copy_from_slice(&(i as u16).to_be_bytes());
            step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN].copy_from_slice(&sk[i]);
            for step in 0..SIRWOTS_CAP {
                step_buf[CTX_ID_LEN + 2..CTX_ID_LEN + 4]
                    .copy_from_slice(&(step as u16).to_be_bytes());
                let h = sha256_slices_ref(&[&step_buf]);
                step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN].copy_from_slice(&h[0..16]);
            }
            let off = CTX_ID_LEN + i * 16;
            root_buf[off..off + 16].copy_from_slice(&step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN]);
        }
        let r_full = sha256_slices_ref(&[&root_buf]);
        let mut pk_root = [0u8; 16];
        pk_root.copy_from_slice(&r_full[0..16]);
        (sk, pk_root)
    }

    /// Sign a recovery message for `current_epoch` (advancing wallet to `current_epoch + 1`),
    /// producing an exact `770`-byte proof that fits in 1 single Solana transaction!
    pub fn sign_recovery(
        &self,
        current_epoch: u32,
        salt: [u8; 16],
        recovery_msg: &[u8; 32],
    ) -> [u8; XMSS_RECOVERY_PROOF_LEN] {
        assert!(current_epoch < RECOVERY_MAX_EPOCHS);
        let (sk, leaf_pk_root) = Self::derive_leaf_keypair(
            &self.cold_seed,
            self.network_id,
            &self.wallet_pda,
            current_epoch,
        );
        assert_eq!(leaf_pk_root, self.leaf_roots[current_epoch as usize]);

        let mut auth = SirWotsAuth {
            scheme_id: SIRWOTS_SCHEME_ID,
            lane_id: RECOVERY_LANE_ID,
            next_pk: [0u8; 16],
            salt,
            openings: [[0u8; 16]; SIRWOTS_L],
        };

        let chal_ctx = build_context_64(
            DOMAIN_REC_MSG,
            self.network_id,
            &self.wallet_pda,
            RECOVERY_LANE_ID as u32,
            current_epoch,
            0,
        );
        let mut chal_buf = [0u8; 152];
        chal_buf[0..64].copy_from_slice(&chal_ctx);
        chal_buf[64..80].copy_from_slice(&leaf_pk_root);
        chal_buf[80..96].copy_from_slice(&auth.next_pk);
        chal_buf[96..112].copy_from_slice(&auth.salt);
        chal_buf[112..120].copy_from_slice(&(current_epoch as u64).to_be_bytes());
        chal_buf[120..152].copy_from_slice(recovery_msg);
        let chal_full = sha256_slices_ref(&[&chal_buf]);
        let mut digest16 = [0u8; 16];
        digest16.copy_from_slice(&chal_full[0..16]);
        let digits = unrank_sirwots_29_25_302(&digest16);

        let chain_ctx = build_context_64(
            DOMAIN_REC_CHAIN,
            self.network_id,
            &self.wallet_pda,
            RECOVERY_LANE_ID as u32,
            current_epoch,
            0,
        );
        let ctx_id = sha256_slices_ref(&[&chain_ctx]);
        let mut step_buf = [0u8; STEP_BUF_LEN];
        step_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_id);

        for i in 0..SIRWOTS_L {
            let reveal_steps = SIRWOTS_CAP - (digits[i] as usize);
            step_buf[CTX_ID_LEN..CTX_ID_LEN + 2].copy_from_slice(&(i as u16).to_be_bytes());
            step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN].copy_from_slice(&sk[i]);
            for step in 0..reveal_steps {
                step_buf[CTX_ID_LEN + 2..CTX_ID_LEN + 4]
                    .copy_from_slice(&(step as u16).to_be_bytes());
                let h = sha256_slices_ref(&[&step_buf]);
                step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN].copy_from_slice(&h[0..16]);
            }
            auth.openings[i].copy_from_slice(&step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN]);
        }

        let mut out = [0u8; XMSS_RECOVERY_PROOF_LEN];
        out[0..16].copy_from_slice(&leaf_pk_root);
        out[16..16 + SIRWOTS_AUTH_LEN].copy_from_slice(&auth.to_bytes());
        let mut idx = current_epoch as usize;
        let path_base = 16 + SIRWOTS_AUTH_LEN;
        for level in 0..RECOVERY_TREE_HEIGHT {
            let sib_idx = idx ^ 1;
            let off = path_base + level * 32;
            out[off..off + 32].copy_from_slice(&self.tree[level][sib_idx]);
            idx >>= 1;
        }
        out
    }
}
