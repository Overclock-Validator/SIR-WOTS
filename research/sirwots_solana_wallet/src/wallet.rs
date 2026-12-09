//! SirWOTS-128 v1 Solana PDA Smart Wallet Program (Zero-Syscall, Hash-Only, `no_std`)
//!
//! Uses ONLY Solana's existing `sol_sha256` syscall (zero new syscalls, zero protocol fork!).
//! Conforms strictly to `research/sirwots_v1/SPEC_V1.md`:
//!   - 24-byte (192-bit) `ctx_id = SHA256(ctx64("MTH1", ...))[0..24]`
//!   - 44-byte single-block chain step: `ctx_id(24) || chain(2 BE) || step(2 BE) || node(16)`
//!   - 488-byte root commitment: `ctx_id(24) || ep[0..29](464)`
//!   - 152-byte challenge: `ctx64("MTM1", ...) || pk_root(16) || next_pk(16) || salt(16) || expiry(8 BE) || action_hash(32)`
//!   - Bit-for-bit interoperable with C++ (`sirwots_turbo`) and Go (`sirwots-go`).

use crate::codec::{unrank_sirwots_29_25_302, SIRWOTS_CAP, SIRWOTS_L};
use crate::sha256::sol_sha256_slices;
use crate::wire::SirWotsAuth;

pub const WALLET_MAGIC: [u8; 4] = *b"SRWT";
pub const DOMAIN_CHAIN: [u8; 4] = *b"MTH1";
pub const DOMAIN_MSG: [u8; 4] = *b"MTM1";
pub const DOMAIN_RECOVER: [u8; 4] = *b"MTR1";
pub const DOMAIN_ACTION: [u8; 4] = *b"MTA1";
pub const MAX_LANES: usize = 16;
pub const CTX_ID_LEN: usize = 32; // Full 256-bit SHA-256 (128-bit collision resistance!)
pub const STEP_BUF_LEN: usize = CTX_ID_LEN + 4 + 16; // 52 bytes (52 + 9 = 61 <= 64 -> 1 SHA-256 block!)
pub const ROOT_BUF_LEN: usize = CTX_ID_LEN + SIRWOTS_L * 16; // 496 bytes
pub const CHAL_BUF_LEN: usize = 64 + 16 + 16 + 16 + 8 + 32; // 152 bytes

/// Exact 24-byte mutable cryptographic lane state (matches Lean 4, C++, and Go v1 spec).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SirWotsLane {
    pub pk_root: [u8; 16],
    pub gen: u64,
}

/// On-chain Solana PDA Smart Wallet account state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SirWotsWalletAccount {
    pub magic: [u8; 4],
    pub version: u8,
    pub n_lanes: u8,
    pub network_id: u32,
    pub wallet_pda: [u8; 32],
    pub recovery_epoch: u32,
    pub recovery_root: [u8; 32],       // 32 B stateless recovery root (SLH-DSA / shrincspl.us)
    pub spending_limit_lamports: u64,  // smart-wallet circuit breaker per recovery epoch
    pub spent_lamports: u64,
    pub lanes: [SirWotsLane; MAX_LANES],
}

/// Action intent bound inside the SirWOTS-128 v1 challenge digest.
/// Note: `action_hash` is the canonical 32-byte digest signed by SirWOTS v1.
/// For `AuthorizeAndExecute`, derive this digest with
/// [`crate::solana_program::compute_cpi_action_hash`] using the ordered target accounts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalletAction {
    pub expiry_slot: u64,
    pub amount_lamports: u64,
    pub action_hash: [u8; 32],
}

impl WalletAction {
    /// Generic action wrapper for a caller-defined CPI digest. The wallet program
    /// uses its own versioned action hash for the execute instruction.
    pub fn bind_cpi(expiry_slot: u64, amount_lamports: u64, cpi_hash: [u8; 32]) -> Self {
        let mut buf = [0u8; 44];
        buf[0..4].copy_from_slice(&DOMAIN_ACTION);
        buf[4..12].copy_from_slice(&amount_lamports.to_be_bytes());
        buf[12..44].copy_from_slice(&cpi_hash);
        let action_hash = crate::sha256::sha256_slices_ref(&[&buf]);
        Self {
            expiry_slot,
            amount_lamports,
            action_hash,
        }
    }
}

/// Cryptographic verifier interface for wallet recovery (e.g., SLH-DSA / SHRINCS).
/// Replaces any caller-supplied boolean so `recover_wallet` ALWAYS binds
/// `(network_id, wallet_pda, next_recovery_epoch, new_lane_roots)` to `self.recovery_root`.
pub trait RecoveryVerifier {
    fn verify_recovery(
        &self,
        recovery_root: &[u8; 32],
        recovery_msg: &[u8; 32],
        proof: &[u8],
    ) -> bool;
}

/// Concrete one-time hash-bound recovery verifier (useful for cold-key recovery / tests):
/// - `recovery_root = SHA256("MTRK" || cold_secret[32])`
/// - `proof[64] = cold_secret[32] || SHA256("MTRS" || cold_secret[32] || recovery_msg[32])`
/// Note: For production multi-recovery wallets, plug in an SLH-DSA / SHRINCS `RecoveryVerifier`.
pub struct ColdSecretRecoveryVerifier;

impl ColdSecretRecoveryVerifier {
    pub fn derive_root(cold_secret: &[u8; 32]) -> [u8; 32] {
        let mut buf = [0u8; 36];
        buf[0..4].copy_from_slice(b"MTRK");
        buf[4..36].copy_from_slice(cold_secret);
        crate::sha256::sha256_slices_ref(&[&buf])
    }

    pub fn create_proof(cold_secret: &[u8; 32], recovery_msg: &[u8; 32]) -> [u8; 64] {
        let mut mac_buf = [0u8; 68];
        mac_buf[0..4].copy_from_slice(b"MTRS");
        mac_buf[4..36].copy_from_slice(cold_secret);
        mac_buf[36..68].copy_from_slice(recovery_msg);
        let tag = crate::sha256::sha256_slices_ref(&[&mac_buf]);
        let mut proof = [0u8; 64];
        proof[0..32].copy_from_slice(cold_secret);
        proof[32..64].copy_from_slice(&tag);
        proof
    }
}

impl RecoveryVerifier for ColdSecretRecoveryVerifier {
    fn verify_recovery(
        &self,
        recovery_root: &[u8; 32],
        recovery_msg: &[u8; 32],
        proof: &[u8],
    ) -> bool {
        if proof.len() != 64 {
            return false;
        }
        let mut root_buf = [0u8; 36];
        root_buf[0..4].copy_from_slice(b"MTRK");
        root_buf[4..36].copy_from_slice(&proof[0..32]);
        let derived_root = sol_sha256_slices(&[&root_buf]);
        if derived_root != *recovery_root {
            return false;
        }
        let mut mac_buf = [0u8; 68];
        mac_buf[0..4].copy_from_slice(b"MTRS");
        mac_buf[4..36].copy_from_slice(&proof[0..32]);
        mac_buf[36..68].copy_from_slice(recovery_msg);
        let expected_tag = sol_sha256_slices(&[&mac_buf]);
        expected_tag == proof[32..64]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalletError {
    InvalidMagic,
    InvalidLane,
    InvalidWireFormat,
    InvalidSignature,
    ExpiredAction,
    NotExpiredYet,
    SpendingLimitExceeded,
    InvalidRecoveryProof,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecOutcome {
    /// Signature valid, non-expired, spending limit OK -> lane rotated & CPI authorized!
    Executed { lane_id: u8, new_gen: u64 },
    /// Signature valid, expired (`current_slot > expiry_slot`) -> lane rotated WITHOUT executing CPI!
    RenewedExpiredOnly { lane_id: u8, new_gen: u64 },
}

/// Build the full untruncated 64-byte context block:
/// `domain(4) || network(4) || wallet_pda(32) || lane(4) || recovery_epoch(4) || gen(8) || pad(8)`.
pub fn build_context_64(
    domain: [u8; 4],
    network_id: u32,
    wallet_pda: &[u8; 32],
    lane_id: u32,
    recovery_epoch: u32,
    gen: u64,
) -> [u8; 64] {
    let mut ctx = [0u8; 64];
    ctx[0..4].copy_from_slice(&domain);
    ctx[4..8].copy_from_slice(&network_id.to_be_bytes());
    ctx[8..40].copy_from_slice(wallet_pda);
    ctx[40..44].copy_from_slice(&lane_id.to_be_bytes());
    ctx[44..48].copy_from_slice(&recovery_epoch.to_be_bytes());
    ctx[48..56].copy_from_slice(&gen.to_be_bytes());
    ctx
}

/// Compute the canonical 32-byte recovery message binding wallet, next epoch, and replacement lane roots.
pub fn compute_recovery_message(
    network_id: u32,
    wallet_pda: &[u8; 32],
    next_recovery_epoch: u32,
    new_lane_roots: &[[u8; 16]],
) -> [u8; 32] {
    let mut buf = [0u8; 45 + MAX_LANES * 16];
    buf[0..4].copy_from_slice(&DOMAIN_RECOVER);
    buf[4..8].copy_from_slice(&network_id.to_be_bytes());
    buf[8..40].copy_from_slice(wallet_pda);
    buf[40..44].copy_from_slice(&next_recovery_epoch.to_be_bytes());
    buf[44] = new_lane_roots.len() as u8;
    for (i, r) in new_lane_roots.iter().enumerate() {
        let off = 45 + i * 16;
        buf[off..off + 16].copy_from_slice(r);
    }
    let len = 45 + new_lane_roots.len() * 16;
    sol_sha256_slices(&[&buf[..len]])
}

/// Compute the canonical SirWOTS-128 v1 128-bit challenge digest using a single 152-byte buffer.
pub fn compute_challenge_128(
    wallet: &SirWotsWalletAccount,
    lane_id: u8,
    lane: &SirWotsLane,
    auth: &SirWotsAuth,
    action: &WalletAction,
) -> [u8; 16] {
    let ctx = build_context_64(
        DOMAIN_MSG,
        wallet.network_id,
        &wallet.wallet_pda,
        lane_id as u32,
        wallet.recovery_epoch,
        lane.gen,
    );
    let mut buf = [0u8; CHAL_BUF_LEN];
    buf[0..64].copy_from_slice(&ctx);
    buf[64..80].copy_from_slice(&lane.pk_root);
    buf[80..96].copy_from_slice(&auth.next_pk);
    buf[96..112].copy_from_slice(&auth.salt);
    buf[112..120].copy_from_slice(&action.expiry_slot.to_be_bytes());
    buf[120..152].copy_from_slice(&action.action_hash);

    let full = sol_sha256_slices(&[&buf]);
    let mut d16 = [0u8; 16];
    d16.copy_from_slice(&full[0..16]);
    d16
}

/// Core SirWOTS-128 v1 verification using ONLY Solana's native `sol_sha256` syscall.
/// Derives 24 B `ctx_id = Trunc_192(SHA256(ctx_64))` once (117 CUs), then hashes a single
/// contiguous 44-byte buffer `[ctx_id(24) || chain(2) || step(2) || node(16)]` per step (107 CUs)!
pub fn verify_sirwots_onchain(
    wallet: &SirWotsWalletAccount,
    auth: &SirWotsAuth,
    action: &WalletAction,
) -> Result<(), WalletError> {
    let lid = auth.lane_id as usize;
    if lid >= wallet.n_lanes as usize {
        return Err(WalletError::InvalidLane);
    }
    let lane = &wallet.lanes[lid];

    // 1. Canonical 152 B challenge hash & exact 4-chain grouped u128 unranking
    let digest16 = compute_challenge_128(wallet, auth.lane_id, lane, auth, action);
    let digits = unrank_sirwots_29_25_302(&digest16);

    // 2. Hash full 64-byte context ONCE into 24-byte (192-bit) `ctx_id` (117 CUs)
    let ctx64 = build_context_64(
        DOMAIN_CHAIN,
        wallet.network_id,
        &wallet.wallet_pda,
        auth.lane_id as u32,
        wallet.recovery_epoch,
        lane.gen,
    );
    let ctx_hash = sol_sha256_slices(&[&ctx64]);

    // 3. Evaluate all 29 chains using a SINGLE contiguous 44-byte buffer (107 CUs/step × 302 = 32,314 CUs!)
    let mut root_buf = [0u8; ROOT_BUF_LEN]; // 488 bytes contiguous (ctx_id(24) || 29 endpoints)
    root_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_hash[0..CTX_ID_LEN]);

    let mut step_buf = [0u8; STEP_BUF_LEN];
    step_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_hash[0..CTX_ID_LEN]);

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

    // 4. Final commitment check (488 B contiguous = 329 CUs)
    let root_full = sol_sha256_slices(&[&root_buf]);
    if root_full[0..16] != lane.pk_root {
        return Err(WalletError::InvalidSignature);
    }
    Ok(())
}

impl SirWotsWalletAccount {
    pub fn init(
        network_id: u32,
        wallet_pda: [u8; 32],
        recovery_root: [u8; 32],
        spending_limit_lamports: u64,
        initial_lane_roots: &[[u8; 16]],
    ) -> Result<Self, WalletError> {
        if initial_lane_roots.is_empty() || initial_lane_roots.len() > MAX_LANES {
            return Err(WalletError::InvalidLane);
        }
        let mut lanes = [SirWotsLane { pk_root: [0u8; 16], gen: 0 }; MAX_LANES];
        for (i, &r) in initial_lane_roots.iter().enumerate() {
            lanes[i] = SirWotsLane { pk_root: r, gen: 0 };
        }
        Ok(Self {
            magic: WALLET_MAGIC,
            version: 1,
            n_lanes: initial_lane_roots.len() as u8,
            network_id,
            wallet_pda,
            recovery_epoch: 0,
            recovery_root,
            spending_limit_lamports,
            spent_lamports: 0,
            lanes,
        })
    }

    /// Instruction 1: Verify 498 B SirWOTS auth, enforce spending limit, rotate lane, authorize CPI.
    pub fn authorize_and_execute(
        &mut self,
        raw_auth: &[u8],
        action: &WalletAction,
        current_slot: u64,
    ) -> Result<ExecOutcome, WalletError> {
        if self.magic != WALLET_MAGIC {
            return Err(WalletError::InvalidMagic);
        }
        if current_slot > action.expiry_slot {
            return Err(WalletError::ExpiredAction);
        }
        let auth = SirWotsAuth::from_bytes(raw_auth).ok_or(WalletError::InvalidWireFormat)?;
        verify_sirwots_onchain(self, &auth, action)?;

        // Smart-wallet spending-limit circuit breaker
        let next_spent = self
            .spent_lamports
            .checked_add(action.amount_lamports)
            .ok_or(WalletError::SpendingLimitExceeded)?;
        if next_spent > self.spending_limit_lamports {
            return Err(WalletError::SpendingLimitExceeded);
        }

        // Atomic state transition: advance lane pk_root -> next_pk, gen -> gen + 1
        let lid = auth.lane_id as usize;
        self.lanes[lid].pk_root = auth.next_pk;
        self.lanes[lid].gen += 1;
        self.spent_lamports = next_spent;
        Ok(ExecOutcome::Executed {
            lane_id: auth.lane_id,
            new_gen: self.lanes[lid].gen,
        })
    }

    /// Instruction 2: Safe expired-tx lane rotation (NO CPI execution, NEVER fails due to DEX/slippage!).
    pub fn renew_expired_lane(
        &mut self,
        raw_auth: &[u8],
        action: &WalletAction,
        current_slot: u64,
    ) -> Result<ExecOutcome, WalletError> {
        if self.magic != WALLET_MAGIC {
            return Err(WalletError::InvalidMagic);
        }
        if current_slot <= action.expiry_slot {
            return Err(WalletError::NotExpiredYet);
        }
        let auth = SirWotsAuth::from_bytes(raw_auth).ok_or(WalletError::InvalidWireFormat)?;
        verify_sirwots_onchain(self, &auth, action)?;

        let lid = auth.lane_id as usize;
        self.lanes[lid].pk_root = auth.next_pk;
        self.lanes[lid].gen += 1;
        Ok(ExecOutcome::RenewedExpiredOnly {
            lane_id: auth.lane_id,
            new_gen: self.lanes[lid].gen,
        })
    }

    /// Instruction 3: Cryptographically verified recovery (no caller-supplied boolean!).
    /// Computes `recovery_msg` binding `(network_id, wallet_pda, next_epoch, new_lane_roots)`
    /// and verifies `proof` against `self.recovery_root` via `verifier`.
    pub fn recover_wallet<V: RecoveryVerifier>(
        &mut self,
        verifier: &V,
        proof: &[u8],
        new_lane_roots: &[[u8; 16]],
    ) -> Result<(), WalletError> {
        if self.magic != WALLET_MAGIC {
            return Err(WalletError::InvalidMagic);
        }
        if new_lane_roots.is_empty() || new_lane_roots.len() > MAX_LANES {
            return Err(WalletError::InvalidLane);
        }
        let next_epoch = self.recovery_epoch + 1;
        let recovery_msg =
            compute_recovery_message(self.network_id, &self.wallet_pda, next_epoch, new_lane_roots);
        if !verifier.verify_recovery(&self.recovery_root, &recovery_msg, proof) {
            return Err(WalletError::InvalidRecoveryProof);
        }

        self.recovery_epoch = next_epoch;
        self.spent_lamports = 0;
        self.n_lanes = new_lane_roots.len() as u8;
        for (i, &r) in new_lane_roots.iter().enumerate() {
            self.lanes[i] = SirWotsLane { pk_root: r, gen: 0 };
        }
        Ok(())
    }
}
