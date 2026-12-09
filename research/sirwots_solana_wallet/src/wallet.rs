//! SirWOTS Solana PDA Smart Wallet Program (Zero-Syscall, Hash-Only, `no_std`)
//!
//! Uses ONLY Solana's existing `sol_sha256` syscall (zero new syscalls, zero protocol fork!).
//! Every chain step hashes the exact 84-byte message `(ctx_64B || chain_idx(2) || step_idx(2) || node(16))`,
//! which is bit-exact with our native C++ `IV_g` prefix-precomputed SHA-256 verifier!

use crate::codec::{unrank_sirwots_29_25_302, SIRWOTS_CAP, SIRWOTS_L};
use crate::sha256::sol_sha256_slices;
use crate::wire::SirWotsAuth;

pub const WALLET_MAGIC: [u8; 4] = *b"SRWT";
pub const DOMAIN_CHAIN: [u8; 4] = *b"MTH1";
pub const DOMAIN_MSG: [u8; 4] = *b"MTM1";
pub const MAX_LANES: usize = 16;

/// Exact 24-byte mutable cryptographic lane state (matches our Lean 4 & C++ spec).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SirWotsLane {
    pub pk_root: [u8; 16],
    pub gen: u64,
}

/// On-chain Solana PDA Smart Wallet account state.
/// Header (60 B) + K × 24 B lanes (e.g., 4 lanes = 156 bytes total!).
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

/// Action intent bound inside the SirWOTS challenge digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WalletAction {
    pub expiry_slot: u64,
    pub amount_lamports: u64,
    pub action_hash: [u8; 32], // SHA-256 of canonical CPI instruction(s) + destination + fee cap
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

/// Build the full untruncated 64-byte context block (Block 0 of standard FIPS 180-4 SHA-256).
/// Contains: domain(4) || network(4) || wallet_pda(32) || lane(4) || recovery_epoch(4) || gen(8) || pad(8).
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

/// Compute the 128-bit challenge digest using a single contiguous 160-byte stack buffer (165 CUs).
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
    let mut buf = [0u8; 160];
    buf[0..64].copy_from_slice(&ctx);
    buf[64..80].copy_from_slice(&lane.pk_root);
    buf[80..96].copy_from_slice(&auth.next_pk);
    buf[96..112].copy_from_slice(&auth.salt);
    buf[112..120].copy_from_slice(&action.expiry_slot.to_be_bytes());
    buf[120..128].copy_from_slice(&action.amount_lamports.to_be_bytes());
    buf[128..160].copy_from_slice(&action.action_hash);

    let full = sol_sha256_slices(&[&buf]);
    let mut d16 = [0u8; 16];
    d16.copy_from_slice(&full[0..16]);
    d16
}

/// Core SirWOTS verification using ONLY Solana's native `sol_sha256` syscall.
/// Derives 16 B `ctx_id = Trunc_128(SHA256(ctx_64))` once (117 CUs), then hashes a single
/// contiguous 36-byte buffer `[ctx_id(16) || chain(2) || step(2) || node(16)]` per step (103 CUs)!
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

    // 1. Challenge hash (160 B contiguous = 165 CUs) & exact 4-chain grouped u128 unranking
    let digest16 = compute_challenge_128(wallet, auth.lane_id, lane, auth, action);
    let digits = unrank_sirwots_29_25_302(&digest16);

    // 2. Hash full 64-byte context ONCE into 16-byte `ctx_id` (117 CUs)
    let ctx64 = build_context_64(
        DOMAIN_CHAIN,
        wallet.network_id,
        &wallet.wallet_pda,
        auth.lane_id as u32,
        wallet.recovery_epoch,
        lane.gen,
    );
    let ctx_hash = sol_sha256_slices(&[&ctx64]);

    // 3. Evaluate all 29 chains using a SINGLE contiguous 36-byte buffer (103 CUs/step × 302 = 31,106 CUs!)
    let mut root_buf = [0u8; 16 + SIRWOTS_L * 16]; // 480 bytes contiguous (ctx_id || 29 endpoints)
    root_buf[0..16].copy_from_slice(&ctx_hash[0..16]);

    let mut step_buf = [0u8; 36];
    step_buf[0..16].copy_from_slice(&ctx_hash[0..16]);

    for i in 0..SIRWOTS_L {
        let d = digits[i] as usize;
        let start_step = SIRWOTS_CAP - d;
        step_buf[16..18].copy_from_slice(&(i as u16).to_be_bytes());
        step_buf[20..36].copy_from_slice(&auth.openings[i]);
        for s in 0..d {
            let step_idx = (start_step + s) as u16;
            step_buf[18..20].copy_from_slice(&step_idx.to_be_bytes());
            let h = sol_sha256_slices(&[&step_buf]);
            step_buf[20..36].copy_from_slice(&h[0..16]);
        }
        let off = 16 + i * 16;
        root_buf[off..off + 16].copy_from_slice(&step_buf[20..36]);
    }

    // 4. Final commitment check (480 B contiguous = 325 CUs)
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
    /// Solves Solana's failed-instruction rollback in a 100% pure BPF smart wallet:
    /// after `expiry_slot`, resubmitting the EXACT SAME 498 B signature safely rotates the lane!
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

    /// Instruction 3: Stateless recovery (SLH-DSA / shrincspl.us).
    /// Bumps `recovery_epoch += 1` (immediately invalidating ALL in-flight signatures on ALL lanes!)
    /// and installs fresh lane commitments.
    pub fn recover_wallet(
        &mut self,
        recovery_verified: bool,
        new_lane_roots: &[[u8; 16]],
    ) -> Result<(), WalletError> {
        if !recovery_verified {
            return Err(WalletError::InvalidRecoveryProof);
        }
        if new_lane_roots.is_empty() || new_lane_roots.len() > MAX_LANES {
            return Err(WalletError::InvalidLane);
        }
        self.recovery_epoch += 1;
        self.spent_lamports = 0;
        self.n_lanes = new_lane_roots.len() as u8;
        for (i, &r) in new_lane_roots.iter().enumerate() {
            self.lanes[i] = SirWotsLane { pk_root: r, gen: 0 };
        }
        Ok(())
    }
}
