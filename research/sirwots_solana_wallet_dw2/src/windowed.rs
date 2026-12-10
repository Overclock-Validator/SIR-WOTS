//! Dual-Window W-SIR-WOTS v2 (`DW2`, `h = 5`: 31 ordinary leaves + 1 reserved rotation-only leaf).
//!
//! Incorporates full intent-slot separation, signer-owned durable leaf allocation, and rotation escape:
//!   - **Intent Bitmap (`payment_slot ∈ [0..30]`):** On-chain 32-bit bitmap tracks *payment slots*
//!     (not one-time signing leaves). Replacements & cancellations use a *fresh* one-time `leaf_idx`
//!     with the *same* `payment_slot`, while unrelated payments execute independently out-of-order!
//!   - **Reserved Rotation Escape Hatch (`leaf_idx = 31`):** Moves no funds, advances `window_id -> window_id + 1`,
//!     and installs `future_root` even if all 31 ordinary leaves were signed away and none landed.
//!   - **Full 64-bit `window_id`** in all cryptographic contexts (zero 32-bit truncation).
//!   - **Wallet-bound `ChainMode`:** Mode (`SolanaExpiry` / `EthereumNonce` / `BitcoinUtxo`) lives in
//!     on-chain wallet state, not caller-supplied auth payloads.
//!   - **Exact Complete Serialized Wire Size:**
//!     - Normal / Replacement / Cancellation: **`572 B`** (`94 B` smaller than Falcon-512's `666 B`)
//!     - Rollover / Rotation-Only: **`588 B`** (`78 B` smaller than Falcon-512's `666 B`)
//!   - **Machine-checked in Lean 4.19** (`research/stateful_auth/lean/SirWotsDualWindow.lean`, 0 `sorry`).

use crate::codec::{unrank_sirwots_29_25_302, SIRWOTS_CAP, SIRWOTS_L};
use crate::sha256::sol_sha256_slices;
use crate::wallet::{CTX_ID_LEN, ROOT_BUF_LEN, STEP_BUF_LEN};

pub const DW2_MAGIC: u8 = 0x57; // 'W'
pub const WINDOW_HEIGHT: u8 = 5;
pub const WINDOW_LEAVES: usize = 1 << (WINDOW_HEIGHT as usize); // 32
pub const ORDINARY_LEAVES: u8 = 31; // leaves 0..30 for payments/replacements
pub const ROTATION_ONLY_LEAF: u8 = 31; // reserved escape-hatch leaf (moves no funds!)

pub const FLAG_ROLLOVER: u8 = 0x01;
pub const FLAG_ROTATION_ONLY: u8 = 0x02;

/// Exact complete serialized wire authorization sizes:
/// `magic(1) + flags(1) + payment_slot(1) + leaf_idx(1) + target_window(8) + salt(16) + openings(464) + path(80)` = **572 B**
pub const DW2_WIRE_NORMAL_LEN: usize = 1 + 1 + 1 + 1 + 8 + 16 + SIRWOTS_L * 16 + (WINDOW_HEIGHT as usize) * 16; // 572 B
/// Rollover / Rotation-Only appends `future_root(16)` = **588 B**
pub const DW2_WIRE_ROLLOVER_LEN: usize = DW2_WIRE_NORMAL_LEN + 16; // 588 B

pub const DOMAIN_DW2_CHAIN: [u8; 4] = *b"MWC2";
pub const DOMAIN_DW2_MERKLE: [u8; 4] = *b"MWM2";
pub const DOMAIN_DW2_CHAL: [u8; 4] = *b"MWK2";
pub const DOMAIN_DW2_PAYLOAD: [u8; 4] = *b"MWP2";

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainMode {
    SolanaExpiry = 1,
    EthereumNonce = 2,
    BitcoinUtxo = 3,
}

/// On-chain mutable Dual-Window v2 wallet state.
/// `mode` is bound to the wallet configuration (cannot be altered by callers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualWindowState {
    pub mode: ChainMode,
    pub network_id: u32,
    pub account_id: [u8; 32],
    pub recovery_epoch: u32,
    pub cur_root: [u8; 16],
    pub next_root: [u8; 16],
    /// Tracks consumed `payment_slot` intent bits (`0..30`), NOT signing leaves!
    pub intent_bitmap: u32,
    /// One bit per ordinary signing leaf consumed in the current window.
    pub spent_leaf_bitmap: u32,
    pub window_id: u64,
    pub exec_nonce: u64,
}

/// Complete Dual-Window v2 authorization (`572 B` normal, `588 B` rollover/rotation-only).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DualWindowAuth {
    pub flags: u8,
    pub payment_slot: u8,
    pub leaf_idx: u8,
    pub target_window: u64,
    pub salt: [u8; 16],
    pub openings: [[u8; 16]; SIRWOTS_L],
    pub merkle_path: [[u8; 16]; WINDOW_HEIGHT as usize],
    /// Non-zero when `FLAG_ROLLOVER` or `FLAG_ROTATION_ONLY` is set.
    pub future_root: [u8; 16],
    /// Transaction-level fields bound inside `payload_hash`.
    pub exec_nonce: u64,
    pub expiry_slot: u64,
    pub action_hash: [u8; 32],
}

impl DualWindowAuth {
    pub fn has_future_root(&self) -> bool {
        (self.flags & (FLAG_ROLLOVER | FLAG_ROTATION_ONLY)) != 0
    }

    pub fn is_rollover(&self) -> bool {
        (self.flags & FLAG_ROLLOVER) != 0
    }

    pub fn is_rotation_only(&self) -> bool {
        (self.flags & FLAG_ROTATION_ONLY) != 0
    }

    /// Serialize the complete authorization bytes (`572 B` normal, `588 B` rollover/rotation-only).
    pub fn write_wire_bytes(&self, out: &mut [u8]) -> Result<usize, DualWindowError> {
        let needed = if self.has_future_root() {
            DW2_WIRE_ROLLOVER_LEN
        } else {
            DW2_WIRE_NORMAL_LEN
        };
        if out.len() < needed {
            return Err(DualWindowError::InvalidWireFormat);
        }
        out[0] = DW2_MAGIC;
        out[1] = self.flags;
        out[2] = self.payment_slot;
        out[3] = self.leaf_idx;
        out[4..12].copy_from_slice(&self.target_window.to_be_bytes());
        out[12..28].copy_from_slice(&self.salt);
        let mut off = 28;
        for i in 0..SIRWOTS_L {
            out[off..off + 16].copy_from_slice(&self.openings[i]);
            off += 16;
        }
        for lvl in 0..(WINDOW_HEIGHT as usize) {
            out[off..off + 16].copy_from_slice(&self.merkle_path[lvl]);
            off += 16;
        }
        if self.has_future_root() {
            out[off..off + 16].copy_from_slice(&self.future_root);
            off += 16;
        }
        Ok(off)
    }

    /// Deserialize the complete authorization bytes (`572 B` or `588 B`).
    pub fn from_wire_bytes(
        bytes: &[u8],
        exec_nonce: u64,
        expiry_slot: u64,
        action_hash: [u8; 32],
    ) -> Result<Self, DualWindowError> {
        if bytes.len() < DW2_WIRE_NORMAL_LEN || bytes[0] != DW2_MAGIC {
            return Err(DualWindowError::InvalidWireFormat);
        }
        let flags = bytes[1];
        if (flags & !(FLAG_ROLLOVER | FLAG_ROTATION_ONLY)) != 0 {
            return Err(DualWindowError::InvalidWireFormat);
        }
        let has_fr = (flags & (FLAG_ROLLOVER | FLAG_ROTATION_ONLY)) != 0;
        let expected_len = if has_fr {
            DW2_WIRE_ROLLOVER_LEN
        } else {
            DW2_WIRE_NORMAL_LEN
        };
        if bytes.len() != expected_len {
            return Err(DualWindowError::InvalidWireFormat);
        }
        let payment_slot = bytes[2];
        let leaf_idx = bytes[3];
        let target_window = u64::from_be_bytes([
            bytes[4], bytes[5], bytes[6], bytes[7], bytes[8], bytes[9], bytes[10], bytes[11],
        ]);
        let mut salt = [0u8; 16];
        salt.copy_from_slice(&bytes[12..28]);
        let mut openings = [[0u8; 16]; SIRWOTS_L];
        let mut off = 28;
        for i in 0..SIRWOTS_L {
            openings[i].copy_from_slice(&bytes[off..off + 16]);
            off += 16;
        }
        let mut merkle_path = [[0u8; 16]; WINDOW_HEIGHT as usize];
        for lvl in 0..(WINDOW_HEIGHT as usize) {
            merkle_path[lvl].copy_from_slice(&bytes[off..off + 16]);
            off += 16;
        }
        let mut future_root = [0u8; 16];
        if has_fr {
            future_root.copy_from_slice(&bytes[off..off + 16]);
        }
        Ok(Self {
            flags,
            payment_slot,
            leaf_idx,
            target_window,
            salt,
            openings,
            merkle_path,
            future_root,
            exec_nonce,
            expiry_slot,
            action_hash,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DualWindowError {
    InvalidWireFormat,
    InvalidLeafIndex,
    InvalidPaymentSlot,
    StaleWindow,
    WindowTooFarAhead,
    IntentSlotAlreadySpent,
    LeafAlreadySpent,
    MissingFutureRoot,
    FutureRootMismatch,
    InvalidRotationOnlyPayload,
    ExpiredAction,
    InvalidExecNonce,
    InvalidSignature,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DualWindowOutcome {
    pub window_id: u64,
    pub payment_slot: u8,
    pub leaf_idx: u8,
    pub rolled_over: bool,
    pub rotation_only: bool,
    pub new_exec_nonce: u64,
}

/// Full 64-bit `window_id` context block (64 B exact, zero 32-bit truncation!):
/// `domain(4) || network_id(4 BE) || account_id(32) || recovery_epoch(4 BE) || window_id(8 BE) || leaf_idx(4 BE) || pad(8)`
pub fn build_dw2_context_64(
    domain: [u8; 4],
    network_id: u32,
    account_id: &[u8; 32],
    recovery_epoch: u32,
    window_id: u64,
    leaf_idx: u8,
) -> [u8; 64] {
    let mut ctx = [0u8; 64];
    ctx[0..4].copy_from_slice(&domain);
    ctx[4..8].copy_from_slice(&network_id.to_be_bytes());
    ctx[8..40].copy_from_slice(account_id);
    ctx[40..44].copy_from_slice(&recovery_epoch.to_be_bytes());
    ctx[44..52].copy_from_slice(&window_id.to_be_bytes());
    ctx[52..56].copy_from_slice(&(leaf_idx as u32).to_be_bytes());
    ctx
}

/// Canonical 79-byte payload digest binding wallet mode, flags, `payment_slot`, 64-bit `target_window`,
/// `future_root`, `exec_nonce`, `expiry_slot`, and `action_hash`.
pub fn compute_dw2_payload_hash(
    mode: ChainMode,
    flags: u8,
    payment_slot: u8,
    target_window: u64,
    future_root: &[u8; 16],
    exec_nonce: u64,
    expiry_slot: u64,
    action_hash: &[u8; 32],
) -> [u8; 32] {
    let mut buf = [0u8; 79];
    buf[0..4].copy_from_slice(&DOMAIN_DW2_PAYLOAD);
    buf[4] = mode as u8;
    buf[5] = flags;
    buf[6] = payment_slot;
    buf[7..15].copy_from_slice(&target_window.to_be_bytes());
    buf[15..31].copy_from_slice(future_root);
    buf[31..39].copy_from_slice(&exec_nonce.to_be_bytes());
    buf[39..47].copy_from_slice(&expiry_slot.to_be_bytes());
    buf[47..79].copy_from_slice(action_hash);
    sol_sha256_slices(&[&buf])
}

#[inline]
fn hash_dw2_merkle_node(
    network_id: u32,
    account_id: &[u8; 32],
    recovery_epoch: u32,
    window_id: u64,
    lvl: u16,
    pos: u32,
    left: &[u8; 16],
    right: &[u8; 16],
) -> [u8; 16] {
    let mut buf = [0u8; 90];
    buf[0..4].copy_from_slice(&DOMAIN_DW2_MERKLE);
    buf[4..8].copy_from_slice(&network_id.to_be_bytes());
    buf[8..40].copy_from_slice(account_id);
    buf[40..44].copy_from_slice(&recovery_epoch.to_be_bytes());
    buf[44..52].copy_from_slice(&window_id.to_be_bytes());
    buf[52..54].copy_from_slice(&lvl.to_be_bytes());
    buf[54..58].copy_from_slice(&pos.to_be_bytes());
    buf[58..74].copy_from_slice(left);
    buf[74..90].copy_from_slice(right);
    let full = sol_sha256_slices(&[&buf]);
    let mut out = [0u8; 16];
    out.copy_from_slice(&full[0..16]);
    out
}

/// Pure stateless DW2 signature verification (`sol_sha256` only, bit-exact with Go `VerifyDW2`).
pub fn verify_dw2_sig(
    mode: ChainMode,
    network_id: u32,
    account_id: &[u8; 32],
    recovery_epoch: u32,
    tree_root: &[u8; 16],
    auth: &DualWindowAuth,
) -> Result<(), DualWindowError> {
    if auth.leaf_idx >= (WINDOW_LEAVES as u8) {
        return Err(DualWindowError::InvalidLeafIndex);
    }
    let payload_hash = compute_dw2_payload_hash(
        mode,
        auth.flags,
        auth.payment_slot,
        auth.target_window,
        &auth.future_root,
        auth.exec_nonce,
        auth.expiry_slot,
        &auth.action_hash,
    );

    let chal_ctx = build_dw2_context_64(
        DOMAIN_DW2_CHAL,
        network_id,
        account_id,
        recovery_epoch,
        auth.target_window,
        auth.leaf_idx,
    );
    let mut chal_buf = [0u8; 128];
    chal_buf[0..64].copy_from_slice(&chal_ctx);
    chal_buf[64..80].copy_from_slice(tree_root);
    chal_buf[80..96].copy_from_slice(&auth.salt);
    chal_buf[96..128].copy_from_slice(&payload_hash);
    let chal_full = sol_sha256_slices(&[&chal_buf]);
    let mut digest16 = [0u8; 16];
    digest16.copy_from_slice(&chal_full[0..16]);

    let digits = unrank_sirwots_29_25_302(&digest16);

    let chain_ctx = build_dw2_context_64(
        DOMAIN_DW2_CHAIN,
        network_id,
        account_id,
        recovery_epoch,
        auth.target_window,
        auth.leaf_idx,
    );
    let ctx_id = sol_sha256_slices(&[&chain_ctx]);

    let mut root_buf = [0u8; ROOT_BUF_LEN];
    root_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_id);
    let mut step_buf = [0u8; STEP_BUF_LEN];
    step_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_id);

    for i in 0..SIRWOTS_L {
        let d = digits[i];
        let start_step = (SIRWOTS_CAP as u8) - d;
        step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN].copy_from_slice(&auth.openings[i]);
        crate::sha256::sol_sha256_chain_52_inplace(
            &mut step_buf,
            i as u8,
            start_step,
            SIRWOTS_CAP as u8,
        );
        let ep_off = CTX_ID_LEN + i * 16;
        root_buf[ep_off..ep_off + 16].copy_from_slice(&step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN]);
    }

    let leaf_full = sol_sha256_slices(&[&root_buf]);
    let mut cur = [0u8; 16];
    cur.copy_from_slice(&leaf_full[0..16]);

    let mut idx = auth.leaf_idx as u32;
    for lvl in 0..(WINDOW_HEIGHT as usize) {
        let sib = &auth.merkle_path[lvl];
        let pos = idx >> 1;
        cur = if (idx & 1) == 0 {
            hash_dw2_merkle_node(
                network_id,
                account_id,
                recovery_epoch,
                auth.target_window,
                lvl as u16,
                pos,
                &cur,
                sib,
            )
        } else {
            hash_dw2_merkle_node(
                network_id,
                account_id,
                recovery_epoch,
                auth.target_window,
                lvl as u16,
                pos,
                sib,
                &cur,
            )
        };
        idx >>= 1;
    }

    if cur != *tree_root {
        return Err(DualWindowError::InvalidSignature);
    }
    Ok(())
}

impl DualWindowState {
    pub fn new(
        mode: ChainMode,
        network_id: u32,
        account_id: [u8; 32],
        recovery_epoch: u32,
        cur_root: [u8; 16],
        next_root: [u8; 16],
    ) -> Self {
        Self {
            mode,
            network_id,
            account_id,
            recovery_epoch,
            cur_root,
            next_root,
            intent_bitmap: 0,
            spent_leaf_bitmap: 0,
            window_id: 0,
            exec_nonce: 0,
        }
    }

    /// Verify and apply a Dual-Window v2 authorization.
    /// - Consumes `intent_bitmap` bit for `payment_slot` (enabling replacement/cancellation with fresh leaves!).
    /// - Records the signing leaf independently of the payment slot after verification succeeds.
    /// - Supports reserved leaf 31 (`FLAG_ROTATION_ONLY`) escape hatch (moves no funds, advances window).
    /// - Supports idempotent concurrent rollover (`target_window == window_id && is_rollover && future_root == next_root`).
    pub fn authorize_and_apply(
        &mut self,
        auth: &DualWindowAuth,
        current_slot: u64,
    ) -> Result<DualWindowOutcome, DualWindowError> {
        if auth.leaf_idx >= (WINDOW_LEAVES as u8) {
            return Err(DualWindowError::InvalidLeafIndex);
        }

        // Case 1: Reserved leaf 31 rotation-only escape hatch (moves NO funds, advances current window -> next!)
        if auth.is_rotation_only() {
            if auth.leaf_idx != ROTATION_ONLY_LEAF
                || auth.payment_slot != ROTATION_ONLY_LEAF
                || auth.action_hash != [0u8; 32]
                || auth.is_rollover()
            {
                return Err(DualWindowError::InvalidRotationOnlyPayload);
            }
            if auth.future_root == [0u8; 16] {
                return Err(DualWindowError::MissingFutureRoot);
            }
            if auth.target_window < self.window_id {
                return Err(DualWindowError::StaleWindow);
            }
            if auth.target_window != self.window_id {
                return Err(DualWindowError::WindowTooFarAhead);
            }
            if self.mode == ChainMode::SolanaExpiry && current_slot > auth.expiry_slot {
                return Err(DualWindowError::ExpiredAction);
            }
            verify_dw2_sig(
                self.mode,
                self.network_id,
                &self.account_id,
                self.recovery_epoch,
                &self.cur_root,
                auth,
            )?;
            self.cur_root = self.next_root;
            self.next_root = auth.future_root;
            self.window_id = self.window_id.saturating_add(1);
            self.intent_bitmap = 0;
            self.spent_leaf_bitmap = 0;
            return Ok(DualWindowOutcome {
                window_id: self.window_id,
                payment_slot: ROTATION_ONLY_LEAF,
                leaf_idx: ROTATION_ONLY_LEAF,
                rolled_over: true,
                rotation_only: true,
                new_exec_nonce: self.exec_nonce,
            });
        }

        // Case 2: Ordinary payment / replacement / cancellation (leaves 0..30, payment_slots 0..30)
        if auth.leaf_idx >= ORDINARY_LEAVES {
            return Err(DualWindowError::InvalidLeafIndex);
        }
        if auth.payment_slot >= ORDINARY_LEAVES {
            return Err(DualWindowError::InvalidPaymentSlot);
        }

        match self.mode {
            ChainMode::SolanaExpiry => {
                if current_slot > auth.expiry_slot {
                    return Err(DualWindowError::ExpiredAction);
                }
            }
            ChainMode::EthereumNonce => {
                if auth.exec_nonce != self.exec_nonce {
                    return Err(DualWindowError::InvalidExecNonce);
                }
            }
            ChainMode::BitcoinUtxo => {
                if auth.target_window != self.window_id {
                    return Err(DualWindowError::StaleWindow);
                }
            }
        }

        let (target_root, do_rollover) = if auth.target_window == self.window_id {
            if (self.intent_bitmap & (1u32 << auth.payment_slot)) != 0 {
                return Err(DualWindowError::IntentSlotAlreadySpent);
            }
            if (self.spent_leaf_bitmap & (1u32 << auth.leaf_idx)) != 0 {
                return Err(DualWindowError::LeafAlreadySpent);
            }
            if auth.is_rollover() && auth.future_root != self.next_root {
                return Err(DualWindowError::FutureRootMismatch);
            }
            (self.cur_root, false)
        } else if auth.target_window == self.window_id.saturating_add(1) {
            if !auth.is_rollover() || auth.future_root == [0u8; 16] {
                return Err(DualWindowError::MissingFutureRoot);
            }
            (self.next_root, true)
        } else if auth.target_window < self.window_id {
            return Err(DualWindowError::StaleWindow);
        } else {
            return Err(DualWindowError::WindowTooFarAhead);
        };

        verify_dw2_sig(
            self.mode,
            self.network_id,
            &self.account_id,
            self.recovery_epoch,
            &target_root,
            auth,
        )?;

        if do_rollover {
            self.cur_root = self.next_root;
            self.next_root = auth.future_root;
            self.window_id = auth.target_window;
            self.intent_bitmap = 1u32 << auth.payment_slot;
            self.spent_leaf_bitmap = 1u32 << auth.leaf_idx;
        } else {
            self.intent_bitmap |= 1u32 << auth.payment_slot;
            self.spent_leaf_bitmap |= 1u32 << auth.leaf_idx;
        }
        if self.mode == ChainMode::EthereumNonce {
            self.exec_nonce = self.exec_nonce.saturating_add(1);
        }

        Ok(DualWindowOutcome {
            window_id: self.window_id,
            payment_slot: auth.payment_slot,
            leaf_idx: auth.leaf_idx,
            rolled_over: do_rollover,
            rotation_only: false,
            new_exec_nonce: self.exec_nonce,
        })
    }
}

#[cfg(not(feature = "solana-sbf"))]
pub mod signer {
    //! Signer-owned durable Dual-Window v2 signer (`sign_payment`, `replace_payment`, `retry_payment`,
    //! `sign_rotation_only`) with NIST SP 800-208 2-phase crash-safe journal & Verify-After-Sign!

    extern crate std;
    use std::collections::BTreeMap;
    use std::fs::{self, File};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::vec::Vec;

    use super::*;
    use crate::sha256::sha256_slices_ref;

    fn hmac_sha256_ref(key: &[u8; 32], parts: &[&[u8]]) -> [u8; 32] {
        let mut ipad = [0x36u8; 64];
        let mut opad = [0x5cu8; 64];
        for i in 0..32 {
            ipad[i] ^= key[i];
            opad[i] ^= key[i];
        }
        let mut inner_slices: [&[u8]; 8] = [&[]; 8];
        inner_slices[0] = &ipad;
        let count = parts.len().min(7);
        for i in 0..count {
            inner_slices[1 + i] = parts[i];
        }
        let inner = sha256_slices_ref(&inner_slices[..1 + count]);
        sha256_slices_ref(&[&opad, &inner])
    }

    fn hash_merkle_ref(
        network_id: u32,
        account_id: &[u8; 32],
        recovery_epoch: u32,
        window_id: u64,
        lvl: u16,
        pos: u32,
        left: &[u8; 16],
        right: &[u8; 16],
    ) -> [u8; 16] {
        let mut buf = [0u8; 90];
        buf[0..4].copy_from_slice(&DOMAIN_DW2_MERKLE);
        buf[4..8].copy_from_slice(&network_id.to_be_bytes());
        buf[8..40].copy_from_slice(account_id);
        buf[40..44].copy_from_slice(&recovery_epoch.to_be_bytes());
        buf[44..52].copy_from_slice(&window_id.to_be_bytes());
        buf[52..54].copy_from_slice(&lvl.to_be_bytes());
        buf[54..58].copy_from_slice(&pos.to_be_bytes());
        buf[58..74].copy_from_slice(left);
        buf[74..90].copy_from_slice(right);
        let full = sha256_slices_ref(&[&buf]);
        let mut out = [0u8; 16];
        out.copy_from_slice(&full[0..16]);
        out
    }

    pub struct WindowTree {
        pub window_id: u64,
        pub root: [u8; 16],
        levels: [[[u8; 16]; WINDOW_LEAVES]; (WINDOW_HEIGHT as usize) + 1],
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct CachedPaymentRecord {
        pub window_id: u64,
        pub payment_slot: u8,
        pub leaf_idx: u8,
        pub exec_nonce: u64,
        pub expiry_slot: u64,
        pub action_hash: [u8; 32],
        pub wire_bytes: Vec<u8>,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum SignerError {
        WindowLeavesExhausted,
        InvalidPaymentSlot,
        NotFoundInJournal,
        RotationLeafAlreadyUsed,
        IoError,
    }

    /// Result of comparing a journal with the finalized active window.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ReconcileStatus {
        InSync,
        StaleBackupSealed {
            onchain_window_id: u64,
            sealed_leaves_mask: u32,
            recommended_next_window: u64,
        },
    }

    /// Durable file-backed signer journal surviving process crashes and restarts.
    /// Records every leaf reservation (`used_leaves_mask`) to disk BEFORE signing, and caches the
    /// exact released authorization bytes for idempotent retries!
    pub struct DurableDualWindowSigner {
        pub mode: ChainMode,
        pub master_seed: [u8; 32],
        pub network_id: u32,
        pub account_id: [u8; 32],
        pub recovery_epoch: u32,
        journal_path: PathBuf,
        /// Per-window bitmask of permanently burned one-time leaves (`0..31`).
        used_leaves: BTreeMap<u64, u32>,
        /// Latest persisted authorization per `(window_id, payment_slot)` for exact retries.
        cached: BTreeMap<(u64, u8), CachedPaymentRecord>,
    }

    impl DurableDualWindowSigner {
        pub fn open(
            mode: ChainMode,
            master_seed: [u8; 32],
            network_id: u32,
            account_id: [u8; 32],
            recovery_epoch: u32,
            journal_path: impl AsRef<Path>,
        ) -> Result<Self, SignerError> {
            let path = journal_path.as_ref().to_path_buf();
            let mut s = Self {
                mode,
                master_seed,
                network_id,
                account_id,
                recovery_epoch,
                journal_path: path,
                used_leaves: BTreeMap::new(),
                cached: BTreeMap::new(),
            };
            if s.journal_path.exists() {
                s.load_journal()?;
            }
            Ok(s)
        }

        /// Seal ordinary leaves when finalized state shows reservations missing from the journal.
        /// Unlanded authorizations are visible only to the original journal.
        pub fn reconcile_with_onchain(
            &mut self,
            window_id: u64,
            spent_leaf_bitmap: u32,
        ) -> Result<ReconcileStatus, SignerError> {
            let local = self.used_leaves_mask(window_id);
            let latest = self.used_leaves.keys().next_back().copied().unwrap_or(0);
            if spent_leaf_bitmap & !local == 0 && window_id <= latest {
                return Ok(ReconcileStatus::InSync);
            }
            let sealed = local | ((1u32 << ORDINARY_LEAVES) - 1);
            self.used_leaves.insert(window_id, sealed);
            if let Err(err) = self.flush_journal() {
                // A retry must attempt the write again before reporting success.
                if local == 0 {
                    self.used_leaves.remove(&window_id);
                } else {
                    self.used_leaves.insert(window_id, local);
                }
                return Err(err);
            }
            Ok(ReconcileStatus::StaleBackupSealed {
                onchain_window_id: window_id,
                sealed_leaves_mask: sealed,
                recommended_next_window: window_id.saturating_add(1),
            })
        }

        fn flush_journal(&self) -> Result<(), SignerError> {
            let mut buf = Vec::new();
            buf.extend_from_slice(b"DWJ2");
            buf.extend_from_slice(&(self.used_leaves.len() as u32).to_be_bytes());
            for (&win, &mask) in &self.used_leaves {
                buf.extend_from_slice(&win.to_be_bytes());
                buf.extend_from_slice(&mask.to_be_bytes());
            }
            buf.extend_from_slice(&(self.cached.len() as u32).to_be_bytes());
            for rec in self.cached.values() {
                buf.extend_from_slice(&rec.window_id.to_be_bytes());
                buf.push(rec.payment_slot);
                buf.push(rec.leaf_idx);
                buf.extend_from_slice(&rec.exec_nonce.to_be_bytes());
                buf.extend_from_slice(&rec.expiry_slot.to_be_bytes());
                buf.extend_from_slice(&rec.action_hash);
                buf.extend_from_slice(&(rec.wire_bytes.len() as u16).to_be_bytes());
                buf.extend_from_slice(&rec.wire_bytes);
            }
            let tmp = self.journal_path.with_extension("tmp");
            let mut f = File::create(&tmp).map_err(|_| SignerError::IoError)?;
            f.write_all(&buf).map_err(|_| SignerError::IoError)?;
            f.sync_all().map_err(|_| SignerError::IoError)?;
            drop(f);
            fs::rename(&tmp, &self.journal_path).map_err(|_| SignerError::IoError)?;
            if let Some(parent) = self.journal_path.parent() {
                if let Ok(dir) = File::open(parent) {
                    let _ = dir.sync_all();
                }
            }
            Ok(())
        }

        fn load_journal(&mut self) -> Result<(), SignerError> {
            let mut f = File::open(&self.journal_path).map_err(|_| SignerError::IoError)?;
            let mut buf = Vec::new();
            f.read_to_end(&mut buf).map_err(|_| SignerError::IoError)?;
            if buf.len() < 8 || &buf[0..4] != b"DWJ2" {
                return Err(SignerError::IoError);
            }
            let mut off = 4;
            let n_wins = u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as usize;
            off += 4;
            for _ in 0..n_wins {
                let win = u64::from_be_bytes(buf[off..off + 8].try_into().unwrap());
                let mask = u32::from_be_bytes(buf[off + 8..off + 12].try_into().unwrap());
                self.used_leaves.insert(win, mask);
                off += 12;
            }
            let n_cached = u32::from_be_bytes(buf[off..off + 4].try_into().unwrap()) as usize;
            off += 4;
            for _ in 0..n_cached {
                let window_id = u64::from_be_bytes(buf[off..off + 8].try_into().unwrap());
                let payment_slot = buf[off + 8];
                let leaf_idx = buf[off + 9];
                let exec_nonce = u64::from_be_bytes(buf[off + 10..off + 18].try_into().unwrap());
                let expiry_slot = u64::from_be_bytes(buf[off + 18..off + 26].try_into().unwrap());
                let mut action_hash = [0u8; 32];
                action_hash.copy_from_slice(&buf[off + 26..off + 58]);
                let wlen = u16::from_be_bytes([buf[off + 58], buf[off + 59]]) as usize;
                let wire_bytes = buf[off + 60..off + 60 + wlen].to_vec();
                off += 60 + wlen;
                self.cached.insert(
                    (window_id, payment_slot),
                    CachedPaymentRecord {
                        window_id,
                        payment_slot,
                        leaf_idx,
                        exec_nonce,
                        expiry_slot,
                        action_hash,
                        wire_bytes,
                    },
                );
            }
            Ok(())
        }

        /// Phase 1 (NIST SP 800-208): Durably burn the next unused ordinary leaf `0..30` BEFORE signing!
        fn reserve_ordinary_leaf(&mut self, window_id: u64) -> Result<u8, SignerError> {
            let mask = *self.used_leaves.get(&window_id).unwrap_or(&0);
            for leaf in 0..ORDINARY_LEAVES {
                if (mask & (1u32 << leaf)) == 0 {
                    self.used_leaves.insert(window_id, mask | (1u32 << leaf));
                    self.flush_journal()?; // Durably burned BEFORE any key material is used!
                    return Ok(leaf);
                }
            }
            Err(SignerError::WindowLeavesExhausted)
        }

        fn derive_leaf_keypair(&self, window_id: u64, leaf_idx: u8) -> ([[u8; 16]; SIRWOTS_L], [u8; 16]) {
            let ctx64 = build_dw2_context_64(
                DOMAIN_DW2_CHAIN,
                self.network_id,
                &self.account_id,
                self.recovery_epoch,
                window_id,
                leaf_idx,
            );
            let ctx_id = sha256_slices_ref(&[&ctx64]);
            let mut sk = [[0u8; 16]; SIRWOTS_L];
            let mut root_buf = [0u8; ROOT_BUF_LEN];
            root_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_id);
            let mut step_buf = [0u8; STEP_BUF_LEN];
            step_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_id);

            let mut sk_in = [0u8; 100];
            sk_in[0..32].copy_from_slice(&self.master_seed);
            sk_in[32..96].copy_from_slice(&ctx64);
            sk_in[96] = b'W';
            sk_in[97] = b'2';

            for i in 0..SIRWOTS_L {
                sk_in[98] = (i >> 8) as u8;
                sk_in[99] = (i & 0xff) as u8;
                let s_full = sha256_slices_ref(&[&sk_in]);
                sk[i].copy_from_slice(&s_full[0..16]);

                step_buf[CTX_ID_LEN..CTX_ID_LEN + 2].copy_from_slice(&(i as u16).to_be_bytes());
                step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN].copy_from_slice(&sk[i]);
                for step in 0..SIRWOTS_CAP {
                    step_buf[CTX_ID_LEN + 2..CTX_ID_LEN + 4]
                        .copy_from_slice(&(step as u16).to_be_bytes());
                    let h = sha256_slices_ref(&[&step_buf]);
                    step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN].copy_from_slice(&h[0..16]);
                }
                let ep_off = CTX_ID_LEN + i * 16;
                root_buf[ep_off..ep_off + 16]
                    .copy_from_slice(&step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN]);
            }
            let root_full = sha256_slices_ref(&[&root_buf]);
            let mut pk = [0u8; 16];
            pk.copy_from_slice(&root_full[0..16]);
            (sk, pk)
        }

        pub fn build_window(&self, window_id: u64) -> WindowTree {
            let mut levels = [[[0u8; 16]; WINDOW_LEAVES]; (WINDOW_HEIGHT as usize) + 1];
            for i in 0..WINDOW_LEAVES {
                let (_, pk) = self.derive_leaf_keypair(window_id, i as u8);
                levels[0][i] = pk;
            }
            for lvl in 0..(WINDOW_HEIGHT as usize) {
                let n_parent = WINDOW_LEAVES >> (lvl + 1);
                for p in 0..n_parent {
                    levels[lvl + 1][p] = hash_merkle_ref(
                        self.network_id,
                        &self.account_id,
                        self.recovery_epoch,
                        window_id,
                        lvl as u16,
                        p as u32,
                        &levels[lvl][2 * p],
                        &levels[lvl][2 * p + 1],
                    );
                }
            }
            let root = levels[WINDOW_HEIGHT as usize][0];
            WindowTree {
                window_id,
                root,
                levels,
            }
        }

        fn sign_leaf_internal(
            &mut self,
            tree: &WindowTree,
            leaf_idx: u8,
            payment_slot: u8,
            flags: u8,
            future_root: [u8; 16],
            exec_nonce: u64,
            expiry_slot: u64,
            action_hash: [u8; 32],
            opt_rand: [u8; 16],
        ) -> Result<DualWindowAuth, SignerError> {
            let mut pbuf = [0u8; 79];
            pbuf[0..4].copy_from_slice(&DOMAIN_DW2_PAYLOAD);
            pbuf[4] = self.mode as u8;
            pbuf[5] = flags;
            pbuf[6] = payment_slot;
            pbuf[7..15].copy_from_slice(&tree.window_id.to_be_bytes());
            pbuf[15..31].copy_from_slice(&future_root);
            pbuf[31..39].copy_from_slice(&exec_nonce.to_be_bytes());
            pbuf[39..47].copy_from_slice(&expiry_slot.to_be_bytes());
            pbuf[47..79].copy_from_slice(&action_hash);
            let payload_hash = sha256_slices_ref(&[&pbuf]);

            let (sk, _) = self.derive_leaf_keypair(tree.window_id, leaf_idx);
            let chain_ctx = build_dw2_context_64(
                DOMAIN_DW2_CHAIN,
                self.network_id,
                &self.account_id,
                self.recovery_epoch,
                tree.window_id,
                leaf_idx,
            );
            let salt_full = hmac_sha256_ref(
                &self.master_seed,
                &[b"MWS2", &opt_rand, &chain_ctx, &tree.root, &payload_hash],
            );
            let mut salt = [0u8; 16];
            salt.copy_from_slice(&salt_full[0..16]);

            let chal_ctx = build_dw2_context_64(
                DOMAIN_DW2_CHAL,
                self.network_id,
                &self.account_id,
                self.recovery_epoch,
                tree.window_id,
                leaf_idx,
            );
            let mut chal_buf = [0u8; 128];
            chal_buf[0..64].copy_from_slice(&chal_ctx);
            chal_buf[64..80].copy_from_slice(&tree.root);
            chal_buf[80..96].copy_from_slice(&salt);
            chal_buf[96..128].copy_from_slice(&payload_hash);
            let chal_full = sha256_slices_ref(&[&chal_buf]);
            let mut digest16 = [0u8; 16];
            digest16.copy_from_slice(&chal_full[0..16]);

            let digits = unrank_sirwots_29_25_302(&digest16);
            let ctx_id = sha256_slices_ref(&[&chain_ctx]);

            let mut openings = [[0u8; 16]; SIRWOTS_L];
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
                openings[i].copy_from_slice(&step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN]);
            }

            let mut merkle_path = [[0u8; 16]; WINDOW_HEIGHT as usize];
            let mut idx = leaf_idx as usize;
            for lvl in 0..(WINDOW_HEIGHT as usize) {
                merkle_path[lvl] = tree.levels[lvl][idx ^ 1];
                idx >>= 1;
            }

            let auth = DualWindowAuth {
                flags,
                payment_slot,
                leaf_idx,
                target_window: tree.window_id,
                salt,
                openings,
                merkle_path,
                future_root,
                exec_nonce,
                expiry_slot,
                action_hash,
            };

            // Mandatory Verify-After-Sign (defeats fault-injection!)
            assert!(
                verify_dw2_sig(
                    self.mode,
                    self.network_id,
                    &self.account_id,
                    self.recovery_epoch,
                    &tree.root,
                    &auth,
                )
                .is_ok(),
                "verify-after-sign fault detected!"
            );

            // Phase 2: Persist exact signed wire bytes BEFORE releasing to caller!
            let mut wire = vec![0u8; DW2_WIRE_ROLLOVER_LEN];
            let wlen = auth.write_wire_bytes(&mut wire).unwrap();
            wire.truncate(wlen);
            self.cached.insert(
                (tree.window_id, payment_slot),
                CachedPaymentRecord {
                    window_id: tree.window_id,
                    payment_slot,
                    leaf_idx,
                    exec_nonce,
                    expiry_slot,
                    action_hash,
                    wire_bytes: wire,
                },
            );
            self.flush_journal()?;
            Ok(auth)
        }

        /// High-level API: Sign a brand-new payment (allocates next unused leaf `0..30`,
        /// sets `payment_slot = leaf_idx`, durably burns BEFORE signing, caches BEFORE returning).
        pub fn sign_payment(
            &mut self,
            tree: &WindowTree,
            is_rollover: bool,
            future_root: [u8; 16],
            exec_nonce: u64,
            expiry_slot: u64,
            action_hash: [u8; 32],
            opt_rand: [u8; 16],
        ) -> Result<DualWindowAuth, SignerError> {
            let leaf_idx = self.reserve_ordinary_leaf(tree.window_id)?;
            let flags = if is_rollover { FLAG_ROLLOVER } else { 0 };
            self.sign_leaf_internal(
                tree,
                leaf_idx,
                leaf_idx, // default: payment_slot = leaf_idx
                flags,
                future_root,
                exec_nonce,
                expiry_slot,
                action_hash,
                opt_rand,
            )
        }

        /// High-level API: Replace or cancel an existing `payment_slot` using a **FRESH** one-time leaf!
        pub fn replace_payment(
            &mut self,
            tree: &WindowTree,
            payment_slot: u8,
            is_rollover: bool,
            future_root: [u8; 16],
            exec_nonce: u64,
            expiry_slot: u64,
            new_action_hash: [u8; 32],
            opt_rand: [u8; 16],
        ) -> Result<DualWindowAuth, SignerError> {
            if payment_slot >= ORDINARY_LEAVES {
                return Err(SignerError::InvalidPaymentSlot);
            }
            let fresh_leaf = self.reserve_ordinary_leaf(tree.window_id)?;
            let flags = if is_rollover { FLAG_ROLLOVER } else { 0 };
            self.sign_leaf_internal(
                tree,
                fresh_leaf,
                payment_slot, // SAME payment_slot -> at most ONE version can land!
                flags,
                future_root,
                exec_nonce,
                expiry_slot,
                new_action_hash,
                opt_rand,
            )
        }

        /// High-level API: Exact idempotent retry returning persisted bytes after restart (zero key use!).
        pub fn retry_payment(
            &self,
            window_id: u64,
            payment_slot: u8,
        ) -> Result<DualWindowAuth, SignerError> {
            let rec = self
                .cached
                .get(&(window_id, payment_slot))
                .ok_or(SignerError::NotFoundInJournal)?;
            DualWindowAuth::from_wire_bytes(
                &rec.wire_bytes,
                rec.exec_nonce,
                rec.expiry_slot,
                rec.action_hash,
            )
            .map_err(|_| SignerError::IoError)
        }

        /// High-level API: Reserved leaf 31 rotation-only escape hatch (moves no funds, idempotent retry!).
        pub fn sign_rotation_only(
            &mut self,
            tree: &WindowTree,
            future_root: [u8; 16],
            expiry_slot: u64,
            opt_rand: [u8; 16],
        ) -> Result<DualWindowAuth, SignerError> {
            if let Some(rec) = self.cached.get(&(tree.window_id, ROTATION_ONLY_LEAF)) {
                return DualWindowAuth::from_wire_bytes(
                    &rec.wire_bytes,
                    rec.exec_nonce,
                    rec.expiry_slot,
                    rec.action_hash,
                )
                .map_err(|_| SignerError::IoError);
            }
            let mask = *self.used_leaves.get(&tree.window_id).unwrap_or(&0);
            if (mask & (1u32 << ROTATION_ONLY_LEAF)) != 0 {
                return Err(SignerError::RotationLeafAlreadyUsed);
            }
            self.used_leaves
                .insert(tree.window_id, mask | (1u32 << ROTATION_ONLY_LEAF));
            self.flush_journal()?;
            self.sign_leaf_internal(
                tree,
                ROTATION_ONLY_LEAF,
                ROTATION_ONLY_LEAF,
                FLAG_ROTATION_ONLY,
                future_root,
                0,
                expiry_slot,
                [0u8; 32],
                opt_rand,
            )
        }

        pub fn used_leaves_mask(&self, window_id: u64) -> u32 {
            *self.used_leaves.get(&window_id).unwrap_or(&0)
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::signer::DurableDualWindowSigner;
    use super::*;
    use crate::sha256::{read_cu_meter, reset_cu_meter};

    #[test]
    fn test_codex_acceptance_crash_restart_permutations_failed_cpi_and_rotation_escape() {
        let seed = [0x42u8; 32];
        let account = [0xAAu8; 32];
        let jpath = std::env::temp_dir().join("sirwots_dw2_acceptance_test.journal");
        let _ = std::fs::remove_file(&jpath);

        // 1. Open durable signer and sign Alice's original, Alice's replacement (same payment_slot!),
        //    and Bob's independent payment — NO caller-supplied leaf_idx!
        let (w0_root, w1_root, w2_root, alice_orig, alice_repl, bob_pay, rot_only, roll_pay) = {
            let mut signer =
                DurableDualWindowSigner::open(ChainMode::SolanaExpiry, seed, 101, account, 0, &jpath)
                    .unwrap();
            let w0 = signer.build_window(0);
            let w1 = signer.build_window(1);
            let w2 = signer.build_window(2);

            let alice_orig = signer
                .sign_payment(&w0, false, [0u8; 16], 0, 500, [0x11u8; 32], [0x01u8; 16])
                .unwrap();
            assert_eq!(alice_orig.leaf_idx, 0);
            assert_eq!(alice_orig.payment_slot, 0);

            // Replace Alice's payment (slot 0) using a FRESH one-time leaf (leaf 1)!
            let alice_repl = signer
                .replace_payment(&w0, 0, false, [0u8; 16], 0, 500, [0x22u8; 32], [0x02u8; 16])
                .unwrap();
            assert_eq!(alice_repl.leaf_idx, 1);
            assert_eq!(alice_repl.payment_slot, 0);

            // Independent payment to Bob (slot 2, leaf 2)
            let bob_pay = signer
                .sign_payment(&w0, false, [0u8; 16], 0, 500, [0x33u8; 32], [0x03u8; 16])
                .unwrap();
            assert_eq!(bob_pay.leaf_idx, 2);
            assert_eq!(bob_pay.payment_slot, 2);

            // Reserved leaf 31 rotation-only escape hatch
            let rot_only = signer
                .sign_rotation_only(&w0, w2.root, 600, [0x04u8; 16])
                .unwrap();
            assert_eq!(rot_only.leaf_idx, ROTATION_ONLY_LEAF);

            // Rollover payment in window 1 committing w2.root
            let roll_pay = signer
                .sign_payment(&w1, true, w2.root, 0, 700, [0x44u8; 32], [0x05u8; 16])
                .unwrap();

            (w0.root, w1.root, w2.root, alice_orig, alice_repl, bob_pay, rot_only, roll_pay)
        }; // <-- simulated process crash / drop!

        // 2. Restart signer from disk & verify durable journal + exact retry + no leaf reuse!
        {
            let mut restarted =
                DurableDualWindowSigner::open(ChainMode::SolanaExpiry, seed, 101, account, 0, &jpath)
                    .unwrap();
            // Retry returns exact persisted replacement for slot 0 and Bob's payment for slot 2
            assert_eq!(restarted.retry_payment(0, 0).unwrap(), alice_repl);
            assert_eq!(restarted.retry_payment(0, 2).unwrap(), bob_pay);
            assert_eq!(restarted.retry_payment(0, ROTATION_ONLY_LEAF).unwrap(), rot_only);

            // Next allocated leaf in window 0 MUST be leaf 3 (never reuses 0, 1, 2, or 31!)
            let w0 = restarted.build_window(0);
            let next_pay = restarted
                .sign_payment(&w0, false, [0u8; 16], 0, 500, [0x55u8; 32], [0x06u8; 16])
                .unwrap();
            assert_eq!(next_pay.leaf_idx, 3);
            assert_eq!(restarted.used_leaves_mask(0), (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 31));
        }
        let _ = std::fs::remove_file(&jpath);

        // 3. Measure exact complete serialized wire sizes & Agave CUs + dump Rust<->Go interop digests
        let mut wire_norm = [0u8; DW2_WIRE_NORMAL_LEN];
        let mut wire_repl = [0u8; DW2_WIRE_NORMAL_LEN];
        let mut wire_roll = [0u8; DW2_WIRE_ROLLOVER_LEN];
        assert_eq!(alice_orig.write_wire_bytes(&mut wire_norm).unwrap(), 572);
        assert_eq!(alice_repl.write_wire_bytes(&mut wire_repl).unwrap(), 572);
        assert_eq!(roll_pay.write_wire_bytes(&mut wire_roll).unwrap(), 588);

        let sha_norm = crate::sha256::sha256_slices_ref(&[&wire_norm]);
        let sha_repl = crate::sha256::sha256_slices_ref(&[&wire_repl]);
        let sha_roll = crate::sha256::sha256_slices_ref(&[&wire_roll]);
        println!(
            "[DW2 RUST<->GO VECTORS] w0_root={:02x?} norm572_sha={:02x?} repl572_sha={:02x?} roll588_sha={:02x?}",
            w0_root, sha_norm, sha_repl, sha_roll
        );

        // 4. Test ALL delivery permutations (Original-first, Replacement-first, Bob-first, Failed CPI rollback!)
        let orders: [[u8; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for (oi, perm) in orders.iter().enumerate() {
            let mut state = DualWindowState::new(
                ChainMode::SolanaExpiry,
                101,
                account,
                0,
                w0_root,
                w1_root,
            );
            let mut alice_bal: u64 = 1000;
            let mut bob_bal: u64 = 0;
            let mut alice_slot0_executed = 0u32;

            // Simulate a failed CPI on the very first attempt: Solana rolls back `state` completely!
            if oi == 0 {
                let snapshot = state;
                reset_cu_meter();
                let _ = state.authorize_and_apply(&alice_orig, 100).unwrap();
                let (calls, bytes, cus) = read_cu_meter();
                println!(
                    "[DW2 SOLANA CU METER] complete_wire={} B (rollover={} B) | sol_sha256: {} calls, {} bytes, {} CUs",
                    DW2_WIRE_NORMAL_LEN, DW2_WIRE_ROLLOVER_LEN, calls, bytes, cus
                );
                // CPI fails -> Solana atomically rolls back wallet state!
                state = snapshot;
                assert_eq!(state.intent_bitmap, 0);
            }

            for &tx_id in perm {
                match tx_id {
                    0 => match state.authorize_and_apply(&alice_orig, 100) {
                        Ok(_) => {
                            alice_bal -= 100;
                            alice_slot0_executed += 1;
                        }
                        Err(DualWindowError::IntentSlotAlreadySpent) => {}
                        Err(e) => panic!("unexpected err on alice_orig: {:?}", e),
                    },
                    1 => match state.authorize_and_apply(&alice_repl, 100) {
                        Ok(_) => {
                            alice_bal -= 150;
                            alice_slot0_executed += 1;
                        }
                        Err(DualWindowError::IntentSlotAlreadySpent) => {}
                        Err(e) => panic!("unexpected err on alice_repl: {:?}", e),
                    },
                    2 => {
                        state.authorize_and_apply(&bob_pay, 100).expect("Bob must always succeed independently!");
                        alice_bal -= 200;
                        bob_bal += 200;
                    }
                    _ => unreachable!(),
                }
            }

            // In EVERY permutation: exactly ONE of Alice's slot-0 versions executed, and Bob ALWAYS succeeded!
            assert_eq!(alice_slot0_executed, 1);
            assert_eq!(bob_bal, 200);
            assert!(alice_bal == 700 || alice_bal == 650);
            assert_eq!(state.intent_bitmap, (1 << 0) | (1 << 2));

            // 5. Test both rollover paths: (a) reserved leaf 31 rotation-only escape, (b) rollover payment!
            let mut esc_state = state;
            let esc_out = esc_state.authorize_and_apply(&rot_only, 101).expect("rotation-only leaf 31 ok");
            assert!(esc_out.rotation_only && esc_out.rolled_over);
            assert_eq!(esc_state.window_id, 1);
            assert_eq!(esc_state.cur_root, w1_root);
            assert_eq!(esc_state.next_root, w2_root);
            assert_eq!(esc_state.intent_bitmap, 0);

            let mut roll_state = state;
            let roll_out = roll_state.authorize_and_apply(&roll_pay, 101).expect("rollover payment ok");
            assert!(roll_out.rolled_over && !roll_out.rotation_only);
            assert_eq!(roll_state.window_id, 1);
            assert_eq!(roll_state.intent_bitmap, 1 << 0);
        }
    }
}
