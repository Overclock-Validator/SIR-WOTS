//! Deployable Zero-Dependency Solana sBPF Program Layer (`entrypoint` + `sol_invoke_signed_c` CPI).
//!
//! Compiles to a tiny `no_std` `.so` binary with `cargo build-sbf --no-default-features --features solana-sbf`
//! using ONLY Solana's existing syscalls for hashing, PDA derivation, CPI, and the clock.
//!
//! Complete `MCA2` CPI Intent Binding (closes authorization-binding & privilege-separation invariants):
//!   - Hashes: `"MCA2" || amount(8 BE) || target_program_id(32) || n_accts(1) || [pubkey(32) || req_writable(1) || req_signer(1)]* || cpi_data`
//!   - Validates requested privileges against available outer privileges:
//!       * `req_writable => avail_writable`
//!       * `req_signer   => avail_signer || (pubkey == derived_vault)`
//!   - Dispatches CPI using strictly the authenticated requested flags and vault seeds
//!     `[b"sirwots_wallet", state_account_pubkey, &[pda_bump]]`.

use crate::recovery::{XmssSirWotsRecoveryVerifier, XMSS_RECOVERY_PROOF_LEN};
use crate::sha256::sol_sha256_slices;
use crate::wallet::{
    SirWotsLane, SirWotsWalletAccount, WalletAction, WalletError, MAX_LANES, WALLET_MAGIC,
};
use crate::windowed::{ChainMode, DualWindowAuth, DualWindowError, DualWindowState, DW2_WIRE_NORMAL_LEN, DW2_WIRE_ROLLOVER_LEN};
use crate::wire::SIRWOTS_AUTH_LEN;

pub const DW2_ACCOUNT_LEN: usize = 136;
pub const DW2_ACCOUNT_MAGIC: [u8; 4] = *b"DW2W";
pub const IX_DW2_INIT: u8 = 4;
pub const IX_DW2_AUTHORIZE_EXECUTE: u8 = 5;
pub const IX_DW2_ROTATION_ONLY: u8 = 6;
pub const ERR_DW2_REJECTED: u64 = 13;
pub const ERR_INTENT_SLOT_SPENT: u64 = 14;
pub const ERR_LEAF_ALREADY_SPENT: u64 = 15;
pub const WALLET_HEADER_LEN: usize = 96;
pub const WALLET_SEED_PREFIX: &[u8] = b"sirwots_wallet";
pub const DOMAIN_MCA2: [u8; 4] = *b"MCA2";
pub const MAX_CPI_ACCOUNTS: usize = 16;

pub const IX_INITIALIZE: u8 = 0x00;
pub const IX_AUTHORIZE_AND_EXECUTE: u8 = 0x01;
pub const IX_RENEW_EXPIRED_LANE: u8 = 0x02;
pub const IX_RECOVER_WALLET: u8 = 0x03;

/// Error codes returned to the Solana runtime (0 = SUCCESS).
pub const ERR_INVALID_INSTRUCTION: u64 = 1;
pub const ERR_INVALID_ACCOUNT: u64 = 2;
pub const ERR_INVALID_MAGIC: u64 = 3;
pub const ERR_INVALID_LANE: u64 = 4;
pub const ERR_INVALID_WIRE: u64 = 5;
pub const ERR_INVALID_SIGNATURE: u64 = 6;
pub const ERR_EXPIRED_ACTION: u64 = 7;
pub const ERR_NOT_EXPIRED_YET: u64 = 8;
pub const ERR_SPENDING_LIMIT: u64 = 9;
pub const ERR_INVALID_RECOVERY: u64 = 10;
pub const ERR_CPI_FAILED: u64 = 11;
pub const ERR_PRIVILEGE_ESCALATION: u64 = 12;

impl WalletError {
    pub fn to_solana_code(self) -> u64 {
        match self {
            WalletError::InvalidMagic => ERR_INVALID_MAGIC,
            WalletError::InvalidLane => ERR_INVALID_LANE,
            WalletError::InvalidWireFormat => ERR_INVALID_WIRE,
            WalletError::InvalidSignature => ERR_INVALID_SIGNATURE,
            WalletError::ExpiredAction => ERR_EXPIRED_ACTION,
            WalletError::NotExpiredYet => ERR_NOT_EXPIRED_YET,
            WalletError::SpendingLimitExceeded => ERR_SPENDING_LIMIT,
            WalletError::InvalidRecoveryProof => ERR_INVALID_RECOVERY,
        }
    }
}

/// Ordered account record for `MCA2` CPI intent binding and dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpiAccountMeta {
    pub pubkey: [u8; 32],
    pub is_writable: bool,
    pub is_signer: bool,
}

/// Zero-copy binary serialization of `SirWotsWalletAccount` + PDA bump.
pub fn pack_wallet_account(
    wallet: &SirWotsWalletAccount,
    pda_bump: u8,
    dst: &mut [u8],
) -> Result<usize, u64> {
    let n = wallet.n_lanes as usize;
    let need = WALLET_HEADER_LEN + n * 24;
    if n == 0 || n > MAX_LANES || dst.len() < need {
        return Err(ERR_INVALID_ACCOUNT);
    }
    dst[0..4].copy_from_slice(&wallet.magic);
    dst[4] = wallet.version;
    dst[5] = wallet.n_lanes;
    dst[6] = pda_bump;
    dst[7] = 0;
    dst[8..12].copy_from_slice(&wallet.network_id.to_be_bytes());
    dst[12..44].copy_from_slice(&wallet.wallet_pda);
    dst[44..48].copy_from_slice(&wallet.recovery_epoch.to_be_bytes());
    dst[48..80].copy_from_slice(&wallet.recovery_root);
    dst[80..88].copy_from_slice(&wallet.spending_limit_lamports.to_be_bytes());
    dst[88..96].copy_from_slice(&wallet.spent_lamports.to_be_bytes());
    for i in 0..n {
        let off = WALLET_HEADER_LEN + i * 24;
        dst[off..off + 16].copy_from_slice(&wallet.lanes[i].pk_root);
        dst[off + 16..off + 24].copy_from_slice(&wallet.lanes[i].gen.to_be_bytes());
    }
    Ok(need)
}

/// Binary deserialization of `SirWotsWalletAccount` + PDA bump from on-chain account bytes.
pub fn unpack_wallet_account(src: &[u8]) -> Result<(SirWotsWalletAccount, u8), u64> {
    if src.len() < WALLET_HEADER_LEN {
        return Err(ERR_INVALID_ACCOUNT);
    }
    let mut magic = [0u8; 4];
    magic.copy_from_slice(&src[0..4]);
    if magic != WALLET_MAGIC {
        return Err(ERR_INVALID_MAGIC);
    }
    let version = src[4];
    let n_lanes = src[5];
    let pda_bump = src[6];
    let n = n_lanes as usize;
    if n == 0 || n > MAX_LANES || src.len() < WALLET_HEADER_LEN + n * 24 {
        return Err(ERR_INVALID_ACCOUNT);
    }
    let network_id = u32::from_be_bytes([src[8], src[9], src[10], src[11]]);
    let mut wallet_pda = [0u8; 32];
    wallet_pda.copy_from_slice(&src[12..44]);
    let recovery_epoch = u32::from_be_bytes([src[44], src[45], src[46], src[47]]);
    let mut recovery_root = [0u8; 32];
    recovery_root.copy_from_slice(&src[48..80]);
    let spending_limit_lamports = u64::from_be_bytes([
        src[80], src[81], src[82], src[83], src[84], src[85], src[86], src[87],
    ]);
    let spent_lamports = u64::from_be_bytes([
        src[88], src[89], src[90], src[91], src[92], src[93], src[94], src[95],
    ]);
    let mut lanes = [SirWotsLane { pk_root: [0u8; 16], gen: 0 }; MAX_LANES];
    for i in 0..n {
        let off = WALLET_HEADER_LEN + i * 24;
        lanes[i].pk_root.copy_from_slice(&src[off..off + 16]);
        lanes[i].gen = u64::from_be_bytes([
            src[off + 16],
            src[off + 17],
            src[off + 18],
            src[off + 19],
            src[off + 20],
            src[off + 21],
            src[off + 22],
            src[off + 23],
        ]);
    }
    Ok((
        SirWotsWalletAccount {
            magic,
            version,
            n_lanes,
            network_id,
            wallet_pda,
            recovery_epoch,
            recovery_root,
            spending_limit_lamports,
            spent_lamports,
            lanes,
        },
        pda_bump,
    ))
}

/// Abstract CPI executor (dispatches to `sol_invoke_signed_c` on Solana sBPF, or mock in host tests).
/// Receives the EXACT validated `requested_accounts` and vault PDA seed (the wallet state account address).
pub trait CpiDispatcher {
    fn invoke_signed_cpi(
        &mut self,
        target_program_id: &[u8; 32],
        requested_accounts: &[CpiAccountMeta],
        cpi_data: &[u8],
        authority_seed: &[u8; 32],
        pda_bump: u8,
    ) -> Result<(), u64>;
}

/// Compute canonical `MCA2` action hash binding declared amount, target program,
/// ordered account records (`pubkey(32) || is_writable(1) || is_signer(1)`), and instruction data.
pub fn compute_cpi_action_hash(
    amount_lamports: u64,
    cpi_program_id: &[u8; 32],
    requested_accounts: &[CpiAccountMeta],
    cpi_data: &[u8],
) -> Result<[u8; 32], u64> {
    if requested_accounts.len() > MAX_CPI_ACCOUNTS {
        return Err(ERR_INVALID_INSTRUCTION);
    }
    // Header (45 B) + up to 16 × 34 B (544 B) = 589 B contiguous stack prefix
    let mut prefix = [0u8; 45 + MAX_CPI_ACCOUNTS * 34];
    prefix[0..4].copy_from_slice(&DOMAIN_MCA2);
    prefix[4..12].copy_from_slice(&amount_lamports.to_be_bytes());
    prefix[12..44].copy_from_slice(cpi_program_id);
    prefix[44] = requested_accounts.len() as u8;
    let mut off = 45usize;
    for acct in requested_accounts {
        prefix[off..off + 32].copy_from_slice(&acct.pubkey);
        prefix[off + 32] = if acct.is_writable { 1 } else { 0 };
        prefix[off + 33] = if acct.is_signer { 1 } else { 0 };
        off += 34;
    }
    Ok(sol_sha256_slices(&[&prefix[..off], cpi_data]))
}

/// Core Solana instruction processor (shared identically by sBPF `entrypoint` and host tests!).
/// Available signer privileges include outer signers and the runtime-derived vault PDA.
pub fn process_instruction<C: CpiDispatcher>(
    wallet_pda_key: &[u8; 32],
    wallet_account_data: &mut [u8],
    available_cpi_accounts: &[CpiAccountMeta],
    current_slot: u64,
    instruction_data: &[u8],
    cpi: &mut C,
) -> Result<(), u64> {
    if instruction_data.is_empty() {
        return Err(ERR_INVALID_INSTRUCTION);
    }
    match instruction_data[0] {
        IX_INITIALIZE => {
            if instruction_data.len() < 47 {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            if wallet_account_data.len() >= 4 && (wallet_account_data[0..4] == WALLET_MAGIC || wallet_account_data[0..4] == DW2_ACCOUNT_MAGIC) {
                return Err(ERR_INVALID_ACCOUNT);
            }
            let bump = instruction_data[1];
            let network_id = u32::from_be_bytes([
                instruction_data[2],
                instruction_data[3],
                instruction_data[4],
                instruction_data[5],
            ]);
            let mut recovery_root = [0u8; 32];
            recovery_root.copy_from_slice(&instruction_data[6..38]);
            let limit = u64::from_be_bytes([
                instruction_data[38],
                instruction_data[39],
                instruction_data[40],
                instruction_data[41],
                instruction_data[42],
                instruction_data[43],
                instruction_data[44],
                instruction_data[45],
            ]);
            let n_lanes = instruction_data[46] as usize;
            if n_lanes == 0 || n_lanes > MAX_LANES || instruction_data.len() != 47 + n_lanes * 16 {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            let mut roots = [[0u8; 16]; MAX_LANES];
            for i in 0..n_lanes {
                let off = 47 + i * 16;
                roots[i].copy_from_slice(&instruction_data[off..off + 16]);
            }
            let wallet = SirWotsWalletAccount::init(
                network_id,
                *wallet_pda_key,
                recovery_root,
                limit,
                &roots[..n_lanes],
            )
            .map_err(|e| e.to_solana_code())?;
            pack_wallet_account(&wallet, bump, wallet_account_data)?;
            Ok(())
        }
        IX_AUTHORIZE_AND_EXECUTE => {
            // [0]=0x01 | [1..499]=auth_498 | [499..507]=expiry | [507..515]=amount | [515..547]=cpi_prog
            // | [547]=n_accts | [548..548+n_accts]=req_flags (bit0=writable, bit1=signer) | [548+n_accts..]=cpi_data
            if instruction_data.len() < 548 {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            let (mut wallet, bump) = unpack_wallet_account(wallet_account_data)?;
            if wallet.wallet_pda != *wallet_pda_key {
                return Err(ERR_INVALID_ACCOUNT);
            }
            let n_accts = instruction_data[547] as usize;
            if n_accts > MAX_CPI_ACCOUNTS
                || instruction_data.len() < 548 + n_accts
                || available_cpi_accounts.len() < n_accts
            {
                return Err(ERR_INVALID_INSTRUCTION);
            }

            // Build requested account list and validate requested <= available privileges!
            let mut req_accts = [CpiAccountMeta {
                pubkey: [0u8; 32],
                is_writable: false,
                is_signer: false,
            }; MAX_CPI_ACCOUNTS];
            for i in 0..n_accts {
                let fl = instruction_data[548 + i];
                if (fl & !0x03) != 0 {
                    return Err(ERR_INVALID_INSTRUCTION); // reject non-canonical flag bits
                }
                let req_w = (fl & 0x01) != 0;
                let req_s = (fl & 0x02) != 0;
                let avail = available_cpi_accounts[i];
                if req_w && !avail.is_writable {
                    return Err(ERR_PRIVILEGE_ESCALATION);
                }
                if req_s && !avail.is_signer {
                    return Err(ERR_PRIVILEGE_ESCALATION);
                }
                req_accts[i] = CpiAccountMeta {
                    pubkey: avail.pubkey,
                    is_writable: req_w,
                    is_signer: req_s,
                };
            }

            let raw_auth = &instruction_data[1..1 + SIRWOTS_AUTH_LEN];
            let expiry_slot = u64::from_be_bytes([
                instruction_data[499],
                instruction_data[500],
                instruction_data[501],
                instruction_data[502],
                instruction_data[503],
                instruction_data[504],
                instruction_data[505],
                instruction_data[506],
            ]);
            let amount_lamports = u64::from_be_bytes([
                instruction_data[507],
                instruction_data[508],
                instruction_data[509],
                instruction_data[510],
                instruction_data[511],
                instruction_data[512],
                instruction_data[513],
                instruction_data[514],
            ]);
            let mut cpi_prog = [0u8; 32];
            cpi_prog.copy_from_slice(&instruction_data[515..547]);
            let cpi_data = &instruction_data[548 + n_accts..];

            let action_hash =
                compute_cpi_action_hash(amount_lamports, &cpi_prog, &req_accts[..n_accts], cpi_data)?;
            let action = WalletAction {
                expiry_slot,
                amount_lamports,
                action_hash,
            };
            wallet
                .authorize_and_execute(raw_auth, &action, current_slot)
                .map_err(|e| e.to_solana_code())?;
            pack_wallet_account(&wallet, bump, wallet_account_data)?;
            // The vault authority is unique to this wallet state account.
            cpi.invoke_signed_cpi(
                &cpi_prog,
                &req_accts[..n_accts],
                cpi_data,
                wallet_pda_key,
                bump,
            )?;
            Ok(())
        }
        IX_RENEW_EXPIRED_LANE => {
            if instruction_data.len() != 1 + SIRWOTS_AUTH_LEN + 8 + 8 + 32 {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            let (mut wallet, bump) = unpack_wallet_account(wallet_account_data)?;
            if wallet.wallet_pda != *wallet_pda_key {
                return Err(ERR_INVALID_ACCOUNT);
            }
            let raw_auth = &instruction_data[1..1 + SIRWOTS_AUTH_LEN];
            let expiry_slot = u64::from_be_bytes([
                instruction_data[499],
                instruction_data[500],
                instruction_data[501],
                instruction_data[502],
                instruction_data[503],
                instruction_data[504],
                instruction_data[505],
                instruction_data[506],
            ]);
            let amount_lamports = u64::from_be_bytes([
                instruction_data[507],
                instruction_data[508],
                instruction_data[509],
                instruction_data[510],
                instruction_data[511],
                instruction_data[512],
                instruction_data[513],
                instruction_data[514],
            ]);
            let mut action_hash = [0u8; 32];
            action_hash.copy_from_slice(&instruction_data[515..547]);
            let action = WalletAction {
                expiry_slot,
                amount_lamports,
                action_hash,
            };
            wallet
                .renew_expired_lane(raw_auth, &action, current_slot)
                .map_err(|e| e.to_solana_code())?;
            pack_wallet_account(&wallet, bump, wallet_account_data)?;
            Ok(())
        }
        IX_RECOVER_WALLET => {
            let hdr = 1 + XMSS_RECOVERY_PROOF_LEN + 1;
            if instruction_data.len() < hdr {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            let (mut wallet, bump) = unpack_wallet_account(wallet_account_data)?;
            if wallet.wallet_pda != *wallet_pda_key {
                return Err(ERR_INVALID_ACCOUNT);
            }
            let proof = &instruction_data[1..1 + XMSS_RECOVERY_PROOF_LEN];
            let n_lanes = instruction_data[1 + XMSS_RECOVERY_PROOF_LEN] as usize;
            if n_lanes == 0 || n_lanes > MAX_LANES || instruction_data.len() != hdr + n_lanes * 16 {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            let mut new_roots = [[0u8; 16]; MAX_LANES];
            for i in 0..n_lanes {
                let off = hdr + i * 16;
                new_roots[i].copy_from_slice(&instruction_data[off..off + 16]);
            }
            let verifier = XmssSirWotsRecoveryVerifier {
                network_id: wallet.network_id,
                wallet_pda: wallet.wallet_pda,
                current_epoch: wallet.recovery_epoch,
            };
            wallet
                .recover_wallet(&verifier, proof, &new_roots[..n_lanes])
                .map_err(|e| e.to_solana_code())?;
            pack_wallet_account(&wallet, bump, wallet_account_data)?;
            Ok(())
        }
        IX_DW2_INIT => {
            // Layout: tag(1) + mode(1) + pda_bump(1) + network_id(4) + recovery_root(32) + cur_root(16) + next_root(16) = 71 B
            if instruction_data.len() != 71 || wallet_account_data.len() != DW2_ACCOUNT_LEN || wallet_account_data.iter().any(|&x| x != 0) {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            let mode = match instruction_data[1] {
                1 => ChainMode::SolanaExpiry,
                _ => return Err(ERR_INVALID_INSTRUCTION),
            };
            let pda_bump = instruction_data[2];
            let network_id = u32::from_be_bytes([
                instruction_data[3],
                instruction_data[4],
                instruction_data[5],
                instruction_data[6],
            ]);
            let mut recovery_root = [0u8; 32];
            recovery_root.copy_from_slice(&instruction_data[7..39]);
            let mut cur_root = [0u8; 16];
            cur_root.copy_from_slice(&instruction_data[39..55]);
            let mut next_root = [0u8; 16];
            next_root.copy_from_slice(&instruction_data[55..71]);
            let st = DualWindowState::new(mode, network_id, *wallet_pda_key, 0, cur_root, next_root);
            pack_dw2_account(&st, &recovery_root, pda_bump, wallet_account_data)?;
            Ok(())
        }
        IX_DW2_AUTHORIZE_EXECUTE => {
            // Layout: tag(1) + wire_len(2 BE) + wire(572|588) + expiry_slot(8) + amount(8) + cpi_prog(32) + n_accts(1) + req_flags[n] + cpi_data
            if instruction_data.len() < 3 {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            let wlen = u16::from_be_bytes([instruction_data[1], instruction_data[2]]) as usize;
            if wlen != DW2_WIRE_NORMAL_LEN && wlen != DW2_WIRE_ROLLOVER_LEN {
                return Err(ERR_INVALID_WIRE);
            }
            let meta_off = 3 + wlen;
            if instruction_data.len() < meta_off + 8 + 8 + 32 + 1 {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            let (mut st, recovery_root, bump) = unpack_dw2_account(wallet_account_data)?;
            if st.account_id != *wallet_pda_key {
                return Err(ERR_INVALID_ACCOUNT);
            }
            let expiry_slot = u64::from_be_bytes(
                instruction_data[meta_off..meta_off + 8].try_into().unwrap(),
            );
            let amount_lamports = u64::from_be_bytes(
                instruction_data[meta_off + 8..meta_off + 16].try_into().unwrap(),
            );
            let mut cpi_prog = [0u8; 32];
            cpi_prog.copy_from_slice(&instruction_data[meta_off + 16..meta_off + 48]);
            let n_accts = instruction_data[meta_off + 48] as usize;
            let flags_off = meta_off + 49;
            if n_accts > MAX_CPI_ACCOUNTS
                || available_cpi_accounts.len() < n_accts
                || instruction_data.len() < flags_off + n_accts
            {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            let mut req_accts = [CpiAccountMeta {
                pubkey: [0u8; 32],
                is_writable: false,
                is_signer: false,
            }; MAX_CPI_ACCOUNTS];
            for i in 0..n_accts {
                let f = instruction_data[flags_off + i];
                if (f & !0x03) != 0 {
                    return Err(ERR_INVALID_INSTRUCTION);
                }
                let req_w = (f & 0x01) != 0;
                let req_s = (f & 0x02) != 0;
                let avail = available_cpi_accounts[i];
                if req_w && !avail.is_writable {
                    return Err(ERR_PRIVILEGE_ESCALATION);
                }
                if req_s && !avail.is_signer {
                    return Err(ERR_PRIVILEGE_ESCALATION);
                }
                req_accts[i] = CpiAccountMeta {
                    pubkey: avail.pubkey,
                    is_writable: req_w,
                    is_signer: req_s,
                };
            }
            let cpi_data = &instruction_data[flags_off + n_accts..];
            let action_hash =
                compute_cpi_action_hash(amount_lamports, &cpi_prog, &req_accts[..n_accts], cpi_data)?;
            let auth = DualWindowAuth::from_wire_bytes(
                &instruction_data[3..3 + wlen],
                st.exec_nonce,
                expiry_slot,
                action_hash,
            )
            .map_err(|_| ERR_INVALID_WIRE)?;
            if auth.is_rotation_only() {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            st.authorize_and_apply(&auth, current_slot)
                .map_err(|e| match e {
                    DualWindowError::IntentSlotAlreadySpent => ERR_INTENT_SLOT_SPENT,
                    DualWindowError::LeafAlreadySpent => ERR_LEAF_ALREADY_SPENT,
                    _ => ERR_DW2_REJECTED,
                })?;
            pack_dw2_account(&st, &recovery_root, bump, wallet_account_data)?;
            cpi.invoke_signed_cpi(&cpi_prog, &req_accts[..n_accts], cpi_data, wallet_pda_key, bump)?;
            Ok(())
        }
        IX_DW2_ROTATION_ONLY => {
            // Layout: tag(1) + wire(588 B) + expiry_slot(8) = 597 B (reserved leaf 31, moves NO funds!)
            if instruction_data.len() != 1 + DW2_WIRE_ROLLOVER_LEN + 8 {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            let (mut st, recovery_root, bump) = unpack_dw2_account(wallet_account_data)?;
            if st.account_id != *wallet_pda_key {
                return Err(ERR_INVALID_ACCOUNT);
            }
            let expiry_slot = u64::from_be_bytes(
                instruction_data[1 + DW2_WIRE_ROLLOVER_LEN..1 + DW2_WIRE_ROLLOVER_LEN + 8]
                    .try_into()
                    .unwrap(),
            );
            let auth = DualWindowAuth::from_wire_bytes(
                &instruction_data[1..1 + DW2_WIRE_ROLLOVER_LEN],
                0,
                expiry_slot,
                [0u8; 32],
            )
            .map_err(|_| ERR_INVALID_WIRE)?;
            if !auth.is_rotation_only() {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            st.authorize_and_apply(&auth, current_slot)
                .map_err(|_| ERR_DW2_REJECTED)?;
            pack_dw2_account(&st, &recovery_root, bump, wallet_account_data)?;
            Ok(())
        }
        _ => Err(ERR_INVALID_INSTRUCTION),
    }
}

/// Zero-copy 136-byte serialization of a DW2 wallet account.
pub fn pack_dw2_account(
    st: &DualWindowState,
    recovery_root: &[u8; 32],
    pda_bump: u8,
    dst: &mut [u8],
) -> Result<usize, u64> {
    if dst.len() < DW2_ACCOUNT_LEN {
        return Err(ERR_INVALID_ACCOUNT);
    }
    dst[0..4].copy_from_slice(&DW2_ACCOUNT_MAGIC);
    dst[4] = 2; // DW2 version
    dst[5] = st.mode as u8;
    dst[6] = pda_bump;
    dst[7] = 0;
    dst[8..12].copy_from_slice(&st.network_id.to_be_bytes());
    dst[12..44].copy_from_slice(&st.account_id);
    dst[44..48].copy_from_slice(&st.recovery_epoch.to_be_bytes());
    dst[48..80].copy_from_slice(recovery_root);
    dst[80..96].copy_from_slice(&st.cur_root);
    dst[96..112].copy_from_slice(&st.next_root);
    dst[112..116].copy_from_slice(&st.intent_bitmap.to_be_bytes());
    dst[116..120].copy_from_slice(&st.spent_leaf_bitmap.to_be_bytes());
    dst[120..128].copy_from_slice(&st.window_id.to_be_bytes());
    dst[128..136].copy_from_slice(&st.exec_nonce.to_be_bytes());
    Ok(DW2_ACCOUNT_LEN)
}

/// Zero-copy 136-byte deserialization of a DW2 wallet account.
pub fn unpack_dw2_account(src: &[u8]) -> Result<(DualWindowState, [u8; 32], u8), u64> {
    if src.len() < DW2_ACCOUNT_LEN || src[0..4] != DW2_ACCOUNT_MAGIC {
        return Err(ERR_INVALID_MAGIC);
    }
    let mode = match src[5] {
        1 => ChainMode::SolanaExpiry,
        2 => ChainMode::EthereumNonce,
        3 => ChainMode::BitcoinUtxo,
        _ => return Err(ERR_INVALID_ACCOUNT),
    };
    let bump = src[6];
    let network_id = u32::from_be_bytes([src[8], src[9], src[10], src[11]]);
    let mut account_id = [0u8; 32];
    account_id.copy_from_slice(&src[12..44]);
    let recovery_epoch = u32::from_be_bytes([src[44], src[45], src[46], src[47]]);
    let mut recovery_root = [0u8; 32];
    recovery_root.copy_from_slice(&src[48..80]);
    let mut cur_root = [0u8; 16];
    cur_root.copy_from_slice(&src[80..96]);
    let mut next_root = [0u8; 16];
    next_root.copy_from_slice(&src[96..112]);
    let intent_bitmap = u32::from_be_bytes([src[112], src[113], src[114], src[115]]);
    let stored_leaves = u32::from_be_bytes(src[116..120].try_into().unwrap());
    // Legacy accounts wrote zero padding here even after a payment. Replacements
    // decouple slot and leaf indices, so only a window change is safe in that case.
    let spent_leaf_bitmap = if stored_leaves == 0 && intent_bitmap != 0 {
        (1u32 << crate::windowed::ORDINARY_LEAVES) - 1
    } else {
        stored_leaves
    };
    let window_id = u64::from_be_bytes(src[120..128].try_into().unwrap());
    let exec_nonce = u64::from_be_bytes(src[128..136].try_into().unwrap());
    Ok((
        DualWindowState {
            mode,
            network_id,
            account_id,
            recovery_epoch,
            cur_root,
            next_root,
            intent_bitmap,
            spent_leaf_bitmap,
            window_id,
            exec_nonce,
        },
        recovery_root,
        bump,
    ))
}


/* ==================== Real Solana sBPF Entrypoint (`--features solana-sbf`) ==================== */
#[cfg(feature = "solana-sbf")]
mod sbf_entrypoint {
    use super::*;

    const MAX_PERMITTED_DATA_INCREASE: usize = 10 * 1024;
    const BPF_ALIGN_OF_U128: usize = 8;

    #[repr(C)]
    struct SolAccountMeta {
        pubkey: *const u8,
        is_writable: bool,
        is_signer: bool,
    }

    #[repr(C)]
    struct SolInstruction {
        program_id: *const u8,
        accounts: *const SolAccountMeta,
        account_len: u64,
        data: *const u8,
        data_len: u64,
    }

    #[repr(C)]
    struct SolAccountInfo {
        key: *const u8,
        lamports: *mut u64,
        data_len: u64,
        data: *mut u8,
        owner: *const u8,
        rent_epoch: u64,
        is_signer: bool,
        is_writable: bool,
        executable: bool,
    }

    #[repr(C)]
    struct SolSignerSeed {
        addr: *const u8,
        len: u64,
    }

    #[repr(C)]
    struct SolSignerSeeds {
        addr: *const SolSignerSeed,
        len: u64,
    }

    #[repr(C)]
    struct ClockSysvar {
        slot: u64,
        epoch_start_timestamp: i64,
        epoch: u64,
        leader_schedule_epoch: u64,
        unix_timestamp: i64,
    }

    extern "C" {
        fn sol_get_clock_sysvar(var_addr: *mut u8) -> u64;
        fn sol_create_program_address(
            seeds: *const SolSignerSeed, count: u64, program_id: *const u8, address: *mut u8,
        ) -> u64;
        fn sol_invoke_signed_c(
            instruction_addr: *const u8,
            account_infos_addr: *const u8,
            account_infos_len: u64,
            signers_seeds_addr: *const u8,
            signers_seeds_len: u64,
        ) -> u64;
    }

    struct SbfCpiDispatcher {
        infos: [SolAccountInfo; MAX_CPI_ACCOUNTS],
        n_infos: usize,
    }

    fn vault_seeds(state_key: &[u8; 32], bump: &[u8; 1]) -> [SolSignerSeed; 3] {
        [
            SolSignerSeed { addr: WALLET_SEED_PREFIX.as_ptr(), len: WALLET_SEED_PREFIX.len() as u64 },
            SolSignerSeed { addr: state_key.as_ptr(), len: 32 },
            SolSignerSeed { addr: bump.as_ptr(), len: 1 },
        ]
    }

    impl CpiDispatcher for SbfCpiDispatcher {
        fn invoke_signed_cpi(
            &mut self,
            target_program_id: &[u8; 32],
            requested_accounts: &[CpiAccountMeta],
            cpi_data: &[u8],
            authority_seed: &[u8; 32],
            pda_bump: u8,
        ) -> Result<(), u64> {
            let n = requested_accounts.len();
            if n > self.n_infos {
                return Err(ERR_INVALID_ACCOUNT);
            }
            // Construct SolAccountMeta strictly from authenticated `requested_accounts`!
            let mut metas: [SolAccountMeta; MAX_CPI_ACCOUNTS] = unsafe { core::mem::zeroed() };
            for i in 0..n {
                metas[i] = SolAccountMeta {
                    pubkey: self.infos[i].key,
                    is_writable: requested_accounts[i].is_writable,
                    is_signer: requested_accounts[i].is_signer,
                };
            }
            let bump_slice = [pda_bump];
            let seeds = vault_seeds(authority_seed, &bump_slice);
            let signer_seeds = SolSignerSeeds {
                addr: seeds.as_ptr(),
                len: seeds.len() as u64,
            };
            let ix = SolInstruction {
                program_id: target_program_id.as_ptr(),
                accounts: metas.as_ptr(),
                account_len: n as u64,
                data: cpi_data.as_ptr(),
                data_len: cpi_data.len() as u64,
            };
            let rc = unsafe {
                sol_invoke_signed_c(
                    &ix as *const SolInstruction as *const u8,
                    self.infos.as_ptr() as *const u8,
                    n as u64,
                    &signer_seeds as *const SolSignerSeeds as *const u8,
                    1,
                )
            };
            if rc != 0 {
                return Err(ERR_CPI_FAILED);
            }
            Ok(())
        }
    }

    #[inline]
    unsafe fn align_up(offset: usize) -> usize {
        (offset + BPF_ALIGN_OF_U128 - 1) & !(BPF_ALIGN_OF_U128 - 1)
    }

    #[no_mangle]
    pub unsafe extern "C" fn entrypoint(input: *mut u8) -> u64 {
        let mut off: usize = 0;
        let num_accounts = *(input.add(off) as *const u64) as usize;
        off += 8;
        if num_accounts == 0 {
            return ERR_INVALID_ACCOUNT;
        }

        let mut wallet_key = [0u8; 32];
        let mut wallet_owner = [0u8; 32];
        let mut wallet_writable = false;
        let mut wallet_signer = false;
        let mut wallet_data_ptr: *mut u8 = core::ptr::null_mut();
        let mut wallet_data_len: usize = 0;

        let mut avail_metas = [CpiAccountMeta {
            pubkey: [0u8; 32],
            is_writable: false,
            is_signer: false,
        }; MAX_CPI_ACCOUNTS];
        let mut cpi = SbfCpiDispatcher {
            infos: core::mem::zeroed(),
            n_infos: 0,
        };

        for idx in 0..num_accounts {
            let dup_info = *input.add(off);
            off += 1;
            if dup_info != 0xFF {
                off += 7;
                continue;
            }
            let is_signer = *input.add(off) != 0;
            let is_writable = *input.add(off + 1) != 0;
            let executable = *input.add(off + 2) != 0;
            off += 7;
            let key_ptr = input.add(off);
            off += 32;
            let owner_ptr = input.add(off);
            off += 32;
            let lamports_ptr = input.add(off) as *mut u64;
            off += 8;
            let data_len = *(input.add(off) as *const u64) as usize;
            off += 8;
            let data_ptr = input.add(off);
            off += data_len + MAX_PERMITTED_DATA_INCREASE;
            off = align_up(off);
            let rent_epoch = *(input.add(off) as *const u64);
            off += 8;

            if idx == 0 {
                core::ptr::copy_nonoverlapping(key_ptr, wallet_key.as_mut_ptr(), 32);
                core::ptr::copy_nonoverlapping(owner_ptr, wallet_owner.as_mut_ptr(), 32);
                wallet_writable = is_writable;
                wallet_signer = is_signer;
                wallet_data_ptr = data_ptr;
                wallet_data_len = data_len;
            } else if cpi.n_infos < MAX_CPI_ACCOUNTS {
                let c = cpi.n_infos;
                core::ptr::copy_nonoverlapping(key_ptr, avail_metas[c].pubkey.as_mut_ptr(), 32);
                avail_metas[c].is_writable = is_writable;
                avail_metas[c].is_signer = is_signer;
                cpi.infos[c] = SolAccountInfo {
                    key: key_ptr,
                    lamports: lamports_ptr,
                    data_len: data_len as u64,
                    data: data_ptr,
                    owner: owner_ptr,
                    rent_epoch,
                    is_signer,
                    is_writable,
                    executable,
                };
                cpi.n_infos += 1;
            }
        }

        let ix_len = *(input.add(off) as *const u64) as usize;
        off += 8;
        let ix_data = core::slice::from_raw_parts(input.add(off), ix_len);
        off += ix_len;
        let mut program_id = [0u8; 32];
        core::ptr::copy_nonoverlapping(input.add(off), program_id.as_mut_ptr(), 32);

        if !wallet_writable || wallet_owner != program_id {
            return ERR_INVALID_ACCOUNT;
        }
        let wallet_slice = core::slice::from_raw_parts_mut(wallet_data_ptr, wallet_data_len);

        let bump = match ix_data.first() {
            Some(&IX_INITIALIZE) => {
                if !wallet_signer {
                    return ERR_INVALID_ACCOUNT;
                }
                ix_data.get(1)
            }
            Some(&IX_DW2_INIT) => {
                if !wallet_signer {
                    return ERR_INVALID_ACCOUNT;
                }
                ix_data.get(2)
            }
            Some(&IX_AUTHORIZE_AND_EXECUTE) | Some(&IX_DW2_AUTHORIZE_EXECUTE) => wallet_slice.get(6),
            _ => None,
        };
        if let Some(&bump) = bump {
            let bump_bytes = [bump];
            let seeds = vault_seeds(&wallet_key, &bump_bytes);
            let mut vault = [0u8; 32];
            if sol_create_program_address(seeds.as_ptr(), seeds.len() as u64, program_id.as_ptr(), vault.as_mut_ptr()) != 0 {
                return ERR_INVALID_ACCOUNT;
            }
            for meta in &mut avail_metas[..cpi.n_infos] {
                meta.is_signer |= meta.pubkey == vault;
            }
        }

        let mut clock = ClockSysvar {
            slot: 0,
            epoch_start_timestamp: 0,
            epoch: 0,
            leader_schedule_epoch: 0,
            unix_timestamp: 0,
        };
        sol_get_clock_sysvar(&mut clock as *mut ClockSysvar as *mut u8);

        match process_instruction(
            &wallet_key,
            wallet_slice,
            &avail_metas[..cpi.n_infos],
            clock.slot,
            ix_data,
            &mut cpi,
        ) {
            Ok(()) => 0,
            Err(code) => code,
        }
    }
}
