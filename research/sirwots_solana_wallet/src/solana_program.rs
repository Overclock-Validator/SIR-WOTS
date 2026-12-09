//! Deployable Zero-Dependency Solana sBPF Program Layer (`entrypoint` + `sol_invoke_signed_c` CPI).
//!
//! Compiles to a tiny `no_std` `.so` binary with `cargo build-sbf --no-default-features --features solana-sbf`
//! using existing Solana syscalls for hashing, PDA derivation, clock access and CPI.
//!
//! Account layout (`96 + n_lanes * 24` bytes; e.g. 4 lanes = 192 bytes):
//!   [0..4)    magic = "SRWT"
//!   [4]       version = 1
//!   [5]       n_lanes (1..=16)
//!   [6]       pda_bump
//!   [7]       reserved = 0
//!   [8..12)   network_id (u32 BE)
//!   [12..44)  wallet_pda ([u8; 32])
//!   [44..48)  recovery_epoch (u32 BE)
//!   [48..80)  recovery_root ([u8; 32], Height-8 XMSS-SirWOTS root for 256 cold recoveries)
//!   [80..88)  spending_limit_lamports (u64 BE)
//!   [88..96)  spent_lamports (u64 BE)
//!   [96..)    n_lanes × 24 B (`pk_root[16] || gen(u64 BE)`)
//!
//! Instructions:
//!   0x00 InitializeWallet
//!   0x01 AuthorizeAndExecute (498 B SirWOTS auth -> rotate lane -> PDA `invoke_signed` CPI!)
//!   0x02 RenewExpiredLane    (498 B SirWOTS auth -> rotate expired lane WITHOUT CPI!)
//!   0x03 RecoverWallet       (770 B Height-8 XMSS-SirWOTS proof -> bump epoch & install fresh lanes!)

use crate::recovery::{XmssSirWotsRecoveryVerifier, XMSS_RECOVERY_PROOF_LEN};
use crate::sha256::sol_sha256_slices;
use crate::wallet::{
    SirWotsLane, SirWotsWalletAccount, WalletAction, WalletError, MAX_LANES,
    WALLET_MAGIC,
};
use crate::wire::SIRWOTS_AUTH_LEN;

pub const WALLET_HEADER_LEN: usize = 96;
pub const WALLET_SEED_PREFIX: &[u8] = b"sirwots_wallet";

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

pub const MAX_CPI_ACCOUNTS: usize = 16;

/// One target instruction account, in the order in which the target will receive it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CpiAccountMeta {
    pub pubkey: [u8; 32],
    pub is_writable: bool,
    pub is_signer: bool,
}

/// Abstract CPI executor (dispatches to `sol_invoke_signed_c` on Solana sBPF, or mock in host tests).
pub trait CpiDispatcher {
    fn invoke_signed_cpi(
        &mut self,
        target_program_id: &[u8; 32],
        accounts: &[CpiAccountMeta],
        cpi_data: &[u8],
        wallet_pda: &[u8; 32],
        pda_bump: u8,
    ) -> Result<(), u64>;
}

/// Hash the exact CPI instruction and declared amount. Each ordered account
/// contributes 32 key bytes followed by writable and signer bytes (0 or 1).
pub fn compute_cpi_action_hash(
    amount_lamports: u64,
    cpi_program_id: &[u8; 32],
    accounts: &[CpiAccountMeta],
    cpi_data: &[u8],
) -> Result<[u8; 32], u64> {
    if accounts.len() > MAX_CPI_ACCOUNTS {
        return Err(ERR_INVALID_ACCOUNT);
    }
    let mut encoded = [0u8; 34 * MAX_CPI_ACCOUNTS];
    for (record, account) in encoded.chunks_exact_mut(34).zip(accounts) {
        record[..32].copy_from_slice(&account.pubkey);
        record[32] = u8::from(account.is_writable);
        record[33] = u8::from(account.is_signer);
    }
    Ok(sol_sha256_slices(&[
        b"MCA2",
        &amount_lamports.to_be_bytes(),
        cpi_program_id,
        &[accounts.len() as u8],
        &encoded[..34 * accounts.len()],
        cpi_data,
    ]))
}

/// Core Solana instruction processor (shared identically by sBPF `entrypoint` and host tests!).
pub fn process_instruction<C: CpiDispatcher>(
    wallet_pda_key: &[u8; 32],
    wallet_account_data: &mut [u8],
    current_slot: u64,
    instruction_data: &[u8],
    cpi_accounts: &[CpiAccountMeta],
    cpi: &mut C,
) -> Result<(), u64> {
    if instruction_data.is_empty() {
        return Err(ERR_INVALID_INSTRUCTION);
    }
    match instruction_data[0] {
        IX_INITIALIZE => {
            // [0]=0x00 | [1]=bump | [2..6]=net_id | [6..38]=rec_root | [38..46]=limit | [46]=n_lanes | [47..]=roots
            if instruction_data.len() < 47 {
                return Err(ERR_INVALID_INSTRUCTION);
            }
            if wallet_account_data.len() >= 4 && wallet_account_data[0..4] == WALLET_MAGIC {
                return Err(ERR_INVALID_ACCOUNT); // already initialized!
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
            // [0]=0x01 | [1..499]=auth_498 | [499..507]=expiry | [507..515]=amount | [515..547]=cpi_prog | [547..]=cpi_data
            if instruction_data.len() < 1 + SIRWOTS_AUTH_LEN + 8 + 8 + 32 {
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
            let mut cpi_prog = [0u8; 32];
            cpi_prog.copy_from_slice(&instruction_data[515..547]);
            let cpi_data = &instruction_data[547..];

            let action_hash = compute_cpi_action_hash(amount_lamports, &cpi_prog, cpi_accounts, cpi_data)?;
            let action = WalletAction {
                expiry_slot,
                amount_lamports,
                action_hash,
            };
            wallet
                .authorize_and_execute(raw_auth, &action, current_slot)
                .map_err(|e| e.to_solana_code())?;
            // Persist rotated lane state BEFORE CPI (checks-effects-interactions)
            pack_wallet_account(&wallet, bump, wallet_account_data)?;
            cpi.invoke_signed_cpi(&cpi_prog, cpi_accounts, cpi_data, wallet_pda_key, bump)?;
            Ok(())
        }
        IX_RENEW_EXPIRED_LANE => {
            // [0]=0x02 | [1..499]=auth_498 | [499..507]=expiry | [507..515]=amount | [515..547]=action_hash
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
            // [0]=0x03 | [1..771]=xmss_proof_770 | [771]=n_lanes | [772..]=new_lane_roots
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
        _ => Err(ERR_INVALID_INSTRUCTION),
    }
}

/* ==================== Real Solana sBPF Entrypoint (`--features solana-sbf`) ==================== */
#[cfg(feature = "solana-sbf")]
mod sbf_entrypoint {
    use super::*;

    const MAX_PERMITTED_DATA_INCREASE: usize = 10 * 1024;
    const BPF_ALIGN_OF_U128: usize = 8;

    #[derive(Clone, Copy)]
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

    #[derive(Clone, Copy)]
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
        infos: [SolAccountInfo; MAX_CPI_ACCOUNTS + 2],
    }

    fn authority_seeds(wallet_key: &[u8; 32], bump: &[u8; 1]) -> [SolSignerSeed; 3] {
        [
            SolSignerSeed { addr: WALLET_SEED_PREFIX.as_ptr(), len: WALLET_SEED_PREFIX.len() as u64 },
            SolSignerSeed { addr: wallet_key.as_ptr(), len: 32 },
            SolSignerSeed { addr: bump.as_ptr(), len: 1 },
        ]
    }

    impl CpiDispatcher for SbfCpiDispatcher {
        fn invoke_signed_cpi(
            &mut self,
            target_program_id: &[u8; 32],
            accounts: &[CpiAccountMeta],
            cpi_data: &[u8],
            wallet_key: &[u8; 32],
            pda_bump: u8,
        ) -> Result<(), u64> {
            let bump_slice = [pda_bump];
            let seeds = authority_seeds(wallet_key, &bump_slice);
            let signer_seeds = SolSignerSeeds {
                addr: seeds.as_ptr(),
                len: seeds.len() as u64,
            };
            let mut metas = [SolAccountMeta {
                pubkey: core::ptr::null(),
                is_writable: false,
                is_signer: false,
            }; MAX_CPI_ACCOUNTS];
            for (meta, signed) in metas.iter_mut().zip(accounts) {
                meta.pubkey = signed.pubkey.as_ptr();
                meta.is_writable = signed.is_writable;
                meta.is_signer = signed.is_signer;
            }
            let ix = SolInstruction {
                program_id: target_program_id.as_ptr(),
                accounts: metas.as_ptr(),
                account_len: accounts.len() as u64,
                data: cpi_data.as_ptr(),
                data_len: cpi_data.len() as u64,
            };
            let rc = unsafe {
                sol_invoke_signed_c(
                    &ix as *const SolInstruction as *const u8,
                    self.infos[1..].as_ptr() as *const u8,
                    (accounts.len() + 1) as u64,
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

    /// Standard Solana sBPF program entrypoint (`0 = SUCCESS`, non-zero = custom error code).
    #[no_mangle]
    pub unsafe extern "C" fn entrypoint(input: *mut u8) -> u64 {
        let mut off: usize = 0;
        let num_accounts = *(input.add(off) as *const u64) as usize;
        off += 8;
        if num_accounts == 0 || num_accounts > MAX_CPI_ACCOUNTS + 2 {
            return ERR_INVALID_ACCOUNT;
        }

        let mut wallet_key = [0u8; 32];
        let mut wallet_owner = [0u8; 32];
        let mut wallet_writable = false;
        let mut wallet_data_ptr: *mut u8 = core::ptr::null_mut();
        let mut wallet_data_len: usize = 0;

        let mut cpi = SbfCpiDispatcher {
            infos: core::mem::zeroed(),
        };

        for idx in 0..num_accounts {
            let dup_info = *input.add(off);
            off += 1;
            if dup_info != 0xFF {
                let previous = usize::from(dup_info);
                if previous >= idx {
                    return ERR_INVALID_ACCOUNT;
                }
                cpi.infos[idx] = cpi.infos[previous];
                off += 7;
                continue;
            }
            let is_signer = *input.add(off) != 0;
            let is_writable = *input.add(off + 1) != 0;
            let executable = *input.add(off + 2) != 0;
            off += 7; // is_signer(1) + is_writable(1) + executable(1) + padding(4)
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
                wallet_data_ptr = data_ptr;
                wallet_data_len = data_len;
            }
            cpi.infos[idx] = SolAccountInfo {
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

        let mut clock = ClockSysvar {
            slot: 0,
            epoch_start_timestamp: 0,
            epoch: 0,
            leader_schedule_epoch: 0,
            unix_timestamp: 0,
        };
        if sol_get_clock_sysvar(&mut clock as *mut ClockSysvar as *mut u8) != 0 {
            return ERR_INVALID_ACCOUNT;
        }

        // State is the first account. Execute also carries the invoked program
        // last, as a runtime account info, outside the target instruction metas.
        let mut accounts = [CpiAccountMeta::default(); MAX_CPI_ACCOUNTS];
        let mut count = 0;
        if ix_data.first() == Some(&IX_INITIALIZE) && !cpi.infos[0].is_signer {
            return ERR_INVALID_ACCOUNT;
        }
        if ix_data.first() == Some(&IX_AUTHORIZE_AND_EXECUTE) {
            if num_accounts < 2 || ix_data.len() < 547 || wallet_slice.len() < WALLET_HEADER_LEN {
                return ERR_INVALID_INSTRUCTION;
            }
            let program = cpi.infos[num_accounts - 1];
            if !program.executable || &*(program.key as *const [u8; 32]) != &ix_data[515..547] {
                return ERR_INVALID_ACCOUNT;
            }
            let bump = [wallet_slice[6]];
            let seeds = authority_seeds(&wallet_key, &bump);
            let mut authority = [0u8; 32];
            if sol_create_program_address(seeds.as_ptr(), 3, program_id.as_ptr(), authority.as_mut_ptr()) != 0 {
                return ERR_INVALID_ACCOUNT;
            }
            count = num_accounts - 2;
            for (meta, info) in accounts[..count].iter_mut().zip(&cpi.infos[1..num_accounts - 1]) {
                let pubkey = *(info.key as *const [u8; 32]);
                *meta = CpiAccountMeta {
                    pubkey,
                    is_writable: info.is_writable,
                    is_signer: info.is_signer || pubkey == authority,
                };
            }
        }
        match process_instruction(&wallet_key, wallet_slice, clock.slot, ix_data, &accounts[..count], &mut cpi) {
            Ok(()) => 0,
            Err(code) => code,
        }
    }
}
