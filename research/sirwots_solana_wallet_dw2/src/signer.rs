//! Off-chain SirWOTS-128 v1 Wallet Signer with Durable Atomic Journal & Pre-Reservation Validation.
//!
//! Security invariants enforced:
//!   1. Validates `(network_id, wallet_pda, recovery_epoch, lane_id, gen, current_pk_root)`
//!      against the on-chain wallet snapshot BEFORE reserving a generation (prevents lane stranding).
//!   2. Atomically persists `(epoch, lane, gen, action_hash, expiry_slot, auth_498B)` to durable
//!      storage BEFORE returning the signature (`FileSigningJournal` uses temp-file + fsync + rename).
//!   3. Safe idempotent retry: re-requesting the exact same `(epoch, lane, gen, action_hash, expiry_slot)`
//!      returns the cached `498 B` authorization; any other action at `gen <= last` is rejected.

use crate::codec::{unrank_sirwots_29_25_302, SIRWOTS_CAP, SIRWOTS_L};
use crate::sha256::sha256_slices_ref;
use crate::wallet::{
    build_context_64, compute_challenge_128, SirWotsLane, SirWotsWalletAccount, WalletAction,
    CTX_ID_LEN, DOMAIN_CHAIN, MAX_LANES, ROOT_BUF_LEN, STEP_BUF_LEN,
};
use crate::wire::{SirWotsAuth, SIRWOTS_AUTH_LEN, SIRWOTS_SCHEME_ID};

/// Persisted record of the highest generation reserved/signed on a lane.
///
/// Mirrors the two-phase NIST SP 800-208 §8.1 / RFC 10033 state machine proved in
/// `SirWotsStateMachine.lean`:
///   - `is_ready == false` (`Burned`): key durably consumed BEFORE signing begins;
///     if a crash occurs before `commit_lane`, this key is permanently retired and
///     cannot be re-signed or replayed.
///   - `is_ready == true` (`Ready`): exact 498 B authorization durably persisted and
///     certified for idempotent retries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaneJournalRecord {
    pub is_ready: bool,
    pub recovery_epoch: u32,
    pub gen: u64,
    pub expiry_slot: u64,
    pub action_hash: [u8; 32],
    pub auth_bytes: [u8; SIRWOTS_AUTH_LEN],
}

/// Pluggable durable signing journal backend implementing two-phase `Fresh → Burned → Ready`.
pub trait SigningJournal {
    fn epoch_floor(&self) -> u32;
    fn load_lane(&self, lane_id: u8) -> Result<Option<LaneJournalRecord>, &'static str>;
    /// Phase 1 (NIST SP 800-208 §8.1): durably mark `(epoch, gen)` as `Burned` BEFORE signing.
    fn reserve_lane(&mut self, lane_id: u8, rec: &LaneJournalRecord) -> Result<(), &'static str>;
    /// Phase 2: durably promote `(epoch, gen)` to `Ready` with the exact 498 B authorization.
    fn commit_lane(&mut self, lane_id: u8, rec: &LaneJournalRecord) -> Result<(), &'static str>;
    /// Monotonically advance `epoch_floor` (retired epochs can never be reopened).
    fn reset_for_epoch(&mut self, new_epoch: u32) -> Result<(), &'static str>;
}

/// In-memory journal for unit tests / `no_std` environments.
/// WARNING: Do NOT use in production wallets — restarts lose state. Use `FileSigningJournal` or HSM storage.
#[derive(Clone, Debug)]
pub struct InMemoryJournal {
    epoch_floor: u32,
    records: [Option<LaneJournalRecord>; MAX_LANES],
}

impl InMemoryJournal {
    pub fn new() -> Self {
        Self {
            epoch_floor: 0,
            records: [None; MAX_LANES],
        }
    }
}

impl Default for InMemoryJournal {
    fn default() -> Self {
        Self::new()
    }
}

impl SigningJournal for InMemoryJournal {
    fn epoch_floor(&self) -> u32 {
        self.epoch_floor
    }

    fn load_lane(&self, lane_id: u8) -> Result<Option<LaneJournalRecord>, &'static str> {
        let lid = lane_id as usize;
        if lid >= MAX_LANES {
            return Err("INVALID_LANE");
        }
        Ok(self.records[lid])
    }

    fn reserve_lane(&mut self, lane_id: u8, rec: &LaneJournalRecord) -> Result<(), &'static str> {
        let lid = lane_id as usize;
        if lid >= MAX_LANES {
            return Err("INVALID_LANE");
        }
        let mut burned = *rec;
        burned.is_ready = false;
        burned.auth_bytes = [0u8; SIRWOTS_AUTH_LEN];
        self.records[lid] = Some(burned);
        Ok(())
    }

    fn commit_lane(&mut self, lane_id: u8, rec: &LaneJournalRecord) -> Result<(), &'static str> {
        let lid = lane_id as usize;
        if lid >= MAX_LANES {
            return Err("INVALID_LANE");
        }
        self.records[lid] = Some(*rec);
        Ok(())
    }

    fn reset_for_epoch(&mut self, new_epoch: u32) -> Result<(), &'static str> {
        if new_epoch <= self.epoch_floor {
            return Err("JOURNAL_EPOCH_ROLLBACK");
        }
        self.epoch_floor = new_epoch;
        self.records = [None; MAX_LANES];
        Ok(())
    }
}

/// Durable file-backed signing journal using atomic temp-file + `sync_all()` + `rename` +
/// parent-directory `sync_all()` (`std` builds).
/// Enforces two-phase `Fresh → Burned → Ready` and a monotonic `epoch_floor` across restarts.
#[cfg(feature = "std")]
pub struct FileSigningJournal {
    path: std::path::PathBuf,
    epoch_floor: u32,
    records: [Option<LaneJournalRecord>; MAX_LANES],
}

#[cfg(feature = "std")]
impl FileSigningJournal {
    const MAGIC: [u8; 4] = *b"SJN2";
    const HEADER_SIZE: usize = 8; // 4 B magic + 4 B big-endian epoch_floor
    const REC_SIZE: usize = 1 + 4 + 8 + 8 + 32 + SIRWOTS_AUTH_LEN; // 551 bytes per lane

    pub fn open<P: AsRef<std::path::Path>>(path: P) -> Result<Self, &'static str> {
        let path = path.as_ref().to_path_buf();
        let mut epoch_floor = 0u32;
        let mut records = [None; MAX_LANES];
        if path.exists() {
            let bytes = std::fs::read(&path).map_err(|_| "JOURNAL_IO_READ_ERR")?;
            if bytes.len() != Self::HEADER_SIZE + MAX_LANES * Self::REC_SIZE
                || bytes[0..4] != Self::MAGIC
            {
                return Err("JOURNAL_CORRUPT");
            }
            epoch_floor = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            for lid in 0..MAX_LANES {
                let base = Self::HEADER_SIZE + lid * Self::REC_SIZE;
                let tag = bytes[base];
                if tag == 1 || tag == 2 {
                    let is_ready = tag == 2;
                    let recovery_epoch = u32::from_be_bytes([
                        bytes[base + 1],
                        bytes[base + 2],
                        bytes[base + 3],
                        bytes[base + 4],
                    ]);
                    let gen = u64::from_be_bytes([
                        bytes[base + 5],
                        bytes[base + 6],
                        bytes[base + 7],
                        bytes[base + 8],
                        bytes[base + 9],
                        bytes[base + 10],
                        bytes[base + 11],
                        bytes[base + 12],
                    ]);
                    let expiry_slot = u64::from_be_bytes([
                        bytes[base + 13],
                        bytes[base + 14],
                        bytes[base + 15],
                        bytes[base + 16],
                        bytes[base + 17],
                        bytes[base + 18],
                        bytes[base + 19],
                        bytes[base + 20],
                    ]);
                    let mut action_hash = [0u8; 32];
                    action_hash.copy_from_slice(&bytes[base + 21..base + 53]);
                    let mut auth_bytes = [0u8; SIRWOTS_AUTH_LEN];
                    auth_bytes.copy_from_slice(&bytes[base + 53..base + 53 + SIRWOTS_AUTH_LEN]);
                    records[lid] = Some(LaneJournalRecord {
                        is_ready,
                        recovery_epoch,
                        gen,
                        expiry_slot,
                        action_hash,
                        auth_bytes,
                    });
                } else if tag != 0 {
                    return Err("JOURNAL_CORRUPT");
                }
            }
        }
        Ok(Self {
            path,
            epoch_floor,
            records,
        })
    }

    fn flush_records_atomic(
        path: &std::path::Path,
        epoch_floor: u32,
        records: &[Option<LaneJournalRecord>; MAX_LANES],
    ) -> Result<(), &'static str> {
        use std::io::Write;
        let mut out = std::vec![0u8; Self::HEADER_SIZE + MAX_LANES * Self::REC_SIZE];
        out[0..4].copy_from_slice(&Self::MAGIC);
        out[4..8].copy_from_slice(&epoch_floor.to_be_bytes());
        for lid in 0..MAX_LANES {
            if let Some(rec) = &records[lid] {
                let base = Self::HEADER_SIZE + lid * Self::REC_SIZE;
                out[base] = if rec.is_ready { 2 } else { 1 };
                out[base + 1..base + 5].copy_from_slice(&rec.recovery_epoch.to_be_bytes());
                out[base + 5..base + 13].copy_from_slice(&rec.gen.to_be_bytes());
                out[base + 13..base + 21].copy_from_slice(&rec.expiry_slot.to_be_bytes());
                out[base + 21..base + 53].copy_from_slice(&rec.action_hash);
                out[base + 53..base + 53 + SIRWOTS_AUTH_LEN].copy_from_slice(&rec.auth_bytes);
            }
        }
        let mut tmp_path = path.to_path_buf();
        tmp_path.set_extension("tmp");
        {
            let mut f = std::fs::File::create(&tmp_path).map_err(|_| "JOURNAL_IO_CREATE_ERR")?;
            f.write_all(&out).map_err(|_| "JOURNAL_IO_WRITE_ERR")?;
            f.sync_all().map_err(|_| "JOURNAL_IO_SYNC_ERR")?;
        }
        std::fs::rename(&tmp_path, path).map_err(|_| "JOURNAL_IO_RENAME_ERR")?;
        // POSIX fsync(2) crash-durability obligation: sync the parent directory entry after rename.
        if let Some(parent) = path.parent() {
            let dir_path = if parent.as_os_str().is_empty() {
                std::path::Path::new(".")
            } else {
                parent
            };
            if let Ok(dir) = std::fs::File::open(dir_path) {
                dir.sync_all().map_err(|_| "JOURNAL_DIR_SYNC_ERR")?;
            }
        }
        Ok(())
    }
}

#[cfg(feature = "std")]
impl SigningJournal for FileSigningJournal {
    fn epoch_floor(&self) -> u32 {
        self.epoch_floor
    }

    fn load_lane(&self, lane_id: u8) -> Result<Option<LaneJournalRecord>, &'static str> {
        let lid = lane_id as usize;
        if lid >= MAX_LANES {
            return Err("INVALID_LANE");
        }
        Ok(self.records[lid])
    }

    fn reserve_lane(&mut self, lane_id: u8, rec: &LaneJournalRecord) -> Result<(), &'static str> {
        let lid = lane_id as usize;
        if lid >= MAX_LANES {
            return Err("INVALID_LANE");
        }
        let mut burned = *rec;
        burned.is_ready = false;
        burned.auth_bytes = [0u8; SIRWOTS_AUTH_LEN];
        let mut candidate = self.records;
        candidate[lid] = Some(burned);
        Self::flush_records_atomic(&self.path, self.epoch_floor, &candidate)?;
        self.records = candidate;
        Ok(())
    }

    fn commit_lane(&mut self, lane_id: u8, rec: &LaneJournalRecord) -> Result<(), &'static str> {
        let lid = lane_id as usize;
        if lid >= MAX_LANES {
            return Err("INVALID_LANE");
        }
        // Persist candidate state durably FIRST; mutate in-memory cache ONLY after Ok(())!
        let mut candidate = self.records;
        candidate[lid] = Some(*rec);
        Self::flush_records_atomic(&self.path, self.epoch_floor, &candidate)?;
        self.records = candidate;
        Ok(())
    }

    fn reset_for_epoch(&mut self, new_epoch: u32) -> Result<(), &'static str> {
        if new_epoch <= self.epoch_floor {
            return Err("JOURNAL_EPOCH_ROLLBACK");
        }
        let candidate = [None; MAX_LANES];
        Self::flush_records_atomic(&self.path, new_epoch, &candidate)?;
        self.epoch_floor = new_epoch;
        self.records = candidate;
        Ok(())
    }
}

pub struct SirWotsClientSigner<J: SigningJournal = InMemoryJournal> {
    pub master_seed: [u8; 32],
    pub network_id: u32,
    pub wallet_pda: [u8; 32],
    pub recovery_epoch: u32,
    pub journal: J,
}

impl SirWotsClientSigner<InMemoryJournal> {
    pub fn new(master_seed: [u8; 32], network_id: u32, wallet_pda: [u8; 32]) -> Self {
        Self::with_journal(master_seed, network_id, wallet_pda, InMemoryJournal::new())
    }
}

impl<J: SigningJournal> SirWotsClientSigner<J> {
    pub fn with_journal(
        master_seed: [u8; 32],
        network_id: u32,
        wallet_pda: [u8; 32],
        journal: J,
    ) -> Self {
        Self {
            master_seed,
            network_id,
            wallet_pda,
            recovery_epoch: 0,
            journal,
        }
    }

    /// Derive the 29 independent secret chain starts and 16-byte `pk_root` for `(lane_id, recovery_epoch, gen)`.
    pub fn derive_keypair(
        &self,
        lane_id: u8,
        recovery_epoch: u32,
        gen: u64,
    ) -> ([[u8; 16]; SIRWOTS_L], [u8; 16]) {
        let ctx64 = build_context_64(
            DOMAIN_CHAIN,
            self.network_id,
            &self.wallet_pda,
            lane_id as u32,
            recovery_epoch,
            gen,
        );
        let ctx_hash = sha256_slices_ref(&[&ctx64]);

        let mut sk = [[0u8; 16]; SIRWOTS_L];
        let mut root_buf = [0u8; ROOT_BUF_LEN];
        root_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_hash[0..CTX_ID_LEN]);

        let mut step_buf = [0u8; STEP_BUF_LEN];
        step_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_hash[0..CTX_ID_LEN]);

        for i in 0..SIRWOTS_L {
            let tag = [b'S', b'K', (i >> 8) as u8, (i & 0xff) as u8];
            let s_full = sha256_slices_ref(&[&self.master_seed, &ctx64, &tag]);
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

        let root_full = sha256_slices_ref(&[&root_buf]);
        let mut pk_root = [0u8; 16];
        pk_root.copy_from_slice(&root_full[0..16]);
        (sk, pk_root)
    }

    /// Derive an unpredictable 128-bit challenge randomizer inside the trusted signing boundary
    /// via RFC 2104 HMAC-SHA-256 (matching FIPS 205 §11.2.1 hedged PRF pattern):
    /// `Trunc_16(HMAC-SHA-256(master_seed, "MTS1" || opt_rand || ctx64 || pk_cur || pk_next || expiry || action_hash))`.
    pub fn derive_hedged_salt(
        &self,
        lane_id: u8,
        gen: u64,
        pk_cur: &[u8; 16],
        pk_next: &[u8; 16],
        action: &WalletAction,
        opt_rand: &[u8; 16],
    ) -> [u8; 16] {
        let ctx64 = build_context_64(
            DOMAIN_CHAIN,
            self.network_id,
            &self.wallet_pda,
            lane_id as u32,
            self.recovery_epoch,
            gen,
        );
        let h = crate::sha256::hmac_sha256_ref(
            &self.master_seed,
            &[
                b"MTS1",
                opt_rand,
                &ctx64,
                pk_cur,
                pk_next,
                &action.expiry_slot.to_be_bytes(),
                &action.action_hash,
            ],
        );
        let mut salt = [0u8; 16];
        salt.copy_from_slice(&h[0..16]);
        salt
    }

    /// Production signing entrypoint: derives the 128-bit challenge randomizer internally via
    /// `derive_hedged_salt` (FIPS 205 hedged PRF pattern) so callers cannot weaken randomization.
    /// Pass fresh OS/HSM entropy in `opt_rand` (or `[0u8; 16]` for deterministic hedged mode).
    pub fn sign_action(
        &mut self,
        wallet_view: &SirWotsWalletAccount,
        lane_id: u8,
        gen: u64,
        opt_rand: [u8; 16],
        action: &WalletAction,
    ) -> Result<[u8; SIRWOTS_AUTH_LEN], &'static str> {
        let (_sk_cur, pk_cur) = self.derive_keypair(lane_id, self.recovery_epoch, gen);
        let (_sk_next, pk_next) = self.derive_keypair(lane_id, self.recovery_epoch, gen + 1);
        let salt = self.derive_hedged_salt(lane_id, gen, &pk_cur, &pk_next, action, &opt_rand);
        self.sign_action_with_raw_salt_unchecked(wallet_view, lane_id, gen, salt, action)
    }

    /// Low-level / test-vector signing helper taking an explicit caller-supplied 16-byte `salt`.
    /// WARNING: Production callers MUST use `sign_action` so the trusted signer owns the randomizer.
    pub fn sign_action_with_raw_salt_unchecked(
        &mut self,
        wallet_view: &SirWotsWalletAccount,
        lane_id: u8,
        gen: u64,
        salt: [u8; 16],
        action: &WalletAction,
    ) -> Result<[u8; SIRWOTS_AUTH_LEN], &'static str> {
        let lid = lane_id as usize;
        if wallet_view.network_id != self.network_id
            || wallet_view.wallet_pda != self.wallet_pda
            || wallet_view.recovery_epoch != self.recovery_epoch
            || lid >= wallet_view.n_lanes as usize
        {
            return Err("STATE_MISMATCH: wallet identity, epoch, or lane invalid!");
        }
        if wallet_view.lanes[lid].gen != gen {
            return Err("STATE_MISMATCH: requested gen does not match on-chain lane gen!");
        }

        // Check monotonic epoch_floor FIRST (retired epochs can never be reopened)
        if self.recovery_epoch < self.journal.epoch_floor() {
            return Err("JOURNAL_GUARD: refusing to sign in retired recovery epoch!");
        }

        // Check durable journal BEFORE deriving/signing
        if let Some(prev) = self.journal.load_lane(lane_id)? {
            if prev.recovery_epoch > self.recovery_epoch {
                return Err("JOURNAL_GUARD: refusing to sign in retired recovery epoch!");
            }
            if prev.recovery_epoch == self.recovery_epoch {
                if gen == prev.gen
                    && prev.action_hash == action.action_hash
                    && prev.expiry_slot == action.expiry_slot
                {
                    if prev.is_ready {
                        // Safe idempotent retry of a durably certified Ready authorization!
                        return Ok(prev.auth_bytes);
                    } else {
                        // Crashed mid-sign after durable Burned reservation: never regenerate!
                        return Err("JOURNAL_GUARD: lane generation burned mid-sign; cold recovery required!");
                    }
                }
                if gen <= prev.gen {
                    return Err("JOURNAL_GUARD: refusing to reuse one-time generation!");
                }
            }
        }

        let (sk_cur, pk_cur) = self.derive_keypair(lane_id, self.recovery_epoch, gen);
        if pk_cur != wallet_view.lanes[lid].pk_root {
            return Err("STATE_MISMATCH: derived pk_root does not match on-chain lane root!");
        }

        // NIST SP 800-208 §8.1 / RFC 10033 Phase 1: durably mark key as Burned BEFORE signing!
        let burn_rec = LaneJournalRecord {
            is_ready: false,
            recovery_epoch: self.recovery_epoch,
            gen,
            expiry_slot: action.expiry_slot,
            action_hash: action.action_hash,
            auth_bytes: [0u8; SIRWOTS_AUTH_LEN],
        };
        self.journal.reserve_lane(lane_id, &burn_rec)?;

        let (_sk_next, pk_next) = self.derive_keypair(lane_id, self.recovery_epoch, gen + 1);
        let lane_view = SirWotsLane { pk_root: pk_cur, gen };
        let mut auth = SirWotsAuth {
            scheme_id: SIRWOTS_SCHEME_ID,
            lane_id,
            next_pk: pk_next,
            salt,
            openings: [[0u8; 16]; SIRWOTS_L],
        };

        let digest16 = compute_challenge_128(wallet_view, lane_id, &lane_view, &auth, action);
        let digits = unrank_sirwots_29_25_302(&digest16);

        let ctx64 = build_context_64(
            DOMAIN_CHAIN,
            self.network_id,
            &self.wallet_pda,
            lane_id as u32,
            self.recovery_epoch,
            gen,
        );
        let ctx_hash = sha256_slices_ref(&[&ctx64]);
        let mut step_buf = [0u8; STEP_BUF_LEN];
        step_buf[0..CTX_ID_LEN].copy_from_slice(&ctx_hash[0..CTX_ID_LEN]);

        for i in 0..SIRWOTS_L {
            let reveal_steps = SIRWOTS_CAP - (digits[i] as usize);
            step_buf[CTX_ID_LEN..CTX_ID_LEN + 2].copy_from_slice(&(i as u16).to_be_bytes());
            step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN].copy_from_slice(&sk_cur[i]);
            for step in 0..reveal_steps {
                step_buf[CTX_ID_LEN + 2..CTX_ID_LEN + 4]
                    .copy_from_slice(&(step as u16).to_be_bytes());
                let h = sha256_slices_ref(&[&step_buf]);
                step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN].copy_from_slice(&h[0..16]);
            }
            auth.openings[i].copy_from_slice(&step_buf[CTX_ID_LEN + 4..STEP_BUF_LEN]);
        }

        let auth_bytes = auth.to_bytes();
        // Phase 2: durably promote Burned → Ready BEFORE releasing signature!
        let rec = LaneJournalRecord {
            is_ready: true,
            recovery_epoch: self.recovery_epoch,
            gen,
            expiry_slot: action.expiry_slot,
            action_hash: action.action_hash,
            auth_bytes,
        };
        self.journal.commit_lane(lane_id, &rec)?;
        Ok(auth_bytes)
    }

    pub fn bump_recovery_epoch(&mut self) -> Result<(), &'static str> {
        self.recovery_epoch += 1;
        self.journal.reset_for_epoch(self.recovery_epoch)
    }
}
