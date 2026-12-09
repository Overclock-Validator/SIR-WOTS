//! Off-chain SirWOTS Wallet Signer with Durable Monotonic Signing Journal Guard.

use crate::codec::{unrank_sirwots_29_25_302, SIRWOTS_CAP, SIRWOTS_L};
use crate::sha256::sha256_slices_ref;
use crate::wallet::{build_context_64, compute_challenge_128, SirWotsLane, SirWotsWalletAccount, WalletAction, DOMAIN_CHAIN, MAX_LANES};
use crate::wire::{SirWotsAuth, SIRWOTS_AUTH_LEN, SIRWOTS_SCHEME_ID};

pub struct SirWotsClientSigner {
    pub master_seed: [u8; 32],
    pub network_id: u32,
    pub wallet_pda: [u8; 32],
    pub recovery_epoch: u32,
    /// Durable monotonic journal: highest generation ALREADY SIGNED per lane (None = none signed yet).
    pub signed_gen_journal: [Option<u64>; MAX_LANES],
}

impl SirWotsClientSigner {
    pub fn new(master_seed: [u8; 32], network_id: u32, wallet_pda: [u8; 32]) -> Self {
        Self {
            master_seed,
            network_id,
            wallet_pda,
            recovery_epoch: 0,
            signed_gen_journal: [None; MAX_LANES],
        }
    }

    /// Derive the 29 independent secret chain starts and 16-byte `pk_root` for `(lane_id, recovery_epoch, gen)`.
    pub fn derive_keypair(&self, lane_id: u8, recovery_epoch: u32, gen: u64) -> ([[u8; 16]; SIRWOTS_L], [u8; 16]) {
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
        let mut root_buf = [0u8; 16 + SIRWOTS_L * 16];
        root_buf[0..16].copy_from_slice(&ctx_hash[0..16]);

        let mut step_buf = [0u8; 36];
        step_buf[0..16].copy_from_slice(&ctx_hash[0..16]);

        for i in 0..SIRWOTS_L {
            let tag = [b'S', b'K', (i >> 8) as u8, (i & 0xff) as u8];
            let s_full = sha256_slices_ref(&[&self.master_seed, &ctx64, &tag]);
            sk[i].copy_from_slice(&s_full[0..16]);

            step_buf[16..18].copy_from_slice(&(i as u16).to_be_bytes());
            step_buf[20..36].copy_from_slice(&sk[i]);
            for step in 0..SIRWOTS_CAP {
                step_buf[18..20].copy_from_slice(&(step as u16).to_be_bytes());
                let h = sha256_slices_ref(&[&step_buf]);
                step_buf[20..36].copy_from_slice(&h[0..16]);
            }
            let off = 16 + i * 16;
            root_buf[off..off + 16].copy_from_slice(&step_buf[20..36]);
        }

        let root_full = sha256_slices_ref(&[&root_buf]);
        let mut pk_root = [0u8; 16];
        pk_root.copy_from_slice(&root_full[0..16]);
        (sk, pk_root)
    }

    /// Sign an action on `lane_id` at generation `gen`, producing an exact 498-byte SirWOTS authorization.
    /// Enforces monotonic journal safety: refuses to sign twice for the same `(lane_id, gen)`!
    pub fn sign_action(
        &mut self,
        wallet_view: &SirWotsWalletAccount,
        lane_id: u8,
        gen: u64,
        salt: [u8; 16],
        action: &WalletAction,
    ) -> Result<[u8; SIRWOTS_AUTH_LEN], &'static str> {
        let lid = lane_id as usize;
        if let Some(last) = self.signed_gen_journal[lid] {
            if gen <= last {
                return Err("JOURNAL_GUARD: refusing to reuse one-time generation!");
            }
        }
        // Persist journal BEFORE releasing signature!
        self.signed_gen_journal[lid] = Some(gen);

        let (sk_cur, pk_cur) = self.derive_keypair(lane_id, self.recovery_epoch, gen);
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
        let mut step_buf = [0u8; 36];
        step_buf[0..16].copy_from_slice(&ctx_hash[0..16]);

        for i in 0..SIRWOTS_L {
            let reveal_steps = SIRWOTS_CAP - (digits[i] as usize);
            step_buf[16..18].copy_from_slice(&(i as u16).to_be_bytes());
            step_buf[20..36].copy_from_slice(&sk_cur[i]);
            for step in 0..reveal_steps {
                step_buf[18..20].copy_from_slice(&(step as u16).to_be_bytes());
                let h = sha256_slices_ref(&[&step_buf]);
                step_buf[20..36].copy_from_slice(&h[0..16]);
            }
            auth.openings[i].copy_from_slice(&step_buf[20..36]);
        }
        Ok(auth.to_bytes())
    }

    pub fn bump_recovery_epoch(&mut self) {
        self.recovery_epoch += 1;
        self.signed_gen_journal = [None; MAX_LANES];
    }
}
