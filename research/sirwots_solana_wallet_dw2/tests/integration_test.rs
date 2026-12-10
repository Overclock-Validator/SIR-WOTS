use core::mem::{size_of, size_of_val};
use sirwots_solana_wallet::codec::{
    unrank_sirwots_29_25_302, DP_REM, SIRWOTS_CAP, SIRWOTS_L, SIRWOTS_R,
};
use sirwots_solana_wallet::sha256::{read_cu_meter, reset_cu_meter, sha256_slices_ref};
use sirwots_solana_wallet::signer::{FileSigningJournal, SirWotsClientSigner};
use sirwots_solana_wallet::wallet::{
    build_context_64, compute_challenge_128, compute_recovery_message, ColdSecretRecoveryVerifier,
    ExecOutcome, SirWotsLane, SirWotsWalletAccount, WalletAction, WalletError, CTX_ID_LEN,
    DOMAIN_CHAIN,
};
use sirwots_solana_wallet::wire::{SirWotsAuth, SIRWOTS_AUTH_LEN};

#[test]
fn test_sizes_and_sha256_vector() {
    assert_eq!(SIRWOTS_AUTH_LEN, 498);
    assert_eq!(size_of::<SirWotsLane>(), 24);
    assert_eq!(size_of_val(&DP_REM), 33_936); // 33.1 KiB .rodata table!

    // NIST FIPS 180-4 SHA-256 test vector for "abc"
    let h = sha256_slices_ref(&[b"ab", b"c"]);
    let expected: [u8; 32] = [
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22,
        0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00,
        0x15, 0xad,
    ];
    assert_eq!(h, expected);
}

#[test]
fn test_decoder_injectivity_and_canonical_v1_vector() {
    // Frozen v1 decoder vector: 00112233445566778899aabbccddeeff -> first 4 digits [0, 0, 2, 2]
    let d_vec: [u8; 16] = [
        0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee,
        0xff,
    ];
    let digits = unrank_sirwots_29_25_302(&d_vec);
    assert_eq!(&digits[0..4], &[0, 0, 2, 2]);
    assert_eq!(digits.iter().map(|&x| x as usize).sum::<usize>(), SIRWOTS_R);

    let mut prev = [0u8; SIRWOTS_L];
    for i in 0u128..200 {
        let r = i.wrapping_mul(0x9e3779b97f4a7c15_u128) ^ (i << 64);
        let digits = unrank_sirwots_29_25_302(&r.to_be_bytes());
        let sum: usize = digits.iter().map(|&d| d as usize).sum();
        assert_eq!(sum, SIRWOTS_R);
        for &d in &digits {
            assert!((d as usize) <= SIRWOTS_CAP);
        }
        if i > 0 {
            assert_ne!(digits, prev);
        }
        prev = digits;
    }
}

#[test]
fn test_p1_durable_journal_restart_and_no_lane_stranding() {
    let journal_path = std::env::temp_dir().join("sirwots_test_durable_journal_v1.bin");
    let _ = std::fs::remove_file(&journal_path);

    let master_seed = [0x51u8; 32];
    let wallet_pda = [0xABu8; 32];
    let cold_secret = [0x77u8; 32];
    let recovery_root = ColdSecretRecoveryVerifier::derive_root(&cold_secret);

    let journal = FileSigningJournal::open(&journal_path).unwrap();
    let mut signer = SirWotsClientSigner::with_journal(master_seed, 1, wallet_pda, journal);

    let init_roots = [signer.derive_keypair(0, 0, 0).1, signer.derive_keypair(1, 0, 0).1];
    let wallet = SirWotsWalletAccount::init(1, wallet_pda, recovery_root, 10_000_000_000, &init_roots).unwrap();

    let action0 = WalletAction::bind_cpi(1000, 1_000_000, [0x11; 32]);
    let action_other = WalletAction::bind_cpi(1000, 2_000_000, [0x22; 32]);

    // P1 #3: Passing wrong gen=1 while wallet is at gen=0 MUST fail WITHOUT stranding lane 0!
    assert!(signer.sign_action(&wallet, 0, 1, [0x01; 16], &action0).is_err());

    // Now signing gen=0 MUST still succeed (lane 0 was NOT stranded)!
    let auth0 = signer.sign_action(&wallet, 0, 0, [0x01; 16], &action0).unwrap();

    // P1 #1: Simulate full process restart by reopening FileSigningJournal from disk!
    drop(signer);
    let journal_reloaded = FileSigningJournal::open(&journal_path).unwrap();
    let mut signer_reloaded =
        SirWotsClientSigner::with_journal(master_seed, 1, wallet_pda, journal_reloaded);

    // After restart: signing a DIFFERENT action at gen=0 MUST be rejected!
    assert!(signer_reloaded.sign_action(&wallet, 0, 0, [0x99; 16], &action_other).is_err());

    // After restart: retrying the EXACT same (lane, gen, action_hash, expiry) returns cached 498 B auth!
    let auth0_retry = signer_reloaded.sign_action(&wallet, 0, 0, [0x99; 16], &action0).unwrap();
    assert_eq!(auth0_retry, auth0);

    let _ = std::fs::remove_file(&journal_path);
}

#[test]
fn test_full_solana_pda_wallet_lifecycle_and_cu_meter() {
    let master_seed = [0x42u8; 32];
    let wallet_pda = [0xAAu8; 32];
    let cold_secret = [0x99u8; 32];
    let recovery_root = ColdSecretRecoveryVerifier::derive_root(&cold_secret);
    let mut signer = SirWotsClientSigner::new(master_seed, 1, wallet_pda);

    let mut init_roots = [[0u8; 16]; 4];
    for lane in 0..4u8 {
        init_roots[lane as usize] = signer.derive_keypair(lane, 0, 0).1;
    }
    let mut wallet = SirWotsWalletAccount::init(
        1,
        wallet_pda,
        recovery_root,
        10_000_000_000,
        &init_roots,
    )
    .unwrap();

    // 1. Five consecutive atomic rotations on lane 0 + exact Solana CU measurement!
    for g in 0..5u64 {
        let action = WalletAction::bind_cpi(1000 + g * 10, 1_000_000_000, [g as u8 + 1; 32]);
        let salt = [g as u8 + 0x10; 16];
        let raw_auth = signer.sign_action(&wallet, 0, g, salt, &action).unwrap();
        assert_eq!(raw_auth.len(), 498);

        // Signing a DIFFERENT action at the same generation MUST be rejected!
        let other_action = WalletAction::bind_cpi(1000 + g * 10, 1_000_000_000, [0xEE; 32]);
        assert!(signer.sign_action(&wallet, 0, g, salt, &other_action).is_err());

        // Tamper tests (flip action_hash, next_pk -> MUST fail!)
        let mut bad_action = action;
        bad_action.action_hash[0] ^= 0x01;
        assert_eq!(
            wallet.authorize_and_execute(&raw_auth, &bad_action, 1000),
            Err(WalletError::InvalidSignature)
        );
        let mut bad_auth = raw_auth;
        bad_auth[5] ^= 0x01;
        assert_eq!(
            wallet.authorize_and_execute(&bad_auth, &action, 1000),
            Err(WalletError::InvalidSignature)
        );

        reset_cu_meter();
        let outcome = wallet.authorize_and_execute(&raw_auth, &action, 1000 + g * 10).unwrap();
        let (calls, bytes, sha_cus) = read_cu_meter();
        assert_eq!(outcome, ExecOutcome::Executed { lane_id: 0, new_gen: g + 1 });
        assert_eq!(calls, 305);

        if g == 0 {
            println!(
                "\n[SIRWOTS-128 v1 SOLANA PDA CU METER — AGAVE EXACT] 498 B auth | 24 B/lane | 32 B ctx_id | 33.1 KiB ROM\n\
                 sol_sha256 calls = {} (1x152B chal + 1x64B ctx_id + 302x52B chains + 1x496B root)\n\
                 total hashed     = {} bytes\n\
                 sol_sha256 CUs   = {} CUs (+ ~3,000 CUs est. decode/framing => ~{} CUs total, <19% of 200K tx budget!)",
                calls, bytes, sha_cus, sha_cus + 3_000
            );
        }

        // Replay of just-executed signature MUST fail!
        assert_eq!(
            wallet.authorize_and_execute(&raw_auth, &action, 1000 + g * 10),
            Err(WalletError::InvalidSignature)
        );
    }

    // 2. Multi-lane Constellation bundle test: sign & execute lanes 1, 2, 3 out of order!
    let a1 = WalletAction::bind_cpi(2000, 500_000_000, [0xA1; 32]);
    let a2 = WalletAction::bind_cpi(2000, 500_000_000, [0xA2; 32]);
    let a3 = WalletAction::bind_cpi(2000, 500_000_000, [0xA3; 32]);
    let sig1 = signer.sign_action(&wallet, 1, 0, [1; 16], &a1).unwrap();
    let sig2 = signer.sign_action(&wallet, 2, 0, [2; 16], &a2).unwrap();
    let sig3 = signer.sign_action(&wallet, 3, 0, [3; 16], &a3).unwrap();
    assert_eq!(wallet.authorize_and_execute(&sig3, &a3, 1500).unwrap(), ExecOutcome::Executed { lane_id: 3, new_gen: 1 });
    assert_eq!(wallet.authorize_and_execute(&sig1, &a1, 1500).unwrap(), ExecOutcome::Executed { lane_id: 1, new_gen: 1 });
    assert_eq!(wallet.authorize_and_execute(&sig2, &a2, 1500).unwrap(), ExecOutcome::Executed { lane_id: 2, new_gen: 1 });

    // 3. Spending-limit circuit breaker + expired-tx renewal
    let big_action = WalletAction::bind_cpi(2500, 4_000_000_000, [0xBB; 32]);
    let sig_big = signer.sign_action(&wallet, 1, 1, [0x44; 16], &big_action).unwrap();
    assert_eq!(
        wallet.authorize_and_execute(&sig_big, &big_action, 2000),
        Err(WalletError::SpendingLimitExceeded)
    );
    assert_eq!(
        wallet.authorize_and_execute(&sig_big, &big_action, 2501),
        Err(WalletError::ExpiredAction)
    );
    assert_eq!(
        wallet.renew_expired_lane(&sig_big, &big_action, 2501).unwrap(),
        ExecOutcome::RenewedExpiredOnly { lane_id: 1, new_gen: 2 }
    );

    // 4. P1 #4: Cryptographically bound Recovery (NO caller-supplied boolean!)
    let inflight_action = WalletAction::bind_cpi(5000, 100_000, [0xCC; 32]);
    let inflight_sig = signer.sign_action(&wallet, 2, 1, [0x55; 16], &inflight_action).unwrap();

    signer.bump_recovery_epoch().unwrap();
    let mut fresh_roots = [[0u8; 16]; 4];
    for lane in 0..4u8 {
        fresh_roots[lane as usize] = signer.derive_keypair(lane, 1, 0).1;
    }
    let rec_msg = compute_recovery_message(1, &wallet_pda, 1, &fresh_roots);
    let valid_proof = ColdSecretRecoveryVerifier::create_proof(&cold_secret, &rec_msg);

    // Tampered proof MUST fail!
    let mut bad_proof = valid_proof;
    bad_proof[40] ^= 0x01;
    assert_eq!(
        wallet.recover_wallet(&ColdSecretRecoveryVerifier, &bad_proof, &fresh_roots),
        Err(WalletError::InvalidRecoveryProof)
    );
    // Valid proof with substituted lane roots MUST fail!
    let mut wrong_roots = fresh_roots;
    wrong_roots[0][0] ^= 0x01;
    assert_eq!(
        wallet.recover_wallet(&ColdSecretRecoveryVerifier, &valid_proof, &wrong_roots),
        Err(WalletError::InvalidRecoveryProof)
    );

    // Valid bound proof succeeds & invalidates pre-recovery in-flight sigs!
    wallet.recover_wallet(&ColdSecretRecoveryVerifier, &valid_proof, &fresh_roots).unwrap();
    assert_eq!(wallet.recovery_epoch, 1);
    assert_eq!(
        wallet.authorize_and_execute(&inflight_sig, &inflight_action, 3000),
        Err(WalletError::InvalidSignature)
    );
    let post_sig = signer.sign_action(&wallet, 2, 0, [0x66; 16], &inflight_action).unwrap();
    assert_eq!(
        wallet.authorize_and_execute(&post_sig, &inflight_action, 3000).unwrap(),
        ExecOutcome::Executed { lane_id: 2, new_gen: 1 }
    );
}

#[test]
fn test_export_cross_language_v1_vector() {
    // Deterministic SirWOTS-128 v1 signed vector verified identically by Rust, C++, and Go!
    let master_seed = [0x13u8; 32];
    let mut wallet_pda = [0u8; 32];
    for i in 0..32 {
        wallet_pda[i] = (i as u8).wrapping_mul(7).wrapping_add(1);
    }
    let recovery_root = [0u8; 32];
    let mut signer = SirWotsClientSigner::new(master_seed, 1, wallet_pda);
    let pk0 = signer.derive_keypair(0, 0, 0).1;
    let wallet = SirWotsWalletAccount::init(1, wallet_pda, recovery_root, 1_000_000, &[pk0]).unwrap();

    let mut action_hash = [0u8; 32];
    for i in 0..32 {
        action_hash[i] = (i as u8).wrapping_mul(19).wrapping_add(3);
    }
    let action = WalletAction {
        expiry_slot: 5000,
        amount_lamports: 0,
        action_hash,
    };
    let salt: [u8; 16] = [
        0xca, 0xfe, 0x00, 0x00, 0xca, 0xfe, 0x00, 0x01,
        0xca, 0xfe, 0x00, 0x02, 0xca, 0xfe, 0x00, 0x03,
    ];
    let raw_auth = signer
        .sign_action_with_raw_salt_unchecked(&wallet, 0, 0, salt, &action)
        .unwrap();
    let auth = SirWotsAuth::from_bytes(&raw_auth).unwrap();

    let ctx64 = build_context_64(DOMAIN_CHAIN, 1, &wallet_pda, 0, 0, 0);
    let ctx_hash = sha256_slices_ref(&[&ctx64]);
    let mut ctx_id = [0u8; CTX_ID_LEN];
    ctx_id.copy_from_slice(&ctx_hash[0..CTX_ID_LEN]);

    let chal_digest = compute_challenge_128(&wallet, 0, &wallet.lanes[0], &auth, &action);
    let digits = unrank_sirwots_29_25_302(&chal_digest);

    // Verify in Rust
    let mut w_check = wallet.clone();
    assert_eq!(
        w_check.authorize_and_execute(&raw_auth, &action, 4999).unwrap(),
        ExecOutcome::Executed { lane_id: 0, new_gen: 1 }
    );

    // Emit C++ header `../sirwots_v1/test_vector_v1.h` so C++ verifies the EXACT SAME bytes!
    fn fmt_bytes(b: &[u8]) -> String {
        b.iter().map(|x| format!("0x{:02x}", x)).collect::<Vec<_>>().join(", ")
    }
    let header = format!(
        "#pragma once\n\
         // AUTO-GENERATED canonical SirWOTS-128 v1 cross-language test vector (Rust -> C++ / Go)\n\
         #include <cstdint>\n\
         namespace sirwots_v1_vec {{\n\
         static constexpr uint32_t NETWORK_ID = 1;\n\
         static constexpr uint32_t LANE_ID = 0;\n\
         static constexpr uint32_t RECOVERY_EPOCH = 0;\n\
         static constexpr uint64_t GEN = 0;\n\
         static constexpr uint64_t EXPIRY_SLOT = 5000;\n\
         static constexpr uint8_t WALLET_PDA[32] = {{ {} }};\n\
         static constexpr uint8_t ACTION_HASH[32] = {{ {} }};\n\
         static constexpr uint8_t PK_ROOT[16] = {{ {} }};\n\
         static constexpr uint8_t NEXT_PK[16] = {{ {} }};\n\
         static constexpr uint8_t SALT[16] = {{ {} }};\n\
         static constexpr uint8_t CTX_ID[32] = {{ {} }};\n\
         static constexpr uint8_t CHAL_DIGEST[16] = {{ {} }};\n\
         static constexpr uint8_t DIGITS[29] = {{ {} }};\n\
         static constexpr uint8_t AUTH_498[498] = {{ {} }};\n\
         }} // namespace sirwots_v1_vec\n",
        fmt_bytes(&wallet_pda),
        fmt_bytes(&action_hash),
        fmt_bytes(&pk0),
        fmt_bytes(&auth.next_pk),
        fmt_bytes(&salt),
        fmt_bytes(&ctx_id),
        fmt_bytes(&chal_digest),
        fmt_bytes(&digits),
        fmt_bytes(&raw_auth),
    );
    let out_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../sirwots_v1/test_vector_v1.h");
    std::fs::write(&out_path, header).unwrap();
}

#[test]
fn test_deployable_solana_program_and_xmss_multi_recovery() {
    use sirwots_solana_wallet::recovery::{ColdXmssRecoverySigner, XMSS_RECOVERY_PROOF_LEN};
    use sirwots_solana_wallet::solana_program::{
        compute_cpi_action_hash, process_instruction, unpack_wallet_account, CpiAccountMeta,
        CpiDispatcher, ERR_INVALID_RECOVERY, ERR_INVALID_SIGNATURE, ERR_PRIVILEGE_ESCALATION,
        IX_AUTHORIZE_AND_EXECUTE, IX_INITIALIZE, IX_RECOVER_WALLET, IX_RENEW_EXPIRED_LANE,
        WALLET_HEADER_LEN,
    };

    struct RecordedCpi {
        program_id: [u8; 32],
        accounts: Vec<CpiAccountMeta>,
        data: Vec<u8>,
        authority_seed: [u8; 32],
        bump: u8,
    }
    struct MockCpi {
        calls: Vec<RecordedCpi>,
    }
    impl CpiDispatcher for MockCpi {
        fn invoke_signed_cpi(
            &mut self,
            target_program_id: &[u8; 32],
            requested_accounts: &[CpiAccountMeta],
            cpi_data: &[u8],
            authority_seed: &[u8; 32],
            pda_bump: u8,
        ) -> Result<(), u64> {
            self.calls.push(RecordedCpi {
                program_id: *target_program_id,
                accounts: requested_accounts.to_vec(),
                data: cpi_data.to_vec(),
                authority_seed: *authority_seed,
                bump: pda_bump,
            });
            Ok(())
        }
    }

    let wallet_pda = [0xDEu8; 32];
    let pda_bump = 253u8;
    let hot_seed = [0x21u8; 32];
    let cold_seed = [0x88u8; 32];

    let cold_recovery = ColdXmssRecoverySigner::generate(cold_seed, 1, wallet_pda);
    let recovery_root = cold_recovery.recovery_root();
    assert_eq!(XMSS_RECOVERY_PROOF_LEN, 770);

    let mut signer = SirWotsClientSigner::new(hot_seed, 1, wallet_pda);
    let mut init_roots = [[0u8; 16]; 4];
    for lane in 0..4u8 {
        init_roots[lane as usize] = signer.derive_keypair(lane, 0, 0).1;
    }

    // 1. IX_INITIALIZE (0x00) -> packs into exact 192-byte Solana PDA account!
    let mut account_data = vec![0u8; WALLET_HEADER_LEN + 4 * 24];
    assert_eq!(account_data.len(), 192);
    let mut init_ix = Vec::new();
    init_ix.push(IX_INITIALIZE);
    init_ix.push(pda_bump);
    init_ix.extend_from_slice(&1u32.to_be_bytes());
    init_ix.extend_from_slice(&recovery_root);
    init_ix.extend_from_slice(&5_000_000_000u64.to_be_bytes());
    init_ix.push(4u8);
    for r in &init_roots {
        init_ix.extend_from_slice(r);
    }
    let mut cpi = MockCpi { calls: Vec::new() };
    process_instruction(&wallet_pda, &mut account_data, &[], 100, &init_ix, &mut cpi).unwrap();

    // 2. IX_AUTHORIZE_AND_EXECUTE (0x01) with FULL MCA2 account-list binding + privilege separation!
    let (wallet_view, bump_out) = unpack_wallet_account(&account_data).unwrap();
    assert_eq!(bump_out, pda_bump);
    let target_prog = [0x33u8; 32];
    let alice = [0xA1u8; 32];
    let bob = [0xB2u8; 32];
    let attacker = [0xEEu8; 32];
    let cpi_payload = b"TRANSFER_1_SOL_TO_ALICE";
    let amount = 1_000_000_000u64;

    // The entrypoint grants the derived vault effective signer privilege for CPI.
    let vault = [0x51u8; 32];
    let avail_accts = [
        CpiAccountMeta { pubkey: vault, is_writable: true, is_signer: true },
        CpiAccountMeta { pubkey: alice, is_writable: true, is_signer: false },
        CpiAccountMeta { pubkey: bob, is_writable: true, is_signer: false },
    ];
    let req_accts = [
        CpiAccountMeta { pubkey: vault, is_writable: true, is_signer: true },
        CpiAccountMeta { pubkey: alice, is_writable: true, is_signer: false },
        CpiAccountMeta { pubkey: bob, is_writable: false, is_signer: false },
    ];
    let action_hash = compute_cpi_action_hash(amount, &target_prog, &req_accts, cpi_payload).unwrap();
    let action = WalletAction {
        expiry_slot: 500,
        amount_lamports: amount,
        action_hash,
    };
    let auth0 = signer.sign_action(&wallet_view, 0, 0, [0x7Au8; 16], &action).unwrap();

    let mut exec_ix = Vec::new();
    exec_ix.push(IX_AUTHORIZE_AND_EXECUTE);
    exec_ix.extend_from_slice(&auth0);
    exec_ix.extend_from_slice(&500u64.to_be_bytes());
    exec_ix.extend_from_slice(&amount.to_be_bytes());
    exec_ix.extend_from_slice(&target_prog);
    exec_ix.push(req_accts.len() as u8);
    for a in &req_accts {
        exec_ix.push((if a.is_writable { 1 } else { 0 }) | (if a.is_signer { 2 } else { 0 }));
    }
    exec_ix.extend_from_slice(cpi_payload);
    assert!(exec_ix.len() < 1232);

    // Attack A: Substitute destination account `alice` -> `attacker` (same cpi_payload!) -> MUST FAIL!
    let mut subst_accts = avail_accts;
    subst_accts[1].pubkey = attacker;
    assert_eq!(
        process_instruction(&wallet_pda, &mut account_data, &subst_accts, 200, &exec_ix, &mut cpi),
        Err(ERR_INVALID_SIGNATURE)
    );
    // Attack B: Reorder accounts (`alice` <-> `bob`) -> MUST FAIL!
    let mut reordered = avail_accts;
    reordered.swap(1, 2);
    assert_eq!(
        process_instruction(&wallet_pda, &mut account_data, &reordered, 200, &exec_ix, &mut cpi),
        Err(ERR_INVALID_SIGNATURE)
    );
    // Attack C: Privilege escalation (`alice` read-only in outer tx, requested writable) -> MUST FAIL!
    let mut ro_accts = avail_accts;
    ro_accts[1].is_writable = false;
    assert_eq!(
        process_instruction(&wallet_pda, &mut account_data, &ro_accts, 200, &exec_ix, &mut cpi),
        Err(ERR_PRIVILEGE_ESCALATION)
    );

    // The state account address alone never grants CPI signer privilege.
    let mut unsigned = avail_accts;
    unsigned[0] = CpiAccountMeta { pubkey: wallet_pda, is_writable: true, is_signer: false };
    let before = account_data.clone();
    assert_eq!(
        process_instruction(&wallet_pda, &mut account_data, &unsigned, 200, &exec_ix, &mut cpi),
        Err(ERR_PRIVILEGE_ESCALATION)
    );
    assert_eq!(account_data, before);
    assert!(cpi.calls.is_empty());

    process_instruction(&wallet_pda, &mut account_data, &avail_accts, 200, &exec_ix, &mut cpi).unwrap();
    assert_eq!(cpi.calls.len(), 1);
    assert_eq!(cpi.calls[0].program_id, target_prog);
    assert_eq!(cpi.calls[0].accounts, req_accts);
    assert_eq!(cpi.calls[0].data, cpi_payload);
    assert_eq!(cpi.calls[0].authority_seed, wallet_pda);
    assert_eq!(cpi.calls[0].bump, pda_bump);
    let (w_after, _) = unpack_wallet_account(&account_data).unwrap();
    assert_eq!(w_after.lanes[0].gen, 1);

    // 3. IX_RENEW_EXPIRED_LANE (0x02) -> rotates expired lane WITHOUT firing CPI!
    let exp_action = WalletAction::bind_cpi(300, 100, [0x44; 32]);
    let exp_auth = signer.sign_action(&w_after, 1, 0, [0x8Bu8; 16], &exp_action).unwrap();
    let mut renew_ix = Vec::new();
    renew_ix.push(IX_RENEW_EXPIRED_LANE);
    renew_ix.extend_from_slice(&exp_auth);
    renew_ix.extend_from_slice(&300u64.to_be_bytes());
    renew_ix.extend_from_slice(&100u64.to_be_bytes());
    renew_ix.extend_from_slice(&exp_action.action_hash);
    process_instruction(&wallet_pda, &mut account_data, &[], 301, &renew_ix, &mut cpi).unwrap();
    assert_eq!(cpi.calls.len(), 1);
    assert_eq!(unpack_wallet_account(&account_data).unwrap().0.lanes[1].gen, 1);

    // 4. Three consecutive post-quantum cold recoveries (epoch 0 -> 1 -> 2 -> 3) via 770 B XMSS-SirWOTS!
    let mut prev_proof = [0u8; XMSS_RECOVERY_PROOF_LEN];
    for ep in 0..3u32 {
        signer.bump_recovery_epoch().unwrap();
        let mut new_roots = [[0u8; 16]; 4];
        for lane in 0..4u8 {
            new_roots[lane as usize] = signer.derive_keypair(lane, ep + 1, 0).1;
        }
        let rec_msg = compute_recovery_message(1, &wallet_pda, ep + 1, &new_roots);
        let proof = cold_recovery.sign_recovery(ep, [ep as u8 + 1; 16], &rec_msg);

        let mut rec_ix = Vec::new();
        rec_ix.push(IX_RECOVER_WALLET);
        rec_ix.extend_from_slice(&proof);
        rec_ix.push(4u8);
        for r in &new_roots {
            rec_ix.extend_from_slice(r);
        }
        assert_eq!(rec_ix.len(), 836);

        let mut bad_ix = rec_ix.clone();
        bad_ix[600] ^= 0x01;
        assert_eq!(
            process_instruction(&wallet_pda, &mut account_data, &[], 400 + ep as u64, &bad_ix, &mut cpi),
            Err(ERR_INVALID_RECOVERY)
        );
        if ep > 0 {
            let mut replay_ix = rec_ix.clone();
            replay_ix[1..1 + XMSS_RECOVERY_PROOF_LEN].copy_from_slice(&prev_proof);
            assert_eq!(
                process_instruction(&wallet_pda, &mut account_data, &[], 400 + ep as u64, &replay_ix, &mut cpi),
                Err(ERR_INVALID_RECOVERY)
            );
        }

        reset_cu_meter();
        process_instruction(&wallet_pda, &mut account_data, &[], 400 + ep as u64, &rec_ix, &mut cpi).unwrap();
        let (calls, bytes, cus) = read_cu_meter();
        if ep == 0 {
            println!(
                "\n[XMSS-SIRWOTS 256-RECOVERY CU METER — AGAVE EXACT] 770 B proof (836 B ix << 1,232 B Solana MTU!)\n\
                 sol_sha256 calls = {} (1 rec_msg + 9 Merkle + 305 SirWOTS)\n\
                 total hashed     = {} bytes\n\
                 sol_sha256 CUs   = {} CUs (<19% of 200K default tx budget, fits in 1 single Solana tx!)",
                calls, bytes, cus
            );
        }
        let (w_rec, _) = unpack_wallet_account(&account_data).unwrap();
        assert_eq!(w_rec.recovery_epoch, ep + 1);
        assert_eq!(w_rec.spent_lamports, 0);
        prev_proof = proof;
    }
}

#[test]
fn test_nist_fips205_slh_dsa_128s_stateless_cold_recovery() {
    use sirwots_solana_wallet::slh_dsa_128s::{
        SlhDsaSha2_128sRecoveryVerifier, SlhDsaSha2_128sSigner, SLH_SIG_LEN,
    };

    assert_eq!(SLH_SIG_LEN, 7_856);
    let wallet_pda = [0xF1u8; 32];
    let hot_seed = [0x33u8; 32];

    // 1. Real NIST FIPS 205 SLH-DSA-SHA2-128s cold keypair -> exact 32-byte pubkey fits in `recovery_root`!
    let cold_slh = SlhDsaSha2_128sSigner::keygen([0x11u8; 16], [0x22u8; 16], [0x33u8; 16]);
    let recovery_root = cold_slh.public_key_32();

    let mut hot_signer = SirWotsClientSigner::new(hot_seed, 1, wallet_pda);
    let init_roots = [
        hot_signer.derive_keypair(0, 0, 0).1,
        hot_signer.derive_keypair(1, 0, 0).1,
    ];
    let mut wallet =
        SirWotsWalletAccount::init(1, wallet_pda, recovery_root, 10_000_000_000, &init_roots)
            .unwrap();

    // 2. Everyday hot payment uses ONLY 498 B SIR-WOTS (ZERO SLH-DSA overhead!)
    let act = WalletAction::bind_cpi(1000, 100_000, [0x55; 32]);
    let hot_auth = hot_signer.sign_action(&wallet, 0, 0, [0x01; 16], &act).unwrap();
    assert_eq!(
        wallet.authorize_and_execute(&hot_auth, &act, 500).unwrap(),
        ExecOutcome::Executed { lane_id: 0, new_gen: 1 }
    );

    // 3. Emergency stateless cold recovery via NIST FIPS 205 SLH-DSA-SHA2-128s (7,856 B sig)
    hot_signer.bump_recovery_epoch().unwrap();
    let fresh_roots = [
        hot_signer.derive_keypair(0, 1, 0).1,
        hot_signer.derive_keypair(1, 1, 0).1,
    ];
    let rec_msg = compute_recovery_message(1, &wallet_pda, 1, &fresh_roots);
    let slh_sig = cold_slh.sign(&rec_msg, [0x99u8; 16]);

    // Tamper checks (flip FORS byte, flip HT byte, substitute lane root -> all MUST fail!)
    let mut bad_sig_fors = slh_sig;
    bad_sig_fors[100] ^= 0x01;
    assert_eq!(
        wallet.recover_wallet(&SlhDsaSha2_128sRecoveryVerifier, &bad_sig_fors, &fresh_roots),
        Err(WalletError::InvalidRecoveryProof)
    );
    let mut bad_sig_ht = slh_sig;
    bad_sig_ht[4000] ^= 0x01;
    assert_eq!(
        wallet.recover_wallet(&SlhDsaSha2_128sRecoveryVerifier, &bad_sig_ht, &fresh_roots),
        Err(WalletError::InvalidRecoveryProof)
    );
    let mut wrong_roots = fresh_roots;
    wrong_roots[0][0] ^= 0x01;
    assert_eq!(
        wallet.recover_wallet(&SlhDsaSha2_128sRecoveryVerifier, &slh_sig, &wrong_roots),
        Err(WalletError::InvalidRecoveryProof)
    );

    // Valid NIST FIPS 205 SLH-DSA-SHA2-128s stateless recovery succeeds!
    reset_cu_meter();
    wallet
        .recover_wallet(&SlhDsaSha2_128sRecoveryVerifier, &slh_sig, &fresh_roots)
        .unwrap();
    let (calls, bytes, cus) = read_cu_meter();
    println!(
        "\n[NIST FIPS 205 SLH-DSA-SHA2-128s STATELESS RECOVERY VERIFIED] 32 B pubkey | 7,856 B sig\n\
         sol_sha256 calls = {} | total hashed = {} bytes | sol_sha256 CUs = {} CUs (emergency cold recovery only; 0% overhead on hot txs!)",
        calls, bytes, cus
    );
    assert_eq!(wallet.recovery_epoch, 1);
    assert_eq!(wallet.lanes[0].pk_root, fresh_roots[0]);
}

#[test]
fn test_nist_sp800_208_two_phase_burn_crash_and_epoch_floor() {
    use sirwots_solana_wallet::signer::{LaneJournalRecord, SigningJournal};
    let journal_path = std::env::temp_dir().join("sirwots_test_sjn2_burn_crash.bin");
    let _ = std::fs::remove_file(&journal_path);

    let seed = [0x91u8; 32];
    let wallet_pda = [0x33u8; 32];
    let network_id = 1u32;

    let j1 = FileSigningJournal::open(&journal_path).unwrap();
    let mut signer = SirWotsClientSigner::with_journal(seed, network_id, wallet_pda, j1);
    let (_, r0) = signer.derive_keypair(0, 0, 0);
    let (_, r1) = signer.derive_keypair(1, 0, 0);
    let wallet = SirWotsWalletAccount::init(
        network_id,
        wallet_pda,
        [0xAA; 32],
        10_000,
        &[r0, r1],
    )
    .unwrap();

    let action = WalletAction::bind_cpi(999, 100, [0x77; 32]);

    // 1. Simulate a crash right after Phase 1 (`reserve_lane` wrote Burned) and BEFORE Phase 2 (`commit_lane`).
    let burn_rec = LaneJournalRecord {
        is_ready: false,
        recovery_epoch: 0,
        gen: 0,
        expiry_slot: action.expiry_slot,
        action_hash: action.action_hash,
        auth_bytes: [0u8; SIRWOTS_AUTH_LEN],
    };
    signer.journal.reserve_lane(0, &burn_rec).unwrap();
    drop(signer);

    // 2. Restart process from disk: Burned key MUST refuse both re-signing AND replay!
    let j2 = FileSigningJournal::open(&journal_path).unwrap();
    let mut restarted = SirWotsClientSigner::with_journal(seed, network_id, wallet_pda, j2);
    let err_same = restarted
        .sign_action(&wallet, 0, 0, [0x11; 16], &action)
        .unwrap_err();
    assert!(err_same.contains("burned mid-sign"), "unexpected err: {}", err_same);

    let other_action = WalletAction::bind_cpi(999, 100, [0x88; 32]);
    let err_diff = restarted
        .sign_action(&wallet, 0, 0, [0x22; 16], &other_action)
        .unwrap_err();
    assert!(err_diff.contains("refusing to reuse"), "unexpected err: {}", err_diff);

    // 3. Monotonic epoch_floor survives restart and permanently blocks retired epochs!
    restarted.bump_recovery_epoch().unwrap();
    assert_eq!(restarted.journal.epoch_floor(), 1);
    assert_eq!(restarted.journal.reset_for_epoch(1), Err("JOURNAL_EPOCH_ROLLBACK"));
    assert_eq!(restarted.journal.reset_for_epoch(0), Err("JOURNAL_EPOCH_ROLLBACK"));
    drop(restarted);

    let j3 = FileSigningJournal::open(&journal_path).unwrap();
    assert_eq!(j3.epoch_floor(), 1);
    let mut stale_epoch_signer = SirWotsClientSigner::with_journal(seed, network_id, wallet_pda, j3);
    // `stale_epoch_signer.recovery_epoch` defaults to 0 (< epoch_floor = 1) -> MUST BE REJECTED!
    let err_epoch = stale_epoch_signer
        .sign_action(&wallet, 1, 0, [0x33; 16], &action)
        .unwrap_err();
    assert!(err_epoch.contains("retired recovery epoch"), "unexpected err: {}", err_epoch);

    let _ = std::fs::remove_file(&journal_path);
}

#[test]
fn dw2_spent_leaves_survive_serialization_and_legacy_upgrade() {
    use sirwots_solana_wallet::solana_program::{pack_dw2_account, unpack_dw2_account, DW2_ACCOUNT_LEN};
    use sirwots_solana_wallet::windowed::{ChainMode, DualWindowState, ORDINARY_LEAVES};

    let mut st = DualWindowState::new(ChainMode::SolanaExpiry, 1, [2; 32], 0, [3; 16], [4; 16]);
    let mut bytes = [0; DW2_ACCOUNT_LEN];
    st.intent_bitmap = 1 << 5;
    st.spent_leaf_bitmap = 1 << 9;
    pack_dw2_account(&st, &[7; 32], 222, &mut bytes).unwrap();
    assert_eq!(unpack_dw2_account(&bytes).unwrap(), (st, [7; 32], 222));

    bytes[116..120].fill(0); // Padding in a partially used legacy window.
    let (used, _, _) = unpack_dw2_account(&bytes).unwrap();
    assert_eq!(used.spent_leaf_bitmap, (1 << ORDINARY_LEAVES) - 1);
    bytes[112..116].fill(0); // A legacy window with no settled payments.
    assert_eq!(unpack_dw2_account(&bytes).unwrap().0.spent_leaf_bitmap, 0);
}

#[test]
fn dw2_journal_seals_a_window_with_unrecorded_finalized_leaves() {
    use sirwots_solana_wallet::windowed::{
        signer::{DurableDualWindowSigner, ReconcileStatus}, ChainMode, ORDINARY_LEAVES,
    };
    let journal = std::env::temp_dir().join(format!("dw2-sealed-{}.journal", std::process::id()));
    let open = || DurableDualWindowSigner::open(
        ChainMode::SolanaExpiry, [1; 32], 2, [3; 32], 0, &journal,
    ).unwrap();
    let all = (1 << ORDINARY_LEAVES) - 1;
    let mut signer = open();
    assert_eq!(signer.reconcile_with_onchain(0, 0).unwrap(), ReconcileStatus::InSync);
    assert_eq!(signer.reconcile_with_onchain(0, 1 << 5).unwrap(), ReconcileStatus::StaleBackupSealed {
        onchain_window_id: 0, sealed_leaves_mask: all, recommended_next_window: 1,
    });
    drop(signer);
    let mut restored = open();
    assert_eq!(restored.used_leaves_mask(0), all);
    assert_eq!(restored.reconcile_with_onchain(0, 1 << 5).unwrap(), ReconcileStatus::InSync);
    assert_eq!(restored.used_leaves_mask(1), 0);
    std::fs::remove_file(journal).unwrap();
}
