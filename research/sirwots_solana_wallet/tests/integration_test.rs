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
        compute_cpi_action_hash, process_instruction, unpack_wallet_account, CpiAccountMeta, CpiDispatcher,
        ERR_INVALID_ACCOUNT, ERR_INVALID_RECOVERY, ERR_INVALID_SIGNATURE, MAX_CPI_ACCOUNTS,
        IX_AUTHORIZE_AND_EXECUTE, IX_INITIALIZE, IX_RECOVER_WALLET,
        IX_RENEW_EXPIRED_LANE, WALLET_HEADER_LEN,
    };

    struct MockCpi {
        calls: Vec<([u8; 32], Vec<u8>, u8)>,
        forwarded_accounts: Vec<CpiAccountMeta>,
    }
    impl CpiDispatcher for MockCpi {
        fn invoke_signed_cpi(
            &mut self,
            target_program_id: &[u8; 32],
            accounts: &[CpiAccountMeta],
            cpi_data: &[u8],
            _wallet_pda: &[u8; 32],
            pda_bump: u8,
        ) -> Result<(), u64> {
            self.forwarded_accounts = accounts.to_vec();
            self.calls.push((*target_program_id, cpi_data.to_vec(), pda_bump));
            Ok(())
        }
    }

    let wallet_pda = [0xDEu8; 32];
    let pda_bump = 253u8;
    let hot_seed = [0x21u8; 32];
    let cold_seed = [0x88u8; 32];

    // 1. Generate 256-recovery Height-8 XMSS-SirWOTS cold keyset (32 B Merkle root!)
    let cold_recovery = ColdXmssRecoverySigner::generate(cold_seed, 1, wallet_pda);
    let recovery_root = cold_recovery.recovery_root();
    assert_eq!(XMSS_RECOVERY_PROOF_LEN, 770);

    let mut signer = SirWotsClientSigner::new(hot_seed, 1, wallet_pda);
    let mut init_roots = [[0u8; 16]; 4];
    for lane in 0..4u8 {
        init_roots[lane as usize] = signer.derive_keypair(lane, 0, 0).1;
    }

    // 2. IX_INITIALIZE (0x00) -> packs into exact 192-byte Solana PDA account!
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
    let mut cpi = MockCpi { calls: Vec::new(), forwarded_accounts: Vec::new() };
    process_instruction(&wallet_pda, &mut account_data, 100, &init_ix, &[], &mut cpi).unwrap();

    // 3. IX_AUTHORIZE_AND_EXECUTE (0x01) -> verifies 498 B SirWOTS auth, rotates lane, fires CPI!
    let (wallet_view, bump_out) = unpack_wallet_account(&account_data).unwrap();
    assert_eq!(bump_out, pda_bump);
    let target_prog = [0x33u8; 32];
    let cpi_payload = b"TRANSFER_1_SOL_TO_ALICE";
    let amount = 1_000_000_000u64;
    let source = CpiAccountMeta { pubkey: [0x11; 32], is_writable: true, is_signer: true };
    let destination = CpiAccountMeta { pubkey: [0x22; 32], is_writable: true, is_signer: false };
    let accounts = [source, destination, source];
    let action_hash = compute_cpi_action_hash(amount, &target_prog, &accounts, cpi_payload).unwrap();
    assert_eq!(action_hash, [
        0x24, 0x9b, 0xfb, 0xbb, 0xca, 0x8d, 0x8b, 0x65,
        0xb8, 0x83, 0x99, 0xd5, 0x02, 0x41, 0x76, 0x26,
        0x98, 0xb1, 0xc1, 0x6e, 0x39, 0x5e, 0x2b, 0xd8,
        0x66, 0xe8, 0xe4, 0xee, 0x2d, 0x70, 0x28, 0xd8,
    ]);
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
    exec_ix.extend_from_slice(cpi_payload);
    assert!(exec_ix.len() < 1232); // Fits easily inside 1 Solana tx!

    for count in [0, MAX_CPI_ACCOUNTS] {
        assert!(compute_cpi_action_hash(amount, &target_prog, &vec![source; count], cpi_payload).is_ok());
    }
    assert_eq!(
        compute_cpi_action_hash(amount, &target_prog, &[source; MAX_CPI_ACCOUNTS + 1], cpi_payload),
        Err(ERR_INVALID_ACCOUNT)
    );
    let before = account_data.clone();
    let changed_key = CpiAccountMeta { pubkey: [0x44; 32], ..destination };
    let changed_write = CpiAccountMeta { is_writable: false, ..destination };
    let changed_signer = CpiAccountMeta { is_signer: true, ..destination };
    for different_accounts in [
        vec![source, changed_key, source],
        vec![source, changed_write, source],
        vec![source, changed_signer, source],
        vec![destination, source, source],
        vec![source, destination],
        vec![source, destination, source, destination],
    ] {
        assert_eq!(
            process_instruction(&wallet_pda, &mut account_data, 200, &exec_ix, &different_accounts, &mut cpi),
            Err(ERR_INVALID_SIGNATURE)
        );
        assert_eq!(account_data, before);
        assert!(cpi.calls.is_empty());
    }
    process_instruction(&wallet_pda, &mut account_data, 200, &exec_ix, &accounts, &mut cpi).unwrap();
    assert_eq!(cpi.forwarded_accounts, accounts);
    assert_eq!(cpi.calls.len(), 1);
    assert_eq!(cpi.calls[0].0, target_prog);
    assert_eq!(cpi.calls[0].1, cpi_payload);
    assert_eq!(cpi.calls[0].2, pda_bump);
    let (w_after, _) = unpack_wallet_account(&account_data).unwrap();
    assert_eq!(w_after.lanes[0].gen, 1);

    // 4. IX_RENEW_EXPIRED_LANE (0x02) -> rotates expired lane WITHOUT firing CPI!
    // Pending authorizations from the old transcript can still retire after expiry.
    let old_cpi_hash = sha256_slices_ref(&[&target_prog, cpi_payload]);
    let exp_action = WalletAction::bind_cpi(300, 100, old_cpi_hash);
    let exp_auth = signer.sign_action(&w_after, 1, 0, [0x8Bu8; 16], &exp_action).unwrap();
    let mut old_exec = exec_ix.clone();
    old_exec[1..499].copy_from_slice(&exp_auth);
    old_exec[499..507].copy_from_slice(&exp_action.expiry_slot.to_be_bytes());
    old_exec[507..515].copy_from_slice(&exp_action.amount_lamports.to_be_bytes());
    let before = account_data.clone();
    assert_eq!(
        process_instruction(&wallet_pda, &mut account_data, 300, &old_exec, &accounts, &mut cpi),
        Err(ERR_INVALID_SIGNATURE)
    );
    assert_eq!(account_data, before);
    assert_eq!(cpi.calls.len(), 1);
    let mut renew_ix = Vec::new();
    renew_ix.push(IX_RENEW_EXPIRED_LANE);
    renew_ix.extend_from_slice(&exp_auth);
    renew_ix.extend_from_slice(&300u64.to_be_bytes());
    renew_ix.extend_from_slice(&100u64.to_be_bytes());
    renew_ix.extend_from_slice(&exp_action.action_hash);
    process_instruction(&wallet_pda, &mut account_data, 301, &renew_ix, &[], &mut cpi).unwrap();
    assert_eq!(cpi.calls.len(), 1); // NO CPI executed!
    assert_eq!(unpack_wallet_account(&account_data).unwrap().0.lanes[1].gen, 1);

    // 5. Three consecutive post-quantum cold recoveries (epoch 0 -> 1 -> 2 -> 3) via 770 B XMSS-SirWOTS!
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
        // Entire multi-recovery instruction = 836 bytes << 1,232 B Solana UDP MTU!
        assert_eq!(rec_ix.len(), 836);

        // Tampered Merkle sibling MUST fail!
        let mut bad_ix = rec_ix.clone();
        bad_ix[600] ^= 0x01;
        assert_eq!(
            process_instruction(&wallet_pda, &mut account_data, 400 + ep as u64, &bad_ix, &[], &mut cpi),
            Err(ERR_INVALID_RECOVERY)
        );

        // Replaying previous epoch's recovery proof MUST fail!
        if ep > 0 {
            let mut replay_ix = rec_ix.clone();
            replay_ix[1..1 + XMSS_RECOVERY_PROOF_LEN].copy_from_slice(&prev_proof);
            assert_eq!(
                process_instruction(&wallet_pda, &mut account_data, 400 + ep as u64, &replay_ix, &[], &mut cpi),
                Err(ERR_INVALID_RECOVERY)
            );
        }

        // Valid XMSS-SirWOTS recovery succeeds & meters exact Agave sol_sha256 CUs!
        reset_cu_meter();
        process_instruction(&wallet_pda, &mut account_data, 400 + ep as u64, &rec_ix, &[], &mut cpi).unwrap();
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
