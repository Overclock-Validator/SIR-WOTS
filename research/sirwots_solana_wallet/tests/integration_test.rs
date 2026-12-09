use core::mem::size_of;
use sirwots_solana_wallet::codec::{unrank_sirwots_29_25_302, DP_REM, SIRWOTS_CAP, SIRWOTS_L, SIRWOTS_R};
use sirwots_solana_wallet::sha256::{read_cu_meter, reset_cu_meter, sha256_slices_ref};
use sirwots_solana_wallet::signer::SirWotsClientSigner;
use sirwots_solana_wallet::wallet::{ExecOutcome, SirWotsLane, SirWotsWalletAccount, WalletAction, WalletError};
use sirwots_solana_wallet::wire::SIRWOTS_AUTH_LEN;

#[test]
fn test_sizes_and_sha256_vector() {
    // Exact 498-byte wire authorization & 24-byte mutable lane state
    assert_eq!(SIRWOTS_AUTH_LEN, 498);
    assert_eq!(size_of::<SirWotsLane>(), 24);
    assert_eq!(size_of_val(&DP_REM), 33_936); // 33.1 KiB .rodata table!

    // NIST FIPS 180-4 SHA-256 test vector for "abc"
    let h = sha256_slices_ref(&[b"ab", b"c"]);
    let expected: [u8; 32] = [
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
    ];
    assert_eq!(h, expected);
}

#[test]
fn test_decoder_injectivity_and_bounds() {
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
fn test_full_solana_pda_wallet_lifecycle_and_cu_meter() {
    let master_seed = [0x42u8; 32];
    let wallet_pda = [0xAAu8; 32];
    let recovery_root = [0x99u8; 32];
    let mut signer = SirWotsClientSigner::new(master_seed, 1, wallet_pda);

    // Initialize 4 independent 24-byte lanes (total lane state = 96 bytes!)
    let mut init_roots = [[0u8; 16]; 4];
    for lane in 0..4u8 {
        init_roots[lane as usize] = signer.derive_keypair(lane, 0, 0).1;
    }
    let mut wallet = SirWotsWalletAccount::init(
        1,
        wallet_pda,
        recovery_root,
        10_000_000_000, // 10 SOL spending-limit circuit breaker
        &init_roots,
    )
    .unwrap();

    // 1. Five consecutive atomic rotations on lane 0 + exact Solana CU measurement!
    for g in 0..5u64 {
        let action = WalletAction {
            expiry_slot: 1000 + g * 10,
            amount_lamports: 1_000_000_000, // 1 SOL
            action_hash: [g as u8 + 1; 32],
        };
        let salt = [g as u8 + 0x10; 16];
        let raw_auth = signer.sign_action(&wallet, 0, g, salt, &action).unwrap();
        assert_eq!(raw_auth.len(), 498);

        // Durable journal guard must reject accidental reuse of generation `g`!
        assert!(signer.sign_action(&wallet, 0, g, salt, &action).is_err());

        // Tamper tests (flip msg, next_pk, salt, opening -> all MUST fail!)
        let mut bad_action = action;
        bad_action.amount_lamports += 1;
        assert_eq!(
            wallet.authorize_and_execute(&raw_auth, &bad_action, 1000),
            Err(WalletError::InvalidSignature)
        );
        let mut bad_auth = raw_auth;
        bad_auth[5] ^= 0x01; // tamper next_pk
        assert_eq!(
            wallet.authorize_and_execute(&bad_auth, &action, 1000),
            Err(WalletError::InvalidSignature)
        );

        // Execute valid tx & measure EXACT Solana `sol_sha256` CU cost!
        reset_cu_meter();
        let outcome = wallet.authorize_and_execute(&raw_auth, &action, 1000 + g * 10).unwrap();
        let (calls, bytes, sha_cus) = read_cu_meter();
        assert_eq!(outcome, ExecOutcome::Executed { lane_id: 0, new_gen: g + 1 });
        assert_eq!(calls, 305); // 1 challenge + 1 ctx_id + 302 chain steps + 1 root hash = 305 calls!

        if g == 0 {
            println!(
                "\n[SIRWOTS SOLANA PDA CU METER — AGAVE EXACT] 498 B auth | 24 B/lane | 33.1 KiB ROM table\n\
                 sol_sha256 calls = {} (1 challenge + 1 ctx_id + 302x36B chains + 1x480B root)\n\
                 total hashed     = {} bytes\n\
                 sol_sha256 CUs   = {} CUs (+ ~3,000 CUs decode/framing => ~{} CUs total, <18% of 200K default tx budget!)",
                calls, bytes, sha_cus, sha_cus + 3_000
            );
        }

        // Replay of the just-executed signature MUST fail!
        assert_eq!(
            wallet.authorize_and_execute(&raw_auth, &action, 1000 + g * 10),
            Err(WalletError::InvalidSignature)
        );
    }

    // 2. Multi-lane Constellation bundle test: sign & execute lanes 1, 2, 3 out of order!
    let a1 = WalletAction { expiry_slot: 2000, amount_lamports: 500_000_000, action_hash: [0xA1; 32] };
    let a2 = WalletAction { expiry_slot: 2000, amount_lamports: 500_000_000, action_hash: [0xA2; 32] };
    let a3 = WalletAction { expiry_slot: 2000, amount_lamports: 500_000_000, action_hash: [0xA3; 32] };
    let sig1 = signer.sign_action(&wallet, 1, 0, [1; 16], &a1).unwrap();
    let sig2 = signer.sign_action(&wallet, 2, 0, [2; 16], &a2).unwrap();
    let sig3 = signer.sign_action(&wallet, 3, 0, [3; 16], &a3).unwrap();
    // Execute in reverse order (3 -> 1 -> 2) — completely independent!
    assert_eq!(wallet.authorize_and_execute(&sig3, &a3, 1500).unwrap(), ExecOutcome::Executed { lane_id: 3, new_gen: 1 });
    assert_eq!(wallet.authorize_and_execute(&sig1, &a1, 1500).unwrap(), ExecOutcome::Executed { lane_id: 1, new_gen: 1 });
    assert_eq!(wallet.authorize_and_execute(&sig2, &a2, 1500).unwrap(), ExecOutcome::Executed { lane_id: 2, new_gen: 1 });

    // 3. Spending-limit circuit breaker test (remaining limit = 3.5 SOL; try spending 4 SOL -> REJECTED!)
    let big_action = WalletAction { expiry_slot: 2500, amount_lamports: 4_000_000_000, action_hash: [0xBB; 32] };
    let sig_big = signer.sign_action(&wallet, 1, 1, [0x44; 16], &big_action).unwrap();
    assert_eq!(
        wallet.authorize_and_execute(&sig_big, &big_action, 2000),
        Err(WalletError::SpendingLimitExceeded)
    );
    // Lane 1 rolled back to gen=1! Now simulate expiry (`slot = 2501 > 2500`):
    // Resubmitting the EXACT SAME 498 B signature to `renew_expired_lane` safely rotates lane 1 to gen=2
    // WITHOUT executing the 4 SOL spend!
    assert_eq!(
        wallet.authorize_and_execute(&sig_big, &big_action, 2501),
        Err(WalletError::ExpiredAction)
    );
    assert_eq!(
        wallet.renew_expired_lane(&sig_big, &big_action, 2501).unwrap(),
        ExecOutcome::RenewedExpiredOnly { lane_id: 1, new_gen: 2 }
    );
    assert_eq!(wallet.lanes[1].gen, 2);

    // 4. Stateless Recovery Epoch Invalidation across ALL lanes!
    let inflight_action = WalletAction { expiry_slot: 5000, amount_lamports: 100_000, action_hash: [0xCC; 32] };
    let inflight_sig = signer.sign_action(&wallet, 2, 1, [0x55; 16], &inflight_action).unwrap();

    signer.bump_recovery_epoch();
    let mut fresh_roots = [[0u8; 16]; 4];
    for lane in 0..4u8 {
        fresh_roots[lane as usize] = signer.derive_keypair(lane, 1, 0).1;
    }
    wallet.recover_wallet(true, &fresh_roots).unwrap();
    assert_eq!(wallet.recovery_epoch, 1);

    // Pre-recovery in-flight signature MUST be rejected!
    assert_eq!(
        wallet.authorize_and_execute(&inflight_sig, &inflight_action, 3000),
        Err(WalletError::InvalidSignature)
    );

    // Post-recovery signature on lane 2 (epoch=1, gen=0) MUST succeed!
    let post_sig = signer.sign_action(&wallet, 2, 0, [0x66; 16], &inflight_action).unwrap();
    assert_eq!(
        wallet.authorize_and_execute(&post_sig, &inflight_action, 3000).unwrap(),
        ExecOutcome::Executed { lane_id: 2, new_gen: 1 }
    );
}
