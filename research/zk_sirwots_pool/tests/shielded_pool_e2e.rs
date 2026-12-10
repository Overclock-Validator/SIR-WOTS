use std::time::Instant;
use zk_sirwots_pool::air_stark::verify_shielded_batch;
use zk_sirwots_pool::babybear::Fp;
use zk_sirwots_pool::pool::{
    aggregate_and_prove_spends, create_test_spend, DelegatedSpendWitness, PoolError,
    ShieldedPoolState,
};
use zk_sirwots_pool::poseidon2::Digest8;

fn make_digest(seed: u32) -> Digest8 {
    core::array::from_fn(|i| Fp::new(seed * 131 + (i as u32) * 17 + 1))
}

#[test]
fn test_zk_sirwots_shielded_pool_e2e_and_adversarial_tamper() {
    let assoc_root = make_digest(9001);
    let mut pool = ShieldedPoolState::new(assoc_root);

    // 1. Deposit 16 shielded notes into the Height-20 Poseidon2 Note Tree
    let mut hw_keys = Vec::new();
    let mut notes = Vec::new();
    let mut indices = Vec::new();
    for i in 0..16u32 {
        let master_seed = make_digest(100 + i);
        let rho = make_digest(500 + i);
        let sighash = make_digest(1000 + i);
        let out_cm = make_digest(2000 + i);
        let (k, n, idx) = create_test_spend(&master_seed, &rho, 1_000_000, sighash, out_cm, &mut pool);
        hw_keys.push(k);
        notes.push(n);
        indices.push(idx);
    }

    let pool_root = pool.root();

    // 2. Benchmark Hardware Wallet Signing (zero STARKs, verify-after-sign!)
    let t_hw = Instant::now();
    let mut delegated_spends = Vec::new();
    for i in 0..16usize {
        let sighash = make_digest(1000 + i as u32);
        let opt_rand = [Fp::new(i as u32 + 7); 4];
        let wots_sig = hw_keys[i].sign_note_spend(&sighash, &opt_rand);
        delegated_spends.push(DelegatedSpendWitness {
            note: notes[i].clone(),
            merkle_idx: indices[i],
            merkle_path: pool.note_tree.open(indices[i]),
            ctx_id: hw_keys[i].ctx_id,
            wots_sig,
            sighash,
            out_commitment: make_digest(2000 + i as u32),
        });
    }
    let hw_us = t_hw.elapsed().as_micros() as f64 / 16.0;
    println!(
        "\n[HARDWARE WALLET SIGN (Poseidon2 ZK-SIR-WOTS + Verify-After-Sign)] {:.1} us/spend (zero STARKs!)",
        hw_us
    );

    // 3. Single-Spend STARK Proof (K = 1, N = 512 rows, 191 algebraic constraints/row, 34 FRI queries)
    let t_p1 = Instant::now();
    let (pub1, proof1) = aggregate_and_prove_spends(pool_root, assoc_root, &delegated_spends[0..1]);
    let prove1_ms = t_p1.elapsed().as_secs_f64() * 1e3;

    let t_v1 = Instant::now();
    assert!(verify_shielded_batch(&proof1, &pub1), "K=1 STARK must verify!");
    let verify1_ms = t_v1.elapsed().as_secs_f64() * 1e3;
    let sz1 = proof1.serialized_size_bytes();
    println!(
        "[ZK-SIR-WOTS STARK K=1]  rows=2^{} | prove={:.2} ms | verify={:.2} ms | proof={:.1} KB ({} B/user)",
        proof1.log_n,
        prove1_ms,
        verify1_ms,
        sz1 as f64 / 1024.0,
        sz1
    );

    // 4. Adversarial Tamper Tests (MUST ALL FAIL!)
    // 4a. Tampered FRI final polynomial
    let mut bad_proof = proof1.clone();
    bad_proof.fri_final_poly[0].0[0] = bad_proof.fri_final_poly[0].0[0].add(Fp::ONE);
    assert!(!verify_shielded_batch(&bad_proof, &pub1), "tampered FRI poly must fail!");

    // 4a2. Tampered PoW nonce
    let mut bad_pow = proof1.clone();
    bad_pow.pow_nonce ^= 1;
    assert!(!verify_shielded_batch(&bad_pow, &pub1), "tampered PoW nonce must fail!");

    // 4b. Tampered OOD trace evaluation
    let mut bad_ood = proof1.clone();
    bad_ood.ood_trace_z[0].0[0] = bad_ood.ood_trace_z[0].0[0].add(Fp::ONE);
    assert!(!verify_shielded_batch(&bad_ood, &pub1), "tampered OOD trace must fail!");

    // 4c. Tampered sighash (prover tries to redirect funds!)
    let mut bad_pub = pub1.clone();
    bad_pub.sighashes[0][0] = bad_pub.sighashes[0][0].add(Fp::ONE);
    assert!(!verify_shielded_batch(&proof1, &bad_pub), "tampered sighash must fail!");

    // 4d. Tampered note_tree_root (fake note not in pool!)
    let mut bad_root_pub = pub1.clone();
    bad_root_pub.note_tree_root[0] = bad_root_pub.note_tree_root[0].add(Fp::ONE);
    assert!(!verify_shielded_batch(&proof1, &bad_root_pub), "tampered pool root must fail!");

    // 5. Batched STARK Aggregation (K = 16 private spends in ONE FRI STARK proof!)
    let t_p16 = Instant::now();
    let (pub16, proof16) = aggregate_and_prove_spends(pool_root, assoc_root, &delegated_spends[0..16]);
    let prove16_ms = t_p16.elapsed().as_secs_f64() * 1e3;

    let t_v16 = Instant::now();
    let settled = pool
        .verify_and_settle_batch(&pub16, &proof16)
        .expect("K=16 batch settle must succeed!");
    let verify16_ms = t_v16.elapsed().as_secs_f64() * 1e3;
    let sz16 = proof16.serialized_size_bytes();
    assert_eq!(settled, 16);
    println!(
        "[ZK-SIR-WOTS STARK K=16] rows=2^{} | prove={:.2} ms ({:.2} ms/user) | verify={:.2} ms ({:.3} ms/user) | proof={:.1} KB ({} B/user!)",
        proof16.log_n,
        prove16_ms,
        prove16_ms / 16.0,
        verify16_ms,
        verify16_ms / 16.0,
        sz16 as f64 / 1024.0,
        sz16 / 16
    );

    // 6. Double-spend rejection (replaying any nullifier from the settled batch MUST fail!)
    assert_eq!(
        pool.verify_and_settle_batch(&pub16, &proof16),
        Err(PoolError::UnknownRoot) // root already advanced by new output notes
    );
    let mut replay_pub = pub16.clone();
    replay_pub.note_tree_root = pool.root();
    assert_eq!(
        pool.verify_and_settle_batch(&replay_pub, &proof16),
        Err(PoolError::NullifierAlreadySpent)
    );
}
