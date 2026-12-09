# Mithril & SirWOTS — Complete Codebase & Research Context (Dec 9, 2026)

## 1. What Is SirWOTS (SIR-WOTS)?
**SIR-WOTS** (*Sequentially Independent, Renewable Winternitz One-Time Signatures*; styled **SirWOTS** in general discussion) is a hash-only (SHA-256) post-quantum transaction authentication scheme designed for mutable blockchain account state (Solana PDA smart wallets / Anza’s Programmatic Signer):

- **Governing Baseline Profile (`29 / 25 / 302`, Explicit Randomizer):**
  - **Primitive:** Standard FIPS 180-4 SHA-256 (16-byte truncated nodes & roots, full untruncated 64-byte context block via SLH-DSA-style `IV_g` prefix precomputation).
  - **Parameters:** `29` hash chains, max chain length `25`, exact constant-sum `302` verification hash steps (zero signing-time grinding, zero STARK proving, zero lattices).
  - **Authorization Size:** **`498 B`** exact (`2 B` header + `16 B` `next_pk` + `16 B` explicit randomizer + `29 × 16 B` chain openings).
  - **Mutable State:** **`24 B` per signing lane** (`16 B` current `pk_root` + `8 B` monotonic generation) + `32 B` stateless recovery root (SLH-DSA / `shrincspl.us`) once per wallet.
- **Lineage & Attribution:** Combines Commonware’s chained rotating-key account model (`commonwarexyz/monorepo#6022`), direct constant-sum Winternitz encoding (Bos–Chaum; Zhang–Cui–Yu CRYPTO 2023; Khovratovich–Kudinov–Wagner CRYPTO 2025), SLH-DSA-style `IV_g` SHA-256 prefix precomputation, and SHRINCS-style stateless recovery.

---

## 2. Headline Verified Numbers

| Target / Environment | Metric | Measured Result |
|---|---|---|
| **Solana PDA Smart Wallet (`no_std` Rust)** | Exact `sol_sha256` CUs (zero new syscalls!) | **`51,896 CUs`** (`304` calls, `26,056 B`) → **`~54.9K CUs` total** (`< 28%` of 200K default tx budget) |
| **Solana PDA Smart Wallet ROM Table** | 4-chain grouped `const fn` `u128` decoder | **`33.1 KiB`** (`33,936 B` in `.rodata`, zero heap) |
| **Native Verifier (EPYC 9V74, ChatGPT Pro)** | Isolated latency & 1-core throughput | **`8.38 µs` p50** (`9.10 µs` p95), **`114K–117K` verifications/core/sec** |
| **Native Verifier (2.30 GHz Xeon AVX2 VM)** | SirWOTS Turbo (`29/25/302`, `498 B`) | **`34,658 /core/s`** iso (`27.0 µs` p50), **`39,314+ /core/s`** batch (vs `8,466 /core/s` Narya AVX2 fallback) |
| **Lean 4.19 Formalization** | 9 machine-checked theorems (`lake build`) | **Zero `sorry`**, **zero custom axioms** (`incomparable_dominance`, `unrank_sound`, `unrank_injective`, `rotwots_completeness`, `forgery_implies_preimage_or_collision`, `replay_impossible`, `recovery_invalidates_inflight`, `expired_never_executes_payment`, exact `≥ 2^128` capacity) |
| **Preserved H100 STARK Prover (`cuda/`)** | 262K A3 Direct (`1,358` sigs, `392.9 KB` proof) | **`83.90 ms`** serial E2E (`16.19K` sigs/s), **`79.31 ms/b`** pipelined (`17.12K` sigs/s), **`15.25 ms`** 16T CPU verify |

---

## 3. Repository Map & Quick Commands

### A. Solana PDA Smart Wallet (`research/sirwots_solana_wallet/`)
Zero-dependency `no_std` Rust crate using only Solana’s existing `sol_sha256` syscall, ready to plug into Anza’s **Programmatic Signer** (`solana-program/programmatic-signer`):
```bash
cd research/sirwots_solana_wallet
cargo check --no-default-features       # strict no_std sBPF check
cargo test --release -- --nocapture     # full lifecycle + exact Solana CU meter
```

### B. Native C++20 Turbo Verifier (`research/stateful_auth/`)
- `rotwots_sha256.hpp` — FIPS 180-4 `IV_g` prefix-precomputed SHA-256 (Scalar, AVX2 8-way, AVX-512 16-way `vpternlogd`, SHA-NI 2-way).
- `rotwots_fast.hpp` & `sirwots_turbo.hpp` — Zero-division `u128`/`u64` grouped decoder, zero-pruned 20B-payload SHA-256, in-register masked AVX-512 16-way single-tx evaluator, exact-length bucketed lockstep batching.
- `bench_sirwots_turbo.cpp` & `run_zen5_turbo.sh` — Run directly on Zen 5:
```bash
cd research/stateful_auth
./run_zen5_turbo.sh
```
- `analyze_tradeoffs.py` — Exact combinatorics, Pareto frontier search, and 20,000-tx rolling-pool depletion simulator.

### C. Machine-Checked Lean 4.19 Proofs (`research/stateful_auth/lean/`)
```bash
cd research/stateful_auth/lean
lake build
```
**Proven in `RotWots128.lean` (zero `sorry`, zero warnings, zero custom axioms — only Lean’s standard `[propext, Classical.choice, Quot.sound]` + `native_decide` for numeric checks):**
1. `incomparable_dominance` — Distinct equal-sum codewords never dominate each other.
2. `cap28_L28_R334_ge_128`, `cap32_L28_R302_ge_128`, `cap63_L28_R279_ge_128`, `cap28_L29_R277_ge_128`, `cap63_L29_R255_ge_128`, `cap28_L30_R245_ge_128`, `cap63_L30_R234_ge_128` — Exact `≥ 2^128` encoding capacities.
3. `unrank_sound` & `unrank_injective` — Unranking always emits valid length-`L` codewords (`≤ cap`, exact sum `R`) with zero artificial collisions.
4. `iterChain_add` & `rotwots_completeness` — Every honest SirWOTS signature always verifies.
5. `forgery_implies_preimage_or_collision` — Any valid forgery against an honest signature implies a 128-bit digest collision, a `rootH` collision, or a strict hash-chain preimage break.
6. `replay_impossible`, `recovery_invalidates_inflight`, `expired_never_executes_payment` — Stateful `24 B` lane safety (no replay after rotation, recovery epoch invalidates all in-flight txs, expired txs never execute payment yet safely rotate via `renewedOnly`).

### D. Preserved Mithril STARK Prover (`cuda/`)
- Untouched verified H100 A3 Direct (`wl_mode = 5`) + Mode B (`wl_mode = 4`) GPU STARK prover & CPU verifier.

### E. Research Reports (`docs/`)
- `docs/Mithril_RotWOTS_Overview_and_Falcon_Comparison.md` — Governing `498 B` baseline spec & honest comparison with Falcon-512 (including Jump Crypto’s `3.6 µs` AVX-512 Zen 5 benchmark).
- `docs/MITHRIL_STATEFUL_PQ_AUTH_REPORT.md` — Full state–bandwidth–computation Pareto frontier & rolling-pool depletion analysis.

---

## 4. What We Still Need (Open Items Checklist)

### Formal Verification (Lean 4)
1. **Add `cap25_L29_R302_ge_128`** for the exact `29 / 25 / 302` (`498 B`) governing baseline and prove **`dpCountFast cap L R = dpSpec cap L R`** (eliminating the spec-vs-compute gap).
2. **Full `rank`/`unrank` bijection** (`rank (unrank r) = r` and `unrank (rank cs) = cs`) to prove exact cardinality and zero bias.
3. **`IV_g` SHA-256 prefix-precomputation equivalence** (`compress(IV_g, padded_step_20B) = SHA256(ctx_64B || step_20B)`) + **64-byte context injectivity** (no cross-account/lane/epoch/gen collisions).
4. **Multi-lane commutativity** (Constellation bundle order-independence) & **optimistic `verify`-tile cache safety**.
5. **Multi-generation chained unforgeability** (induction on generation `g = 0 → 1 → … → k`).
6. **Implementation refinement** (linking the Rust/C++ verifier to the Lean spec).

### Cryptography & Security Assurance
1. **Complete concrete QROM / classical security reduction** for the exact `29 / 25 / 302` (`498 B`) transcript (explicit 16 B salt, multi-user/multi-generation bounds, truncated 16 B commitments).
2. **Implicit-salt (`PK_{g+1}` as randomizer) security proof** if we ever want to drop the explicit 16 B salt (explicit salt remains the conservative default).

### Benchmarking & Solana Integration
1. **Same-machine Zen 5 benchmark:** Run `bench_sirwots_turbo` (`AVX-512` + `SHA-NI`) head-to-head against **Jump Crypto `Falcon-512`** and **`Narya Ed25519`** on the exact same Zen 5 core (both crypto-only and with account state reads/writes).
2. **Programmatic Signer CPI wiring:** Plug `sirwots-solana-wallet` into Anza’s 3-layer **Programmatic Signer** (`Submit → Executor::Execute → CPI`) and measure actual on-chain CUs on Solana Devnet (`cargo build-sbf`).
3. **Stateless recovery integration:** Wire a real SLH-DSA-128s or `shrincspl.us` (~2.8 KB) verifier into `recover_wallet`.
