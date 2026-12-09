# SirWOTS — Zen 5 Benchmark & Verification Guide

Governing profile: **SirWOTS `29 / 25 / 302` (`498 B` wire auth, `24 B/lane` mutable state, explicit 16 B randomizer, zero grinding, zero STARKs)**.

---

## 1. Quickest Way to Benchmark on Zen 5 (1 physical core)

Requires: `g++` (GCC 12+ with C++20) and OpenSSL headers (`libssl-dev`).

```bash
cd research/stateful_auth

# Pin to 1 physical core (core 0) for clean 1-core verifications/core/sec numbers:
g++ -O3 -std=c++20 -march=native -mtune=native bench_sirwots_turbo.cpp -lcrypto -o bench_sirwots_turbo

# Run all 3 SIMD backends (each prints isolated p50, unrank time, and B=1..128 distinct-sig batch sweep):
taskset -c 0 ./bench_sirwots_turbo --backend=avx512
taskset -c 0 ./bench_sirwots_turbo --backend=shani
taskset -c 0 ./bench_sirwots_turbo --backend=avx2
```

Or simply run the helper script:
```bash
taskset -c 0 bash research/stateful_auth/run_zen5_turbo.sh
```

### What to report
Please report **verifications/core/sec** and **µs/sig** for:
- `SirWOTS 29/25/302 ExpSalt (498 B)` — **Isolated (`B=1`)** and **Micro-batched (`B=8`, `B=16`, `B=32`)** from the `Batch-Size Sweep` table (uses distinct randomized signatures + full 128-bit `pk_root` verification).
- CPU model (`lscpu | grep -E "Model name|CPU\(s\)|Flags"`), clock / governor, and GCC version.

---

## 2. Verify Solana PDA Smart Wallet (`no_std` Rust + Exact Agave CU Meter)

```bash
cd research/sirwots_solana_wallet
cargo check --no-default-features
cargo test --release -- --nocapture
```

Expected output:
- `3 passed; 0 failed`
- `sol_sha256 calls = 305` (`1` challenge + `1` `ctx_id` + `302 × 36 B` chains + `1 × 480 B` root; `11,576 B` total hashed)
- `sol_sha256 CUs = 31,713 CUs` (exact Agave formula `85 + sum max(10, floor(L_i / 2))`; `~34.7K CUs` est. total with decode/framing, `< 18%` of Solana's 200K default tx budget)

---

## 3. Verify Machine-Checked Lean 4.19 Proofs

```bash
cd research/stateful_auth/lean
lake build
```
Expected: builds cleanly with **0 `sorry`**, **0 warnings**, **0 custom axioms**.

---

## 4. Open Engineering Priorities (for follow-up work)
1. **Zen 5 micro-optimizations (chasing `~3 µs` isolated / `300K+ /core/s` at `B=16`):**
   - Benchmark `--backend=avx512` vs `--backend=shani` on Zen 5 first to see whether 16-wide AVX-512 or 2-way/4-way SHA-NI wins at `B=1` and `B=16`.
   - Test a **4-chain grouped `u128` decoder LUT** in C++ (matching `src/codec.rs`) to cut unrank iterations in half.
   - Test **SHA-NI** for challenge hash, `IV_g`/`ctx_id`, and `pk_root` at `B=1`.
2. **Wallet hardening & Rust/C++ wire unification (flagged in code review):**
   - Unify Rust (`src/codec.rs`, `src/wallet.rs`) and C++ (`sirwots_turbo.hpp`) onto one single canonical SirWOTS-128 v1 spec (`36 B` `ctx_id` single-block step hash, identical challenge bytes, identical 4-chain decoder ranking) with a shared cross-language signed test vector.
   - Replace in-memory journal in `src/signer.rs` with atomic durable storage (`write + fsync + rename`), retain signed `498 B` auths for safe retries, and validate on-chain lane state before reserving a generation.
   - Replace `recovery_verified: bool` in `src/wallet.rs` with a real cryptographic `RecoveryVerifier` bound to `self.recovery_root`.
