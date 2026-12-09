# Mithril: Compact Post-Quantum Wallet Signature — Grøstl-P512 Implementation & Security Review

## Executive Summary

We reproduced all reference artifacts in `Mithril_Message_Encoding_Research.zip` (including **Lean 4.19** formal checks), analyzed four Grøstl-P512 compression constructions for 25-byte (200-bit) nodes, swept Pareto-optimal 164-bit encodings under the 2,000-byte authorization budget, and built an independently testable native C CPU prototype ([`mithril_g512_sig.c`](./mithril_g512_sig.c)) that exports every private Grøstl-P512 MMO permutation and wiring edge for Mithril's existing STARK constraint system.

**Key Conclusions:**
1. **Naive 14-byte tweak truncation and naive XOR-in/XOR-out masking (`P(X⊕K)⊕X⊕K`) are unsafe** at fleet scale (`2^{52}` honest tree nodes) due to 112-bit birthday collisions and cross-domain equivalence.
2. **Two defensible Grøstl-P512 constructions exist — with a sharp security-vs-throughput trade-off:**
   - **Construction B (Public-Mask DM-EM: `Trunc_200(P(X⊕K_ctx)⊕X)`):** Keeps **1 private Grøstl-P512 permutation per hash** (`193` perms for A3-1811B, `169` perms for A3W-1986B, `152` perms for A2-1811B), eliminates cross-domain equivalence, satisfies Dodis et al.'s `b ≥ 2n, q ≥ n/2` (`512 ≥ 400, 112 ≥ 100`), and bounds multi-target slice multiplicity to `c ≤ 2` at `M = 2^{52}` (`Pr[c ≥ 3] ≤ 2^{-68}`). **However, it has NO off-the-shelf QRPM indifferentiability theorem** and requires a dedicated QRPM proof before production claims.
   - **Construction C (Conservative 256-bit-Capacity Sponge-F with Public Prefix Midstate `H_pub`):** Uses **1 private perm per chain step** and **2 private perms per 2-to-1 tree node** (`261` perms for A3-1811B, `244` perms for A3W-1986B, `220` perms for A2-1811B). It maintains a **full 256-bit untouched capacity** (`2^{-153}` capacity collision at `M = 2^{52}`), directly matching Sponge-F [GHJ+25] and 2025 QRPM multi-round sponge lifting bounds (arXiv:2504.18188).
3. **Encoding Optimization (< 2 KB):** Expanding the 164-bit encoding from `1,811 B` (A3: `d=7, U=53, K=125`) to **`1,986 B` (A3W: `d=8, U=60, K=94`)** stays under the 2,000 B authorization cap and cuts private permutations from **193 → 169 (-12.4%)** in Mode B and **261 → 244 (-6.5%)** in Mode C, with **zero slot padding waste** (`max == avg == min`).
4. **Honest 100K sigs/s H100 Assessment:** At `169–261` private permutations per 164-bit signature (vs. `86` in experimental Pruned-W4), a single H100 SXM at a **25 ms** 262K proof latency achieves **40K–62K sigs/s** (and **67K–103K sigs/s** only if 262K proving reaches the **15 ms** stretch ceiling under Mode B A3W). Reaching 100K sigs/s with conservative Mode C (`244–261` perms) requires ~10 ms/proof or 2× H100s.

---

## 1. Reference Reproduction (`Mithril_Message_Encoding_Research.zip`)

All reference checks executed locally with **0 failures**:
- **Fixture Checksums (`sha256sum -c VECTORS.sha256`):** **9/9 OK** (`a1`, `a2`, `a3` authorizations, messages, wallet openings).
- **Standalone Wire Auditor (`python3 hash/control/audit_wire.py`):**
  - `a1`: 1,821 B, 76 chain + 56 OTS + 15 wallet = 147 private SHA-256 compressions → **ACCEPTED**.
  - `a2` (144-bit rank): **1,811 B**, 84 chain + 53 OTS + 15 wallet = **152** private compressions → **ACCEPTED**.
  - `a3` (164-bit rank): **1,811 B**, 125 chain + 53 OTS + 15 wallet = **193** private compressions → **ACCEPTED**.
- **Reference Generator/Verifier (`reference.py` & `reference.py --a3`):** Full-to-pruned projection and endpoint-assisted completion matched C-generated roots; **4/4 altered fixtures REJECTED**.
- **Codec & Residual Target Checks (`check_residual_targets.py`, `budgets/fleet.py`):** Confirmed `148b → 159`, `164b/1811B → 193`, `164b/1986B → 171` (for `d=7/8` sweep), and exact DKKW quantum rank bounds (`1.1642×10^{-10}` at `W=2^{30}, p=2^{45}, q=2^{64}` for 164-bit rank).
- **Lean 4.19 Formal Proof (`elan run leanprover/lean4:v4.19.0 lean formal/PrunedBinding.lean`):** **VERIFIED OK** (0 errors, 0 `sorry`; both `agree_or_targetCollision` and `different_ranks_incomparable` depend only on standard Lean axioms `[propext, Classical.choice, Quot.sound]`).

---

## 2. Grøstl-P512 Compression Analysis (25-Byte / 200-Bit Nodes)

Two 25-byte child digests occupy **50 of 64 input bytes** (400 of 512 bits), leaving only **14 bytes (112 bits)** in a single Grøstl-P512 state. Every construction below binds the full canonical 64-byte public prefix `Prefix_64` (`"MITHRIL-G512-V1\0"` || `role` || `profile` || `hash_mode` || `0` || `pub_seed[24]` || `leaf_idx[4]` || `node_idx[4]` || `step_or_height[2]` || `0^{10}`).

| Construction | Definition | Private P512 Perms (Chain / Node) | A3 Total Perms | Security Verdict & Exact Assumptions |
|---|---|---:|---:|---|
| **A: 14-Byte Truncated Tweak** | `Trunc_200(P(L‖R‖T_14) ⊕ (L‖R‖T_14))` | 1 / 1 | 193 | **REJECTED.** 112-bit tweak collides across `M = 2^{52}`–`2^{56}` fleet nodes (`M^2/2^{113}`), breaking multi-user domain separation. |
| **A′: Naive Masked MMO** | `Trunc_200(P(X⊕K_ctx) ⊕ X ⊕ K_ctx)` | 1 / 1 | 193 | **REJECTED.** Trivial cross-domain equivalence: if `Top_112(K_1) == Top_112(K_2)`, setting `X_2 = X_1 ⊕ K_1 ⊕ K_2` gives identical output with **0 queries**. |
| **B: Public-Mask DM-EM** *(Fast 1-Perm Candidate)* | `K_ctx = P(Pref)⊕Pref ⊕ P(Pref′)⊕Pref′`<br>`Trunc_200(P(X⊕K_ctx) ⊕ X)` | **1 / 1** | **193** *(169 in A3W)* | **CONDITIONAL (Research Candidate).** Removing outer `⊕ K_ctx` breaks cross-domain equivalence: `P(U)⊕U = Y_i ⊕ Trunc_200(K_i)` has distinct 200-bit targets per coordinate. Satisfies Dodis et al. `b=512 ≥ 2n=400`, `q=112 ≥ n/2=100`; bucket multiplicity `c ≤ 2` at `M=2^{52}` (`Pr[c≥3] ≤ 2^{-68}`). **Requires new QRPM proof** (not covered by off-the-shelf indifferentiability). |
| **C: 256-bit-Capacity Sponge-F** *(Conservative Fallback)* | `H_pub = P(Pref)⊕Pref` (`r=256, c=256`)<br>Chain: absorb `W_25‖0x80` (1 perm)<br>Node: absorb `L_25‖0x01`, then `R_25‖0x80` (2 perms), capacity feed-forward | **1 / 2** | **261** *(244 in A3W)* | **RECOMMENDED FOR PRODUCTION PROOF.** Full **256-bit untouched capacity** (`M^2/2^{257} = 2^{-153}` at `M=2^{52}`). Directly supported by Sponge-F [GHJ+25] classical indifferentiability and 2025 QRPM multi-round sponge lifting (arXiv:2504.18188). |
| **D: Standard Grøstl-256** | `P(H⊕M)⊕Q(M)⊕H` + final `Ω(H)` | 3 / 3 | 579 | **DOMINATED.** 2.2× slower than Mode C with no security advantage over 256-bit-capacity Sponge-F. |

> [!IMPORTANT]
> **STARK Circuit Compatibility:** Both Construction B and Construction C map **100% natively** onto Mithril's existing Grøstl-P512 MMO (`Y = P(I) ⊕ I`) STARK constraint system. In Mode B, `K_ctx` is a pure linear public boundary offset (`I = X ⊕ K_ctx`, `Out = Trunc_200(Y ⊕ K_ctx)`). In Mode C, `S = Y ⊕ (Rate(I) ‖ 0^{32})` is likewise a pure linear wire offset with zero new nonlinear constraints.

---

## 3. Encoding Optimization (< 2,000 B Cap) & `ots.golf` Comparison

We swept `d ∈ {5..8}`, `cap ∈ {3, 7, 15, 31}`, `U ∈ {d..64}`, `K ∈ {1..300}` for exact fixed-node pruned encodings under both Mode B (`K + U + 15`) and Mode C (`K + 2(U + 15)`):

| Profile | Rank Bits | Auth Size | `d` (Chains) | `cap` | `U` (EP Nodes) | `K` (Chain Steps) | Mode B Perms | Mode C Perms | Sigs / 262K (Mode B / Mode C) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A2 (144b control)** | 144 | 1,811 B | 7 (128) | 15 | 53 | 84 | 152 | 220 | 1,724 / 1,191 |
| **A3 (164b ref)** | 164 | **1,811 B** | 7 (128) | 15 | 53 | 125 | 193 | 261 | 1,358 / 1,004 |
| **A3W (164b Pareto <2KB)** | 164 | **1,986 B** | 8 (256) | 15 | 60 | 94 | **169** | **244** | **1,551 / 1,074** |

- **Fixed-size signer slots:** Because the combinatorial unranking enforces exact `sum(residuals) == K` and exact `active_internal_nodes == U`, **every signature uses the exact same fixed number of permutations (`max == avg == min`)** — zero padding waste.
- **Why Ethereum `ots.golf` / generalized Winternitz classical parameters do not transfer directly:** `ots.golf` optimizes constant-sum / top-of-the-hypercube Winternitz encodings primarily for single-user, classical or single-target Ethereum consensus committees (often using smaller digests or grinding). In Mithril's multi-user post-quantum wallet setting (`W = 2^{30}` wallets, `p = 2^{45}` signatures), DKKW Theorem 5 forces both a wide rank (`≥ 164` bits for `≤ 2^{-32}` at `q = 2^{64}` quantum queries) and a 256-bit salt, while pruned binary-tree frontier encoding saves substantial wire bytes over full-chain WOTS+ under the 2,000 B cap.

---

## 4. Native C CPU Prototype, Verification & Adversarial Results

Implemented in [`grostl_sig_v2/grostl_p512.h`](./grostl_p512.h), [`grostl_sig_v2/rank_codec_c.h`](./rank_codec_c.h), and [`grostl_sig_v2/mithril_g512_sig.c`](./mithril_g512_sig.c) (raw log: [`benchmark_and_tests.log`](./benchmark_and_tests.log)).

- **C Codec Cross-Check vs Python Reference:** `A2` (`sum=84, active=25`) and `A3` (`sum=125, active=35`) matched bit-for-bit.
- **Functional & Witness-Graph Gates (ALL 6 Profile × Mode Combinations):**
  - **64 distinct one-time leaves** signed and independently verified from public bytes alone: **64/64 PASS**.
  - **Multi-signer transaction test** (independent Wallet A + Wallet B): **PASS**.
  - **STARK Witness & Wiring Exporter + Independent P512-MMO Graph Verifier** (verifies `P512(in64) ⊕ in64 == out_mmo64`, all 221–262 wiring edges, public frontier/root boundaries, and Mode C 512-bit state chaining): **PASS**.
  - **Adversarial Suite (8/8 REJECTED across all 6 configs):** (1) modified tx message, (2) signer substitution, (3) 1-bit flip in chain frontier, (4) flipped leaf index / tree position, (5) cross-wallet node substitution (valid node from Wallet B inserted into Wallet A), (6) swapped wallet sibling, (7) 1-bit flip / broken wiring constraint in exported STARK witness, (8) cross-mode domain confusion (Mode B vs Mode C).

---

## 5. Performance Comparison vs. Experimental 86-Perm Pruned-W4

*Distinguishing **measured single-core CPU** timings from **modeled 1× H100 SXM** throughput (anchored to our measured Phase 2G `84.9 ms` connected-wiring 262K proof and modeled `25 ms` / `15 ms` H100 targets).*

| Profile | Auth Size | Private P512 Perms (Fixed) | Public Hashes / Sig | Wiring Edges | Measured CPU Keygen (ms/leaf) | Measured CPU Sign (ms) | Measured CPU Native Verify (ms) | Sigs / 262K Batch | Modeled H100 @ 84.9 ms | Modeled H100 @ 25 ms | Modeled H100 @ 15 ms |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Exp. Pruned-W4 (baseline)** | ~1.1 KB | 86 | — | ~130 | — | — | — | 3,048 | 35.9K/s | 121.9K/s | 203.2K/s |
| **A2 (144b) · Mode B** | 1,811 B | 152 | 304 P512 + 3 Keccak | 221 | 28.12 | 27.15 | 1.88 | 1,724 | 20.3K/s | 69.0K/s | 114.9K/s |
| **A3 (164b) · Mode B** | 1,811 B | 193 | 386 P512 + 3 Keccak | 262 | 25.94 | 30.01 | 3.19 | 1,358 | 16.0K/s | 54.3K/s | 90.5K/s |
| **A3W (164b) · Mode B** | 1,986 B | **169** | 338 P512 + 3 Keccak | 245 | 53.56 | 52.78 | 2.42 | **1,551** | **18.3K/s** | **62.0K/s** | **103.4K/s** |
| **A2 (144b) · Mode C** | 1,811 B | 220 | 152 P512 + 3 Keccak | 221 | 18.12 | 21.15 | 1.97 | 1,191 | 14.0K/s | 47.6K/s | 79.4K/s |
| **A3 (164b) · Mode C** | 1,811 B | 261 | 193 P512 + 3 Keccak | 262 | 17.71 | 19.63 | 1.94 | 1,004 | 11.8K/s | 40.2K/s | 66.9K/s |
| **A3W (164b) · Mode C** | 1,986 B | **244** | 169 P512 + 3 Keccak | 245 | 36.54 | 38.75 | 1.38 | **1,074** | **12.7K/s** | **43.0K/s** | **71.6K/s** |

*(Note: Full 32,768-leaf wallet keygen on 1 CPU core is ~9.7 minutes for Mode C A3 / ~14 minutes for Mode B A3, or ~18–26 seconds across 32 CPU cores. CPU STARK verification remains ~10–15 ms per 262K batch via implicit wiring.)*

---

## 6. Security Classification & Honest Limitations

| Security Dimension | 164-bit Profile (A3 / A3W, 200-bit nodes, 256-bit salt) | Honest Scope / Limitation |
|---|---|---|
| **Classical Security** | **≥ 128-bit** (graph term `2 Q_G / 2^{200}`, account `W Q_A / 2^{256}`, rank `R_C ≈ 2^{-100}` at `q=2^{64}`, `~2^{164}` single-target rank search) | Exceeds 128-bit classical target under ideal-hash assumptions. |
| **Quantum Query Complexity** | **Rank:** `~2^{82}` single-target; `R_Q = 1.16×10^{-10}` (`2^{-33}`) at `W=2^{30}, p=2^{45}, q=2^{64}`.<br>**Graph:** `16 Q_G^2 / 2^{200} ≈ 2^{-68}` at `q=2^{64}` (`~2^{100}` query scale). | `q = 2^{64}` is a stress-test query budget, **not** `2^{128}` unrestricted quantum-query resistance (which rules out 164-bit rank). |
| **Concrete Quantum Cost & NIST Category 1** | **Not yet formally classified as NIST Category 1.** | NIST Category 1 is defined by **concrete gate/depth resource equivalence to Grover key-search on AES-128** (`MAXDEPTH`-constrained `T`-gates). Neither 200-bit nodes nor 164-bit rank automatically proves Category 1 without a concrete quantum circuit cost analysis of SHAKE256 + Grøstl-P512. |
| **Single-User vs Multi-User** | Explicitly analyzed for `W = 2^{30}` wallets, `p = 2^{45}` signatures (`32,768` leaves/wallet). | Assumes strict **stateful one-time leaf reservation** before signature exposure (rollback / multi-device reuse breaks OTS unforgeability). |
| **Message-Binding vs Complete Unforgeability** | Rank term (`R_Q`) bounds message-binding reuse; full unforgeability adds graph term, account-opening term, seed-collision term (`\binom{W}{2} 2^{-192}`), and HMAC-PRF hybrid. | Excludes concrete-primitive cryptanalysis of Grøstl-P512, implementation side-channels, and stateful wallet failures. |

### What Survives Replacing SHA-256 with Grøstl-P512 vs. What Requires New Proofs
- **Survives unchanged:**
  1. **Lean 4.19 deterministic theorems** (`agree_or_targetCollision`, `different_ranks_incomparable` — hash-agnostic).
  2. **DKKW Theorem 5 message-rank binding bound** (still uses SHAKE256 over the full canonical transcript).
  3. **Self-certifying account term** (still uses SHA-256 over full seed + root).
- **Requires NEW proofs:**
  1. **Construction B (Mode B DM-EM) QRPM proof:** Must prove multi-target second-preimage / graph security of `Trunc_200(P(X⊕K_ctx)⊕X)` in the Quantum Random Permutation Model with inverse queries `P^{-1}`.
  2. **Construction C (Mode C Sponge-F) concrete bound:** Needs instantiation of 2025 QRPM multi-round sponge lifting (arXiv:2504.18188) to obtain tight concrete constants (the published lifting theorem is non-tight).
  3. **Concrete Grøstl-P512 & STARK Extraction:** Replacing ideal `P` with 10-round Grøstl-P512, replacing independent chain starts with HMAC-SHA256, and proving adaptive knowledge soundness of the Mithril RS32/FRI STARK (including the `156`-query / `pow_bits` production soundness profile) remain separate security obligations.
