# Security assessment of Mithril A3 Mode B

**December 7, 2026 · Native wallet authorization and its relationship to the GPU proof**

**Decision.** Keep the 1,811-byte A3 authorization as a research candidate. Its 164-bit message rank is compatible with pursuing an AES-128-equivalent resource target under generic search. A requirement of 2^128 unrestricted quantum queries would rule it out. This review supplies a combined, explicitly idealized bound for native forgery and a full-wallet correctness fixture. The concrete Grøstl construction, the one-time signing lifecycle and the succinct proof of knowledge still need security review before securing funds.

| Property | Evidence from this review |
|---|---|
| Producing a native authorization under the assumed one-time signing policy | Draft combined quantum upper bound in a model of ideal public primitives |
| Correctness of a genuine height-15 wallet | 32,768 real one-time leaves generated, all 32,767 wallet parents reconstructed, eight authorizations verified including the last slot |
| Message encoding | Exact C and Python codebook counts agree, with 1,560 cross-language inverse checks |
| Concrete ten-round Grøstl-P512 | Literature on related output transforms and reduced rounds. No published bound or forgery for the precise Mithril relation identified |
| H100-only authorization of a transaction | Separate argument of knowledge and public statement binding required. The Phase 3E note reports prototype verifier tests and GPU wiring benchmarks |

The reviewed profile is **original Mode B**, identifier 1, with **386 public and 193 private Grøstl-P512 calls** per native verification. The previously prototyped 68-public-call variant has a different identifier and different wallet roots. The C sources checked here are the supplied Phase 3D archive. The subsequent Phase 3E note reports a dynamic transaction buffer, independent native graph reconstruction and a corrected two-signer test. We did not reproduce those later changes from source. The fixed-size synthetic transactions in the new full-wallet fixture use the supplied archive's valid input range.

## What the native security claim covers

The adversary can choose messages adaptively, obtain classical signatures and query public primitives in quantum superposition. A win is an accepted authorization for a new canonical transaction under any honest wallet. Model up to W fixed honest wallets. Each complete wallet permits 2^15 signing choices over its whole lifetime, with each actual one-time key used at most once across all networks, devices and signing sessions. The attacker may choose which wallet to target after seeing the signatures. Secret keys and independent public seeds are uniformly generated. Salts are fresh uniform 256-bit values chosen by the signer after the message is fixed. Corruptions, device leakage, rollback and free correlated advice about unqueried primitives lie outside the claim.

The analysis models Grøstl-P512 as one random permutation with both oracle directions. It models SHA-256's **compression** as one public random function used jointly by HMAC and account hashing. It models the SHAKE256-derived 164-bit rank as an independent quantum random oracle on the canonical framing. These choices expose the actual HMAC/account structure and shared Grøstl calls. They still leave concrete primitive substitutions to justify.

Four events cover an accepted fresh native authorization under canonical verification. An alternative opening for an authorized account breaks account binding. A new transaction that reuses the signed rank at its old leaf breaks rank binding. Otherwise an incorrect chain or ordered parent that merges into the authentic root yields a different input at the same honest hash address. If the candidate's values are authentic, at least one chain supplies the genuine predecessor of the first value previously disclosed. Fresh slots have a positive residual. At used slots two different decoded ranks have equal total distance, so some candidate distance increases. The existing Lean tree, antichain and chain-boundary lemmas check the deterministic part of this reasoning. The probability calculations in this assessment are draft mathematics. [Hash-based multisignatures for Ethereum, definitions and reductions](https://eprint.iacr.org/2025/055)

### Combined budget

Assume W=2^30 honest wallets, up to 2^45 classical signatures and q=2^64 adversarial queries **per primitive**. Each individual reduction charges its final checks. For Grøstl the calculation allows 1,024 extra raw queries to verify and extract an event from one candidate authorization. The HMAC transition also charges initial public account setup. This is an illustrative lifetime query budget, with no conversion to calendar years or annual failure risk.

| Event or transition | Bound or contribution |
|---|---:|
| Fresh rank retargeting, published formula instantiated for A3 | ≈1.164164321×10^-10 |
| Different honest-address input with the same Grøstl output | ≈1.301043×10^-18 |
| Genuine hidden predecessor, including inverse queries and adaptive signature disclosures | ≈8.470330×10^-22 |
| Different opening for one of the honest SHA-256 accounts | ≈1.262178×10^-29 |
| HMAC key-derived oracle regions, additive **amplitude** loss | ≈3.552714×10^-15 |
| **Combined draft native forgery bound in the stated model** | **<1.17×10^-10** |

The arithmetic includes honest seed, master key, chaining-state and inner-digest collisions. It adds the HMAC transition to the square root of the other success terms before squaring. Adding that transition as a probability would miss a cross term. The published component is Drake et al.'s rank theorem in its ideal-function setting. The full-wallet combination and Grøstl-specific lemmas are ours and have not received independent external review. The result is an upper bound at one budget, not a probability prediction. At q=2^48 and q=2^56 the same combined calculation gives less than 2.80×10^-18 and 1.82×10^-15, respectively. [Drake et al., Theorem 5](https://eprint.iacr.org/2025/055.pdf#page=47)

## The hidden-chain question and the actual permutation

In Mode B, let a be a canonical 64-byte address and let d be zero except for 0xA5 at byte 19. With padded payload X and head selecting the first 200 bits, the implementation computes

    K = P(a) XOR P(a XOR d) XOR d
    U = X XOR K
    y = head(P(U) XOR U) XOR head(K).

The public mask is a fixed-difference function of exactly the same public P that evaluates the node. For ideal P, a single K is uniform over all 512-bit values **except d**. The marginal difference from uniform is only 2^-512. The security question concerns joint behavior across addresses and node evaluations. A unary input fixes 312 trailing bits of U, and a binary parent fixes 112. The first 25 retained bytes span three whole state columns and one additional byte in the prototype's layout.

The earlier different-input argument grants the entire honest graph transcript. Conditioned on its classical permutation rows, a uniform residual bijection remains. A published bound on search with both oracle directions controls the degrees of the allowed input/output relation. This treatment explicitly includes both mask calls. [Cojocaru et al., Theorem 6.1](https://arxiv.org/pdf/2504.18188#page=31)

The genuine-predecessor argument cannot reveal that transcript. Instead, it compares the real permutation containing all honest pairs to a comparison permutation containing just disclosed pairs. Parent values and authentic endpoints can be given away. A legitimate signing disclosure installs the newly revealed suffix of each chain. Previously undisclosed predecessor words are uniform 200-bit labels in the comparison game. A hidden raw output has an independent 312-bit tail. Except for a separately charged collision in the public unary address suffixes, each raw input can name at most one hidden unary address. This prevents a billion wallets from multiplying the forward search term by a billion. The bound still accounts for all honest rows.

A new simplification ties the comparison to published permutation-reprogramming results. Their Definition 2.3 and Lemmas 2.4 and 2.6 give the one-pair operation, inverse rule and commutativity. Also exclude the rare event that the comparison base permutation maps one of S honest data inputs to any of the S prescribed data outputs. Conditional on the prefix table and the private tapes, its probability is bounded by S²/(2^512−2S) when raw alias events have been separated. Their Lemma 2.9 then identifies the affected points on both sides for every adaptive subset of visible pairs. The comparison query states must remain unconditioned on secret-dependent setup success. The good-tape projector is used only to bound the norm difference. This supplies a literature-backed route through the most delicate step of the earlier derivation. [Cojocaru et al., Section 2.2 and Appendix A](https://arxiv.org/pdf/2504.18188#page=13)

The technical appendix contains the disclosure game and formula. Recovery of one publicly selected genuine hidden predecessor, after signature disclosures, is the specific event under review. The mathematical model does not show that fixed, ten-round Grøstl has these same target properties. The standard Grøstl-256 transform retains the last 256 bits. Mithril retains the first 200, masks the input and restricts it to the address's domain. The closest quantum result located evaluates six of ten rounds of the standard output transform. It supplies neither a full-round A3 forgery nor a security margin for A3. An external cryptanalyst should review the exact input difference d, the 112/312-bit domains, the first-200-bit projection and the honest-target distribution together. [Grøstl specification](https://www.groestl.info/Groestl.pdf) · [Schrottenloher and Stevens, CRYPTO 2022, Table 1](https://eprint.iacr.org/2022/189.pdf#page=5)

## The 128-bit decision

For an exposed target under a fresh honest salt, a generic fixed-target search against a 164-bit rank takes on the order of 2^164 classical evaluations or 2^82 sequential quantum evaluations. AES-128 key search has a generic scale of about 2^64 sequential quantum iterations. NIST Category 1 is a comparison of attack **resources**, including gate cost and depth. The rank offers room to pursue that goal, while ruling out a literal 2^128 unrestricted-quantum-query requirement. A longer salt helps prevent work before the transaction is selected. It cannot increase the 164-bit output width after signing. The exact C ranker, platform-wide costs and all other forgery branches matter. [NIST additional digital signatures call, pp. 16–17](https://csrc.nist.gov/csrc/media/Projects/pqc-dig-sig/documents/call-for-proposals-dig-sig-sept-2022.pdf)

The appendix provides an optional tighter rank-specific derivation for unique slots. The headline uses the published bound instead. Treating SHAKE256 as the rank oracle is an assumption, particularly when an adversary can exploit the concrete sponge or its public permutation. No practical failure follows from a proof's numerical looseness.

## Operational conditions that affect the design

**Use one leaf allocator per wallet across networks.** Genesis is in the rank transcript. It is absent from the HMAC chain-start derivation, the public hash addresses and the self-certifying account. Thus a wallet made from the same signing key, public seed, profile and mode has the same one-time chains on mainnet and testnet. Two per-network counters can spend the same one-time key. Use genuinely independent wallet keys/seeds per network or one durable allocator for every use of that wallet.

**Retries and backups count as signatures.** A retry on the same transaction with a new salt generally produces a different rank and discloses a different set of chain values. Serialize leaf reservation durably before releasing any authorization. A retry can return the exact cached bytes or sign at a newly reserved leaf. On restore or device cloning, the system must preserve global allocation or move to a fresh key. A chain-observed counter cannot track signatures sent to an aggregator and subsequently dropped. The code examined accepts salts from its caller and uses an in-memory next-leaf counter. Test vectors can supply salts, while the production signing API needs the signer to generate an unpredictable salt after the request bytes are fixed. These properties can be addressed without changing the 1,811-byte wire format. [RFC 10033, state and backup management](https://www.rfc-editor.org/rfc/rfc10033.html) · [NIST SP 800-208, Section 9](https://doi.org/10.6028/NIST.SP.800-208)

**Match the key entropy to the claimed model.** The calculation assumes an independently generated 256-bit signing secret. A wallet restored from a 12-word BIP-39 mnemonic with no independent secret passphrase starts with 128 bits of entropy. Deriving a longer HMAC key cannot add entropy. A consumer-wallet integration must state its actual seed policy and redo the master-key term accordingly. [BIP-39 entropy table](https://bips.dev/39/)

**Protect the signer implementation.** The supplied scalar Grøstl code indexes a 256-byte S-box with state bytes. During wallet generation and signing, some state bytes derive from unrevealed chain values. This source does not establish secret-independent memory access. A production signer needs a side-channel-reviewed implementation and key-handling policy. Public verification and GPU proving can use separate implementations. [Intel guidance on secret-indexed table lookup](https://www.intel.com/content/www/us/en/developer/articles/technical/software-security-guidance/secure-coding/mitigate-timing-side-channel-crypto-implementation.html)

**Establish knowledge for the aggregate.** If validators accept a proof in place of the hidden native authorizations, merely asserting that a signature exists for a message is insufficient. A usable honest key can sign any admissible message. The security argument needs to turn a proof accepted on a freshly chosen batch into possession or extraction of the corresponding ordered native authorizations, with quantified failure and resource losses. The inputs must bind the actual genesis, transaction bytes, runtime-selected account, profile and slot. The Phase 3E native graph tests are relevant evidence for relation correctness. They do not establish that extraction theorem for the H100 proof protocol. [Drake et al., Section 2.4 and Theorem 2](https://eprint.iacr.org/2025/055)

## Reproducible work and recommendation

The original Phase 3D archive's SHA-256 is `66acab480deef9af7dbe8d48ced4476d7c1404242e0ed2636ef3dcc8f8ed4dd7`. The test kit builds a deterministic public fixture through the native wallet initializer at height 15. A separate streaming traversal reconstructs each internal wallet parent and matches the stored node and root. The signing and verification implementations share the supplied Grøstl backend, so agreement checks protocol behavior while leaving primitive security open.

- Complete wallet root: `f20fb275005ac15e0793f972b82d081b304b14ba24f1ffa3c6`.
- Successfully verified slots: 0, 1, 63, 64, 16,383, 16,384, 32,766 and 32,767. Every authorization was 1,811 bytes and used 193 private permutations. Skipped slots were deliberately burned in the isolated test.
- Exact admissible-vector class: 26,610,822,474,611,298,258,852,165,535,903,839,572,383,886,950,272. The codec uses the first 2^164 ranks. All 38 native block descriptions matched the arbitrary-precision Python reference. The 1,560 sampled or boundary C outputs re-encoded to their original rank and had exactly 125 chain steps and 53 inside-leaf parents. This is a cross-language check, not an exhaustive test of 2^164 ranks.

**I would keep 1,811 bytes and 193 rows for the next independent review.** The two questions for that reviewer are whether the concrete targeted Grøstl assumptions are defensible and whether the proof protocol supplies the required authorization knowledge. In parallel, settle the wallet's crash, retry and multi-device state design. Increasing the rank alone would not repair any of those three issues.
