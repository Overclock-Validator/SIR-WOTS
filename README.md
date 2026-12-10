# SIR-WOTS

**Sequentially Independent, Renewable Winternitz One-Time Signatures** is a hash-only (SHA-256) research prototype for post-quantum Solana smart wallets, with no lattice assumptions and no signing-time grinding. In the 498-byte profile, the signing key rotates with every accepted payment and your **wallet address stays the same**.

Anza’s post-quantum migration plan gives users a choice of signature schemes. SIR-WOTS explores a complementary option for everyday smart-wallet payments. Its **498-byte** authorization uses only SHA-256 and is **25% smaller** than a padded Falcon-512 signature (666 bytes). A stateless hash-based SLH-DSA-128s signature takes 7,856 bytes, exceeding both Solana’s 1,232-byte legacy/v0 limit and the 4,096-byte v1 format limit. [Anza’s migration plan](https://anza.xyz/blog/solanas-post-quantum-path-in-the-ai-era) · [Solana versioned transactions](https://solana.com/developers/docs/core/transactions/versioned-transactions) · [SLH-DSA parameters](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.205.pdf) · [Solana transaction format](https://solana.com/developers/docs/core/transactions/transaction-structure) · [Falcon parameters](https://falcon-sign.info/)

SIR-WOTS uses mutable account state to keep each payment compact. On one Zen 5 core, the native C++ verifier processed **252K authorizations/s** individually and **299K/s** in batches of 128 (about **4.0 µs** and **3.3 µs** per authorization, respectively). On Solana today, Ed25519 authorizes the relayer’s fee payment. Spending from the wallet requires a separate SIR-WOTS authorization. [Zen 5 benchmark](#ryzen-7-9700x-benchmark) · [Solana architecture](#solana)

## Why SIR-WOTS?

SIR-WOTS draws its key rotation model from **Commonware**. Research on hash-based signatures for **Ethereum validators** informs a separate design choice: how to balance signature size against the number of hashes needed to verify a payment. [Commonware’s account proposal](https://github.com/commonwarexyz/monorepo/issues/6022) · [Ethereum multisignature research](https://eprint.iacr.org/2025/055) · [Signature size and verification cost](https://eprint.iacr.org/2025/889)

When you sign a payment, you also authenticate the commitment to the next one-time key. The wallet already knows which key to verify against, so each payment can omit a Merkle proof. The wallet tracks each independent sequence of keys, called a **signing lane**, in **24 bytes** of account state: a 16-byte current key root and an 8-byte generation counter. When the wallet accepts the payment, it installs the next root and advances the counter atomically. Your address stays the same.

**The tradeoff is signer state.** Falcon-512 and ML-DSA-44 can sign repeatedly with the same key. A SIR-WOTS key can sign once, even if the payment never lands. The signer saves each authorization in a durable journal before releasing it. After a crash, an intact journal lets the wallet retry the same bytes or renew the lane after expiry. If the journal is lost and key use is uncertain, the cold recovery key can install fresh lane roots. A wallet can hold **up to 16 signing lanes** for independently prepared payments and multi-device signing. One shared **32-byte recovery root** supports up to **256 cold recoveries**, with one proof per recovery. The four-lane recovery instruction takes **836 bytes** and can fit in a single Solana transaction. [Signing journal](research/sirwots_solana_wallet/src/signer.rs) · [Recovery and transaction sizes](#transaction-size)

## At a glance

| Property | Current SIR-WOTS profile |
| --- | --- |
| Authorization size | **498 bytes**, including the commitment to the next key |
| Native verification | **About 4 microseconds** for one authorization (251,785 verifications/core/s). Batches of 16 reached 289,042/core/s and batches of 128 reached 299,189/core/s on one Ryzen 7 9700X core with AVX-512. [Benchmark](#ryzen-7-9700x-benchmark) |
| Wallet state | **24 bytes per signing lane** for the current key commitment and generation counter |
| Cryptography | SHA-256 Winternitz chains. Each of the 29 chains has 25 steps, and verification performs exactly 302 chain steps in total. |
| Security status | Lean proofs cover properties of the encoding and key rotation. A proof for the complete scheme remains open. [Security analysis](#what-the-security-analysis-establishes) |

The latest Solana research wallet supports this 498-byte v1 format and the **Dual-Window (DW2)** format for out-of-order payments. Both authorize ordinary, publicly visible Solana transfers. The core wallet builds and runs independently. Confidential transfers and shielded notes belong to a separate experimental Rust crate with its own proof system and tests. [Latest wallet source](research/sirwots_solana_wallet_dw2) · [DW2 on Solana](#dual-window-payments) · [Privacy research](#privacy-research)

## How the 498-byte profile works

Approving an action advances only the selected lane. The wallet installs the new 16-byte key commitment and increments the lane’s 8-byte generation counter.

| Field | Bytes | Purpose |
| --- | ---: | --- |
| Scheme and lane IDs | 2 | Select the verifier and the current lane |
| Successor commitment | 16 | Name the key for the next generation |
| Explicit randomizer | 16 | Randomize the signed challenge |
| 29 chain openings | 464 | Supply one 16-byte value per chain |
| **Total** | **498** | |

Each chain has 25 steps. The verifier maps a 128-bit challenge to 29 digits between 0 and 25 whose sum is 302. The normal Rust signing API derives the 16-byte randomizer internally from the master seed, optional caller randomness, signing context, current and successor roots, expiry and action hash. The original CLI wallet uses a domain-tagged SHA-256 digest. The combined v1/DW2 wallet uses HMAC-SHA-256 keyed by the master seed for the v1 randomizer. The Rust API also exposes a raw-salt method for generating deterministic vectors. [Original signer](research/sirwots_solana_wallet/src/signer.rs) · [Combined wallet signer](research/sirwots_solana_wallet_dw2/src/signer.rs) · [FIPS 205, §11.2.1](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.205.pdf)

Every 128-bit challenge digest maps directly to a valid set of chain lengths. Signing takes one encoding pass without searching for a favorable randomizer. The recipient can verify the disclosed chain values directly with SHA-256. The separate STARK prover in this repository is outside the wallet signing and verification path. Each digit gives the number of steps remaining from the disclosed opening to its endpoint. The verifier hashes forward, commits to the ordered endpoints, and checks the entire 16-byte root against the current lane.

The fixed sum has a useful consequence. Changing the digit vector requires increasing at least one digit and decreasing another. Advancing the disclosed values along their chains alone cannot yield the honest openings for a different vector.

### Signature size and verification keys

For a wallet developer, there are two costs to count: what each payment carries and what the wallet must remember between payments. SIR-WOTS carries the successor key commitment in each authorization and advances the stored key after use. Falcon and SLH-DSA can verify many messages against one public key.

| Scheme | Bytes sent for one authorization or signature | Key material used for verification |
| --- | ---: | --- |
| SIR-WOTS-128 | **498** | 16-byte current commitment and 8-byte counter per signing lane. The shared wallet header also holds a 32-byte recovery root. |
| Falcon-512 | **666** in the padded encoding | 897-byte public key for the lattice-based signature. [Falcon parameters](https://falcon-sign.info/) · [Signature encodings](https://falcon-sign.info/impl/falcon.h.html) |
| ML-DSA-44 | **2,420** | 1,312-byte public key for the stateless lattice-based signature. [FIPS 204, Table 2](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf) |
| SLH-DSA-SHA2-128s | **7,856** | 32-byte public key for the stateless hash-based signature. [FIPS 205, Table 2](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.205.pdf) |

ML-DSA-44 and SLH-DSA-128s signatures occupy **4.9×** and **15.8×** the bytes of a SIR-WOTS authorization, respectively. These sizes exclude the surrounding transaction.

**Active key storage.** A full Falcon-512 or ML-DSA-44 public key occupies about **37×** or **55×** the bytes of one SIR-WOTS lane. At 10 million single-lane wallets, the lane records alone total **240 MB**. Storing that many raw Falcon or ML-DSA public keys would take **8.97 GB** or **13.12 GB**. These figures count only key material in decimal units. Each SIR-WOTS wallet also has a 96-byte header, and a registry can store commitments instead of full keys. Validator RAM and cache use depend on the implementation.

**Hardware wallets.** Producing the 29 chain openings takes exactly **423 SHA-256 steps** (29 × 25 − 302). The signer also derives keys and hashes the signing transcript. It uses integer operations and SHA-256 throughout, with no floating-point Gaussian sampler. The 498-byte authorization fits in one binary QR code for air-gapped transport. Device memory use and side-channel resistance still need hardware testing. [Rust signer](research/sirwots_solana_wallet/src/signer.rs) · [SHA-256 specification](https://csrc.nist.gov/pubs/fips/180-4/upd1/final) · [QR capacity by version](https://www.qrcode.com/en/about/version.html)

**Zero-knowledge verification.** A circuit for this profile can reuse one SHA-256 compression gadget for all **302 chain steps**. It must also constrain the challenge, decoder and final root comparison. A comparison with Falcon or SLH-DSA would need constraint counts and prover timings in the same proof system.

### What the security analysis establishes

The Lean model proves soundness and injectivity for its mathematical grouped decoder and checks that the parameter set has capacity for at least 2¹²⁸ ranks. For an honest signature and a second accepted opening, its abstract verifier theorem identifies four possibilities: equal challenge ranks, distinct endpoint vectors with the same root, a preimage at an addressed chain step, or distinct inputs that merge at a later step. This is a deterministic statement. A forgery probability requires a bound on each case. [Lean definitions and theorems](research/stateful_auth/lean/RotWots128.lean)

A proposed classical random-oracle bound for forging a new payload after one signing query is min(1, (2Q + 28)/2¹²⁸), where Q is the total query budget across the chain, root and challenge oracles. The derivation and exact game assumptions are pending publication and independent review. Applying it to the implemented SHA-256 randomizer and verifier, quantum queries, and composition across wallets, generations and recoveries requires further analysis. The shared Rust/C++ vector tests implementation agreement on a specific input. [Signed test vector](research/sirwots_v1/test_vector_v1.h)

## Current implementation and wire format

Rust, C++, and Go implement the frozen SIR-WOTS-128 v1 wire format. Each chain step hashes the full 32-byte context ID, a two-byte chain index, a two-byte step index, and a 16-byte node. The 52-byte input fits in one padded SHA-256 block. A four-chain grouped decoder maps the 128-bit digest of the 152-byte challenge to chain distances. The shared vector covers the 498-byte authorization, expected root, challenge digest, and all 29 chain positions. The C++ test verifies the Rust signature with both scalar and AVX-512 paths and rejects a modified opening. [Wire specification](research/sirwots_v1/SPEC_V1.md) · [Signed vector](research/sirwots_v1/test_vector_v1.h)

The native C++ and Go (Plan 9 assembly) AVX-512 verifiers benchmark the signature algorithm on a CPU. They provide a baseline for comparisons with native Falcon-512 and SLH-DSA verifiers and for evaluating validator integration, including in Mithril. The Rust sBPF wallet verifies during transaction execution on unmodified Solana using the existing `sol_sha256` syscall. The native timings below measure CPU verification alone.

### Ryzen 7 9700X benchmark

On December 9, 2026, the C++ AVX-512 verifier reached **251,785 verifications/core/s** for individual authorizations (3.97 µs each). At batch sizes 16 through 128 it reached **289K–299K verifications/core/s** (3.46–3.34 µs per signature). Jump Crypto reports about **3.6 µs** for Falcon-512 verification on Zen 5, between our individual and batched times. The two projects used separate benchmark harnesses. [Falcon verification paper](https://eprint.iacr.org/2026/1539) · [Falcon benchmark](https://github.com/JumpCrypto/falcon)

| Batch size | Verifications/core/s | µs/signature | Throughput range across runs, verifications/core/s |
|---:|---:|---:|---:|
| 1 | 251,785 | 3.97 | 251,599–252,106 |
| 2 | 235,370 | 4.25 | 235,339–236,482 |
| 4 | 257,992 | 3.88 | 257,827–258,197 |
| 8 | 266,505 | 3.75 | 266,496–266,695 |
| 16 | 289,042 | 3.46 | 288,679–289,158 |
| 32 | 296,551 | 3.37 | 296,136–296,821 |
| 64 | 297,668 | 3.36 | 297,661–298,185 |
| 128 | 299,189 | 3.34 | 298,820–299,220 |

Throughput dipped 6.5% at batch size 2. Size 1 calls the single-authorization verifier directly. Size 2 enters the batch path, which groups chain jobs but has too few authorizations for 16-way challenge and root hashing. The timings cover the entire verification call, so the cost of each stage is still unmeasured.

The C++ batch verifier groups chains by the number of steps remaining so AVX-512 can advance independent chains together. From 16 authorizations per batch, it also hashes challenges, contexts and endpoint commitments 16 at a time. Each signature still gets its own full 16-byte root comparison. [Benchmark implementation](research/sirwots_v1/test_sirwots_v1_interop.cpp)

The benchmark used GCC 15.2.0 and ran three times on Linux CPU 0 with the performance governor. SMT was enabled with sibling CPU 8. The table gives the median of the three run averages and the observed throughput range. Each process verified all 128 in-memory fixtures before timing, then measured `max(80, 4096 / B)` batches at each batch size `B`. [Rerun output and source hashes](benchmarks/zen5-9700x/v1-native-rerun.log)

To reproduce on a Linux x86-64 host with AVX-512, GCC with C++20 support, and CPU 0 available to the process, run from the repository root:

```sh
cd research/sirwots_v1
g++ -O3 -std=c++20 -march=native -mtune=native test_sirwots_v1_interop.cpp -o test_sirwots_v1_interop
for run in 1 2 3; do taskset -c 0 ./test_sirwots_v1_interop --backend=avx512; done
```

### Go verifier and benchmarks

The Go module verifies the same 498-byte Rust vector with the portable `crypto/sha256` implementation and the amd64 AVX2 and AVX-512 assembly backends. Verification selects the backend at runtime. The Go signing helpers leave durable one-time-key tracking to the caller. [Go package and tests](research/sirwots_go)

One run with Go 1.27.3 on Ryzen 7 9700X CPU 0 under the performance governor measured the following times for full verification. At batch size 128, the time is the batch duration divided by 128 distinct authorizations. All three backends reported zero allocations per timed operation after warmup. [Full test and benchmark output](benchmarks/zen5-9700x/v1-go.log)

| Go backend | One authorization | Batch of 128, per authorization | Verifications/core/s at 128 |
| --- | ---: | ---: | ---: |
| Generic | 17.04 µs | 16.99 µs | 58,867 |
| AVX2 | 10.40 µs | 9.98 µs | 100,160 |
| AVX-512 | 5.27 µs | 4.40 µs | 227,253 |

A separate comparison verified the same Rust signature 200,000 times per run with AVX-512 on CPU 0. The median of three runs was **5.64 µs in Go** and **4.09 µs in C++**. The batch sweep above uses its own signed fixtures. [Shared Rust vector](research/sirwots_v1/test_vector_v1.h) · [Measurements](benchmarks/zen5-9700x/v1-go.log)

To run the full sweep on Linux with CPU 0 available and Go 1.24 or later:

```sh
cd research/sirwots_go
taskset -c 0 go test -v ./...
taskset -c 0 go test -bench=. -benchmem -benchtime=1s -run='^$' ./...
```

## Solana

The Rust wallet has executed test payments on an unmodified local validator using the existing `sol_sha256` syscall. It requires no new syscall or validator upgrade. The single-device CLI can create a wallet, receive and send test SOL, and resume or renew a pending payment. [Try the wallet on devnet or a local validator](research/sirwots_solana_wallet/cli/README.md)

### Dual-Window payments

DW2 keeps two consecutive signing-window roots in a 136-byte wallet state account. A **572-byte** payment authorization selects a payment slot and opens a one-time signing key. Slots 0–30 can settle in any order. The account records spent payment slots and spent signing leaves in separate 32-bit masks. A replacement uses a fresh signing key for the same payment slot. Once either version lands, the wallet rejects the other. A **588-byte** rollover payment also commits the next window root. Reserved leaf 31 can advance the window without moving funds. The local-validator client exercises these paths, including a rejected replacement and a vault-signed transfer. [DW2 wire format and core checks](research/sirwots_solana_wallet_dw2/README.md) · [Validator client](research/sirwots_solana_wallet_dw2/tests/dw2_validator.py)

When upgrading a DW2 account that has already settled a payment under the older format, advance to the next window before making another payment. The old account recorded payment slots alone, so the verifier treats all ordinary keys in that window as spent.

The original single-device CLI uses the v1-only wallet below. The combined v1/DW2 program has its own client, execute-instruction framing, and signing journal. Use the client that matches the deployed program. [Original CLI](research/sirwots_solana_wallet/cli) · [Combined program](research/sirwots_solana_wallet_dw2/src/solana_program.rs)

### Signing on multiple devices

The bank loads the wallet’s signing state from an ordinary program-owned Solana account during transaction execution. The TPU’s earlier, stateless signature check needs no lane data or mutable key registry. A separate program-derived address (PDA) holds the test SOL and serves as the stable receiving address. The state account stores a **96-byte wallet header** and **24 bytes per lane**, with room in the format for up to 16 lanes. A four-lane wallet uses **192 bytes of account data**, including its shared recovery root. A phone and a hardware signer can each use their own lane and prepare payments independently. Payments on different lanes can land in either order if wallet-wide checks, such as the spending limit, allow both. Both transactions still write to the same Solana account. [Account layout](research/sirwots_solana_wallet/src/solana_program.rs) · [Wallet transitions](research/sirwots_solana_wallet/src/wallet.rs) · [Solana transaction pipeline](https://solana.com/developers/docs/core/transactions/transaction-pipeline)

### Execution, retries and cold recovery

| Situation | What the wallet or signer does |
| --- | --- |
| A payment lands before or at expiry | The wallet verifies the authorization, checks the spending limit, updates the lane and requests the cross-program invocation (CPI). Solana commits the transaction atomically. |
| A submission is dropped or the invoked program fails | A dropped transaction leaves the lane current. A failed transaction rolls back its account writes. The signer has already used that key and can retry the original signed payment while it is valid. |
| The payment expires with its key still current | Anyone holding the original authorization and action data can submit `RenewExpiredLane`. The wallet verifies the same 498 bytes and advances to the signed successor key without executing the payment. |
| The hot signing keys need replacement | The cold signer authorizes fresh lane roots. The wallet increments its recovery epoch, which invalidates outstanding authorizations from the old epoch. |

**Signer storage matters.** The file-backed journal caches the signed bytes so a restart can retry the same intent. It syncs a temporary file and renames it into place before releasing the signature. Independent signing processes still need coordination to keep two writers from using the same one-time key. [Signer and journal](research/sirwots_solana_wallet/src/signer.rs) · [Wallet instructions](research/sirwots_solana_wallet/src/solana_program.rs) · [Solana transaction semantics](https://solana.com/developers/docs/core/transactions)

**Cold recovery has its own one-time keys.** The wallet instruction uses height-eight XMSS-SIR-WOTS. One 32-byte root commits to **256 recovery keys**. Using FIPS 205 SLH-DSA-128s for stateless recovery would require a verifier integration and a way to deliver its 7,856-byte signature. The wallet’s recovery epoch selects the leaf. A proof contains a 16-byte leaf commitment, a 498-byte recovery authorization and eight 32-byte sibling hashes, for **770 bytes**. The cold signer must keep track of leaves it has used, including when a signed recovery never lands. The host test completed three consecutive recoveries and rejected a modified Merkle path and a prior epoch’s proof. [Recovery design](research/sirwots_solana_wallet/src/recovery.rs) · [Lifecycle test](research/sirwots_solana_wallet/tests/integration_test.rs)

### Transaction size

| Instruction | Instruction data |
| --- | ---: |
| Authorize and execute | 547 bytes plus the target program’s instruction data |
| Renew an expired lane | 547 bytes |
| Recover a four-lane wallet | 836 bytes, including the 770-byte proof and four replacement roots |

For a three-approval multisig, three SIR-WOTS authorizations occupy **1,494 bytes**, leaving **2,602 bytes** of a v1 transaction for accounts, instructions and outer signatures. Three padded Falcon signatures occupy **1,998 bytes** if the wallet already knows the public keys, or **4,689 bytes** if all three full keys travel with them. This is a payload budget for a possible multisig integration. [Solana v1 format](https://solana.com/developers/docs/core/transactions/versioned-transactions)

The 1,232-byte limit for legacy and v0 transactions applies to the whole serialized transaction. A relayer also needs room for signatures, account addresses, a blockhash and instruction framing. The host test checks the four-lane recovery instruction length. Full transaction size depends on the accounts and instructions the relayer includes. [Instruction formats and tests](research/sirwots_solana_wallet/tests/integration_test.rs) · [Solana transaction structure](https://solana.com/developers/docs/core/transactions/transaction-structure)

### Programmatic Signer integration

Ed25519 is a requirement of today’s outer transaction format. The SIR-WOTS signing and verification algorithms use SHA-256.

- **On unmodified Solana today**, the relayer signs the outer transaction and pays its fee. The funds live in the wallet PDA. Even a forged relayer signature confers no spending authority over those funds. A payment requires a valid **498-byte SIR-WOTS authorization**.
- **With Programmatic Signer**, the relayer still signs and pays for the outer transaction. Today’s implementation checks an Ed25519 approval and grants a PDA signer privileges for the approved inner instructions. A SIR-WOTS integration would replace that inner approval. [Programmatic Signer documentation](https://www.solana-program.com/docs/programmatic-signer)
- **With future native runtime support**, a transaction could omit Ed25519 entirely if the protocol accepted SIR-WOTS for both spending and fee payment and required no other Ed25519 signer. A faster native verifier alone does not change the fee-payer rule. [Solana transaction structure](https://solana.com/developers/docs/core/transactions/transaction-structure)

Programmatic Signer documents its relayer flow as an alternative to durable nonces and links the proposed nonce removal in SIMD-0723. The local validator exercises SIR-WOTS’s own sBPF entrypoint and CPI dispatcher with a System Program transfer. Programmatic Signer interoperability still needs testing. [Programmatic Signer](https://www.solana-program.com/docs/programmatic-signer) · [Instruction processor](research/sirwots_solana_wallet/src/solana_program.rs)

**What the wallet authorizes.** For `AuthorizeAndExecute`, the signer and wallet program hash the same fields in order: the four ASCII bytes `MCA2`, the declared amount (8 bytes, big-endian), target program ID (32 bytes), account count (1 byte), ordered account records, and the target instruction data. Each record contains the 32-byte public key, one writable byte and one signer byte (0 or 1 each). Duplicate positions count. The dispatcher constructs the target instruction from the same account list used for verification. The maximum is 16 target accounts. [Instruction processor](research/sirwots_solana_wallet/src/solana_program.rs)

Clients must use `compute_cpi_action_hash` with the intended target accounts before signing. The 498-byte authorization format is unchanged. Pending execute authorizations produced with the earlier digest can retire their lane after expiry using the original action hash. Signing a replacement payment requires a fresh one-time key. [Integration tests](research/sirwots_solana_wallet/tests/integration_test.rs)

### Compute cost

| Host-metered operation | SHA-256 calls | Bytes hashed | Modeled hash-syscall CUs |
| --- | ---: | ---: | ---: |
| Verify a hot authorization | 305 | 16,416 | **34,133** |
| Verify and process a four-lane recovery in the host fixture | 315 | 17,133 | **35,337** |

Hot verification hashes one challenge, one context, 302 chain steps and one endpoint commitment. At 85 CUs per call, fixed charges account for 25,925 CUs, about 76% of the hot hash subtotal. This makes a stateless syscall that evaluates several chain steps per call worth investigating. Pricing such a syscall requires a runtime implementation and measurements. Full wallet execution also includes decoding, account updates and the invoked program. [Meter implementation](research/sirwots_solana_wallet/src/sha256.rs) · [Hot verification output](benchmarks/zen5-9700x/v1-rust.log) · [Recovery meter test](research/sirwots_solana_wallet/tests/integration_test.rs)

### Reproducing the wallet tests

On an Apple Silicon host, Rust 1.93.1 passed the no-default-features check with the SBF feature enabled and all six release integration tests. The execute test covers changed account keys, order, count and privileges, repeated account positions, and expiry renewal of an older authorization. The vector export reproduced the checked-in header byte for byte. The SBF build excludes the host signer. The local-validator payment flow covers initialization, transfer, client restart, and expiry renewal. To rerun from the repository root:

```sh
cd research/sirwots_solana_wallet
cargo check --no-default-features --features solana-sbf
cargo test --release -- --nocapture
```

### Validator votes, wallet payments and out-of-order messages

In Anza’s **Ax** proposal for Quantumglow, validators exchange and cache one-time public keys in advance, so consensus votes between them can omit Merkle paths. For user accounts, SIR-WOTS avoids a network-wide cache of wallet keys. Each **498-byte** payment authenticates `next_pk` and renews the lane’s **24 bytes** of state without a fixed tree of future payments. Independent lanes can authorize transactions for different Constellation proposers before either lands. Execution still observes wallet-wide limits and account write locks. [Alpenglow white paper, §5.2](https://drive.google.com/file/d/1RPJ9OyohFMuFfLmTB5ydPYlrKTIlUxq9/view) · [New Constellation proposal](https://acrux.computer/paper/new-constellation-v1.0.pdf)

For shreds, gossip and proposer messages that may arrive out of order, the research bundle’s `research/sirwots_go/xmss_shred.go` reuses the same `29/25/302` constant-sum Winternitz core. Each **XMSS-SirWOTS** signature carries a Merkle path to an authenticated window root, so it can be verified without waiting for earlier messages. Height 4 gives **550 bytes** and 16 leaves, one per slot for a proposer in a proposed 16-slot Constellation window. Height 8 gives **614 bytes** and 256 leaves, enough for 256 FEC sets at one leaf per set. The signer must enforce one-time use of each leaf.

## Privacy research

A v1 or DW2 payment exposes the vault, recipient and amount in the System Program transfer. The privacy prototype explores two ways to disclose less when spending.

- **Confidential amounts.** Sender and recipient addresses would stay public. The sender would publish commitments to the old balance, new balance and transfer amount, then prove that the debit balances and the values fit in 64 bits. The prototype batches these checks. The Lean model establishes conservation for its limb arithmetic. [Confidential-transfer circuit](research/zk_sirwots_pool/src/confidential.rs) · [Arithmetic model](research/stateful_auth/lean/SirWotsConfidential.lean)
- **Shielded notes.** A deposit would publish a commitment to a note. To spend it, a wallet would prove membership in the pool and publish a *nullifier*, a value the pool records to reject a second spend. The design separates signing from proving so a hardware wallet could authorize a note and a phone could build a batch proof. The Rust host test settles a batch of 16 spends and checks replay rejection. [Pool model](research/zk_sirwots_pool/src/pool.rs) · [Batch test](research/zk_sirwots_pool/tests/shielded_pool_e2e.rs)

Before either design can offer private Solana payments, the proof needs independent analysis of what its public inputs and trace openings reveal, and whether its constraints bind every accepted debit and credit. Solana settlement and end-to-end verifier costs also remain open. [Proof implementation](research/zk_sirwots_pool/src/air_stark.rs) · [Proof-buffer prototype](research/zk_sirwots_pool/src/solana_buffer.rs)

## Design origins

- **Rotating account keys.** The immediate source for the account design is Commonware’s proposal. Its “Accounts (user transactions)” section describes a stable account holding a current key hash and counter, with every signature authenticating the transaction and the next key hash. SIR-WOTS uses the same idea to rotate one-time keys. Commonware also credits earlier rotation schemes, including Mochimo. [Commonware proposal, issue 6022](https://github.com/commonwarexyz/monorepo/issues/6022)
- **Constant-sum Winternitz encoding.** Bos and Chaum described the constant-sum method in *Provably Unforgeable Signatures*. Zhang, Cui and Yu analyzed it in the Winternitz setting. SIR-WOTS uses this idea to encode a 128-bit digest directly as 29 chain distances whose sum is 302. [Bos and Chaum, CRYPTO 1992](https://chaum.com/wp-content/uploads/2022/01/Bos-Chaum-1993-Chapter-Provably-Unforgeable-Signatures.pdf) · [Zhang, Cui and Yu, CRYPTO 2023](https://eprint.iacr.org/2023/850)
- **Ethereum research on verification work.** Drake, Khovratovich, Kudinov and Wagner studied how incomparable encodings select chain positions for Ethereum validator signatures. Khovratovich, Kudinov and Wagner subsequently analyzed the tradeoff between signature size and verification cost. This work provides context for our parameter choices. Ethereum’s leanSig implements a generalized XMSS construction. SIR-WOTS uses the account’s current root and a signed successor to rotate authority. [Ethereum multisignature paper](https://eprint.iacr.org/2025/055) · [At the Top of the Hypercube](https://eprint.iacr.org/2025/889) · [leanSig implementation](https://github.com/leanEthereum/leanSig)
- **Failure and recovery.** An Ethereum Research account-abstraction prototype identifies a concrete wallet problem. A failed application call can leave an already-used signer current. SIR-WOTS models a different transition in which the wallet can accept the expired authorization to rotate the used key without executing the payment. The proposed stateless fallback also follows the line of work on combining stateful signing with stateless recovery described by Kudinov and Nick and cited by Commonware. The current Rust instruction processor uses stateful Merkle-tree recovery. [Ethereum Research discussion](https://ethresear.ch/t/achieving-quantum-safety-through-ephemeral-key-pairs-and-account-abstraction/24273) · [Kudinov and Nick](https://eprint.iacr.org/2025/2203)

This repository brings these ideas together in the 29/25/302 profile, its 498-byte record, the C++ verifier and benchmark, the Rust wallet prototype, and the Lean model. Security bounds in the cited papers apply to the constructions and assumptions stated there. The exact SIR-WOTS transcript and rotating-key protocol still require their own analysis.

## Repository guide

- [Native verifier and interop benchmark](research/sirwots_v1) contains the current C++ implementation, specification and Rust vector.
- [Lean 4.19 model](research/stateful_auth/lean) builds with `lake build` from that directory.
- [Combined v1/DW2 wallet](research/sirwots_solana_wallet_dw2) contains the optimized sBPF verifier and local-validator clients. [Original v1 wallet and CLI](research/sirwots_solana_wallet) retains the original instruction and client formats.
- [Privacy prototype](research/zk_sirwots_pool) contains the confidential-transfer and shielded-note experiments.
- [CUDA prover](cuda), [Grøstl signature experiments](grostl_sig_v2), and [renewable-slot experiments](research/renewable_slots) preserve related research. The 498-byte verifier runs independently of these components.

## License

Overclock’s original work in this repository is available under the [Apache License, Version 2.0](LICENSE). Third-party materials remain subject to their respective licenses and notices.
