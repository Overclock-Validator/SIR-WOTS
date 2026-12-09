# SIR-WOTS

**Sequentially Independent, Renewable Winternitz One-Time Signatures** is a hash-based research prototype for post-quantum Solana smart wallets.

## Why SIR-WOTS?

When you sign a payment, you also authorize the key for the next payment. The wallet records that change when it accepts the payment. Your address stays the same, and each payment can carry a compact signature because the wallet already knows which key to verify it against.

Each key can sign only once, even if the payment never lands. The signer saves the authorization before returning it so a retry can submit the same bytes. A wallet can track several independent sequences of one-time keys. Each sequence is called a **signing lane**. [Signing journal](research/sirwots_solana_wallet/src/signer.rs)

## At a glance

| Property | Current SIR-WOTS profile |
| --- | --- |
| Authorization size | **498 bytes**, including the commitment to the next key |
| Native verification time | **About 4 microseconds** for one authorization on one Ryzen 7 9700X core with AVX-512. [Benchmark](#ryzen-7-9700x-benchmark) |
| Wallet state | **24 bytes per signing lane** for the current key commitment and generation counter |
| Cryptography | SHA-256 Winternitz chains. Each of the 29 chains has 25 steps, and verification performs exactly 302 chain steps in total. |
| Security status | Lean proofs cover properties of the encoding and key rotation. A proof for the complete scheme remains open. [Security analysis](#what-the-security-analysis-establishes) |

## How the 498-byte profile works

Approving an action advances only the selected lane. The wallet installs the new 16-byte key commitment and increments the lane’s 8-byte generation counter.

| Field | Bytes | Purpose |
| --- | ---: | --- |
| Scheme and lane IDs | 2 | Select the verifier and the current lane |
| Successor commitment | 16 | Name the key for the next generation |
| Explicit randomizer | 16 | Randomize the signed challenge |
| 29 chain openings | 464 | Supply one 16-byte value per chain |
| **Total** | **498** | |

Each chain has 25 steps. The verifier maps a 128-bit challenge to 29 digits between 0 and 25 whose sum is 302. The normal Rust signing API derives the 16-byte randomizer internally from the master seed, optional caller randomness, signing context, current and successor roots, expiry and action hash. It uses a domain-tagged SHA-256 digest. FIPS 205 uses HMAC-SHA-256 for its SHA2-128 message randomizer. The Rust API also exposes a raw-salt method for generating deterministic vectors. [Signer](research/sirwots_solana_wallet/src/signer.rs) · [FIPS 205, §11.2.1](https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.205.pdf)

The signer derives these digits directly from the digest without searching for a favorable randomizer. Each digit gives the number of steps remaining from the disclosed opening to its endpoint. The verifier hashes forward, commits to the ordered endpoints, and checks the entire 16-byte root against the current lane.

The fixed sum has a useful consequence. Changing the digit vector requires increasing at least one digit and decreasing another. Advancing the disclosed values along their chains alone cannot yield the honest openings for a different vector.

### What the security analysis establishes

The Lean model proves soundness and injectivity for its mathematical grouped decoder and checks that the parameter set has capacity for at least 2¹²⁸ ranks. For an honest signature and a second accepted opening, its abstract verifier theorem identifies four possibilities: equal challenge ranks, distinct endpoint vectors with the same root, a preimage at an addressed chain step, or distinct inputs that merge at a later step. This is a deterministic statement. A forgery probability requires a bound on each case. [Lean definitions and theorems](research/stateful_auth/lean/RotWots128.lean)

A proposed classical random-oracle bound for forging a new payload after one signing query is min(1, (2Q + 28)/2¹²⁸), where Q is the total query budget across the chain, root and challenge oracles. The derivation and exact game assumptions are pending publication and independent review. Applying it to the implemented SHA-256 randomizer and verifier, quantum queries, and composition across wallets, generations and recoveries requires further analysis. The shared Rust/C++ vector tests implementation agreement on a specific input. [Signed test vector](research/sirwots_v1/test_vector_v1.h)

## Current implementation and wire format

Rust and C++ implement the frozen SirWOTS-128 v1 wire format. Each chain step hashes the full 32-byte context ID, a two-byte chain index, a two-byte step index, and a 16-byte node. The 52-byte input fits in one padded SHA-256 block. A four-chain grouped decoder maps the 128-bit digest of the 152-byte challenge to chain distances. The shared vector covers the 498-byte authorization, expected root, challenge digest, and all 29 chain positions. The C++ test verifies the Rust signature with both scalar and AVX-512 paths and rejects a modified opening. [Wire specification](research/sirwots_v1/SPEC_V1.md) · [Signed vector](research/sirwots_v1/test_vector_v1.h)

### Ryzen 7 9700X benchmark

On December 9, 2026, the AVX-512 verifier reached **251,785 verifications/core/s** for individual authorizations (3.97 µs each). At a batch size of 128, it reached **299,189 verifications/core/s** (3.34 µs per signature).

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

The benchmark used GCC 15.2.0 and ran three times on Linux CPU 0 with the performance governor. SMT was enabled with sibling CPU 8. The table gives the median of the three run averages and the observed throughput range. Each process verified all 128 in-memory fixtures before timing, then measured `max(80, 4096 / B)` batches at each batch size `B`. [Rerun output and source hashes](benchmarks/zen5-9700x/v1-native-rerun.log)

To reproduce on a Linux x86-64 host with AVX-512, GCC with C++20 support, and CPU 0 available to the process, run from the repository root:

```sh
cd research/sirwots_v1
g++ -O3 -std=c++20 -march=native -mtune=native test_sirwots_v1_interop.cpp -o test_sirwots_v1_interop
for run in 1 2 3; do taskset -c 0 ./test_sirwots_v1_interop --backend=avx512; done
```

## Solana

**Wallet behavior.** The Rust model keeps up to 16 independent signing lanes and a shared 32-byte recovery root in a program-derived account (PDA). Two devices can prepare payments on different lanes without either needing the other’s next key. Both payments still write to the same wallet account. If a signed payment never lands and its key is still current after expiry, the wallet can verify the original authorization and advance to the next key without sending funds. [Wallet transitions](research/sirwots_solana_wallet/src/wallet.rs)

**Program integration.** A relayer could submit the authorization in an ordinary Solana transaction. The wallet program would verify it using the existing SHA-256 syscall and invoke the approved instructions. Solana’s Programmatic Signer documents a similar relayer and executor flow. The crate now includes a feature-gated SBF entrypoint, account serialization and a CPI dispatcher. Host tests exercise the processor through a mock dispatcher. Programmatic Signer interoperability and end-to-end SBF execution remain unverified. [Instruction processor](research/sirwots_solana_wallet/src/solana_program.rs) · [Programmatic Signer](https://www.solana-program.com/docs/programmatic-signer) · [Wallet prototype](research/sirwots_solana_wallet/src/wallet.rs)

**Compute cost.** The Rust host meter recorded **34,133 modeled hash-syscall CUs** across 305 calls and 16,416 input bytes. The fixed charge of 85 CUs per call accounts for 25,925 CUs, about 76% of that subtotal. The calls hash one challenge, one context, 302 chain steps and one endpoint commitment. Full wallet execution, including decoding, account updates and invoking the payment, still needs an SBF runtime measurement. [Meter implementation](research/sirwots_solana_wallet/src/sha256.rs) · [Test output](benchmarks/zen5-9700x/v1-rust.log)

On an Apple Silicon host, Rust 1.93.1 passed the no-default-features check with the SBF feature enabled and all six release integration tests. The vector export reproduced the checked-in header byte for byte. To rerun from the repository root:

```sh
cd research/sirwots_solana_wallet
cargo check --no-default-features --features solana-sbf
cargo test --release -- --nocapture
```

**Wallet security status.** The file journal supports restart and exact retry. Its atomic file replacement still needs coordination between independent signing processes. The instruction processor now uses a height-eight Merkle tree for recovery. A host test exercised three successive recoveries using 770-byte proofs. Each cold key also requires one-time use. Before deployment, the signed action must bind the complete CPI account list and privileges as well as the program and instruction data. [Signer and journal](research/sirwots_solana_wallet/src/signer.rs) · [Recovery implementation](research/sirwots_solana_wallet/src/recovery.rs) · [Instruction tests](research/sirwots_solana_wallet/tests/integration_test.rs)

## Design origins

- **Rotating account keys.** The immediate source for the account design is Commonware’s proposal. Its “Accounts (user transactions)” section describes a stable account holding a current key hash and counter, with every signature authenticating the transaction and the next key hash. SirWOTS uses the same idea to rotate one-time keys. Commonware also credits earlier rotation schemes, including Mochimo. [Commonware proposal, issue 6022](https://github.com/commonwarexyz/monorepo/issues/6022)
- **Constant-sum Winternitz encoding.** Bos and Chaum described the constant-sum method in *Provably Unforgeable Signatures*. Zhang, Cui and Yu analyzed it in the Winternitz setting. SirWOTS uses this idea to encode a 128-bit digest directly as 29 chain distances whose sum is 302. [Bos and Chaum, CRYPTO 1992](https://chaum.com/wp-content/uploads/2022/01/Bos-Chaum-1993-Chapter-Provably-Unforgeable-Signatures.pdf) · [Zhang, Cui and Yu, CRYPTO 2023](https://eprint.iacr.org/2023/850)
- **Ethereum research on verification work.** Drake, Khovratovich, Kudinov and Wagner studied how incomparable encodings select chain positions for Ethereum validator signatures. Khovratovich, Kudinov and Wagner subsequently analyzed the tradeoff between signature size and verification cost. This work provides context for our parameter choices. Ethereum’s leanSig implements a generalized XMSS construction. SirWOTS uses the account’s current root and a signed successor to rotate authority. [Ethereum multisignature paper](https://eprint.iacr.org/2025/055) · [At the Top of the Hypercube](https://eprint.iacr.org/2025/889) · [leanSig implementation](https://github.com/leanEthereum/leanSig)
- **Failure and recovery.** An Ethereum Research account-abstraction prototype identifies a concrete wallet problem. A failed application call can leave an already-used signer current. SirWOTS models a different transition in which the wallet can accept the expired authorization to rotate the used key without executing the payment. The proposed stateless fallback also follows the line of work on combining stateful signing with stateless recovery described by Kudinov and Nick and cited by Commonware. The current Rust instruction processor uses stateful Merkle-tree recovery. [Ethereum Research discussion](https://ethresear.ch/t/achieving-quantum-safety-through-ephemeral-key-pairs-and-account-abstraction/24273) · [Kudinov and Nick](https://eprint.iacr.org/2025/2203)

This repository brings these ideas together in the 29/25/302 profile, its 498-byte record, the C++ verifier and benchmark, the Rust wallet prototype, and the Lean model. Security bounds in the cited papers apply to the constructions and assumptions stated there. The exact SirWOTS transcript and rotating-key protocol still require their own analysis.

## Repository guide

- [Native verifier and interop benchmark](research/sirwots_v1) contains the current C++ implementation, specification and Rust vector.
- [Lean 4.19 model](research/stateful_auth/lean) builds with `lake build` from that directory.
- [Solana wallet prototype](research/sirwots_solana_wallet) contains the Rust signer, verifier and lifecycle tests.
- [CUDA prover](cuda), [Grøstl signature experiments](grostl_sig_v2), and [renewable-slot experiments](research/renewable_slots) preserve related research. The 498-byte verifier runs independently of these components.

## License

Overclock’s original work in this repository is available under the [Apache License, Version 2.0](LICENSE). Third-party materials remain subject to their respective licenses and notices.
