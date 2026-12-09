# SirWOTS

SirWOTS (Sequentially Independent, Renewable Winternitz One-Time Signatures) is a research prototype for authorizing actions on a stateful account. A signing lane holds a commitment to its current one-time key. Each authorization signs both an action and the next key commitment. Accepting it advances the lane by one generation while the account retains its identity.

The baseline uses a **498-byte authorization**, **24 bytes of cryptographic state per lane**, and **302 SHA-256 chain steps per verification**. These figures exclude the transaction envelope, shared wallet metadata, signer storage, challenge hashing and endpoint hashing as applicable. The security of the complete signature scheme remains an open research question.

## Design origins

- **Rotating account keys.** The immediate source for the account design is Commonware’s proposal. Its “Accounts (user transactions)” section describes a stable account holding a current key hash and counter, with every signature authenticating the transaction and the next key hash. SirWOTS adopts that transition for each signing lane. Commonware also credits earlier rotation schemes, including Mochimo. [Commonware proposal, issue 6022](https://github.com/commonwarexyz/monorepo/issues/6022)
- **Constant-sum Winternitz encoding.** Bos and Chaum described the constant-sum method in *Provably Unforgeable Signatures*. Zhang, Cui and Yu analyzed it in the Winternitz setting. SirWOTS uses this idea to encode a 128-bit digest directly as 29 chain distances whose sum is 302. [Bos and Chaum, CRYPTO 1992](https://chaum.com/wp-content/uploads/2022/01/Bos-Chaum-1993-Chapter-Provably-Unforgeable-Signatures.pdf) · [Zhang, Cui and Yu, CRYPTO 2023](https://eprint.iacr.org/2023/850)
- **Ethereum research on verification work.** Drake, Khovratovich, Kudinov and Wagner studied how incomparable encodings select chain positions for Ethereum validator signatures. Khovratovich, Kudinov and Wagner subsequently analyzed the tradeoff between signature size and verification cost. This work provides context for our parameter choices. Ethereum’s leanSig implements a generalized XMSS construction. SirWOTS uses the account’s current root and a signed successor to rotate authority. [Ethereum multisignature paper](https://eprint.iacr.org/2025/055) · [At the Top of the Hypercube](https://eprint.iacr.org/2025/889) · [leanSig implementation](https://github.com/leanEthereum/leanSig)
- **Failure and recovery.** An Ethereum Research account-abstraction prototype identifies a concrete wallet problem. A failed application call can leave an already-used signer current. SirWOTS models a different transition in which the same authorization can retire its lane after expiry. The proposed stateless fallback also follows the line of work on combining stateful signing with stateless recovery described by Kudinov and Nick and cited by Commonware. The Rust prototype currently has a recovery hook. [Ethereum Research discussion](https://ethresear.ch/t/achieving-quantum-safety-through-ephemeral-key-pairs-and-account-abstraction/24273) · [Kudinov and Nick](https://eprint.iacr.org/2025/2203)

This repository brings these ideas together in the 29/25/302 profile, its 498-byte record, the C++ verifier and benchmark, the Rust wallet prototype, and the Lean model. Security bounds in the cited papers apply to the constructions and assumptions stated there. The exact SirWOTS transcript and rotating-key protocol still require their own analysis.

## How the 498-byte profile works

| Field | Bytes | Purpose |
| --- | ---: | --- |
| Scheme and lane IDs | 2 | Select the verifier and the current lane |
| Successor commitment | 16 | Name the key for the next generation |
| Explicit randomizer | 16 | Randomize the signed challenge |
| 29 chain openings | 464 | Supply one 16-byte value per chain |
| **Total** | **498** | |

Each chain has 25 steps. The verifier maps a 128-bit challenge to 29 digits between 0 and 25 whose sum is 302. Each digit gives the number of steps remaining from the disclosed opening to its endpoint. The verifier hashes forward, commits to the ordered endpoints, and checks the entire 16-byte root against the current lane. The 16-byte root and 8-byte generation make up the 24-byte lane state.

The fixed sum has a useful consequence. Changing the digit vector requires increasing at least one digit and decreasing another. Advancing the disclosed values along their chains alone cannot yield the honest openings for a different vector. A concrete classical or quantum forgery bound must also cover digest collisions, alternative paths to the same endpoint, truncated commitments, and composition across keys and generations. The abstract Lean model covers selected encoding, chain, and state-transition properties. [Lean model](research/stateful_auth/lean/RotWots128.lean) · [Constant-sum Winternitz encoding](https://eprint.iacr.org/2023/850)

## SirWOTS-128 v1

Rust and C++ use the same 32-byte context ID, 52-byte chain input, 152-byte challenge, and four-chain grouped decoder. The shared vector covers the 498-byte authorization, expected root, challenge digest, and all 29 chain positions. The C++ test verifies the Rust signature with both scalar and AVX-512 paths and rejects a modified opening. [v1 specification](research/sirwots_v1/SPEC_V1.md) · [Signed vector](research/sirwots_v1/test_vector_v1.h)

### Ryzen 7 9700X benchmark

On December 9, 2026, the v1 AVX-512 verifier reached **381,147 verifications/core/s at B=128** and **184,239 at B=1**. The earlier verifier was faster at batches of 1–8. The crossover at B=16 held in all three passes. At that size v1 reached 291,736 verifications/core/s, up 7.9% from the earlier three-run median.

| Batch | Pre-v1 verifications/core/s | Pre-v1 µs/sig | v1 verifications/core/s | v1 µs/sig | v1 range, verifications/core/s | Change |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 207,378 | 4.82 | 184,239 | 5.43 | 183,960–184,797 | -11.2% |
| 2 | 250,506 | 3.99 | 176,540 | 5.66 | 176,302–177,021 | -29.5% |
| 4 | 261,446 | 3.82 | 188,686 | 5.30 | 188,396–189,010 | -27.8% |
| 8 | 263,044 | 3.80 | 192,991 | 5.18 | 192,446–193,091 | -26.6% |
| 16 | 270,437 | 3.70 | 291,736 | 3.43 | 291,141–291,742 | +7.9% |
| 32 | 270,602 | 3.70 | 318,772 | 3.14 | 318,607–319,450 | +17.8% |
| 64 | 271,116 | 3.69 | 356,951 | 2.80 | 356,358–357,616 | +31.7% |
| 128 | 270,461 | 3.70 | 381,147 | 2.62 | 380,430–381,363 | +40.9% |

Both sweeps used GCC 15.2.0, Linux CPU 0, the performance governor, and deterministic fixtures already in memory. SMT was enabled with sibling CPU 8. Each value is the median of three process means. The range spans the three v1 rates. Each v1 process verified all 128 fixtures before timing, then timed `max(80, 4096 / B)` batches per row. Pre-v1 used `max(40, 2048 / B)`. The implementations use different transcripts and decoders. The v1 harness enables 16-way challenge, context and root hashing at B≥16. The measurements cover the whole verification path, so they cannot isolate any individual optimization. [v1 raw output and source hashes](benchmarks/zen5-9700x/v1-native.log) · [Pre-v1 raw output](benchmarks/zen5-9700x/native.log)

To reproduce on a Linux x86-64 host with AVX-512, GCC with C++20 support, and CPU 0 available to the process, run from the repository root:

```sh
cd research/sirwots_v1
g++ -O3 -std=c++20 -march=native -mtune=native test_sirwots_v1_interop.cpp -o test_sirwots_v1_interop
for run in 1 2 3; do taskset -c 0 ./test_sirwots_v1_interop --backend=avx512; done
```

## Solana

The Rust crate models a program-derived account (PDA) wallet with up to 16 signing lanes. An accepted action rotates its lane and authorizes execution within a spending limit. After expiry, the same authorization can retire the lane without executing the payment. Integration requires an SBF entrypoint, account validation and serialization, and binding the signed action hash and amount to the actual cross-program invocation. [Wallet](research/sirwots_solana_wallet/src/wallet.rs)

The v1 host meter recorded **305 SHA-256 calls**, **16,416 input bytes** and **34,133 modeled hash-syscall CUs**. These comprise one 152-byte challenge, one 64-byte context, 302 chain inputs of 52 bytes, and one 496-byte endpoint commitment. Full transaction CU, including decoding, state handling and CPI, requires an on-chain or SBF runtime measurement. [Meter and five-test run](benchmarks/zen5-9700x/v1-rust.log)

On the 9700X, Rust 1.93.1 passed the no-default-features check and all five release integration tests. The vector export reproduced the checked-in header byte for byte. To rerun from the repository root:

```sh
cd research/sirwots_solana_wallet
cargo check --no-default-features
cargo test --release -- --nocapture
```

**Wallet security status.** The file journal supports restart and exact retry. Its atomic file replacement still needs coordination between independent signing processes. The example cold-secret recovery proof discloses its secret on use. A deployed wallet needs an appropriate recovery signature verifier and enforcement of the signed action’s binding to execution. [Signer and journal](research/sirwots_solana_wallet/src/signer.rs) · [Recovery interface and prototype](research/sirwots_solana_wallet/src/wallet.rs)

## Repository guide

- [v1 native verifier and interop benchmark](research/sirwots_v1) contains the current C++ implementation, specification and Rust vector.
- [Pre-v1 native verification and parameter experiments](research/stateful_auth) contains the C++ benchmark, hash implementations and encoding tradeoff analysis.
- [Lean 4.19 model](research/stateful_auth/lean) builds with `lake build` from that directory.
- [Solana wallet prototype](research/sirwots_solana_wallet) contains the Rust signer, verifier and lifecycle tests.
- [CUDA prover](cuda), [Grøstl signature experiments](grostl_sig_v2), and [renewable-slot experiments](research/renewable_slots) preserve related research. The 498-byte verifier runs independently of these components.

## License

Overclock’s original work in this repository is available under the [Apache License, Version 2.0](LICENSE). Third-party materials remain subject to their respective licenses and notices.
