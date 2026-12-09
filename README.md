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

## Native verifier and Zen 5 benchmark

The C++ harness measures CPU verification of synthetic signatures with the lane state already in memory. It groups independent chains for SIMD execution and supports AVX-512, SHA-NI and AVX2 chain backends. Build on the intended Linux x86-64 host with a C++20 GCC toolchain, OpenSSL development files, and util-linux. Check CPU 0 is in the process affinity mask and the processor supports all three instruction sets before running.

```sh
cd research/stateful_auth
lscpu | grep -E 'Model name|CPU\(s\)|Flags' | head -n 5
g++ -O3 -std=c++20 -march=native -mtune=native bench_sirwots_turbo.cpp -lcrypto -o bench_sirwots_turbo
taskset -c 0 ./bench_sirwots_turbo --backend=avx512
taskset -c 0 ./bench_sirwots_turbo --backend=shani
taskset -c 0 ./bench_sirwots_turbo --backend=avx2
```

Read the two output tables separately. The first reports isolated p50 for a repeated signature and a repeated-input batch throughput. The second sweeps powers of two from 1 through 128 for the 498-byte profile using distinct, deterministically generated fixtures within each batch. It checks all 16 bytes of each resulting root and reports average time per signature, whole-batch time and verifications per second. CPU affinity pins one logical CPU. Its SMT sibling may still be active. Fixture key generation serves benchmarking purposes only. [Benchmark source](research/stateful_auth/bench_sirwots_turbo.cpp)

### Ryzen 7 9700X results

On December 9, 2026, all three backends passed the benchmark’s verification checks in three processes each. The binary was built with GCC 15.2.0 using the flags above. Every benchmark process was pinned to Linux CPU 0 with the performance governor. SMT was enabled (sibling CPU 8). Backend order rotated across passes. The table reports the median of three process summaries for the 498-byte profile.

| Chain backend | Isolated p50, µs | Sweep B=1, µs/sig | B=8, µs/sig | B=16, µs/sig | B=32, µs/sig | B=16 verifications/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AVX-512 | 4.59 | 4.82 | 3.80 | 3.70 | 3.70 | 270,437 |
| SHA-NI | 6.90 | 6.82 | 6.71 | 6.75 | 6.76 | 148,151 |
| AVX2 | 8.39 | 8.47 | 8.06 | 8.04 | 8.01 | 124,451 |

At B=16, AVX-512 processed a whole batch in about 59 µs and ranged from 270,076 to 272,073 verifications/s across the runs. The batch sweep times include challenge hashing, decoding, chain scheduling, endpoint reconstruction and checking each root. They exclude fixture generation and ledger access. The isolated p50 uses 1,000 calls per process. The sweep repeats each batch size `max(40, 2048 / B)` times. These measurements cover the native C++ transcript described below. [Raw output for every batch size, CPU flags, compiler and source hashes](benchmarks/zen5-9700x/native.log)

## Solana

The Rust crate models a program-derived account (PDA) wallet with up to 16 signing lanes. A valid action can rotate its lane and authorize an execution within the spending limit. After expiry, resubmitting the same authorization can rotate the lane without executing the payment. The crate includes a host signer, a fixed-size wire decoder, and a verifier targeting the existing `sol_sha256` syscall. Deployment still requires a Solana program entrypoint, account validation and serialization, and binding the authorized action to the actual cross-program invocation. Recovery currently accepts a caller-supplied boolean. The signer’s one-time-use journal lives in process memory and requires durable reservation and retry handling before use with assets. [Wallet](research/sirwots_solana_wallet/src/wallet.rs) · [Signer](research/sirwots_solana_wallet/src/signer.rs)

The host lifecycle test recorded **305 hash calls**, **11,576 input bytes**, and **31,713 modeled hash-syscall CUs**. It hashes a 160-byte challenge, a 64-byte context, 302 contiguous 36-byte chain inputs, and a 480-byte root input. Full transaction CU, including decoding, state handling and CPI, requires an SBF runtime measurement. Native CPU timings and modeled syscall CUs describe different operations. [Host meter](research/sirwots_solana_wallet/src/sha256.rs) · [Lifecycle tests](research/sirwots_solana_wallet/tests/integration_test.rs)

```sh
cd research/sirwots_solana_wallet
cargo check --no-default-features
cargo test --release -- --nocapture
```

### Relationship to the native format

The Rust wallet compresses the context to a 16-byte ID, includes an explicit amount in its challenge and decodes groups of four digits. The C++ benchmark precomputes the SHA-256 state after a full 64-byte context, uses a different challenge layout and decodes pairs. Both exercise the 29/25/302 parameters. A shared wire specification and signed cross-language vectors are still needed for interoperability.

A proposed shared format would use a 24-byte context ID, two 2-byte indices and a 16-byte node. That 44-byte chain input fits in a single padded SHA-256 block. A 192-bit ID has a generic birthday-collision scale of about 2⁹⁶ under ideal hashing. This proposal awaits implementation, benchmarks and security analysis.

## Repository guide

- [Native verification and parameter experiments](research/stateful_auth) contains the C++ benchmark, hash implementations and encoding tradeoff analysis.
- [Lean 4.19 model](research/stateful_auth/lean) builds with `lake build` from that directory.
- [Solana wallet prototype](research/sirwots_solana_wallet) contains the Rust signer, verifier and lifecycle tests.
- [CUDA prover](cuda), [Grøstl signature experiments](grostl_sig_v2), and [renewable-slot experiments](research/renewable_slots) preserve related research. The 498-byte verifier runs independently of these components.

## License

Overclock’s original work in this repository is available under the [Apache License, Version 2.0](LICENSE). Third-party materials remain subject to their respective licenses and notices.
