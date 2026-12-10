# SIR-WOTS privacy prototype

This Rust crate explores confidential transfers with public addresses and a shielded pool built from note commitments and nullifiers. The experiments use Poseidon2 over BabyBear and a FRI-based proof system. The note signer uses a Poseidon2 Winternitz construction. Ordinary v1 and DW2 wallet payments use SHA-256 and remain publicly visible. [Project privacy plans](../../README.md#privacy-research)

The host tests exercise batched proofs, modified-proof rejection and pool state transitions. The verifier builds without the Rust standard library. These checks leave zero knowledge, proof soundness, complete value conservation and the cost of settlement in a deployed Solana program open for review.

## Quickstart

```bash
cd research/zk_sirwots_pool
cargo test --release -- --nocapture
cargo check --no-default-features
```
