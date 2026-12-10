# Core Solana wallet

This crate builds the SHA-256 v1 and Dual-Window (DW2) Solana wallet. Its Cargo manifest has no dependencies. The confidential-transfer and shielded-pool experiments have their own manifest, prover and tests. [Privacy prototype](../zk_sirwots_pool)

## DW2 wire and state

| Byte offset | Payment authorization field |
| --- | --- |
| 0–3 | Magic `0x57`, flags, payment slot, signing leaf (one byte each) |
| 4–11 | Target window, unsigned 64-bit big-endian |
| 12–27 | Challenge randomizer |
| 28–491 | 29 Winternitz openings of 16 bytes each |
| 492–571 | Five 16-byte Merkle siblings, from leaf toward root |
| 572–587 | Future window root, present on rollover and rotation-only |

The normal authorization is 572 bytes. Rollover (flag `0x01`) and rotation-only (flag `0x02`) are 588 bytes. The Solana instruction supplies the expiry and binds the action to the CPI program, account privileges and instruction data. [Authorization format and verification](src/windowed.rs) · [Instruction framing](src/solana_program.rs)

Each 136-byte state account stores separate big-endian 32-bit masks at offsets 112 (settled payment slots) and 116 (spent signing leaves). Within the active window, a payment needs both bits clear. A successful transfer consumes both. A rollover payment initializes both masks from the accepted payment in the new window. Rotation with reserved leaf 31 advances the window and clears both masks. A partially used account from the earlier format must advance its window because its spent leaves cannot be reconstructed from its payment slots.

## Reproduce the core checks

From this directory, run:

```sh
cargo test --release --locked -- --test-threads=1
cargo build-sbf --no-default-features --features solana-sbf
```

The Go test checks fixed Rust-compatible authorization digests. The loopback validator client runs the compiled sBPF program, checks each vault-signed transfer, and distinguishes a spent payment slot from a spent signing leaf. The Lean model covers payment-slot and window transitions. [Go vectors](../sirwots_go/windowed_test.go) · [Validator client](tests/dw2_validator.py) · [Lean model](../stateful_auth/lean/SirWotsDualWindow.lean)
