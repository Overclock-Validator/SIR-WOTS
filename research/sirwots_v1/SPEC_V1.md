# SirWOTS-128 v1 — Frozen Canonical Specification

**Status:** Frozen v1 canonical format shared identically by Rust (`sirwots_solana_wallet`), C++ (`sirwots_turbo`), and Go (`sirwots-go`).

## 1. Parameters
| Parameter | Value |
|---|---|
| Primitive | Standard FIPS 180-4 SHA-256 (standard `IV_0`, no custom midstate) |
| Node / root / salt width | `16` bytes (`128` bits, first 16 bytes of SHA-256 digest) |
| Context ID width | `32` bytes (`256` bits, full untruncated SHA-256 digest — 128-bit generic collision resistance) |
| Chains `L` | `29` |
| Max chain length `cap` | `25` |
| Constant sum `R` | `302` |
| Wire authorization length | `498` bytes |
| Mutable lane state | `24` bytes (`16 B pk_root` + `8 B gen`) |

## 2. Context Block & 256-bit Context ID (`ctx_id`)
64-byte context block `ctx64(domain, network_id, wallet_id, lane_id, recovery_epoch, gen)`:
- `[0..4]`: `domain` (`"MTH1"` = `0x4D544831` for chains/root; `"MTM1"` = `0x4D544D31` for challenge)
- `[4..8]`: `network_id` (`u32` big-endian)
- `[8..40]`: `wallet_id` (`32` bytes)
- `[40..44]`: `lane_id` (`u32` big-endian)
- `[44..48]`: `recovery_epoch` (`u32` big-endian)
- `[48..56]`: `gen` (`u64` big-endian)
- `[56..64]`: `0x00 * 8`

Context ID (computed once per verification, full untruncated 256-bit SHA-256):
```text
ctx_id[0..32] = SHA256(ctx64("MTH1", network_id, wallet_id, lane_id, recovery_epoch, gen))
```

## 3. Single-Block Chain Step (52 bytes -> 1 SHA-256 Compression Everywhere)
For chain index `i in 0..29` and step index `s in 0..25`:
```text
step_buf[52] = ctx_id[0..32] || (i as u16 BE) || (s as u16 BE) || node[0..16]
next_node[0..16] = SHA256(step_buf)[0..16]
```
Because `52 + 1 (0x80) + 8 (bitlen = 416) = 61 <= 64`, every chain step is **exactly 1 SHA-256 compression block** on both Solana `sol_sha256` and native AVX-512 / SHA-NI / AVX2 CPUs.

## 4. Public-Key Root Commitment (496 bytes)
Given endpoints `ep[0..29]` (each `16` bytes, at step `25`):
```text
root_buf[496] = ctx_id[0..32] || ep[0][0..16] || ep[1][0..16] || ... || ep[28][0..16]
pk_root[0..16] = SHA256(root_buf)[0..16]
```

## 5. Wire Authorization Format (`498` bytes)
- `[0]`: `scheme_id` = `0x53` (`'S'`)
- `[1]`: `lane_id` (`u8`)
- `[2..18]`: `next_pk` (`16` bytes)
- `[18..34]`: `salt` (`16` bytes)
- `[34..498]`: `openings[29][16]` (`464` bytes; `openings[i]` is chain `i` at step `25 - digits[i]`)

## 6. Challenge Digest (152 bytes)
```text
chal_buf[152] = ctx64("MTM1", network_id, wallet_id, lane_id, recovery_epoch, gen)
             || pk_root[0..16]
             || next_pk[0..16]
             || salt[0..16]
             || (expiry_slot as u64 BE)
             || action_hash[0..32]
digest[0..16] = SHA256(chal_buf)[0..16]
```
Application-level policy fields (such as `amount_lamports`) must be committed inside `action_hash[0..32]`.

## 7. Canonical 4-Chain Grouped Unranking (`unrank_v1`)
Interpret `digest[0..16]` as an unsigned big-endian 128-bit integer `r`.
Partition the 29 chains into **7 quads** (`(0..3), (4..7), ..., (24..27)`) plus **1 final single chain** (`28`):
- `PAIR_W[p] = min(p, 50 - p) + 1` for `p in 0..=50`.
- `QUAD_W[qs] = sum_{p1+p2=qs} PAIR_W[p1] * PAIR_W[p2]` for `qs in 0..=100`.
- `DP_REM[0][s] = 1` for `s in 0..=25` (0 otherwise).
- `DP_REM[g][s] = sum_{qs=0..=min(100,s)} DP_REM[g-1][s-qs] * QUAD_W[qs]` for `g in 1..=6`.
- For `q = 0..7` (`g_rem = 6 - q`), iterate `qs` from `max(0, rem_s - (g_rem*100 + 25))` upward; subtract `sub * QUAD_W[qs]` while `r >= sub * QUAD_W[qs]`; on the selected `qs`, set `q_rank = r / sub`, `r %= sub`, and split `q_rank` lexicographically by `(p1, a, c)` where `p1` increases from `max(0, qs - 50)`, `r1 = q_rank / PAIR_W[qs - p1]`, `r2 = q_rank % PAIR_W[qs - p1]`, `a = max(0, p1 - 25) + r1`, `b = p1 - a`, `c = max(0, p2 - 25) + r2`, `d = p2 - c`.
- Set `out[28] = rem_s`.

Reference check: for `digest = 00112233445566778899aabbccddeeff`, the first four digits are `[0, 0, 2, 2]`.
