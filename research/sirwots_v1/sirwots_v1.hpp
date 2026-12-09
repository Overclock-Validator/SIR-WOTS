#pragma once
/*
 * SirWOTS-128 v1 — Frozen Canonical C++20 Verifier (Zen 5 Ultra-Turbo Edition)
 *
 * Strictly bit-exact with `research/sirwots_v1/SPEC_V1.md` and `research/sirwots_solana_wallet`:
 *   - Parameters: L = 29, cap = 25, R = 302, auth = 498 B, lane state = 24 B
 *   - Full 32-byte (256-bit) `ctx_id = SHA256(ctx64("MTH1", ...))` (full 128-bit collision resistance!)
 *   - 52-byte single-block SHA-256 step (`ctx_id[32] || chain(2 BE) || step(2 BE) || node[16]`):
 *       w[0..7]  = ctx_id[0..7], w[8] = (chain<<16)|step, w[9..12] = node[0..3],
 *       w[13]    = 0x80000000u,  w[14] = 0u,              w[15] = 416u (52*8)
 *   - 496-byte root commitment (`ctx_id[32] || ep[0..29]`)
 *   - 152-byte challenge (`ctx64("MTM1", ...) || pk_root[16] || next_pk[16] || salt[16] || expiry(8 BE) || action_hash[32]`)
 *   - Exact 4-chain grouped constant-sum unranking (`DecoderV1`), bit-exact with Rust `codec.rs`.
 *
 * Zen 5 Optimizations:
 *   1. 2x Interleaved 32-way AVX-512 (`compress_52B_x32_avx512`) — runs 32 independent chains in lockstep
 *      across two ZMM state banks to hide SHA-256 round latency and saturate Zen 5's dual 512-bit pipes!
 *   2. 16-way AVX-512 batched `challenge` (152 B), `ctx_id` (64 B), and `pk_root` (496 B) -> ZERO scalar
 *      SHA-256 calls at B >= 16!
 *   3. In-register masked 16-way AVX-512 single-sig evaluator (`eval_single_sig_v1_avx512`) for B = 1.
 *   4. Tail-packed exact-length bucketed lockstep batch evaluator (32-way -> 16-way -> packed SIMD tail).
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include "../stateful_auth/rotwots_sha256.hpp"

namespace sirwots_v1 {

using namespace mithril_rotwots_sha256;

static constexpr int L = 29;
static constexpr int CAP = 25;
static constexpr int R = 302;
static constexpr int QUAD_MAX_SUM = 4 * CAP; // 100
static constexpr int PAIR_MAX_SUM = 2 * CAP; // 50
static constexpr int AUTH_LEN = 498;
static constexpr uint8_t SCHEME_ID = 0x53;   // 'S' for SirWOTS-128 v1
static constexpr int CTX_ID_LEN = 32;        // Full 256-bit SHA-256
static constexpr uint32_t STEP_BITS_52B = 52u * 8u; // 416 bits -> 1 SHA-256 block!

static constexpr uint32_t H0[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

static inline void sha256_bytes_v1(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t st[8];
    for (int i = 0; i < 8; i++) st[i] = H0[i];
    size_t off = 0;
    uint32_t w[16];
    while (off + 64 <= len) {
        for (int i = 0; i < 16; i++) w[i] = load_be32(data + off + 4 * i);
        uint32_t nxt[8];
        compress_1block_iv_scalar(st, w, nxt);
        for (int i = 0; i < 8; i++) st[i] = nxt[i];
        off += 64;
    }
    uint8_t blk[64] = {0};
    size_t rem = len - off;
    if (rem > 0) std::memcpy(blk, data + off, rem);
    blk[rem] = 0x80;
    if (rem >= 56) {
        for (int i = 0; i < 16; i++) w[i] = load_be32(blk + 4 * i);
        uint32_t nxt[8];
        compress_1block_iv_scalar(st, w, nxt);
        for (int i = 0; i < 8; i++) st[i] = nxt[i];
        std::memset(blk, 0, 64);
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    store_be32(blk + 56, (uint32_t)(bitlen >> 32));
    store_be32(blk + 60, (uint32_t)(bitlen & 0xFFFFFFFFu));
    for (int i = 0; i < 16; i++) w[i] = load_be32(blk + 4 * i);
    uint32_t nxt[8];
    compress_1block_iv_scalar(st, w, nxt);
    for (int i = 0; i < 8; i++) store_be32(out + 4 * i, nxt[i]);
}

/* ============================ 1. Canonical 4-Chain Grouped Decoder (Bit-Exact with Rust codec.rs) ============================ */
struct DecoderV1 {
    uint32_t pair_w[PAIR_MAX_SUM + 1];
    uint32_t quad_w[QUAD_MAX_SUM + 1];
    __uint128_t max_sub_for_quad[QUAD_MAX_SUM + 1];
    __uint128_t dp_rem[7][R + 1];

    DecoderV1() {
        for (int p = 0; p <= PAIR_MAX_SUM; p++) {
            int m = (p < PAIR_MAX_SUM - p) ? p : (PAIR_MAX_SUM - p);
            pair_w[p] = (uint32_t)(m + 1);
        }
        std::memset(quad_w, 0, sizeof(quad_w));
        for (int p1 = 0; p1 <= PAIR_MAX_SUM; p1++) {
            for (int p2 = 0; p2 <= PAIR_MAX_SUM; p2++) {
                quad_w[p1 + p2] += pair_w[p1] * pair_w[p2];
            }
        }
        for (int qs = 0; qs <= QUAD_MAX_SUM; qs++) {
            max_sub_for_quad[qs] = (~(__uint128_t)0) / (uint64_t)quad_w[qs];
        }
        std::memset(dp_rem, 0, sizeof(dp_rem));
        for (int s = 0; s <= CAP; s++) dp_rem[0][s] = 1;
        for (int g = 1; g < 7; g++) {
            for (int sum = 0; sum <= R; sum++) {
                __uint128_t acc = 0;
                int lim = (QUAD_MAX_SUM < sum) ? QUAD_MAX_SUM : sum;
                for (int qs = 0; qs <= lim; qs++) {
                    acc += dp_rem[g - 1][sum - qs] * (__uint128_t)quad_w[qs];
                }
                dp_rem[g][sum] = acc;
            }
        }
    }

    inline void unrank_quad(int qs, uint32_t q_rank, uint8_t *out4) const {
        int p1_min = (qs > PAIR_MAX_SUM) ? (qs - PAIR_MAX_SUM) : 0;
        int p1_max = (qs < PAIR_MAX_SUM) ? qs : PAIR_MAX_SUM;
        for (int p1 = p1_min; p1 <= p1_max; p1++) {
            int p2 = qs - p1;
            uint32_t w1 = pair_w[p1], w2 = pair_w[p2];
            uint32_t block = w1 * w2;
            if (q_rank >= block) {
                q_rank -= block;
            } else {
                uint32_t r1 = q_rank / w2;
                uint32_t r2 = q_rank % w2;
                uint32_t a_min = (p1 > CAP) ? (uint32_t)(p1 - CAP) : 0u;
                uint32_t c_min = (p2 > CAP) ? (uint32_t)(p2 - CAP) : 0u;
                uint8_t a = (uint8_t)(a_min + r1);
                uint8_t c = (uint8_t)(c_min + r2);
                out4[0] = a;
                out4[1] = (uint8_t)(p1 - a);
                out4[2] = c;
                out4[3] = (uint8_t)(p2 - c);
                return;
            }
        }
    }

    inline void unrank(const uint8_t digest16[16], uint8_t out[L]) const {
        uint64_t hi = 0, lo = 0;
        for (int i = 0; i < 8; i++) hi = (hi << 8) | digest16[i];
        for (int i = 0; i < 8; i++) lo = (lo << 8) | digest16[8 + i];
        __uint128_t r = (((__uint128_t)hi) << 64) | lo;
        int rem_s = R;

        for (int q = 0; q < 7; q++) {
            int g_rem = 6 - q;
            int max_tail = g_rem * QUAD_MAX_SUM + CAP;
            int qs_min = (rem_s > max_tail) ? (rem_s - max_tail) : 0;
            int qs_max = (rem_s < QUAD_MAX_SUM) ? rem_s : QUAD_MAX_SUM;
            const __uint128_t *row = dp_rem[g_rem];

            if ((uint64_t)(r >> 64) == 0) {
                uint64_t r64 = (uint64_t)r;
                for (int qs = qs_min; qs <= qs_max; qs++) {
                    __uint128_t sub128 = row[rem_s - qs];
                    if (sub128 == 0) continue;
                    if ((uint64_t)(sub128 >> 64) == 0) {
                        uint64_t sub = (uint64_t)sub128;
                        uint64_t w = quad_w[qs];
                        if (sub <= (~0ULL) / w) {
                            uint64_t blk = sub * w;
                            if (r64 >= blk) { r64 -= blk; continue; }
                        }
                        uint32_t q_rank = (uint32_t)(r64 / sub);
                        r64 %= sub;
                        unrank_quad(qs, q_rank, out + 4 * q);
                        rem_s -= qs;
                        r = r64;
                        break;
                    } else {
                        unrank_quad(qs, 0, out + 4 * q);
                        rem_s -= qs;
                        break;
                    }
                }
            } else {
                for (int qs = qs_min; qs <= qs_max; qs++) {
                    __uint128_t sub = row[rem_s - qs];
                    if (sub == 0) continue;
                    uint64_t w = quad_w[qs];
                    if (sub <= max_sub_for_quad[qs]) {
                        __uint128_t blk = sub * w;
                        if (r >= blk) { r -= blk; continue; }
                    }
                    uint32_t q_rank = (uint32_t)(r / sub);
                    r -= (__uint128_t)q_rank * sub;
                    unrank_quad(qs, q_rank, out + 4 * q);
                    rem_s -= qs;
                    break;
                }
            }
        }
        out[28] = (uint8_t)rem_s;
    }
};

/* ============================ 2. 52-Byte Single-Block SHA-256 Kernels (Scalar / AVX2 / AVX-512 16-way & 32-way) ============================ */
static inline void compress_52B_scalar(const uint32_t ctx_w[8], uint32_t w8, uint32_t node[4]) {
    uint32_t w[16];
    for (int i = 0; i < 8; i++) w[i] = ctx_w[i];
    w[8] = w8;
    w[9] = node[0]; w[10] = node[1]; w[11] = node[2]; w[12] = node[3];
    w[13] = 0x80000000u;
    w[14] = 0u;
    w[15] = STEP_BITS_52B;
    uint32_t out[8];
    compress_1block_iv_scalar(H0, w, out);
    node[0] = out[0]; node[1] = out[1]; node[2] = out[2]; node[3] = out[3];
}

#ifdef __AVX2__
static inline void compress_52B_x8_avx2(
    const __m256i ctx_v[8], __m256i w8,
    __m256i &n0, __m256i &n1, __m256i &n2, __m256i &n3
) {
    __m256i w[16];
    for (int i = 0; i < 8; i++) w[i] = ctx_v[i];
    w[8] = w8;
    w[9] = n0; w[10] = n1; w[11] = n2; w[12] = n3;
    w[13] = _mm256_set1_epi32((int)0x80000000u);
    w[14] = _mm256_setzero_si256();
    w[15] = _mm256_set1_epi32((int)STEP_BITS_52B);

    __m256i a = _mm256_set1_epi32((int)H0[0]), b = _mm256_set1_epi32((int)H0[1]);
    __m256i c = _mm256_set1_epi32((int)H0[2]), d = _mm256_set1_epi32((int)H0[3]);
    __m256i e = _mm256_set1_epi32((int)H0[4]), f = _mm256_set1_epi32((int)H0[5]);
    __m256i g = _mm256_set1_epi32((int)H0[6]), h = _mm256_set1_epi32((int)H0[7]);

    auto rnd = [&](int i, __m256i wi) {
        __m256i S1 = _mm256_xor_si256(rotr32_x8(e, 6), _mm256_xor_si256(rotr32_x8(e, 11), rotr32_x8(e, 25)));
        __m256i ch = _mm256_xor_si256(_mm256_and_si256(e, f), _mm256_andnot_si256(e, g));
        __m256i t1 = _mm256_add_epi32(_mm256_add_epi32(h, S1), _mm256_add_epi32(ch, _mm256_add_epi32(_mm256_set1_epi32((int)K[i]), wi)));
        __m256i S0 = _mm256_xor_si256(rotr32_x8(a, 2), _mm256_xor_si256(rotr32_x8(a, 13), rotr32_x8(a, 22)));
        __m256i maj = _mm256_xor_si256(_mm256_and_si256(a, b), _mm256_xor_si256(_mm256_and_si256(a, c), _mm256_and_si256(b, c)));
        __m256i t2 = _mm256_add_epi32(S0, maj);
        h = g; g = f; f = e; e = _mm256_add_epi32(d, t1);
        d = c; c = b; b = a; a = _mm256_add_epi32(t1, t2);
    };

    for (int i = 0; i < 16; i++) rnd(i, w[i]);
    for (int i = 16; i < 64; i++) {
        __m256i w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
        __m256i s0 = _mm256_xor_si256(rotr32_x8(w15, 7), _mm256_xor_si256(rotr32_x8(w15, 18), _mm256_srli_epi32(w15, 3)));
        __m256i s1 = _mm256_xor_si256(rotr32_x8(w2, 17), _mm256_xor_si256(rotr32_x8(w2, 19), _mm256_srli_epi32(w2, 10)));
        __m256i wi = _mm256_add_epi32(_mm256_add_epi32(w[i & 15], s0), _mm256_add_epi32(w[(i - 7) & 15], s1));
        w[i & 15] = wi;
        rnd(i, wi);
    }
    n0 = _mm256_add_epi32(a, _mm256_set1_epi32((int)H0[0]));
    n1 = _mm256_add_epi32(b, _mm256_set1_epi32((int)H0[1]));
    n2 = _mm256_add_epi32(c, _mm256_set1_epi32((int)H0[2]));
    n3 = _mm256_add_epi32(d, _mm256_set1_epi32((int)H0[3]));
}
#endif

#ifdef __AVX512F__
static inline void compress_52B_x16_avx512(
    const __m512i ctx_v[8], __m512i w8,
    __m512i &n0, __m512i &n1, __m512i &n2, __m512i &n3
) {
    __m512i w[16];
    for (int i = 0; i < 8; i++) w[i] = ctx_v[i];
    w[8] = w8;
    w[9] = n0; w[10] = n1; w[11] = n2; w[12] = n3;
    w[13] = _mm512_set1_epi32((int)0x80000000u);
    w[14] = _mm512_setzero_si512();
    w[15] = _mm512_set1_epi32((int)STEP_BITS_52B);

    __m512i a = _mm512_set1_epi32((int)H0[0]), b = _mm512_set1_epi32((int)H0[1]);
    __m512i c = _mm512_set1_epi32((int)H0[2]), d = _mm512_set1_epi32((int)H0[3]);
    __m512i e = _mm512_set1_epi32((int)H0[4]), f = _mm512_set1_epi32((int)H0[5]);
    __m512i g = _mm512_set1_epi32((int)H0[6]), h = _mm512_set1_epi32((int)H0[7]);

    auto rnd = [&](int i, __m512i wi) {
        __m512i S1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(e, 6), _mm512_ror_epi32(e, 11), _mm512_ror_epi32(e, 25), 0x96);
        __m512i ch = _mm512_ternarylogic_epi32(e, f, g, 0xCA);
        __m512i t1 = _mm512_add_epi32(_mm512_add_epi32(h, S1), _mm512_add_epi32(ch, _mm512_add_epi32(_mm512_set1_epi32((int)K[i]), wi)));
        __m512i S0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(a, 2), _mm512_ror_epi32(a, 13), _mm512_ror_epi32(a, 22), 0x96);
        __m512i maj = _mm512_ternarylogic_epi32(a, b, c, 0xE8);
        __m512i t2 = _mm512_add_epi32(S0, maj);
        h = g; g = f; f = e; e = _mm512_add_epi32(d, t1);
        d = c; c = b; b = a; a = _mm512_add_epi32(t1, t2);
    };

    for (int i = 0; i < 16; i++) rnd(i, w[i]);
    for (int i = 16; i < 64; i++) {
        __m512i w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
        __m512i s0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w15, 7), _mm512_ror_epi32(w15, 18), _mm512_srli_epi32(w15, 3), 0x96);
        __m512i s1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w2, 17), _mm512_ror_epi32(w2, 19), _mm512_srli_epi32(w2, 10), 0x96);
        __m512i wi = _mm512_add_epi32(_mm512_add_epi32(w[i & 15], s0), _mm512_add_epi32(w[(i - 7) & 15], s1));
        w[i & 15] = wi;
        rnd(i, wi);
    }
    n0 = _mm512_add_epi32(a, _mm512_set1_epi32((int)H0[0]));
    n1 = _mm512_add_epi32(b, _mm512_set1_epi32((int)H0[1]));
    n2 = _mm512_add_epi32(c, _mm512_set1_epi32((int)H0[2]));
    n3 = _mm512_add_epi32(d, _mm512_set1_epi32((int)H0[3]));
}

/* 2x Interleaved 32-way AVX-512 (hides SHA-256 round latency across Zen 5's dual 512-bit ALU pipes!) */
static inline void compress_52B_x32_avx512(
    const __m512i ctxA[8], __m512i w8A, __m512i &n0A, __m512i &n1A, __m512i &n2A, __m512i &n3A,
    const __m512i ctxB[8], __m512i w8B, __m512i &n0B, __m512i &n1B, __m512i &n2B, __m512i &n3B
) {
    __m512i wA[16], wB[16];
    for (int i = 0; i < 8; i++) { wA[i] = ctxA[i]; wB[i] = ctxB[i]; }
    wA[8] = w8A; wA[9] = n0A; wA[10] = n1A; wA[11] = n2A; wA[12] = n3A;
    wB[8] = w8B; wB[9] = n0B; wB[10] = n1B; wB[11] = n2B; wB[12] = n3B;
    __m512i pad = _mm512_set1_epi32((int)0x80000000u);
    __m512i z = _mm512_setzero_si512();
    __m512i bl = _mm512_set1_epi32((int)STEP_BITS_52B);
    wA[13] = pad; wA[14] = z; wA[15] = bl;
    wB[13] = pad; wB[14] = z; wB[15] = bl;

    __m512i aA = _mm512_set1_epi32((int)H0[0]), bA = _mm512_set1_epi32((int)H0[1]);
    __m512i cA = _mm512_set1_epi32((int)H0[2]), dA = _mm512_set1_epi32((int)H0[3]);
    __m512i eA = _mm512_set1_epi32((int)H0[4]), fA = _mm512_set1_epi32((int)H0[5]);
    __m512i gA = _mm512_set1_epi32((int)H0[6]), hA = _mm512_set1_epi32((int)H0[7]);

    __m512i aB = aA, bB = bA, cB = cA, dB = dA, eB = eA, fB = fA, gB = gA, hB = hA;

    auto rnd2 = [&](int i, __m512i wiA, __m512i wiB) {
        __m512i ki = _mm512_set1_epi32((int)K[i]);
        __m512i S1A = _mm512_ternarylogic_epi32(_mm512_ror_epi32(eA, 6), _mm512_ror_epi32(eA, 11), _mm512_ror_epi32(eA, 25), 0x96);
        __m512i S1B = _mm512_ternarylogic_epi32(_mm512_ror_epi32(eB, 6), _mm512_ror_epi32(eB, 11), _mm512_ror_epi32(eB, 25), 0x96);
        __m512i chA = _mm512_ternarylogic_epi32(eA, fA, gA, 0xCA);
        __m512i chB = _mm512_ternarylogic_epi32(eB, fB, gB, 0xCA);
        __m512i t1A = _mm512_add_epi32(_mm512_add_epi32(hA, S1A), _mm512_add_epi32(chA, _mm512_add_epi32(ki, wiA)));
        __m512i t1B = _mm512_add_epi32(_mm512_add_epi32(hB, S1B), _mm512_add_epi32(chB, _mm512_add_epi32(ki, wiB)));
        __m512i S0A = _mm512_ternarylogic_epi32(_mm512_ror_epi32(aA, 2), _mm512_ror_epi32(aA, 13), _mm512_ror_epi32(aA, 22), 0x96);
        __m512i S0B = _mm512_ternarylogic_epi32(_mm512_ror_epi32(aB, 2), _mm512_ror_epi32(aB, 13), _mm512_ror_epi32(aB, 22), 0x96);
        __m512i mjA = _mm512_ternarylogic_epi32(aA, bA, cA, 0xE8);
        __m512i mjB = _mm512_ternarylogic_epi32(aB, bB, cB, 0xE8);
        __m512i t2A = _mm512_add_epi32(S0A, mjA);
        __m512i t2B = _mm512_add_epi32(S0B, mjB);
        hA = gA; gA = fA; fA = eA; eA = _mm512_add_epi32(dA, t1A);
        dA = cA; cA = bA; bA = aA; aA = _mm512_add_epi32(t1A, t2A);
        hB = gB; gB = fB; fB = eB; eB = _mm512_add_epi32(dB, t1B);
        dB = cB; cB = bB; bB = aB; aB = _mm512_add_epi32(t1B, t2B);
    };

    for (int i = 0; i < 16; i++) rnd2(i, wA[i], wB[i]);
    for (int i = 16; i < 64; i++) {
        __m512i w15A = wA[(i - 15) & 15], w2A = wA[(i - 2) & 15];
        __m512i w15B = wB[(i - 15) & 15], w2B = wB[(i - 2) & 15];
        __m512i s0A = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w15A, 7), _mm512_ror_epi32(w15A, 18), _mm512_srli_epi32(w15A, 3), 0x96);
        __m512i s0B = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w15B, 7), _mm512_ror_epi32(w15B, 18), _mm512_srli_epi32(w15B, 3), 0x96);
        __m512i s1A = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w2A, 17), _mm512_ror_epi32(w2A, 19), _mm512_srli_epi32(w2A, 10), 0x96);
        __m512i s1B = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w2B, 17), _mm512_ror_epi32(w2B, 19), _mm512_srli_epi32(w2B, 10), 0x96);
        __m512i wiA = _mm512_add_epi32(_mm512_add_epi32(wA[i & 15], s0A), _mm512_add_epi32(wA[(i - 7) & 15], s1A));
        __m512i wiB = _mm512_add_epi32(_mm512_add_epi32(wB[i & 15], s0B), _mm512_add_epi32(wB[(i - 7) & 15], s1B));
        wA[i & 15] = wiA; wB[i & 15] = wiB;
        rnd2(i, wiA, wiB);
    }
    __m512i h0 = _mm512_set1_epi32((int)H0[0]), h1 = _mm512_set1_epi32((int)H0[1]);
    __m512i h2 = _mm512_set1_epi32((int)H0[2]), h3 = _mm512_set1_epi32((int)H0[3]);
    n0A = _mm512_add_epi32(aA, h0); n1A = _mm512_add_epi32(bA, h1);
    n2A = _mm512_add_epi32(cA, h2); n3A = _mm512_add_epi32(dA, h3);
    n0B = _mm512_add_epi32(aB, h0); n1B = _mm512_add_epi32(bB, h1);
    n2B = _mm512_add_epi32(cB, h2); n3B = _mm512_add_epi32(dB, h3);
}

/* Generic 16-way AVX-512 multi-block SHA-256 (for batched challenge 152 B, ctx_id 64 B, root 496 B!) */
static inline void sha256_fixed_len_x16_avx512(const uint8_t *msgs[16], size_t len, uint32_t out_w[16][8]) {
    size_t n_blocks = (len + 9 + 63) / 64;
    __m512i st[8];
    for (int k = 0; k < 8; k++) st[k] = _mm512_set1_epi32((int)H0[k]);

    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (size_t blk = 0; blk < n_blocks; blk++) {
        alignas(64) uint32_t wt[16][16];
        for (int l = 0; l < 16; l++) {
            uint8_t b64[64] = {0};
            size_t off = blk * 64;
            if (off < len) {
                size_t take = std::min((size_t)64, len - off);
                std::memcpy(b64, msgs[l] + off, take);
            }
            if (len >= off && len < off + 64) b64[len - off] = 0x80;
            if (blk + 1 == n_blocks) {
                store_be32(b64 + 56, (uint32_t)(bitlen >> 32));
                store_be32(b64 + 60, (uint32_t)(bitlen & 0xFFFFFFFFu));
            }
            for (int i = 0; i < 16; i++) wt[i][l] = load_be32(b64 + 4 * i);
        }
        __m512i w[16];
        for (int i = 0; i < 16; i++) w[i] = _mm512_load_si512((const __m512i *)wt[i]);
        __m512i a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
        auto rnd = [&](int i, __m512i wi) {
            __m512i S1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(e, 6), _mm512_ror_epi32(e, 11), _mm512_ror_epi32(e, 25), 0x96);
            __m512i ch = _mm512_ternarylogic_epi32(e, f, g, 0xCA);
            __m512i t1 = _mm512_add_epi32(_mm512_add_epi32(h, S1), _mm512_add_epi32(ch, _mm512_add_epi32(_mm512_set1_epi32((int)K[i]), wi)));
            __m512i S0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(a, 2), _mm512_ror_epi32(a, 13), _mm512_ror_epi32(a, 22), 0x96);
            __m512i maj = _mm512_ternarylogic_epi32(a, b, c, 0xE8);
            __m512i t2 = _mm512_add_epi32(S0, maj);
            h = g; g = f; f = e; e = _mm512_add_epi32(d, t1);
            d = c; c = b; b = a; a = _mm512_add_epi32(t1, t2);
        };
        for (int i = 0; i < 16; i++) rnd(i, w[i]);
        for (int i = 16; i < 64; i++) {
            __m512i w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
            __m512i s0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w15, 7), _mm512_ror_epi32(w15, 18), _mm512_srli_epi32(w15, 3), 0x96);
            __m512i s1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w2, 17), _mm512_ror_epi32(w2, 19), _mm512_srli_epi32(w2, 10), 0x96);
            __m512i wi = _mm512_add_epi32(_mm512_add_epi32(w[i & 15], s0), _mm512_add_epi32(w[(i - 7) & 15], s1));
            w[i & 15] = wi;
            rnd(i, wi);
        }
        st[0] = _mm512_add_epi32(st[0], a); st[1] = _mm512_add_epi32(st[1], b);
        st[2] = _mm512_add_epi32(st[2], c); st[3] = _mm512_add_epi32(st[3], d);
        st[4] = _mm512_add_epi32(st[4], e); st[5] = _mm512_add_epi32(st[5], f);
        st[6] = _mm512_add_epi32(st[6], g); st[7] = _mm512_add_epi32(st[7], h);
    }
    alignas(64) uint32_t res[8][16];
    for (int k = 0; k < 8; k++) _mm512_store_si512((__m512i *)res[k], st[k]);
    for (int l = 0; l < 16; l++) for (int k = 0; k < 8; k++) out_w[l][k] = res[k][l];
}
#endif

/* ============================ 3. Canonical SirWOTS-128 v1 Transcript & Evaluators ============================ */
struct ChainJobV1 {
    const uint32_t *ctx_w; // pointer to 8-word (32 B) ctx_id
    uint32_t chain_hi;     // (chain_idx << 16)
    uint32_t cur_step;
    uint32_t rem_steps;
    uint32_t node_w[4];
    uint32_t orig_idx;
};

static inline void compute_ctx_id_v1(
    uint32_t network_id, const uint8_t wallet_pda[32],
    uint32_t lane_id, uint32_t recovery_epoch, uint64_t gen,
    uint8_t ctx_id_out[32], uint32_t ctx_w_out[8]
) {
    uint8_t ctx64[64];
    build_context_block(0x4D544831u, network_id, wallet_pda, lane_id, recovery_epoch, gen, ctx64);
    sha256_bytes_v1(ctx64, 64, ctx_id_out);
    for (int i = 0; i < 8; i++) ctx_w_out[i] = load_be32(ctx_id_out + 4 * i);
}

static inline void build_challenge_buf_v1(
    uint32_t network_id, const uint8_t wallet_pda[32],
    uint32_t lane_id, uint32_t recovery_epoch, uint64_t gen,
    const uint8_t pk_root[16], const uint8_t next_pk[16], const uint8_t salt[16],
    uint64_t expiry_slot, const uint8_t action_hash[32],
    uint8_t buf[152]
) {
    build_context_block(0x4D544D31u, network_id, wallet_pda, lane_id, recovery_epoch, gen, buf);
    std::memcpy(buf + 64, pk_root, 16);
    std::memcpy(buf + 80, next_pk, 16);
    std::memcpy(buf + 96, salt, 16);
    store_be32(buf + 112, (uint32_t)(expiry_slot >> 32));
    store_be32(buf + 116, (uint32_t)(expiry_slot & 0xFFFFFFFFu));
    std::memcpy(buf + 120, action_hash, 32);
}

static inline void compute_challenge_v1(
    uint32_t network_id, const uint8_t wallet_pda[32],
    uint32_t lane_id, uint32_t recovery_epoch, uint64_t gen,
    const uint8_t pk_root[16], const uint8_t next_pk[16], const uint8_t salt[16],
    uint64_t expiry_slot, const uint8_t action_hash[32],
    uint8_t digest16_out[16]
) {
    uint8_t buf[152];
    build_challenge_buf_v1(network_id, wallet_pda, lane_id, recovery_epoch, gen,
                           pk_root, next_pk, salt, expiry_slot, action_hash, buf);
    uint8_t h[32];
    sha256_bytes_v1(buf, 152, h);
    std::memcpy(digest16_out, h, 16);
}

static inline void compute_root_v1(const uint8_t ctx_id[32], const uint32_t ep[L][4], uint8_t pk_root_out[16]) {
    uint8_t buf[32 + L * 16]; // 496 bytes
    std::memcpy(buf, ctx_id, 32);
    for (int i = 0; i < L; i++) {
        for (int k = 0; k < 4; k++) store_be32(buf + 32 + i * 16 + k * 4, ep[i][k]);
    }
    uint8_t h[32];
    sha256_bytes_v1(buf, sizeof(buf), h);
    std::memcpy(pk_root_out, h, 16);
}

static inline void eval_jobs_v1_scalar(ChainJobV1 *jobs, int n) {
    for (int i = 0; i < n; i++) {
        ChainJobV1 &jb = jobs[i];
        for (uint32_t s = 0; s < jb.rem_steps; s++) {
            compress_52B_scalar(jb.ctx_w, jb.chain_hi | (jb.cur_step + s), jb.node_w);
        }
        jb.rem_steps = 0;
    }
}

#ifdef __AVX2__
static inline void eval_jobs_v1_avx2(ChainJobV1 *jobs, int n) {
    if (n <= 0) return;
    std::sort(jobs, jobs + n, [](const ChainJobV1 &a, const ChainJobV1 &b) {
        return a.rem_steps > b.rem_steps;
    });
    int active_idx[8];
    int next_job = 0, alive = 0;
    for (int l = 0; l < 8; l++) {
        if (next_job < n && jobs[next_job].rem_steps > 0) { active_idx[l] = next_job++; alive++; }
        else active_idx[l] = -1;
    }
    __m256i v_one = _mm256_set1_epi32(1);
    while (alive > 0) {
        uint32_t min_rem = 0xFFFFFFFFu;
        for (int l = 0; l < 8; l++) {
            if (active_idx[l] >= 0 && jobs[active_idx[l]].rem_steps < min_rem)
                min_rem = jobs[active_idx[l]].rem_steps;
        }
        alignas(32) uint32_t ct[8][8] = {{0}}, ch[8] = {0}, st[8] = {0}, nw[4][8] = {{0}};
        for (int l = 0; l < 8; l++) {
            if (active_idx[l] >= 0) {
                const ChainJobV1 &jb = jobs[active_idx[l]];
                for (int k = 0; k < 8; k++) ct[k][l] = jb.ctx_w[k];
                ch[l] = jb.chain_hi; st[l] = jb.cur_step;
                for (int k = 0; k < 4; k++) nw[k][l] = jb.node_w[k];
            }
        }
        __m256i vct[8];
        for (int k = 0; k < 8; k++) vct[k] = _mm256_load_si256((const __m256i *)ct[k]);
        __m256i v_ch = _mm256_load_si256((const __m256i *)ch);
        __m256i v_st = _mm256_load_si256((const __m256i *)st);
        __m256i n0 = _mm256_load_si256((const __m256i *)nw[0]);
        __m256i n1 = _mm256_load_si256((const __m256i *)nw[1]);
        __m256i n2 = _mm256_load_si256((const __m256i *)nw[2]);
        __m256i n3 = _mm256_load_si256((const __m256i *)nw[3]);
        for (uint32_t s = 0; s < min_rem; s++) {
            compress_52B_x8_avx2(vct, _mm256_or_si256(v_ch, v_st), n0, n1, n2, n3);
            v_st = _mm256_add_epi32(v_st, v_one);
        }
        _mm256_store_si256((__m256i *)nw[0], n0);
        _mm256_store_si256((__m256i *)nw[1], n1);
        _mm256_store_si256((__m256i *)nw[2], n2);
        _mm256_store_si256((__m256i *)nw[3], n3);
        for (int l = 0; l < 8; l++) {
            if (active_idx[l] >= 0) {
                ChainJobV1 &jb = jobs[active_idx[l]];
                for (int k = 0; k < 4; k++) jb.node_w[k] = nw[k][l];
                jb.cur_step += min_rem;
                jb.rem_steps -= min_rem;
                if (jb.rem_steps == 0) {
                    if (next_job < n && jobs[next_job].rem_steps > 0) active_idx[l] = next_job++;
                    else { active_idx[l] = -1; alive--; }
                }
            }
        }
    }
}
#endif

#ifdef __AVX512F__
static inline void eval_jobs_v1_avx512(ChainJobV1 *jobs, int n) {
    if (n <= 0) return;
    std::sort(jobs, jobs + n, [](const ChainJobV1 &a, const ChainJobV1 &b) {
        return a.rem_steps > b.rem_steps;
    });
    int active_idx[16];
    int next_job = 0, alive = 0;
    for (int l = 0; l < 16; l++) {
        if (next_job < n && jobs[next_job].rem_steps > 0) { active_idx[l] = next_job++; alive++; }
        else active_idx[l] = -1;
    }
    __m512i v_one = _mm512_set1_epi32(1);
    while (alive > 0) {
        uint32_t min_rem = 0xFFFFFFFFu;
        for (int l = 0; l < 16; l++) {
            if (active_idx[l] >= 0 && jobs[active_idx[l]].rem_steps < min_rem)
                min_rem = jobs[active_idx[l]].rem_steps;
        }
        alignas(64) uint32_t ct[8][16] = {{0}}, ch[16] = {0}, st[16] = {0}, nw[4][16] = {{0}};
        for (int l = 0; l < 16; l++) {
            if (active_idx[l] >= 0) {
                const ChainJobV1 &jb = jobs[active_idx[l]];
                for (int k = 0; k < 8; k++) ct[k][l] = jb.ctx_w[k];
                ch[l] = jb.chain_hi; st[l] = jb.cur_step;
                for (int k = 0; k < 4; k++) nw[k][l] = jb.node_w[k];
            }
        }
        __m512i vct[8];
        for (int k = 0; k < 8; k++) vct[k] = _mm512_load_si512((const __m512i *)ct[k]);
        __m512i v_ch = _mm512_load_si512((const __m512i *)ch);
        __m512i v_st = _mm512_load_si512((const __m512i *)st);
        __m512i n0 = _mm512_load_si512((const __m512i *)nw[0]);
        __m512i n1 = _mm512_load_si512((const __m512i *)nw[1]);
        __m512i n2 = _mm512_load_si512((const __m512i *)nw[2]);
        __m512i n3 = _mm512_load_si512((const __m512i *)nw[3]);
        for (uint32_t s = 0; s < min_rem; s++) {
            compress_52B_x16_avx512(vct, _mm512_or_si512(v_ch, v_st), n0, n1, n2, n3);
            v_st = _mm512_add_epi32(v_st, v_one);
        }
        _mm512_store_si512((__m512i *)nw[0], n0);
        _mm512_store_si512((__m512i *)nw[1], n1);
        _mm512_store_si512((__m512i *)nw[2], n2);
        _mm512_store_si512((__m512i *)nw[3], n3);
        for (int l = 0; l < 16; l++) {
            if (active_idx[l] >= 0) {
                ChainJobV1 &jb = jobs[active_idx[l]];
                for (int k = 0; k < 4; k++) jb.node_w[k] = nw[k][l];
                jb.cur_step += min_rem;
                jb.rem_steps -= min_rem;
                if (jb.rem_steps == 0) {
                    if (next_job < n && jobs[next_job].rem_steps > 0) active_idx[l] = next_job++;
                    else { active_idx[l] = -1; alive--; }
                }
            }
        }
    }
}

/* Tail-packed bucketed lockstep with 2x interleaved 32-way AVX-512 -> 16-way -> packed SIMD tail! */
static inline void eval_bucketed_v1_avx512(ChainJobV1 *sorted_jobs, const int bucket_off[CAP + 2]) {
    __m512i v_one = _mm512_set1_epi32(1);
    ChainJobV1 tail_jobs[(CAP + 1) * 16];
    int n_tail = 0;
    for (int d = CAP; d >= 1; d--) {
        int beg = bucket_off[d], end = bucket_off[d - 1];
        int p = beg;
        // 32-way 2x interleaved AVX-512 (saturates Zen 5's dual 512-bit pipes!)
        while (p + 32 <= end) {
            alignas(64) uint32_t ctA[8][16], chA[16], stA[16], nwA[4][16];
            alignas(64) uint32_t ctB[8][16], chB[16], stB[16], nwB[4][16];
            for (int l = 0; l < 16; l++) {
                const ChainJobV1 &jA = sorted_jobs[p + l];
                const ChainJobV1 &jB = sorted_jobs[p + 16 + l];
                for (int k = 0; k < 8; k++) { ctA[k][l] = jA.ctx_w[k]; ctB[k][l] = jB.ctx_w[k]; }
                chA[l] = jA.chain_hi; stA[l] = jA.cur_step;
                chB[l] = jB.chain_hi; stB[l] = jB.cur_step;
                for (int k = 0; k < 4; k++) { nwA[k][l] = jA.node_w[k]; nwB[k][l] = jB.node_w[k]; }
            }
            __m512i vctA[8], vctB[8];
            for (int k = 0; k < 8; k++) {
                vctA[k] = _mm512_load_si512((const __m512i *)ctA[k]);
                vctB[k] = _mm512_load_si512((const __m512i *)ctB[k]);
            }
            __m512i v_chA = _mm512_load_si512((const __m512i *)chA), v_stA = _mm512_load_si512((const __m512i *)stA);
            __m512i v_chB = _mm512_load_si512((const __m512i *)chB), v_stB = _mm512_load_si512((const __m512i *)stB);
            __m512i n0A = _mm512_load_si512((const __m512i *)nwA[0]), n1A = _mm512_load_si512((const __m512i *)nwA[1]);
            __m512i n2A = _mm512_load_si512((const __m512i *)nwA[2]), n3A = _mm512_load_si512((const __m512i *)nwA[3]);
            __m512i n0B = _mm512_load_si512((const __m512i *)nwB[0]), n1B = _mm512_load_si512((const __m512i *)nwB[1]);
            __m512i n2B = _mm512_load_si512((const __m512i *)nwB[2]), n3B = _mm512_load_si512((const __m512i *)nwB[3]);
            for (int s = 0; s < d; s++) {
                compress_52B_x32_avx512(
                    vctA, _mm512_or_si512(v_chA, v_stA), n0A, n1A, n2A, n3A,
                    vctB, _mm512_or_si512(v_chB, v_stB), n0B, n1B, n2B, n3B
                );
                v_stA = _mm512_add_epi32(v_stA, v_one);
                v_stB = _mm512_add_epi32(v_stB, v_one);
            }
            _mm512_store_si512((__m512i *)nwA[0], n0A); _mm512_store_si512((__m512i *)nwA[1], n1A);
            _mm512_store_si512((__m512i *)nwA[2], n2A); _mm512_store_si512((__m512i *)nwA[3], n3A);
            _mm512_store_si512((__m512i *)nwB[0], n0B); _mm512_store_si512((__m512i *)nwB[1], n1B);
            _mm512_store_si512((__m512i *)nwB[2], n2B); _mm512_store_si512((__m512i *)nwB[3], n3B);
            for (int l = 0; l < 16; l++) {
                for (int k = 0; k < 4; k++) {
                    sorted_jobs[p + l].node_w[k] = nwA[k][l];
                    sorted_jobs[p + 16 + l].node_w[k] = nwB[k][l];
                }
                sorted_jobs[p + l].rem_steps = 0;
                sorted_jobs[p + 16 + l].rem_steps = 0;
            }
            p += 32;
        }
        // 16-way AVX-512 lockstep
        while (p + 16 <= end) {
            alignas(64) uint32_t ct[8][16], ch[16], st[16], nw[4][16];
            for (int l = 0; l < 16; l++) {
                const ChainJobV1 &jb = sorted_jobs[p + l];
                for (int k = 0; k < 8; k++) ct[k][l] = jb.ctx_w[k];
                ch[l] = jb.chain_hi; st[l] = jb.cur_step;
                for (int k = 0; k < 4; k++) nw[k][l] = jb.node_w[k];
            }
            __m512i vct[8];
            for (int k = 0; k < 8; k++) vct[k] = _mm512_load_si512((const __m512i *)ct[k]);
            __m512i v_ch = _mm512_load_si512((const __m512i *)ch), v_st = _mm512_load_si512((const __m512i *)st);
            __m512i n0 = _mm512_load_si512((const __m512i *)nw[0]), n1 = _mm512_load_si512((const __m512i *)nw[1]);
            __m512i n2 = _mm512_load_si512((const __m512i *)nw[2]), n3 = _mm512_load_si512((const __m512i *)nw[3]);
            for (int s = 0; s < d; s++) {
                compress_52B_x16_avx512(vct, _mm512_or_si512(v_ch, v_st), n0, n1, n2, n3);
                v_st = _mm512_add_epi32(v_st, v_one);
            }
            _mm512_store_si512((__m512i *)nw[0], n0); _mm512_store_si512((__m512i *)nw[1], n1);
            _mm512_store_si512((__m512i *)nw[2], n2); _mm512_store_si512((__m512i *)nw[3], n3);
            for (int l = 0; l < 16; l++) {
                for (int k = 0; k < 4; k++) sorted_jobs[p + l].node_w[k] = nw[k][l];
                sorted_jobs[p + l].rem_steps = 0;
            }
            p += 16;
        }
        for (; p < end; p++) {
            tail_jobs[n_tail] = sorted_jobs[p];
            tail_jobs[n_tail].orig_idx = (uint32_t)p;
            n_tail++;
        }
    }
    if (n_tail > 0) {
        eval_jobs_v1_avx512(tail_jobs, n_tail);
        for (int t = 0; t < n_tail; t++) {
            int dst = (int)tail_jobs[t].orig_idx;
            for (int k = 0; k < 4; k++) sorted_jobs[dst].node_w[k] = tail_jobs[t].node_w[k];
            sorted_jobs[dst].rem_steps = 0;
        }
    }
}

/* In-register masked 16-way AVX-512 single-sig evaluator for B = 1 */
static inline void eval_single_sig_v1_avx512(
    const uint32_t ctx_w[8], const uint8_t digits[L],
    const uint32_t openings[L][4], uint32_t ep_out[L][4]
) {
    uint8_t cnt[CAP + 1] = {0}, order[L];
    int nz = 0;
    for (int i = 0; i < L; i++) {
        uint8_t d = digits[i];
        if (d == 0) { for (int k = 0; k < 4; k++) ep_out[i][k] = openings[i][k]; }
        else { cnt[d]++; nz++; }
    }
    if (nz == 0) return;
    uint8_t pos[CAP + 1], acc = 0;
    for (int d = CAP; d >= 1; d--) { pos[d] = acc; acc += cnt[d]; }
    for (int i = 0; i < L; i++) if (digits[i] > 0) order[pos[digits[i]]++] = (uint8_t)i;

    int n_lanes = std::min(16, nz);
    int n_pair = (nz > 16) ? (nz - 16) : 0;
    int n_single = n_lanes - n_pair;

    alignas(64) uint32_t chA[16] = {0}, stA[16] = {0}, remA[16] = {0}, nwA[4][16] = {{0}};
    alignas(64) uint32_t chB[16] = {0}, stB[16] = {0}, totAB[16] = {0}, nwB[4][16] = {{0}};
    int idxA[16], idxB[16];
    uint32_t max_rounds = 0;
    for (int l = 0; l < 16; l++) { idxA[l] = -1; idxB[l] = -1; }
    for (int l = 0; l < n_single; l++) {
        int c = order[l]; uint32_t d = digits[c];
        idxA[l] = c; chA[l] = (uint32_t)c << 16; stA[l] = (uint32_t)(CAP - d); remA[l] = d; totAB[l] = d;
        for (int k = 0; k < 4; k++) nwA[k][l] = openings[c][k];
        if (d > max_rounds) max_rounds = d;
    }
    for (int p = 0; p < n_pair; p++) {
        int l = n_single + p;
        int cA = order[n_single + p], cB = order[nz - 1 - p];
        uint32_t dA = digits[cA], dB = digits[cB];
        idxA[l] = cA; idxB[l] = cB;
        chA[l] = (uint32_t)cA << 16; stA[l] = (uint32_t)(CAP - dA); remA[l] = dA;
        chB[l] = (uint32_t)cB << 16; stB[l] = (uint32_t)(CAP - dB); totAB[l] = dA + dB;
        for (int k = 0; k < 4; k++) { nwA[k][l] = openings[cA][k]; nwB[k][l] = openings[cB][k]; }
        if (dA + dB > max_rounds) max_rounds = dA + dB;
    }

    __m512i vct[8];
    for (int k = 0; k < 8; k++) vct[k] = _mm512_set1_epi32((int)ctx_w[k]);
    __m512i v_ch = _mm512_load_si512((const __m512i *)chA), v_st = _mm512_load_si512((const __m512i *)stA);
    __m512i v_remA = _mm512_load_si512((const __m512i *)remA), v_totAB = _mm512_load_si512((const __m512i *)totAB);
    __m512i v_chB = _mm512_load_si512((const __m512i *)chB), v_stB = _mm512_load_si512((const __m512i *)stB);
    __m512i v_nwB[4], resA[4], resB[4];
    for (int k = 0; k < 4; k++) {
        v_nwB[k] = _mm512_load_si512((const __m512i *)nwB[k]);
        resA[k] = _mm512_setzero_si512(); resB[k] = _mm512_setzero_si512();
    }
    __m512i n0 = _mm512_load_si512((const __m512i *)nwA[0]), n1 = _mm512_load_si512((const __m512i *)nwA[1]);
    __m512i n2 = _mm512_load_si512((const __m512i *)nwA[2]), n3 = _mm512_load_si512((const __m512i *)nwA[3]);
    __m512i v_one = _mm512_set1_epi32(1);

    for (uint32_t r = 1; r <= max_rounds; r++) {
        compress_52B_x16_avx512(vct, _mm512_or_si512(v_ch, v_st), n0, n1, n2, n3);
        v_st = _mm512_add_epi32(v_st, v_one);
        __m512i vr = _mm512_set1_epi32((int)r);
        __mmask16 mA = _mm512_cmpeq_epi32_mask(vr, v_remA);
        __mmask16 mB = _mm512_cmpeq_epi32_mask(vr, v_totAB);
        if (mA) {
            resA[0] = _mm512_mask_mov_epi32(resA[0], mA, n0);
            resA[1] = _mm512_mask_mov_epi32(resA[1], mA, n1);
            resA[2] = _mm512_mask_mov_epi32(resA[2], mA, n2);
            resA[3] = _mm512_mask_mov_epi32(resA[3], mA, n3);
            v_ch = _mm512_mask_mov_epi32(v_ch, mA, v_chB);
            v_st = _mm512_mask_mov_epi32(v_st, mA, v_stB);
            n0 = _mm512_mask_mov_epi32(n0, mA, v_nwB[0]);
            n1 = _mm512_mask_mov_epi32(n1, mA, v_nwB[1]);
            n2 = _mm512_mask_mov_epi32(n2, mA, v_nwB[2]);
            n3 = _mm512_mask_mov_epi32(n3, mA, v_nwB[3]);
        }
        if (mB) {
            resB[0] = _mm512_mask_mov_epi32(resB[0], mB, n0);
            resB[1] = _mm512_mask_mov_epi32(resB[1], mB, n1);
            resB[2] = _mm512_mask_mov_epi32(resB[2], mB, n2);
            resB[3] = _mm512_mask_mov_epi32(resB[3], mB, n3);
        }
    }
    alignas(64) uint32_t outA[4][16], outB[4][16];
    for (int k = 0; k < 4; k++) {
        _mm512_store_si512((__m512i *)outA[k], resA[k]);
        _mm512_store_si512((__m512i *)outB[k], resB[k]);
    }
    for (int l = 0; l < n_lanes; l++) {
        for (int k = 0; k < 4; k++) ep_out[idxA[l]][k] = outA[k][l];
        if (idxB[l] >= 0) for (int k = 0; k < 4; k++) ep_out[idxB[l]][k] = outB[k][l];
    }
}
#endif

static inline void eval_jobs_v1_dispatch(ChainJobV1 *jobs, int n) {
#ifdef __AVX512F__
    if (g_active_backend == SimdBackend::AVX512) { eval_jobs_v1_avx512(jobs, n); return; }
#endif
#ifdef __AVX2__
    if (g_active_backend == SimdBackend::AVX2) { eval_jobs_v1_avx2(jobs, n); return; }
#endif
    eval_jobs_v1_scalar(jobs, n);
}

/* Complete single-authorization verifier taking raw 498-byte wire format */
static inline bool verify_auth_498_v1(
    const DecoderV1 &dec,
    uint32_t network_id, const uint8_t wallet_pda[32],
    uint32_t recovery_epoch, uint64_t gen, const uint8_t pk_root[16],
    uint64_t expiry_slot, const uint8_t action_hash[32],
    const uint8_t auth_498[AUTH_LEN]
) {
    if (auth_498[0] != SCHEME_ID) return false;
    uint32_t lane_id = (uint32_t)auth_498[1];
    const uint8_t *next_pk = auth_498 + 2;
    const uint8_t *salt = auth_498 + 18;
    const uint8_t *openings = auth_498 + 34;

    uint8_t digest16[16];
    compute_challenge_v1(network_id, wallet_pda, lane_id, recovery_epoch, gen,
                         pk_root, next_pk, salt, expiry_slot, action_hash, digest16);
    uint8_t digits[L];
    dec.unrank(digest16, digits);

    uint8_t ctx_id[32];
    uint32_t ctx_w[8];
    compute_ctx_id_v1(network_id, wallet_pda, lane_id, recovery_epoch, gen, ctx_id, ctx_w);

    uint32_t ep[L][4];
#ifdef __AVX512F__
    if (g_active_backend == SimdBackend::AVX512) {
        uint32_t op_w[L][4];
        for (int i = 0; i < L; i++) {
            for (int k = 0; k < 4; k++) op_w[i][k] = load_be32(openings + i * 16 + k * 4);
        }
        eval_single_sig_v1_avx512(ctx_w, digits, op_w, ep);
    } else
#endif
    {
        ChainJobV1 jobs[L];
        int nj = 0;
        for (int i = 0; i < L; i++) {
            uint32_t w0 = load_be32(openings + i * 16 + 0);
            uint32_t w1 = load_be32(openings + i * 16 + 4);
            uint32_t w2 = load_be32(openings + i * 16 + 8);
            uint32_t w3 = load_be32(openings + i * 16 + 12);
            if (digits[i] == 0) {
                ep[i][0] = w0; ep[i][1] = w1; ep[i][2] = w2; ep[i][3] = w3;
            } else {
                ChainJobV1 &jb = jobs[nj++];
                jb.ctx_w = ctx_w;
                jb.chain_hi = (uint32_t)i << 16;
                jb.cur_step = (uint32_t)(CAP - digits[i]);
                jb.rem_steps = (uint32_t)digits[i];
                jb.node_w[0] = w0; jb.node_w[1] = w1; jb.node_w[2] = w2; jb.node_w[3] = w3;
                jb.orig_idx = (uint32_t)i;
            }
        }
        eval_jobs_v1_dispatch(jobs, nj);
        for (int j = 0; j < nj; j++) {
            uint32_t idx = jobs[j].orig_idx;
            for (int k = 0; k < 4; k++) ep[idx][k] = jobs[j].node_w[k];
        }
    }

    uint8_t computed_root[16];
    compute_root_v1(ctx_id, ep, computed_root);
    return std::memcmp(computed_root, pk_root, 16) == 0;
}

} // namespace sirwots_v1
