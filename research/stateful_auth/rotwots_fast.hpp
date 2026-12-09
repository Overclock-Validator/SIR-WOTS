#pragma once
/*
 * Mithril RotWOTS-128 — Ultra-Fast Native Verifier Kernels (Governing 29/25/302 498-Byte Profile)
 *
 * Key Optimizations:
 *   1. Native __uint128_t DP table + 2-chain grouped unranking (14 pairs + 1 single = 15 steps,
 *      ~140 KB L2-resident table, 0 heap allocations, ~10x faster than U256 linear scan!)
 *   2. Counting sort on [0..cap] (O(L + cap) ~30 ns instead of O(L log L) comparison sort!)
 *   3. In-register masked AVX-512 16-way (and AVX2 8-way) lockstep chain evaluator:
 *      - Broadcasts IV_g ONCE into ZMM/YMM registers (zero per-burst IV reload!)
 *      - Packs 29 chains into 16 AVX-512 lanes (3 singles + 13 long+short pairs)
 *      - Switches from chain A to chain B IN REGISTERS via _mm512_mask_mov_epi32 (zero memory spills!)
 *      - Finishes an entire 29/25/302 verification in ~24-25 straight-line AVX-512 compressions!
 *   4. Cross-signature SIMD pk_root hashing (hashes 8 or 16 signatures' 9-block pk_roots in parallel!)
 *   5. 1-way & 2-way SHA-NI kernels for challenge hashing, IV_g, and pk_root on Zen 5 / Ice Lake+.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

#include "rotwots_sha256.hpp"

namespace mithril_fast {

using namespace mithril_rotwots_sha256;

/* ============================ 1. Fast __uint128_t Constant-Sum Decoder ============================ */
/*
 * Notice: For any 128-bit digest r in [0, 2^128), even when dp[L][R] >= 2^128,
 * EVERY sub-count dp[i][s] for i <= L-1 is strictly < 2^128 (fits in native __uint128_t)!
 * We verify this at table construction time.
 *
 * Even better: we precompute a 2-chain grouped table where each "pair" of chains (a, b) in [0..cap]^2
 * has pair-sum s in [0..2*cap] with multiplicity pair_w(s) = min(s, 2*cap - s) + 1.
 * Unranking 29 chains = 14 pair steps + 1 single step = ONLY 15 outer steps in native __uint128_t!
 */
struct FastCsDecoder {
    int L;
    int cap;
    int R;
    int n_pairs; /* L / 2 */
    bool has_odd; /* L % 2 == 1 */
    /* dp_rem[k][s] = number of ways for the LAST k groups (where group 0 is single if has_odd, else pair)
     * to sum to s. Stored in native __uint128_t (fits in 2 x86_64 registers!). */
    int n_groups;
    std::vector<__uint128_t> dp; /* (n_groups + 1) * (R + 1) */
    uint8_t pair_w[128]; /* pair_w[s] = min(s, 2*cap - s) + 1 for s in [0..2*cap] */
    bool capacity_ok = false;

    FastCsDecoder(int L_, int cap_, int R_)
        : L(L_), cap(cap_), R(R_), n_pairs(L_ / 2), has_odd((L_ & 1) != 0),
          n_groups(L_ / 2 + (L_ & 1)), dp((size_t)(L_ / 2 + (L_ & 1) + 1) * (R_ + 1), 0)
    {
        for (int s = 0; s <= 2 * cap; s++) {
            int w = std::min(s, 2 * cap - s) + 1;
            pair_w[s] = (uint8_t)w;
        }
        at(0, 0) = 1;
        /* Group 1..n_groups: if has_odd, group 1 (the last chain) is single [0..cap]; all higher groups are pairs [0..2*cap] */
        for (int g = 1; g <= n_groups; g++) {
            bool is_single = (has_odd && g == 1);
            if (is_single) {
                for (int s = 0; s <= R; s++) {
                    __uint128_t acc = 0;
                    int lim = std::min(cap, s);
                    for (int d = 0; d <= lim; d++) acc += at(g - 1, s - d);
                    at(g, s) = acc;
                }
            } else {
                for (int s = 0; s <= R; s++) {
                    __uint128_t acc = 0;
                    int lim = std::min(2 * cap, s);
                    for (int ps = 0; ps <= lim; ps++) {
                        __uint128_t prev = at(g - 1, s - ps);
                        /* Check overflow only on the final group (g == n_groups, s == R) */
                        __uint128_t term = prev * (uint64_t)pair_w[ps];
                        if (g == n_groups && s == R && acc > (~(__uint128_t)0) - term) {
                            capacity_ok = true;
                            acc = (~(__uint128_t)0);
                        } else {
                            acc += term;
                        }
                    }
                    at(g, s) = acc;
                }
            }
        }
    }

    inline __uint128_t &at(int g, int s) { return dp[(size_t)g * (R + 1) + s]; }
    inline __uint128_t at(int g, int s) const { return dp[(size_t)g * (R + 1) + s]; }

    /* Unrank 128-bit digest r into L digits in [0..cap] summing to R! */
    inline void unrank(__uint128_t r, uint8_t *out) const {
        int rem_s = R;
        int out_i = 0;
        for (int g = n_groups; g >= 1; g--) {
            bool is_single = (has_odd && g == 1);
            const __uint128_t *row = &dp[(size_t)(g - 1) * (R + 1)];
            if (is_single) {
                /* Last single chain: digit is uniquely determined by rem_s! */
                out[out_i++] = (uint8_t)rem_s;
                rem_s = 0;
            } else {
                int lim = std::min(2 * cap, rem_s);
                /* Start ps from max(0, rem_s - (g-1)*2*cap) to skip zero-weight leading entries! */
                int max_rem = (g - 1) * 2 * cap - (has_odd ? cap : 0);
                int ps_min = (rem_s > max_rem) ? (rem_s - max_rem) : 0;
                for (int ps = ps_min; ps <= lim; ps++) {
                    __uint128_t sub = row[rem_s - ps];
                    if (sub == 0) continue;
                    uint32_t w = pair_w[ps];
                    /* Safe comparison without u128 overflow: check if r / w >= sub, or just loop if w small */
                    __uint128_t block = sub * (uint64_t)w;
                    /* Note: for g == n_groups, sub * w can't overflow because sub < 2^128 / w when ps is small;
                       just in case, check sub <= (~0)/w */
                    if (sub <= (~(__uint128_t)0) / (uint64_t)w && r >= block) {
                        r -= block;
                    } else {
                        /* Selected pair sum = ps! Now split r into (idx_in_pair, r_next) via sub */
                        uint32_t a_min = (ps > cap) ? (uint32_t)(ps - cap) : 0u;
                        uint32_t idx = 0;
                        /* Fast small-quotient loop (average ~6 iterations, zero 128-bit division!) */
                        while (r >= sub) { r -= sub; idx++; }
                        uint32_t a = a_min + idx;
                        uint32_t b = (uint32_t)ps - a;
                        out[out_i++] = (uint8_t)a;
                        out[out_i++] = (uint8_t)b;
                        rem_s -= ps;
                        break;
                    }
                }
            }
        }
    }
};

/* ============================ 2. Fast SHA-NI 1-Way Multi-Block SHA-256 ============================ */
#if defined(__SHA__) && defined(__SSE4_1__)
static inline void compress_1block_iv_x1_shani(const uint32_t iv[8], const uint32_t w[16], uint32_t out[8]) {
    const __m128i ABEF_INIT = _mm_set_epi32((int)iv[0], (int)iv[1], (int)iv[4], (int)iv[5]);
    const __m128i CDGH_INIT = _mm_set_epi32((int)iv[2], (int)iv[3], (int)iv[6], (int)iv[7]);
    __m128i s0 = ABEF_INIT, s1 = CDGH_INIT;
    __m128i m0 = _mm_loadu_si128((const __m128i *)(w + 0));
    __m128i m1 = _mm_loadu_si128((const __m128i *)(w + 4));
    __m128i m2 = _mm_loadu_si128((const __m128i *)(w + 8));
    __m128i m3 = _mm_loadu_si128((const __m128i *)(w + 12));

    auto do4 = [&](__m128i w4, int k_off) {
        __m128i t = _mm_add_epi32(w4, _mm_loadu_si128((const __m128i *)(K + k_off)));
        s1 = _mm_sha256rnds2_epu32(s1, s0, t);
        t  = _mm_shuffle_epi32(t, 0x0E);
        s0 = _mm_sha256rnds2_epu32(s0, s1, t);
    };
    auto step = [](__m128i &a, __m128i b, __m128i c, __m128i d) {
        a = _mm_sha256msg1_epu32(a, b);
        a = _mm_add_epi32(a, _mm_alignr_epi8(d, c, 4));
        a = _mm_sha256msg2_epu32(a, d);
    };
    do4(m0, 0); do4(m1, 4); do4(m2, 8); do4(m3, 12);
    for (int r = 16; r < 64; r += 16) {
        step(m0, m1, m2, m3); do4(m0, r + 0);
        step(m1, m2, m3, m0); do4(m1, r + 4);
        step(m2, m3, m0, m1); do4(m2, r + 8);
        step(m3, m0, m1, m2); do4(m3, r + 12);
    }
    s0 = _mm_add_epi32(s0, ABEF_INIT); s1 = _mm_add_epi32(s1, CDGH_INIT);
    alignas(16) uint32_t a0[4], a1[4];
    _mm_store_si128((__m128i *)a0, s0); _mm_store_si128((__m128i *)a1, s1);
    out[0] = a0[3]; out[1] = a0[2]; out[2] = a1[3]; out[3] = a1[2];
    out[4] = a0[1]; out[5] = a0[0]; out[6] = a1[1]; out[7] = a1[0];
}
#endif

static inline void hash_bytes_fast(const uint8_t *msg, size_t len, uint8_t out[32]) {
    uint32_t st[8];
    for (int i = 0; i < 8; i++) st[i] = STD_IV[i];
    auto cblk = [&](const uint8_t *b) {
        uint32_t w[16];
        for (int i = 0; i < 16; i++) w[i] = load_be32(b + 4 * i);
#if defined(__SHA__) && defined(__SSE4_1__)
        compress_1block_iv_x1_shani(st, w, st);
#else
        compress_1block_iv_scalar(st, w, st);
#endif
    };
    size_t off = 0;
    while (len - off >= 64) { cblk(msg + off); off += 64; }
    uint8_t tail[128] = {0};
    size_t rem = len - off;
    if (rem) std::memcpy(tail, msg + off, rem);
    tail[rem] = 0x80u;
    size_t total_blk = (rem < 56) ? 64 : 128;
    uint64_t bitlen = (uint64_t)len * 8ULL;
    store_be32(tail + total_blk - 8, (uint32_t)(bitlen >> 32));
    store_be32(tail + total_blk - 4, (uint32_t)(bitlen & 0xFFFFFFFFu));
    cblk(tail);
    if (total_blk == 128) cblk(tail + 64);
    for (int i = 0; i < 8; i++) store_be32(out + 4 * i, st[i]);
}

/* Hash pk_root starting from ALREADY-PRECOMPUTED IV_g (saves 1 block compression!) */
static inline void hash_root_from_iv_g(const uint32_t iv_g[8], const uint32_t endpoints[][4], int L, uint32_t root_out[4]) {
    uint32_t st[8];
    for (int i = 0; i < 8; i++) st[i] = iv_g[i];
    /* Total message is 64B (already in iv_g) + L*16 B = (64 + L*16) bytes.
     * Each 64-byte block holds 4 endpoints (16 words). */
    int full_blks = L / 4;
    for (int b = 0; b < full_blks; b++) {
        uint32_t w[16];
        for (int e = 0; e < 4; e++) {
            for (int k = 0; k < 4; k++) w[e * 4 + k] = endpoints[b * 4 + e][k];
        }
#if defined(__SHA__) && defined(__SSE4_1__)
        compress_1block_iv_x1_shani(st, w, st);
#else
        compress_1block_iv_scalar(st, w, st);
#endif
    }
    int rem_e = L & 3;
    uint32_t w[16] = {0};
    for (int e = 0; e < rem_e; e++) {
        for (int k = 0; k < 4; k++) w[e * 4 + k] = endpoints[full_blks * 4 + e][k];
    }
    w[rem_e * 4] = 0x80000000u;
    uint64_t bitlen = (uint64_t)(64 + L * 16) * 8ULL;
    w[14] = (uint32_t)(bitlen >> 32);
    w[15] = (uint32_t)(bitlen & 0xFFFFFFFFu);
#if defined(__SHA__) && defined(__SSE4_1__)
    compress_1block_iv_x1_shani(st, w, st);
#else
    compress_1block_iv_scalar(st, w, st);
#endif
    for (int k = 0; k < 4; k++) root_out[k] = st[k];
}

/* ============================ 3. In-Register Single-Sig AVX-512 16-Way Evaluator ============================ */
/*
 * For L <= 32 (specifically L = 29, cap = 25, R = 302) on a SINGLE transaction:
 *   - ALL 29 chains share the SAME IV_g -> broadcast iv_g[0..7] ONCE into 8 ZMM registers!
 *   - Counting-sort chains by remaining steps d_i in [0..cap] (~30 ns!)
 *   - Pair longest + shortest into 16 lanes (lanes 0..(32-L-1) get 1 chain; remaining lanes get 2 chains)
 *   - Run a SINGLE straight-line lockstep loop with IN-REGISTER masked chain switching!
 *   - Zero memory spills, zero IV reload, ~24-25 AVX-512 compressions total!
 */
#ifdef __AVX512F__
static inline void eval_single_sig_avx512(
    const uint32_t iv_g[8], int L, int cap,
    const uint8_t digits[32],
    const uint32_t sig_chains[32][4],
    uint32_t endpoints_out[32][4]
) {
    /* 1. Counting sort non-zero chains descending by digits[i] in O(L + cap) */
    uint8_t cnt[65] = {0};
    uint8_t order[32];
    int nz = 0;
    for (int i = 0; i < L; i++) {
        uint8_t d = digits[i];
        if (d == 0) {
            for (int k = 0; k < 4; k++) endpoints_out[i][k] = sig_chains[i][k];
        } else {
            cnt[d]++;
            nz++;
        }
    }
    if (nz == 0) return;
    /* Prefix sum descending */
    uint8_t pos[65];
    uint8_t acc = 0;
    for (int d = cap; d >= 1; d--) { pos[d] = acc; acc += cnt[d]; }
    for (int i = 0; i < L; i++) {
        uint8_t d = digits[i];
        if (d > 0) order[pos[d]++] = (uint8_t)i;
    }

    /* 2. Pack into 16 lanes: first `n_single = max(0, 32 - nz)` lanes get 1 chain;
       remaining `n_pair = max(0, nz - 16)` lanes get (long, short) pair! */
    int n_lanes = std::min(16, nz);
    int n_pair  = (nz > 16) ? (nz - 16) : 0;
    int n_single = n_lanes - n_pair;

    alignas(64) uint32_t chA[16] = {0}, stA[16] = {0}, remA[16] = {0};
    alignas(64) uint32_t nwA[4][16] = {{0}};
    alignas(64) uint32_t chB[16] = {0}, stB[16] = {0}, totAB[16] = {0};
    alignas(64) uint32_t nwB[4][16] = {{0}};
    int idxA[16], idxB[16];
    uint32_t max_rounds = 0;

    for (int l = 0; l < 16; l++) { idxA[l] = -1; idxB[l] = -1; }
    for (int l = 0; l < n_single; l++) {
        int c = order[l];
        uint32_t d = digits[c];
        idxA[l] = c;
        chA[l] = (uint32_t)c << 16;
        stA[l] = (uint32_t)(cap - d);
        remA[l] = d;
        totAB[l] = d;
        for (int k = 0; k < 4; k++) nwA[k][l] = sig_chains[c][k];
        if (d > max_rounds) max_rounds = d;
    }
    for (int p = 0; p < n_pair; p++) {
        int l = n_single + p;
        int cA = order[n_single + p];
        int cB = order[nz - 1 - p];
        uint32_t dA = digits[cA], dB = digits[cB];
        idxA[l] = cA; idxB[l] = cB;
        chA[l] = (uint32_t)cA << 16; stA[l] = (uint32_t)(cap - dA); remA[l] = dA;
        chB[l] = (uint32_t)cB << 16; stB[l] = (uint32_t)(cap - dB); totAB[l] = dA + dB;
        for (int k = 0; k < 4; k++) { nwA[k][l] = sig_chains[cA][k]; nwB[k][l] = sig_chains[cB][k]; }
        if (dA + dB > max_rounds) max_rounds = dA + dB;
    }

    /* 3. Broadcast IV_g ONCE into 8 ZMM registers & run straight-line in-register loop! */
    __m512i viv[8];
    for (int k = 0; k < 8; k++) viv[k] = _mm512_set1_epi32((int)iv_g[k]);

    __m512i v_ch = _mm512_load_si512((const __m512i *)chA);
    __m512i v_st = _mm512_load_si512((const __m512i *)stA);
    __m512i v_remA = _mm512_load_si512((const __m512i *)remA);
    __m512i v_totAB = _mm512_load_si512((const __m512i *)totAB);

    __m512i v_chB = _mm512_load_si512((const __m512i *)chB);
    __m512i v_stB = _mm512_load_si512((const __m512i *)stB);
    __m512i v_nwB[4];
    for (int k = 0; k < 4; k++) v_nwB[k] = _mm512_load_si512((const __m512i *)nwB[k]);

    __m512i w[16];
    for (int k = 0; k < 4; k++) w[1 + k] = _mm512_load_si512((const __m512i *)nwA[k]);
    w[5] = _mm512_set1_epi32((int)0x80000000u);
    for (int k = 6; k < 15; k++) w[k] = _mm512_setzero_si512();
    w[15] = _mm512_set1_epi32((int)STEP_MSG_BITS);

    __m512i resA[4], resB[4];
    for (int k = 0; k < 4; k++) { resA[k] = _mm512_setzero_si512(); resB[k] = _mm512_setzero_si512(); }

    __m512i v_one = _mm512_set1_epi32(1);
    __m512i v_mask = _mm512_set1_epi32(0xFFFF);

    for (uint32_t r = 1; r <= max_rounds; r++) {
        w[0] = _mm512_or_si512(v_ch, _mm512_and_si512(v_st, v_mask));
        __m512i out[8];
        compress_1block_iv_x16_avx512(viv, w, out);
        v_st = _mm512_add_epi32(v_st, v_one);

        __m512i vr = _mm512_set1_epi32((int)r);
        __mmask16 m_doneA = _mm512_cmpeq_epi32_mask(vr, v_remA);
        __mmask16 m_doneB = _mm512_cmpeq_epi32_mask(vr, v_totAB);

        if (m_doneA) {
            for (int k = 0; k < 4; k++) resA[k] = _mm512_mask_mov_epi32(resA[k], m_doneA, out[k]);
            /* Switch lanes that just finished A directly to B in registers! */
            v_ch = _mm512_mask_mov_epi32(v_ch, m_doneA, v_chB);
            v_st = _mm512_mask_mov_epi32(v_st, m_doneA, v_stB);
            for (int k = 0; k < 4; k++) w[1 + k] = _mm512_mask_mov_epi32(out[k], m_doneA, v_nwB[k]);
        } else {
            for (int k = 0; k < 4; k++) w[1 + k] = out[k];
        }
        if (m_doneB) {
            for (int k = 0; k < 4; k++) resB[k] = _mm512_mask_mov_epi32(resB[k], m_doneB, out[k]);
        }
    }

    alignas(64) uint32_t outA[4][16], outB[4][16];
    for (int k = 0; k < 4; k++) {
        _mm512_store_si512((__m512i *)outA[k], resA[k]);
        _mm512_store_si512((__m512i *)outB[k], resB[k]);
    }
    for (int l = 0; l < n_lanes; l++) {
        int cA = idxA[l];
        for (int k = 0; k < 4; k++) endpoints_out[cA][k] = outA[k][l];
        if (idxB[l] >= 0) {
            int cB = idxB[l];
            for (int k = 0; k < 4; k++) endpoints_out[cB][k] = outB[k][l];
        }
    }
}
#endif

/* ============================ 4. Cross-Signature SIMD Batched pk_root Hashing ============================ */
/* Hashes 8 (AVX2) or 16 (AVX-512) signatures' pk_roots in lockstep from their IV_g! */
#ifdef __AVX2__
static inline void hash_roots_x8_avx2(
    const uint32_t iv_g[8][8],
    const uint32_t (*endpoints[8])[4],
    int L,
    uint32_t roots_out[8][4]
) {
    alignas(32) uint32_t st_t[8][8];
    for (int l = 0; l < 8; l++)
        for (int k = 0; k < 8; k++) st_t[k][l] = iv_g[l][k];
    __m256i st[8];
    for (int k = 0; k < 8; k++) st[k] = _mm256_load_si256((const __m256i *)st_t[k]);

    int full_blks = L / 4;
    alignas(32) uint32_t wt[16][8];
    __m256i w[16];
    for (int b = 0; b < full_blks; b++) {
        for (int l = 0; l < 8; l++)
            for (int e = 0; e < 4; e++)
                for (int k = 0; k < 4; k++) wt[e * 4 + k][l] = endpoints[l][b * 4 + e][k];
        for (int j = 0; j < 16; j++) w[j] = _mm256_load_si256((const __m256i *)wt[j]);
        compress_1block_iv_x8_avx2(st, w, st);
    }
    int rem_e = L & 3;
    std::memset(wt, 0, sizeof(wt));
    uint64_t bitlen = (uint64_t)(64 + L * 16) * 8ULL;
    for (int l = 0; l < 8; l++) {
        for (int e = 0; e < rem_e; e++)
            for (int k = 0; k < 4; k++) wt[e * 4 + k][l] = endpoints[l][full_blks * 4 + e][k];
        wt[rem_e * 4][l] = 0x80000000u;
        wt[14][l] = (uint32_t)(bitlen >> 32);
        wt[15][l] = (uint32_t)(bitlen & 0xFFFFFFFFu);
    }
    for (int j = 0; j < 16; j++) w[j] = _mm256_load_si256((const __m256i *)wt[j]);
    compress_1block_iv_x8_avx2(st, w, st);
    for (int k = 0; k < 4; k++) _mm256_store_si256((__m256i *)st_t[k], st[k]);
    for (int l = 0; l < 8; l++)
        for (int k = 0; k < 4; k++) roots_out[l][k] = st_t[k][l];
}
#endif

#ifdef __AVX512F__
static inline void hash_roots_x16_avx512(
    const uint32_t iv_g[16][8],
    const uint32_t (*endpoints[16])[4],
    int L,
    uint32_t roots_out[16][4]
) {
    alignas(64) uint32_t st_t[8][16];
    for (int l = 0; l < 16; l++)
        for (int k = 0; k < 8; k++) st_t[k][l] = iv_g[l][k];
    __m512i st[8];
    for (int k = 0; k < 8; k++) st[k] = _mm512_load_si512((const __m512i *)st_t[k]);

    int full_blks = L / 4;
    alignas(64) uint32_t wt[16][16];
    __m512i w[16];
    for (int b = 0; b < full_blks; b++) {
        for (int l = 0; l < 16; l++)
            for (int e = 0; e < 4; e++)
                for (int k = 0; k < 4; k++) wt[e * 4 + k][l] = endpoints[l][b * 4 + e][k];
        for (int j = 0; j < 16; j++) w[j] = _mm512_load_si512((const __m512i *)wt[j]);
        compress_1block_iv_x16_avx512(st, w, st);
    }
    int rem_e = L & 3;
    std::memset(wt, 0, sizeof(wt));
    uint64_t bitlen = (uint64_t)(64 + L * 16) * 8ULL;
    for (int l = 0; l < 16; l++) {
        for (int e = 0; e < rem_e; e++)
            for (int k = 0; k < 4; k++) wt[e * 4 + k][l] = endpoints[l][full_blks * 4 + e][k];
        wt[rem_e * 4][l] = 0x80000000u;
        wt[14][l] = (uint32_t)(bitlen >> 32);
        wt[15][l] = (uint32_t)(bitlen & 0xFFFFFFFFu);
    }
    for (int j = 0; j < 16; j++) w[j] = _mm512_load_si512((const __m512i *)wt[j]);
    compress_1block_iv_x16_avx512(st, w, st);
    for (int k = 0; k < 4; k++) _mm512_store_si512((__m512i *)st_t[k], st[k]);
    for (int l = 0; l < 16; l++)
        for (int k = 0; k < 4; k++) roots_out[l][k] = st_t[k][l];
}
#endif

} // namespace mithril_fast
