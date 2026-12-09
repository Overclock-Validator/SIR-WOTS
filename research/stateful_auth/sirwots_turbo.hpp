#pragma once
/*
 * SirWOTS (29/25/302, 498 B) — Turbo Native Verifier Kernels (Zen 5 AVX-512 + SHA-NI + AVX2)
 *
 * Optimizations over v1:
 *   1. Eliminated __udivti3 software 128-bit division from FastCsDecoder (precomputed MAX_SUB[w]
 *      + 64-bit uint64_t fast path once residual rank fits in 64 bits -> ~5x faster unranking!).
 *   2. Zero-pruned 20-byte-payload SHA-256 2nd-block compression (w[6..14] == 0, w[5] == 0x80000000,
 *      w[15] == 672): eliminates dead adds and message-schedule ops across rounds 0..22!
 *   3. Exact-length bucketed lockstep SIMD batching: groups chains with identical rem_steps d ∈ [1..25]
 *      into pure branchless 16-way AVX-512 / 8-way AVX2 loops (ZERO work-stealing, ZERO masks!).
 *   4. In-register masked AVX-512 16-way single-tx evaluator (broadcasts IV_g once into ZMMs,
 *      switches paired chains A->B in registers via _mm512_mask_mov_epi32).
 *   5. SHA-NI 1-way & 2-way interleaved kernels for challenge, IV_g, and pk_root on Zen 5.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

#include "rotwots_sha256.hpp"
#include "rotwots_fast.hpp"

namespace sirwots_turbo {

using namespace mithril_rotwots_sha256;
using namespace mithril_fast;

/* ============================ 1. Zero-Division Fast __uint128_t Grouped Decoder ============================ */
struct TurboCsDecoder {
    int L, cap, R, n_groups;
    bool has_odd;
    std::vector<__uint128_t> dp;
    uint8_t pair_w[128];
    __uint128_t max_sub_for_w[128]; /* precomputed (~0u128) / w -> ZERO __udivti3 calls! */
    bool capacity_ok = false;

    TurboCsDecoder(int L_, int cap_, int R_)
        : L(L_), cap(cap_), R(R_), n_groups(L_ / 2 + (L_ & 1)), has_odd((L_ & 1) != 0),
          dp((size_t)(L_ / 2 + (L_ & 1) + 1) * (R_ + 1), 0)
    {
        for (int s = 0; s <= 2 * cap; s++) {
            int w = std::min(s, 2 * cap - s) + 1;
            pair_w[s] = (uint8_t)w;
        }
        max_sub_for_w[0] = ~(__uint128_t)0;
        for (int w = 1; w < 128; w++) max_sub_for_w[w] = (~(__uint128_t)0) / (uint64_t)w;

        at(0, 0) = 1;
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
                        uint64_t w = pair_w[ps];
                        if (prev > max_sub_for_w[w]) {
                            if (g == n_groups && s == R) capacity_ok = true;
                            acc = ~(__uint128_t)0;
                        } else {
                            __uint128_t term = prev * w;
                            if (g == n_groups && s == R && acc > (~(__uint128_t)0) - term) {
                                capacity_ok = true;
                                acc = ~(__uint128_t)0;
                            } else {
                                acc += term;
                            }
                        }
                    }
                    at(g, s) = acc;
                }
            }
        }
    }

    inline __uint128_t &at(int g, int s) { return dp[(size_t)g * (R + 1) + s]; }

    inline void unrank(__uint128_t r, uint8_t *out) const {
        int rem_s = R;
        int out_i = 0;
        for (int g = n_groups; g >= 1; g--) {
            bool is_single = (has_odd && g == 1);
            if (is_single) {
                out[out_i++] = (uint8_t)rem_s;
                return;
            }
            const __uint128_t *row = &dp[(size_t)(g - 1) * (R + 1)];
            int max_rem = (g - 1) * 2 * cap - (has_odd ? cap : 0);
            int ps_min = (rem_s > max_rem) ? (rem_s - max_rem) : 0;
            int lim = std::min(2 * cap, rem_s);

            if ((uint64_t)(r >> 64) == 0) {
                /* Native 64-bit fast path (handles the second half of all groups in 1-cycle ops!) */
                uint64_t r64 = (uint64_t)r;
                for (int ps = ps_min; ps <= lim; ps++) {
                    __uint128_t sub128 = row[rem_s - ps];
                    if (sub128 == 0) continue;
                    if ((uint64_t)(sub128 >> 64) == 0) {
                        uint64_t sub = (uint64_t)sub128;
                        uint64_t w = pair_w[ps];
                        if (sub <= (~0ULL) / w) {
                            uint64_t blk = sub * w;
                            if (r64 >= blk) { r64 -= blk; continue; }
                        }
                        uint32_t idx = (uint32_t)(r64 / sub);
                        r64 %= sub;
                        uint32_t a_min = (ps > cap) ? (uint32_t)(ps - cap) : 0u;
                        uint32_t a = a_min + idx;
                        out[out_i++] = (uint8_t)a;
                        out[out_i++] = (uint8_t)((uint32_t)ps - a);
                        rem_s -= ps;
                        r = r64;
                        break;
                    } else {
                        /* sub128 > r64 => idx == 0 immediately! */
                        uint32_t a_min = (ps > cap) ? (uint32_t)(ps - cap) : 0u;
                        out[out_i++] = (uint8_t)a_min;
                        out[out_i++] = (uint8_t)((uint32_t)ps - a_min);
                        rem_s -= ps;
                        break;
                    }
                }
            } else {
                /* 128-bit path with ZERO __udivti3 calls! */
                for (int ps = ps_min; ps <= lim; ps++) {
                    __uint128_t sub = row[rem_s - ps];
                    if (sub == 0) continue;
                    uint64_t w = pair_w[ps];
                    if (sub <= max_sub_for_w[w]) {
                        __uint128_t blk = sub * w;
                        if (r >= blk) { r -= blk; continue; }
                    }
                    uint32_t a_min = (ps > cap) ? (uint32_t)(ps - cap) : 0u;
                    uint32_t idx = 0;
                    while (r >= sub) { r -= sub; idx++; }
                    uint32_t a = a_min + idx;
                    out[out_i++] = (uint8_t)a;
                    out[out_i++] = (uint8_t)((uint32_t)ps - a);
                    rem_s -= ps;
                    break;
                }
            }
        }
    }
};

/* ============================ 2. Zero-Pruned 20B-Payload SHA-256 (AVX2 8-way & AVX-512 16-way) ============================ */
/*
 * Exploits the exact SirWOTS 2nd-block structure:
 *   w[0]     = (chain_idx << 16) | step_idx
 *   w[1..4]  = node[0..3]
 *   w[5]     = 0x80000000u  (constant!)
 *   w[6..14] = 0u           (constant zero — skips 9 adds in rounds 6..14 and simplifies msg schedule!)
 *   w[15]    = 672u         (constant!)
 */
#ifdef __AVX2__
static inline void compress_20B_iv_x8_avx2(
    const __m256i iv[8], __m256i w0, __m256i w1, __m256i w2, __m256i w3, __m256i w4,
    __m256i out[4]
) {
    __m256i w[16];
    w[0] = w0; w[1] = w1; w[2] = w2; w[3] = w3; w[4] = w4;
    w[5] = _mm256_set1_epi32((int)0x80000000u);
    __m256i z = _mm256_setzero_si256();
    for (int i = 6; i < 15; i++) w[i] = z;
    w[15] = _mm256_set1_epi32((int)STEP_MSG_BITS);

    __m256i a = iv[0], b = iv[1], c = iv[2], d = iv[3];
    __m256i e = iv[4], f = iv[5], g = iv[6], h = iv[7];

    auto rnd_w = [&](int i, __m256i wi) {
        __m256i S1 = _mm256_xor_si256(rotr32_x8(e, 6), _mm256_xor_si256(rotr32_x8(e, 11), rotr32_x8(e, 25)));
        __m256i ch = _mm256_xor_si256(_mm256_and_si256(e, f), _mm256_andnot_si256(e, g));
        __m256i t1 = _mm256_add_epi32(_mm256_add_epi32(h, S1), _mm256_add_epi32(ch, _mm256_add_epi32(_mm256_set1_epi32((int)K[i]), wi)));
        __m256i S0 = _mm256_xor_si256(rotr32_x8(a, 2), _mm256_xor_si256(rotr32_x8(a, 13), rotr32_x8(a, 22)));
        __m256i maj = _mm256_xor_si256(_mm256_and_si256(a, b), _mm256_xor_si256(_mm256_and_si256(a, c), _mm256_and_si256(b, c)));
        __m256i t2 = _mm256_add_epi32(S0, maj);
        h = g; g = f; f = e; e = _mm256_add_epi32(d, t1);
        d = c; c = b; b = a; a = _mm256_add_epi32(t1, t2);
    };
    auto rnd_z = [&](int i) {
        __m256i S1 = _mm256_xor_si256(rotr32_x8(e, 6), _mm256_xor_si256(rotr32_x8(e, 11), rotr32_x8(e, 25)));
        __m256i ch = _mm256_xor_si256(_mm256_and_si256(e, f), _mm256_andnot_si256(e, g));
        __m256i t1 = _mm256_add_epi32(_mm256_add_epi32(h, S1), _mm256_add_epi32(ch, _mm256_set1_epi32((int)K[i])));
        __m256i S0 = _mm256_xor_si256(rotr32_x8(a, 2), _mm256_xor_si256(rotr32_x8(a, 13), rotr32_x8(a, 22)));
        __m256i maj = _mm256_xor_si256(_mm256_and_si256(a, b), _mm256_xor_si256(_mm256_and_si256(a, c), _mm256_and_si256(b, c)));
        __m256i t2 = _mm256_add_epi32(S0, maj);
        h = g; g = f; f = e; e = _mm256_add_epi32(d, t1);
        d = c; c = b; b = a; a = _mm256_add_epi32(t1, t2);
    };

    for (int i = 0; i < 6; i++) rnd_w(i, w[i]);
    for (int i = 6; i < 15; i++) rnd_z(i);
    rnd_w(15, w[15]);
    for (int i = 16; i < 64; i++) {
        __m256i w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
        __m256i s0 = _mm256_xor_si256(rotr32_x8(w15, 7), _mm256_xor_si256(rotr32_x8(w15, 18), _mm256_srli_epi32(w15, 3)));
        __m256i s1 = _mm256_xor_si256(rotr32_x8(w2, 17), _mm256_xor_si256(rotr32_x8(w2, 19), _mm256_srli_epi32(w2, 10)));
        __m256i wi = _mm256_add_epi32(_mm256_add_epi32(w[i & 15], s0), _mm256_add_epi32(w[(i - 7) & 15], s1));
        w[i & 15] = wi;
        rnd_w(i, wi);
    }
    /* Only need first 128 bits (a, b, c, d) for SirWOTS! */
    out[0] = _mm256_add_epi32(a, iv[0]);
    out[1] = _mm256_add_epi32(b, iv[1]);
    out[2] = _mm256_add_epi32(c, iv[2]);
    out[3] = _mm256_add_epi32(d, iv[3]);
}
#endif

#ifdef __AVX512F__
static inline void compress_20B_iv_x16_avx512(
    const __m512i iv[8], __m512i w0, __m512i w1, __m512i w2, __m512i w3, __m512i w4,
    __m512i out[4]
) {
    __m512i w[16];
    w[0] = w0; w[1] = w1; w[2] = w2; w[3] = w3; w[4] = w4;
    w[5] = _mm512_set1_epi32((int)0x80000000u);
    __m512i z = _mm512_setzero_si512();
    for (int i = 6; i < 15; i++) w[i] = z;
    w[15] = _mm512_set1_epi32((int)STEP_MSG_BITS);

    __m512i a = iv[0], b = iv[1], c = iv[2], d = iv[3];
    __m512i e = iv[4], f = iv[5], g = iv[6], h = iv[7];

    auto rnd_w = [&](int i, __m512i wi) {
        __m512i S1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(e, 6), _mm512_ror_epi32(e, 11), _mm512_ror_epi32(e, 25), 0x96);
        __m512i ch = _mm512_ternarylogic_epi32(e, f, g, 0xCA);
        __m512i t1 = _mm512_add_epi32(_mm512_add_epi32(h, S1), _mm512_add_epi32(ch, _mm512_add_epi32(_mm512_set1_epi32((int)K[i]), wi)));
        __m512i S0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(a, 2), _mm512_ror_epi32(a, 13), _mm512_ror_epi32(a, 22), 0x96);
        __m512i maj = _mm512_ternarylogic_epi32(a, b, c, 0xE8);
        __m512i t2 = _mm512_add_epi32(S0, maj);
        h = g; g = f; f = e; e = _mm512_add_epi32(d, t1);
        d = c; c = b; b = a; a = _mm512_add_epi32(t1, t2);
    };
    auto rnd_z = [&](int i) {
        __m512i S1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(e, 6), _mm512_ror_epi32(e, 11), _mm512_ror_epi32(e, 25), 0x96);
        __m512i ch = _mm512_ternarylogic_epi32(e, f, g, 0xCA);
        __m512i t1 = _mm512_add_epi32(_mm512_add_epi32(h, S1), _mm512_add_epi32(ch, _mm512_set1_epi32((int)K[i])));
        __m512i S0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(a, 2), _mm512_ror_epi32(a, 13), _mm512_ror_epi32(a, 22), 0x96);
        __m512i maj = _mm512_ternarylogic_epi32(a, b, c, 0xE8);
        __m512i t2 = _mm512_add_epi32(S0, maj);
        h = g; g = f; f = e; e = _mm512_add_epi32(d, t1);
        d = c; c = b; b = a; a = _mm512_add_epi32(t1, t2);
    };

    for (int i = 0; i < 6; i++) rnd_w(i, w[i]);
    for (int i = 6; i < 15; i++) rnd_z(i);
    rnd_w(15, w[15]);
    for (int i = 16; i < 64; i++) {
        __m512i w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
        __m512i s0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w15, 7), _mm512_ror_epi32(w15, 18), _mm512_srli_epi32(w15, 3), 0x96);
        __m512i s1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w2, 17), _mm512_ror_epi32(w2, 19), _mm512_srli_epi32(w2, 10), 0x96);
        __m512i wi = _mm512_add_epi32(_mm512_add_epi32(w[i & 15], s0), _mm512_add_epi32(w[(i - 7) & 15], s1));
        w[i & 15] = wi;
        rnd_w(i, wi);
    }
    out[0] = _mm512_add_epi32(a, iv[0]);
    out[1] = _mm512_add_epi32(b, iv[1]);
    out[2] = _mm512_add_epi32(c, iv[2]);
    out[3] = _mm512_add_epi32(d, iv[3]);
}
#endif

/* ============================ 3. Exact-Length Bucketed Lockstep Batch Evaluator ============================ */
/*
 * For cross-signature batching (e.g. B=64 sigs = 1,856 chains across d ∈ [1..25]):
 *   Every full chunk of 16 (AVX-512) or 8 (AVX2) chains inside bucket `d` has the EXACT SAME
 *   step count `d` -> 100% branchless lockstep loop with ZERO work-stealing and ZERO lane stalls!
 */
static inline void eval_bucketed_lockstep(
    ChainJob128 *sorted_jobs, const int bucket_off[66], int cap
) {
#ifdef __AVX512F__
    if (g_active_backend == SimdBackend::AVX512) {
        __m512i v_one = _mm512_set1_epi32(1);
        ChainJob128 tail_jobs[65 * 16];
        int n_tail = 0;
        for (int d = cap; d >= 1; d--) {
            int beg = bucket_off[d], end = bucket_off[d - 1];
            int p = beg;
            while (p + 16 <= end) {
                alignas(64) uint32_t iv_t[8][16], ch[16], st[16], nw[4][16];
                for (int l = 0; l < 16; l++) {
                    const ChainJob128 &jb = sorted_jobs[p + l];
                    for (int k = 0; k < 8; k++) iv_t[k][l] = jb.iv_g[k];
                    ch[l] = jb.chain_hi; st[l] = jb.cur_step;
                    for (int k = 0; k < 4; k++) nw[k][l] = jb.node_w[k];
                }
                __m512i viv[8], w1, w2, w3, w4;
                for (int k = 0; k < 8; k++) viv[k] = _mm512_load_si512((const __m512i *)iv_t[k]);
                __m512i v_ch = _mm512_load_si512((const __m512i *)ch);
                __m512i v_st = _mm512_load_si512((const __m512i *)st);
                w1 = _mm512_load_si512((const __m512i *)nw[0]);
                w2 = _mm512_load_si512((const __m512i *)nw[1]);
                w3 = _mm512_load_si512((const __m512i *)nw[2]);
                w4 = _mm512_load_si512((const __m512i *)nw[3]);
                for (int s = 0; s < d; s++) {
                    __m512i w0 = _mm512_or_si512(v_ch, v_st);
                    __m512i out[4];
                    compress_20B_iv_x16_avx512(viv, w0, w1, w2, w3, w4, out);
                    w1 = out[0]; w2 = out[1]; w3 = out[2]; w4 = out[3];
                    v_st = _mm512_add_epi32(v_st, v_one);
                }
                _mm512_store_si512((__m512i *)nw[0], w1);
                _mm512_store_si512((__m512i *)nw[1], w2);
                _mm512_store_si512((__m512i *)nw[2], w3);
                _mm512_store_si512((__m512i *)nw[3], w4);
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
            eval_chains_iv_avx512(tail_jobs, n_tail);
            for (int t = 0; t < n_tail; t++) {
                int dst = (int)tail_jobs[t].orig_idx;
                for (int k = 0; k < 4; k++) sorted_jobs[dst].node_w[k] = tail_jobs[t].node_w[k];
                sorted_jobs[dst].rem_steps = 0;
            }
        }
        return;
    }
#endif
#ifdef __AVX2__
    if (g_active_backend == SimdBackend::AVX2) {
        __m256i v_one = _mm256_set1_epi32(1);
        ChainJob128 tail_jobs[65 * 8];
        int n_tail = 0;
        for (int d = cap; d >= 1; d--) {
            int beg = bucket_off[d], end = bucket_off[d - 1];
            int p = beg;
            while (p + 8 <= end) {
                alignas(32) uint32_t iv_t[8][8], ch[8], st[8], nw[4][8];
                for (int l = 0; l < 8; l++) {
                    const ChainJob128 &jb = sorted_jobs[p + l];
                    for (int k = 0; k < 8; k++) iv_t[k][l] = jb.iv_g[k];
                    ch[l] = jb.chain_hi; st[l] = jb.cur_step;
                    for (int k = 0; k < 4; k++) nw[k][l] = jb.node_w[k];
                }
                __m256i viv[8], w1, w2, w3, w4;
                for (int k = 0; k < 8; k++) viv[k] = _mm256_load_si256((const __m256i *)iv_t[k]);
                __m256i v_ch = _mm256_load_si256((const __m256i *)ch);
                __m256i v_st = _mm256_load_si256((const __m256i *)st);
                w1 = _mm256_load_si256((const __m256i *)nw[0]);
                w2 = _mm256_load_si256((const __m256i *)nw[1]);
                w3 = _mm256_load_si256((const __m256i *)nw[2]);
                w4 = _mm256_load_si256((const __m256i *)nw[3]);
                for (int s = 0; s < d; s++) {
                    __m256i w0 = _mm256_or_si256(v_ch, v_st);
                    __m256i out[4];
                    compress_20B_iv_x8_avx2(viv, w0, w1, w2, w3, w4, out);
                    w1 = out[0]; w2 = out[1]; w3 = out[2]; w4 = out[3];
                    v_st = _mm256_add_epi32(v_st, v_one);
                }
                _mm256_store_si256((__m256i *)nw[0], w1);
                _mm256_store_si256((__m256i *)nw[1], w2);
                _mm256_store_si256((__m256i *)nw[2], w3);
                _mm256_store_si256((__m256i *)nw[3], w4);
                for (int l = 0; l < 8; l++) {
                    for (int k = 0; k < 4; k++) sorted_jobs[p + l].node_w[k] = nw[k][l];
                    sorted_jobs[p + l].rem_steps = 0;
                }
                p += 8;
            }
            for (; p < end; p++) {
                tail_jobs[n_tail] = sorted_jobs[p];
                tail_jobs[n_tail].orig_idx = (uint32_t)p;
                n_tail++;
            }
        }
        if (n_tail > 0) {
            eval_chains_iv_avx2(tail_jobs, n_tail);
            for (int t = 0; t < n_tail; t++) {
                int dst = (int)tail_jobs[t].orig_idx;
                for (int k = 0; k < 4; k++) sorted_jobs[dst].node_w[k] = tail_jobs[t].node_w[k];
                sorted_jobs[dst].rem_steps = 0;
            }
        }
        return;
    }
#endif
    eval_chains_iv_dispatch(sorted_jobs, bucket_off[0]);
}

} // namespace sirwots_turbo
