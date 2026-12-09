#pragma once
/*
 * Mithril RotWOTS-128 — Standard FIPS 180-4 SHA-256 Prefix-Precomputed (IV_g) SIMD Kernels
 *
 * Implements SLH-DSA-style SHA-256 prefix precomputation with ZERO account-ID truncation:
 *   Block 0 (once per signature):
 *     IV_g = SHA256_Compress(IV, domain(4) || network(4) || account_pubkey(32) || lane(4) || epoch(4) || gen(8) || pad(8))
 *   Block 1 (each chain step, 100% standard SHA-256 of 84-byte message = 672 bits):
 *     x_{i,j+1} = Trunc_128( SHA256_Compress(IV_g, chain_idx(2) || step_idx(2) || x_{i,j}(16) || 0x80 || 0..0 || 672) )
 *
 * Backends (all verified bit-exact vs OpenSSL SHA256(context_64B || step_20B)):
 *   1. Scalar 1-way
 *   2. AVX2 8-way
 *   3. AVX-512 16-way (vpternlogd + vprord)
 *   4. SHA-NI 2-way interleaved
 */

#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace mithril_rotwots_sha256 {

enum class SimdBackend { SCALAR, AVX2, AVX512, SHANI };

alignas(64) static constexpr uint32_t K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static constexpr uint32_t STD_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint32_t load_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}
static inline void store_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)(v);
}

/* Scalar single-block compression with arbitrary initial state iv[8] */
static inline void compress_1block_iv_scalar(const uint32_t iv[8], const uint32_t w_in[16], uint32_t out_state[8]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = w_in[i];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = iv[0], b = iv[1], c = iv[2], d = iv[3];
    uint32_t e = iv[4], f = iv[5], g = iv[6], h = iv[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    out_state[0] = iv[0] + a; out_state[1] = iv[1] + b;
    out_state[2] = iv[2] + c; out_state[3] = iv[3] + d;
    out_state[4] = iv[4] + e; out_state[5] = iv[5] + f;
    out_state[6] = iv[6] + g; out_state[7] = iv[7] + h;
}

/* Precompute IV_g from full 64-byte context block:
 * domain(4) || network(4) || account_pubkey(32) || lane(4) || epoch(4) || gen(8) || pad(8) */
static inline void build_context_block(
    uint32_t domain, uint32_t network_id, const uint8_t account_pk[32],
    uint32_t lane_id, uint32_t rec_epoch, uint64_t gen,
    uint8_t ctx_blk_out[64]
) {
    std::memset(ctx_blk_out, 0, 64);
    store_be32(ctx_blk_out + 0, domain);
    store_be32(ctx_blk_out + 4, network_id);
    std::memcpy(ctx_blk_out + 8, account_pk, 32);
    store_be32(ctx_blk_out + 40, lane_id);
    store_be32(ctx_blk_out + 44, rec_epoch);
    store_be32(ctx_blk_out + 48, (uint32_t)(gen >> 32));
    store_be32(ctx_blk_out + 52, (uint32_t)(gen & 0xFFFFFFFFu));
}

static inline void precompute_iv_g(const uint8_t ctx_blk[64], uint32_t iv_g_out[8]) {
    uint32_t w[16];
    for (int i = 0; i < 16; i++) w[i] = load_be32(ctx_blk + 4 * i);
    compress_1block_iv_scalar(STD_IV, w, iv_g_out);
}

/* Standard multi-block SHA-256 (for digest & pk_root hashing) */
static inline void hash_bytes_scalar(const uint8_t *msg, size_t len, uint8_t out[32]) {
    uint32_t st[8];
    for (int i = 0; i < 8; i++) st[i] = STD_IV[i];
    size_t off = 0;
    while (len - off >= 64) {
        uint32_t w[16];
        for (int i = 0; i < 16; i++) w[i] = load_be32(msg + off + 4 * i);
        compress_1block_iv_scalar(st, w, st);
        off += 64;
    }
    uint8_t tail[128] = {0};
    size_t rem = len - off;
    if (rem) std::memcpy(tail, msg + off, rem);
    tail[rem] = 0x80u;
    size_t total_blk = (rem < 56) ? 64 : 128;
    uint64_t bitlen = (uint64_t)len * 8ULL;
    store_be32(tail + total_blk - 8, (uint32_t)(bitlen >> 32));
    store_be32(tail + total_blk - 4, (uint32_t)(bitlen & 0xFFFFFFFFu));
    uint32_t w[16];
    for (int i = 0; i < 16; i++) w[i] = load_be32(tail + 4 * i);
    compress_1block_iv_scalar(st, w, st);
    if (total_blk == 128) {
        for (int i = 0; i < 16; i++) w[i] = load_be32(tail + 64 + 4 * i);
        compress_1block_iv_scalar(st, w, st);
    }
    for (int i = 0; i < 8; i++) store_be32(out + 4 * i, st[i]);
}

/* ============================ AVX2 8-Way with Per-Lane IV_g ============================ */
#ifdef __AVX2__
static inline __m256i rotr32_x8(__m256i x, int n) {
    return _mm256_or_si256(_mm256_srli_epi32(x, n), _mm256_slli_epi32(x, 32 - n));
}

static inline void compress_1block_iv_x8_avx2(const __m256i iv[8], const __m256i w_in[16], __m256i out[8]) {
    __m256i w[16];
    for (int i = 0; i < 16; i++) w[i] = w_in[i];
    __m256i a = iv[0], b = iv[1], c = iv[2], d = iv[3];
    __m256i e = iv[4], f = iv[5], g = iv[6], h = iv[7];

    auto round = [&](int i, __m256i wi) {
        __m256i S1 = _mm256_xor_si256(rotr32_x8(e, 6), _mm256_xor_si256(rotr32_x8(e, 11), rotr32_x8(e, 25)));
        __m256i ch = _mm256_xor_si256(_mm256_and_si256(e, f), _mm256_andnot_si256(e, g));
        __m256i t1 = _mm256_add_epi32(_mm256_add_epi32(h, S1), _mm256_add_epi32(ch, _mm256_add_epi32(_mm256_set1_epi32((int)K[i]), wi)));
        __m256i S0 = _mm256_xor_si256(rotr32_x8(a, 2), _mm256_xor_si256(rotr32_x8(a, 13), rotr32_x8(a, 22)));
        __m256i maj = _mm256_xor_si256(_mm256_and_si256(a, b), _mm256_xor_si256(_mm256_and_si256(a, c), _mm256_and_si256(b, c)));
        __m256i t2 = _mm256_add_epi32(S0, maj);
        h = g; g = f; f = e; e = _mm256_add_epi32(d, t1);
        d = c; c = b; b = a; a = _mm256_add_epi32(t1, t2);
    };
    for (int i = 0; i < 16; i++) round(i, w[i]);
    for (int i = 16; i < 64; i++) {
        __m256i w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
        __m256i s0 = _mm256_xor_si256(rotr32_x8(w15, 7), _mm256_xor_si256(rotr32_x8(w15, 18), _mm256_srli_epi32(w15, 3)));
        __m256i s1 = _mm256_xor_si256(rotr32_x8(w2, 17), _mm256_xor_si256(rotr32_x8(w2, 19), _mm256_srli_epi32(w2, 10)));
        __m256i wi = _mm256_add_epi32(_mm256_add_epi32(w[i & 15], s0), _mm256_add_epi32(w[(i - 7) & 15], s1));
        w[i & 15] = wi;
        round(i, wi);
    }
    out[0] = _mm256_add_epi32(a, iv[0]); out[1] = _mm256_add_epi32(b, iv[1]);
    out[2] = _mm256_add_epi32(c, iv[2]); out[3] = _mm256_add_epi32(d, iv[3]);
    out[4] = _mm256_add_epi32(e, iv[4]); out[5] = _mm256_add_epi32(f, iv[5]);
    out[6] = _mm256_add_epi32(g, iv[6]); out[7] = _mm256_add_epi32(h, iv[7]);
}
#endif

/* ============================ AVX-512 16-Way with Per-Lane IV_g (vpternlogd + vprord) ============================ */
#ifdef __AVX512F__
static inline void compress_1block_iv_x16_avx512(const __m512i iv[8], const __m512i w_in[16], __m512i out[8]) {
    __m512i w[16];
    for (int i = 0; i < 16; i++) w[i] = w_in[i];
    __m512i a = iv[0], b = iv[1], c = iv[2], d = iv[3];
    __m512i e = iv[4], f = iv[5], g = iv[6], h = iv[7];

    auto round = [&](int i, __m512i wi) {
        __m512i S1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(e, 6), _mm512_ror_epi32(e, 11), _mm512_ror_epi32(e, 25), 0x96);
        __m512i ch = _mm512_ternarylogic_epi32(e, f, g, 0xCA);
        __m512i t1 = _mm512_add_epi32(_mm512_add_epi32(h, S1), _mm512_add_epi32(ch, _mm512_add_epi32(_mm512_set1_epi32((int)K[i]), wi)));
        __m512i S0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(a, 2), _mm512_ror_epi32(a, 13), _mm512_ror_epi32(a, 22), 0x96);
        __m512i maj = _mm512_ternarylogic_epi32(a, b, c, 0xE8);
        __m512i t2 = _mm512_add_epi32(S0, maj);
        h = g; g = f; f = e; e = _mm512_add_epi32(d, t1);
        d = c; c = b; b = a; a = _mm512_add_epi32(t1, t2);
    };
    for (int i = 0; i < 16; i++) round(i, w[i]);
    for (int i = 16; i < 64; i++) {
        __m512i w15 = w[(i - 15) & 15], w2 = w[(i - 2) & 15];
        __m512i s0 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w15, 7), _mm512_ror_epi32(w15, 18), _mm512_srli_epi32(w15, 3), 0x96);
        __m512i s1 = _mm512_ternarylogic_epi32(_mm512_ror_epi32(w2, 17), _mm512_ror_epi32(w2, 19), _mm512_srli_epi32(w2, 10), 0x96);
        __m512i wi = _mm512_add_epi32(_mm512_add_epi32(w[i & 15], s0), _mm512_add_epi32(w[(i - 7) & 15], s1));
        w[i & 15] = wi;
        round(i, wi);
    }
    out[0] = _mm512_add_epi32(a, iv[0]); out[1] = _mm512_add_epi32(b, iv[1]);
    out[2] = _mm512_add_epi32(c, iv[2]); out[3] = _mm512_add_epi32(d, iv[3]);
    out[4] = _mm512_add_epi32(e, iv[4]); out[5] = _mm512_add_epi32(f, iv[5]);
    out[6] = _mm512_add_epi32(g, iv[6]); out[7] = _mm512_add_epi32(h, iv[7]);
}
#endif

/* ============================ SHA-NI 2-Way Interleaved with Per-Lane IV_g ============================ */
#if defined(__SHA__) && defined(__SSE4_1__)
static inline void compress_1block_iv_x2_shani(
    const uint32_t ivA[8], const uint32_t wA[16], uint32_t outA[8],
    const uint32_t ivB[8], const uint32_t wB[16], uint32_t outB[8]
) {
    const __m128i ABEF_A = _mm_set_epi32((int)ivA[0], (int)ivA[1], (int)ivA[4], (int)ivA[5]);
    const __m128i CDGH_A = _mm_set_epi32((int)ivA[2], (int)ivA[3], (int)ivA[6], (int)ivA[7]);
    const __m128i ABEF_B = _mm_set_epi32((int)ivB[0], (int)ivB[1], (int)ivB[4], (int)ivB[5]);
    const __m128i CDGH_B = _mm_set_epi32((int)ivB[2], (int)ivB[3], (int)ivB[6], (int)ivB[7]);

    __m128i s0A = ABEF_A, s1A = CDGH_A;
    __m128i s0B = ABEF_B, s1B = CDGH_B;

    __m128i m0A = _mm_loadu_si128((const __m128i *)(wA + 0));
    __m128i m1A = _mm_loadu_si128((const __m128i *)(wA + 4));
    __m128i m2A = _mm_loadu_si128((const __m128i *)(wA + 8));
    __m128i m3A = _mm_loadu_si128((const __m128i *)(wA + 12));

    __m128i m0B = _mm_loadu_si128((const __m128i *)(wB + 0));
    __m128i m1B = _mm_loadu_si128((const __m128i *)(wB + 4));
    __m128i m2B = _mm_loadu_si128((const __m128i *)(wB + 8));
    __m128i m3B = _mm_loadu_si128((const __m128i *)(wB + 12));

    auto do4 = [&](__m128i w4A, __m128i w4B, int k_off) {
        __m128i kv = _mm_loadu_si128((const __m128i *)(K + k_off));
        __m128i tA = _mm_add_epi32(w4A, kv);
        __m128i tB = _mm_add_epi32(w4B, kv);
        s1A = _mm_sha256rnds2_epu32(s1A, s0A, tA);
        s1B = _mm_sha256rnds2_epu32(s1B, s0B, tB);
        tA  = _mm_shuffle_epi32(tA, 0x0E);
        tB  = _mm_shuffle_epi32(tB, 0x0E);
        s0A = _mm_sha256rnds2_epu32(s0A, s1A, tA);
        s0B = _mm_sha256rnds2_epu32(s0B, s1B, tB);
    };
    auto step_sched = [](__m128i &a, __m128i b, __m128i c, __m128i d) {
        a = _mm_sha256msg1_epu32(a, b);
        a = _mm_add_epi32(a, _mm_alignr_epi8(d, c, 4));
        a = _mm_sha256msg2_epu32(a, d);
    };

    do4(m0A, m0B, 0); do4(m1A, m1B, 4); do4(m2A, m2B, 8); do4(m3A, m3B, 12);
    for (int r = 16; r < 64; r += 16) {
        step_sched(m0A, m1A, m2A, m3A); step_sched(m0B, m1B, m2B, m3B); do4(m0A, m0B, r + 0);
        step_sched(m1A, m2A, m3A, m0A); step_sched(m1B, m2B, m3B, m0B); do4(m1A, m1B, r + 4);
        step_sched(m2A, m3A, m0A, m1A); step_sched(m2B, m3B, m0B, m1B); do4(m2A, m2B, r + 8);
        step_sched(m3A, m0A, m1A, m2A); step_sched(m3B, m0B, m1B, m2B); do4(m3A, m3B, r + 12);
    }

    s0A = _mm_add_epi32(s0A, ABEF_A); s1A = _mm_add_epi32(s1A, CDGH_A);
    s0B = _mm_add_epi32(s0B, ABEF_B); s1B = _mm_add_epi32(s1B, CDGH_B);
    alignas(16) uint32_t a0[4], a1[4], b0[4], b1[4];
    _mm_store_si128((__m128i *)a0, s0A); _mm_store_si128((__m128i *)a1, s1A);
    _mm_store_si128((__m128i *)b0, s0B); _mm_store_si128((__m128i *)b1, s1B);
    outA[0] = a0[3]; outA[1] = a0[2]; outA[2] = a1[3]; outA[3] = a1[2];
    outA[4] = a0[1]; outA[5] = a0[0]; outA[6] = a1[1]; outA[7] = a1[0];
    outB[0] = b0[3]; outB[1] = b0[2]; outB[2] = b1[3]; outB[3] = b1[2];
    outB[4] = b0[1]; outB[5] = b0[0]; outB[6] = b1[1]; outB[7] = b1[0];
}
#endif

/* ============================ Unified 128-bit Chain Job Evaluator (Prefix IV_g) ============================ */
struct ChainJob128 {
    const uint32_t *iv_g; /* pointer to 8-word precomputed IV_g (shared by all chains in a sig!) */
    uint32_t chain_hi;    /* (chain_idx << 16) */
    uint32_t cur_step;
    uint32_t rem_steps;
    uint32_t node_w[4];   /* 128-bit node */
    uint32_t orig_idx;
};

static inline void sort_jobs_desc(ChainJob128 *jobs, int n_jobs) {
    if (n_jobs <= 64) {
        for (int i = 1; i < n_jobs; i++) {
            ChainJob128 key = jobs[i];
            int j = i - 1;
            while (j >= 0 && jobs[j].rem_steps < key.rem_steps) { jobs[j + 1] = jobs[j]; j--; }
            jobs[j + 1] = key;
        }
    }
}

/* Second-block padding for 84-byte message (64B context + 20B step payload = 672 bits):
 *   w[0]    = (chain_idx << 16) | step_idx
 *   w[1..4] = node_w[0..3]
 *   w[5]    = 0x80000000u
 *   w[6..14]= 0
 *   w[15]   = 672u */
static constexpr uint32_t STEP_MSG_BITS = 672u;

#ifdef __AVX2__
static inline void eval_chains_iv_avx2(ChainJob128 *jobs, int n_jobs) {
    if (n_jobs <= 0) return;
    sort_jobs_desc(jobs, n_jobs);

    int active[8], next_job = 0, n_active = 0;
    alignas(32) uint32_t iv_l[8][8] = {{0}};
    alignas(32) uint32_t ch[8] = {0}, st[8] = {0};
    alignas(32) uint32_t nw[4][8] = {{0}};
    uint32_t rem[8] = {0};

    auto load_lane = [&](int lane, int idx) {
        active[lane] = idx;
        const ChainJob128 &jb = jobs[idx];
        for (int k = 0; k < 8; k++) iv_l[k][lane] = jb.iv_g[k];
        ch[lane] = jb.chain_hi; st[lane] = jb.cur_step; rem[lane] = jb.rem_steps;
        for (int k = 0; k < 4; k++) nw[k][lane] = jb.node_w[k];
    };
    for (int lane = 0; lane < 8; lane++) {
        active[lane] = -1;
        while (next_job < n_jobs && jobs[next_job].rem_steps == 0) next_job++;
        if (next_job < n_jobs) { load_lane(lane, next_job++); n_active++; }
    }

    __m256i v_pad = _mm256_set1_epi32((int)0x80000000u), v_zero = _mm256_setzero_si256();
    __m256i v_len = _mm256_set1_epi32((int)STEP_MSG_BITS), v_one = _mm256_set1_epi32(1), v_mask = _mm256_set1_epi32(0xFFFF);

    while (n_active > 0) {
        uint32_t burst = 0xFFFFFFFFu;
        for (int l = 0; l < 8; l++) if (active[l] >= 0 && rem[l] < burst) burst = rem[l];

        __m256i viv[8], w[16];
        for (int k = 0; k < 8; k++) viv[k] = _mm256_load_si256((const __m256i *)iv_l[k]);
        __m256i v_ch = _mm256_load_si256((const __m256i *)ch);
        __m256i v_st = _mm256_load_si256((const __m256i *)st);
        for (int k = 0; k < 4; k++) w[1 + k] = _mm256_load_si256((const __m256i *)nw[k]);
        w[5] = v_pad;
        for (int k = 6; k < 15; k++) w[k] = v_zero;
        w[15] = v_len;

        for (uint32_t b = 0; b < burst; b++) {
            w[0] = _mm256_or_si256(v_ch, _mm256_and_si256(v_st, v_mask));
            __m256i out[8];
            compress_1block_iv_x8_avx2(viv, w, out);
            for (int k = 0; k < 4; k++) w[1 + k] = out[k];
            v_st = _mm256_add_epi32(v_st, v_one);
        }
        _mm256_store_si256((__m256i *)st, v_st);
        for (int k = 0; k < 4; k++) _mm256_store_si256((__m256i *)nw[k], w[1 + k]);

        for (int l = 0; l < 8; l++) {
            if (active[l] >= 0) {
                rem[l] -= burst;
                if (rem[l] == 0) {
                    ChainJob128 &jb = jobs[active[l]];
                    for (int k = 0; k < 4; k++) jb.node_w[k] = nw[k][l];
                    jb.cur_step = st[l]; jb.rem_steps = 0;
                    active[l] = -1; n_active--;
                    while (next_job < n_jobs && jobs[next_job].rem_steps == 0) next_job++;
                    if (next_job < n_jobs) { load_lane(l, next_job++); n_active++; }
                }
            }
        }
    }
}
#endif

#ifdef __AVX512F__
static inline void eval_chains_iv_avx512(ChainJob128 *jobs, int n_jobs) {
    if (n_jobs <= 0) return;
    sort_jobs_desc(jobs, n_jobs);

    int active[16], next_job = 0, n_active = 0;
    alignas(64) uint32_t iv_l[8][16] = {{0}};
    alignas(64) uint32_t ch[16] = {0}, st[16] = {0};
    alignas(64) uint32_t nw[4][16] = {{0}};
    uint32_t rem[16] = {0};

    auto load_lane = [&](int lane, int idx) {
        active[lane] = idx;
        const ChainJob128 &jb = jobs[idx];
        for (int k = 0; k < 8; k++) iv_l[k][lane] = jb.iv_g[k];
        ch[lane] = jb.chain_hi; st[lane] = jb.cur_step; rem[lane] = jb.rem_steps;
        for (int k = 0; k < 4; k++) nw[k][lane] = jb.node_w[k];
    };
    for (int lane = 0; lane < 16; lane++) {
        active[lane] = -1;
        while (next_job < n_jobs && jobs[next_job].rem_steps == 0) next_job++;
        if (next_job < n_jobs) { load_lane(lane, next_job++); n_active++; }
    }

    __m512i v_pad = _mm512_set1_epi32((int)0x80000000u), v_zero = _mm512_setzero_si512();
    __m512i v_len = _mm512_set1_epi32((int)STEP_MSG_BITS), v_one = _mm512_set1_epi32(1), v_mask = _mm512_set1_epi32(0xFFFF);

    while (n_active > 0) {
        uint32_t burst = 0xFFFFFFFFu;
        for (int l = 0; l < 16; l++) if (active[l] >= 0 && rem[l] < burst) burst = rem[l];

        __m512i viv[8], w[16];
        for (int k = 0; k < 8; k++) viv[k] = _mm512_load_si512((const __m512i *)iv_l[k]);
        __m512i v_ch = _mm512_load_si512((const __m512i *)ch);
        __m512i v_st = _mm512_load_si512((const __m512i *)st);
        for (int k = 0; k < 4; k++) w[1 + k] = _mm512_load_si512((const __m512i *)nw[k]);
        w[5] = v_pad;
        for (int k = 6; k < 15; k++) w[k] = v_zero;
        w[15] = v_len;

        for (uint32_t b = 0; b < burst; b++) {
            w[0] = _mm512_or_si512(v_ch, _mm512_and_si512(v_st, v_mask));
            __m512i out[8];
            compress_1block_iv_x16_avx512(viv, w, out);
            for (int k = 0; k < 4; k++) w[1 + k] = out[k];
            v_st = _mm512_add_epi32(v_st, v_one);
        }
        _mm512_store_si512((__m512i *)st, v_st);
        for (int k = 0; k < 4; k++) _mm512_store_si512((__m512i *)nw[k], w[1 + k]);

        for (int l = 0; l < 16; l++) {
            if (active[l] >= 0) {
                rem[l] -= burst;
                if (rem[l] == 0) {
                    ChainJob128 &jb = jobs[active[l]];
                    for (int k = 0; k < 4; k++) jb.node_w[k] = nw[k][l];
                    jb.cur_step = st[l]; jb.rem_steps = 0;
                    active[l] = -1; n_active--;
                    while (next_job < n_jobs && jobs[next_job].rem_steps == 0) next_job++;
                    if (next_job < n_jobs) { load_lane(l, next_job++); n_active++; }
                }
            }
        }
    }
}
#endif

#if defined(__SHA__) && defined(__SSE4_1__)
static inline void eval_chains_iv_shani(ChainJob128 *jobs, int n_jobs) {
    if (n_jobs <= 0) return;
    sort_jobs_desc(jobs, n_jobs);

    int act[2] = {-1, -1}, next_job = 0, n_active = 0;
    const uint32_t *ivp[2] = {STD_IV, STD_IV};
    alignas(16) uint32_t w[2][16] = {{0}};
    uint32_t ch[2] = {0}, st[2] = {0}, rem[2] = {0};

    auto load_lane = [&](int l, int idx) {
        act[l] = idx;
        const ChainJob128 &jb = jobs[idx];
        ivp[l] = jb.iv_g;
        ch[l] = jb.chain_hi; st[l] = jb.cur_step; rem[l] = jb.rem_steps;
        for (int k = 0; k < 4; k++) w[l][1 + k] = jb.node_w[k];
        w[l][5] = 0x80000000u;
        for (int k = 6; k < 15; k++) w[l][k] = 0u;
        w[l][15] = STEP_MSG_BITS;
    };
    for (int l = 0; l < 2; l++) {
        while (next_job < n_jobs && jobs[next_job].rem_steps == 0) next_job++;
        if (next_job < n_jobs) { load_lane(l, next_job++); n_active++; }
    }

    while (n_active > 0) {
        uint32_t burst = 0xFFFFFFFFu;
        for (int l = 0; l < 2; l++) if (act[l] >= 0 && rem[l] < burst) burst = rem[l];
        for (uint32_t b = 0; b < burst; b++) {
            w[0][0] = ch[0] | (st[0] & 0xFFFFu);
            w[1][0] = ch[1] | (st[1] & 0xFFFFu);
            uint32_t o0[8], o1[8];
            compress_1block_iv_x2_shani(ivp[0], w[0], o0, ivp[1], w[1], o1);
            for (int k = 0; k < 4; k++) { w[0][1 + k] = o0[k]; w[1][1 + k] = o1[k]; }
            st[0]++; st[1]++;
        }
        for (int l = 0; l < 2; l++) {
            if (act[l] >= 0) {
                rem[l] -= burst;
                if (rem[l] == 0) {
                    ChainJob128 &jb = jobs[act[l]];
                    for (int k = 0; k < 4; k++) jb.node_w[k] = w[l][1 + k];
                    jb.cur_step = st[l]; jb.rem_steps = 0;
                    act[l] = -1; n_active--;
                    while (next_job < n_jobs && jobs[next_job].rem_steps == 0) next_job++;
                    if (next_job < n_jobs) { load_lane(l, next_job++); n_active++; }
                }
            }
        }
    }
}
#endif

static inline SimdBackend g_active_backend =
#if defined(__SHA__) && defined(__SSE4_1__)
    SimdBackend::SHANI;
#elif defined(__AVX512F__)
    SimdBackend::AVX512;
#elif defined(__AVX2__)
    SimdBackend::AVX2;
#else
    SimdBackend::SCALAR;
#endif

static inline const char *backend_name(SimdBackend b) {
    switch (b) {
        case SimdBackend::SHANI:  return "SHA-NI (2-way interleaved, IV_g)";
        case SimdBackend::AVX512: return "AVX-512 (16-way vpternlogd, IV_g)";
        case SimdBackend::AVX2:   return "AVX2 (8-way, IV_g)";
        default:                  return "Scalar (1-way, IV_g)";
    }
}

static inline void eval_chains_iv_dispatch(ChainJob128 *jobs, int n_jobs) {
#if defined(__SHA__) && defined(__SSE4_1__)
    if (g_active_backend == SimdBackend::SHANI) { eval_chains_iv_shani(jobs, n_jobs); return; }
#endif
#ifdef __AVX512F__
    if (g_active_backend == SimdBackend::AVX512) { eval_chains_iv_avx512(jobs, n_jobs); return; }
#endif
#ifdef __AVX2__
    if (g_active_backend == SimdBackend::AVX2) { eval_chains_iv_avx2(jobs, n_jobs); return; }
#endif
    for (int i = 0; i < n_jobs; i++) {
        uint32_t w[16] = {0};
        for (int k = 0; k < 4; k++) w[1 + k] = jobs[i].node_w[k];
        w[5] = 0x80000000u; w[15] = STEP_MSG_BITS;
        for (uint32_t s = 0; s < jobs[i].rem_steps; s++) {
            w[0] = jobs[i].chain_hi | ((jobs[i].cur_step + s) & 0xFFFFu);
            uint32_t out[8];
            compress_1block_iv_scalar(jobs[i].iv_g, w, out);
            for (int k = 0; k < 4; k++) w[1 + k] = out[k];
        }
        for (int k = 0; k < 4; k++) jobs[i].node_w[k] = w[1 + k];
        jobs[i].cur_step += jobs[i].rem_steps;
        jobs[i].rem_steps = 0;
    }
}

} // namespace mithril_rotwots_sha256
