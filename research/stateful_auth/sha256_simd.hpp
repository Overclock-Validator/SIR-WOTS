#pragma once
/*
 * Mithril Stateful Auth — Fixed-1-Block Hardware-Accelerated SHA-256 Kernels
 * Backends (all bit-exact vs OpenSSL SHA256):
 *   1. Scalar 1-way SHA-256 fixed 64-byte block compression
 *   2. 8-way AVX2 SIMD SHA-256 (8 independent 64-byte blocks in parallel)
 *   3. 16-way AVX-512 SIMD SHA-256 (vpternlogd + vprord, 16 blocks in parallel — Zen 5 / Ice Lake+)
 *   4. 2-way interleaved SHA-NI (hardware SHA-256 instructions — Zen 5 / Zen 4 / Ice Lake+)
 */

#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace mithril_sha256 {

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

static constexpr uint32_t IV[8] = {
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

/* ============================ 1. Scalar 1-Block SHA-256 ============================ */
static inline void compress_1block_scalar(const uint32_t w_in[16], uint32_t out_state[8]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) w[i] = w_in[i];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = IV[0], b = IV[1], c = IV[2], d = IV[3];
    uint32_t e = IV[4], f = IV[5], g = IV[6], h = IV[7];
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
    out_state[0] = IV[0] + a; out_state[1] = IV[1] + b;
    out_state[2] = IV[2] + c; out_state[3] = IV[3] + d;
    out_state[4] = IV[4] + e; out_state[5] = IV[5] + f;
    out_state[6] = IV[6] + g; out_state[7] = IV[7] + h;
}

/* Standard multi-block SHA-256 (for variable-length messages & pubkey hashing) */
static inline void hash_bytes_scalar(const uint8_t *msg, size_t len, uint8_t out[32]) {
    uint32_t st[8];
    for (int i = 0; i < 8; i++) st[i] = IV[i];
    auto compress_blk = [&](const uint8_t *b) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) w[i] = load_be32(b + 4 * i);
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = st[0], bb = st[1], c = st[2], d = st[3];
        uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = bb; bb = a; a = t1 + t2;
        }
        st[0] += a; st[1] += bb; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f;  st[6] += g; st[7] += h;
    };
    size_t off = 0;
    while (len - off >= 64) { compress_blk(msg + off); off += 64; }
    uint8_t tail[128];
    std::memset(tail, 0, sizeof(tail));
    size_t rem = len - off;
    if (rem) std::memcpy(tail, msg + off, rem);
    tail[rem] = 0x80u;
    size_t total_blk = (rem < 56) ? 64 : 128;
    uint64_t bitlen = (uint64_t)len * 8ULL;
    store_be32(tail + total_blk - 8, (uint32_t)(bitlen >> 32));
    store_be32(tail + total_blk - 4, (uint32_t)(bitlen & 0xffffffffu));
    compress_blk(tail);
    if (total_blk == 128) compress_blk(tail + 64);
    for (int i = 0; i < 8; i++) store_be32(out + 4 * i, st[i]);
}

/* ============================ 2. 8-Way AVX2 SHA-256 ============================ */
#ifdef __AVX2__
static inline __m256i rotr32_x8(__m256i x, int n) {
    return _mm256_or_si256(_mm256_srli_epi32(x, n), _mm256_slli_epi32(x, 32 - n));
}

static inline void compress_1block_x8_avx2(const __m256i w_in[16], __m256i out[8]) {
    __m256i w[16];
    for (int i = 0; i < 16; i++) w[i] = w_in[i];
    __m256i a = _mm256_set1_epi32((int)IV[0]), b = _mm256_set1_epi32((int)IV[1]);
    __m256i c = _mm256_set1_epi32((int)IV[2]), d = _mm256_set1_epi32((int)IV[3]);
    __m256i e = _mm256_set1_epi32((int)IV[4]), f = _mm256_set1_epi32((int)IV[5]);
    __m256i g = _mm256_set1_epi32((int)IV[6]), h = _mm256_set1_epi32((int)IV[7]);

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
    out[0] = _mm256_add_epi32(a, _mm256_set1_epi32((int)IV[0]));
    out[1] = _mm256_add_epi32(b, _mm256_set1_epi32((int)IV[1]));
    out[2] = _mm256_add_epi32(c, _mm256_set1_epi32((int)IV[2]));
    out[3] = _mm256_add_epi32(d, _mm256_set1_epi32((int)IV[3]));
    out[4] = _mm256_add_epi32(e, _mm256_set1_epi32((int)IV[4]));
    out[5] = _mm256_add_epi32(f, _mm256_set1_epi32((int)IV[5]));
    out[6] = _mm256_add_epi32(g, _mm256_set1_epi32((int)IV[6]));
    out[7] = _mm256_add_epi32(h, _mm256_set1_epi32((int)IV[7]));
}
#endif

/* ============================ 3. 16-Way AVX-512 SHA-256 (vpternlogd + vprord) ============================ */
#ifdef __AVX512F__
static inline void compress_1block_x16_avx512(const __m512i w_in[16], __m512i out[8]) {
    __m512i w[16];
    for (int i = 0; i < 16; i++) w[i] = w_in[i];
    __m512i a = _mm512_set1_epi32((int)IV[0]), b = _mm512_set1_epi32((int)IV[1]);
    __m512i c = _mm512_set1_epi32((int)IV[2]), d = _mm512_set1_epi32((int)IV[3]);
    __m512i e = _mm512_set1_epi32((int)IV[4]), f = _mm512_set1_epi32((int)IV[5]);
    __m512i g = _mm512_set1_epi32((int)IV[6]), h = _mm512_set1_epi32((int)IV[7]);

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
    out[0] = _mm512_add_epi32(a, _mm512_set1_epi32((int)IV[0]));
    out[1] = _mm512_add_epi32(b, _mm512_set1_epi32((int)IV[1]));
    out[2] = _mm512_add_epi32(c, _mm512_set1_epi32((int)IV[2]));
    out[3] = _mm512_add_epi32(d, _mm512_set1_epi32((int)IV[3]));
    out[4] = _mm512_add_epi32(e, _mm512_set1_epi32((int)IV[4]));
    out[5] = _mm512_add_epi32(f, _mm512_set1_epi32((int)IV[5]));
    out[6] = _mm512_add_epi32(g, _mm512_set1_epi32((int)IV[6]));
    out[7] = _mm512_add_epi32(h, _mm512_set1_epi32((int)IV[7]));
}
#endif

/* ============================ 4. 2-Way Interleaved SHA-NI (Zen 5 / Zen 4 / Ice Lake+) ============================ */
#if defined(__SHA__) && defined(__SSE4_1__)
static inline void compress_1block_x2_shani(
    const uint32_t wA[16], uint32_t outA[8],
    const uint32_t wB[16], uint32_t outB[8]
) {
    const __m128i ABEF_INIT = _mm_set_epi32((int)IV[0], (int)IV[1], (int)IV[4], (int)IV[5]);
    const __m128i CDGH_INIT = _mm_set_epi32((int)IV[2], (int)IV[3], (int)IV[6], (int)IV[7]);

    __m128i s0A = ABEF_INIT, s1A = CDGH_INIT;
    __m128i s0B = ABEF_INIT, s1B = CDGH_INIT;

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

    /* Rounds 0..15 */
    do4(m0A, m0B, 0);
    do4(m1A, m1B, 4);
    do4(m2A, m2B, 8);
    do4(m3A, m3B, 12);

    /* Rounds 16..63 (3 groups of 16 rounds) */
    for (int r = 16; r < 64; r += 16) {
        step_sched(m0A, m1A, m2A, m3A); step_sched(m0B, m1B, m2B, m3B); do4(m0A, m0B, r + 0);
        step_sched(m1A, m2A, m3A, m0A); step_sched(m1B, m2B, m3B, m0B); do4(m1A, m1B, r + 4);
        step_sched(m2A, m3A, m0A, m1A); step_sched(m2B, m3B, m0B, m1B); do4(m2A, m2B, r + 8);
        step_sched(m3A, m0A, m1A, m2A); step_sched(m3B, m0B, m1B, m2B); do4(m3A, m3B, r + 12);
    }

    s0A = _mm_add_epi32(s0A, ABEF_INIT); s1A = _mm_add_epi32(s1A, CDGH_INIT);
    s0B = _mm_add_epi32(s0B, ABEF_INIT); s1B = _mm_add_epi32(s1B, CDGH_INIT);

    /* Unpack [A, B, E, F] and [C, D, G, H] into out[0..7] */
    alignas(16) uint32_t a0[4], a1[4], b0[4], b1[4];
    _mm_store_si128((__m128i *)a0, s0A); _mm_store_si128((__m128i *)a1, s1A);
    _mm_store_si128((__m128i *)b0, s0B); _mm_store_si128((__m128i *)b1, s1B);
    outA[0] = a0[3]; outA[1] = a0[2]; outA[2] = a1[3]; outA[3] = a1[2];
    outA[4] = a0[1]; outA[5] = a0[0]; outA[6] = a1[1]; outA[7] = a1[0];
    outB[0] = b0[3]; outB[1] = b0[2]; outB[2] = b1[3]; outB[3] = b1[2];
    outB[4] = b0[1]; outB[5] = b0[0]; outB[6] = b1[1]; outB[7] = b1[0];
}
#endif

/* ============================ Tweakable Chain Evaluator (Unified Dispatch) ============================ */
static inline void step_chain_scalar(
    const uint32_t seed_w[3],
    uint32_t lane_chain,
    uint32_t epoch_hi,
    uint32_t start_step,
    uint32_t n_steps,
    uint32_t node_w[8],
    int node_words
) {
    uint32_t w[16] = {0};
    w[0] = seed_w[0]; w[1] = seed_w[1]; w[2] = seed_w[2];
    w[3] = lane_chain;
    w[13] = 0x80000000u;
    w[14] = 0u;
    w[15] = 416u;
    for (uint32_t s = 0; s < n_steps; s++) {
        w[4] = epoch_hi | ((start_step + s) & 0xFFFFu);
        for (int j = 0; j < node_words; j++) w[5 + j] = node_w[j];
        for (int j = node_words; j < 8; j++) w[5 + j] = 0u;
        uint32_t out[8];
        compress_1block_scalar(w, out);
        for (int j = 0; j < node_words; j++) node_w[j] = out[j];
    }
}

struct ChainJob {
    uint32_t seed_w[3];
    uint32_t lane_chain;
    uint32_t epoch_hi;
    uint32_t cur_step;
    uint32_t rem_steps;
    uint32_t node_w[8];
    uint32_t orig_idx;
};

static inline void sort_jobs_small(ChainJob *jobs, int n_jobs) {
    if (n_jobs <= 64) {
        for (int i = 1; i < n_jobs; i++) {
            ChainJob key = jobs[i];
            int j = i - 1;
            while (j >= 0 && jobs[j].rem_steps < key.rem_steps) { jobs[j + 1] = jobs[j]; j--; }
            jobs[j + 1] = key;
        }
    }
}

#ifdef __AVX2__
static inline void eval_chains_avx2_longest_first(ChainJob *jobs, int n_jobs, int node_words) {
    if (n_jobs <= 0) return;
    sort_jobs_small(jobs, n_jobs);

    int active[8], next_job = 0, n_active = 0;
    alignas(32) uint32_t s0[8]={0}, s1[8]={0}, s2[8]={0}, lc[8]={0}, ep[8]={0}, st[8]={0};
    alignas(32) uint32_t nw[8][8] = {{0}};
    uint32_t rem[8] = {0};

    auto load_lane = [&](int lane, int job_idx) {
        active[lane] = job_idx;
        const ChainJob &jb = jobs[job_idx];
        s0[lane] = jb.seed_w[0]; s1[lane] = jb.seed_w[1]; s2[lane] = jb.seed_w[2];
        lc[lane] = jb.lane_chain; ep[lane] = jb.epoch_hi; st[lane] = jb.cur_step; rem[lane] = jb.rem_steps;
        for (int k = 0; k < node_words; k++) nw[k][lane] = jb.node_w[k];
    };

    for (int lane = 0; lane < 8; lane++) {
        active[lane] = -1;
        while (next_job < n_jobs && jobs[next_job].rem_steps == 0) next_job++;
        if (next_job < n_jobs) { load_lane(lane, next_job++); n_active++; }
    }

    __m256i v_pad = _mm256_set1_epi32((int)0x80000000u), v_zero = _mm256_setzero_si256(), v_len = _mm256_set1_epi32(416);
    __m256i v_one = _mm256_set1_epi32(1), v_mask = _mm256_set1_epi32(0xFFFF);

    while (n_active > 0) {
        uint32_t burst = 0xFFFFFFFFu;
        for (int lane = 0; lane < 8; lane++) if (active[lane] >= 0 && rem[lane] < burst) burst = rem[lane];

        __m256i w[16];
        w[0] = _mm256_load_si256((const __m256i *)s0);
        w[1] = _mm256_load_si256((const __m256i *)s1);
        w[2] = _mm256_load_si256((const __m256i *)s2);
        w[3] = _mm256_load_si256((const __m256i *)lc);
        __m256i v_ep = _mm256_load_si256((const __m256i *)ep);
        __m256i v_st = _mm256_load_si256((const __m256i *)st);
        for (int k = 0; k < node_words; k++) w[5 + k] = _mm256_load_si256((const __m256i *)nw[k]);
        for (int k = node_words; k < 8; k++) w[5 + k] = v_zero;
        w[13] = v_pad; w[14] = v_zero; w[15] = v_len;

        for (uint32_t b = 0; b < burst; b++) {
            w[4] = _mm256_or_si256(v_ep, _mm256_and_si256(v_st, v_mask));
            __m256i out[8];
            compress_1block_x8_avx2(w, out);
            for (int k = 0; k < node_words; k++) w[5 + k] = out[k];
            v_st = _mm256_add_epi32(v_st, v_one);
        }
        _mm256_store_si256((__m256i *)st, v_st);
        for (int k = 0; k < node_words; k++) _mm256_store_si256((__m256i *)nw[k], w[5 + k]);

        for (int lane = 0; lane < 8; lane++) {
            if (active[lane] >= 0) {
                rem[lane] -= burst;
                if (rem[lane] == 0) {
                    ChainJob &jb = jobs[active[lane]];
                    for (int k = 0; k < node_words; k++) jb.node_w[k] = nw[k][lane];
                    jb.cur_step = st[lane]; jb.rem_steps = 0;
                    active[lane] = -1; n_active--;
                    while (next_job < n_jobs && jobs[next_job].rem_steps == 0) next_job++;
                    if (next_job < n_jobs) { load_lane(lane, next_job++); n_active++; }
                }
            }
        }
    }
}
#endif

#ifdef __AVX512F__
static inline void eval_chains_avx512_longest_first(ChainJob *jobs, int n_jobs, int node_words) {
    if (n_jobs <= 0) return;
    sort_jobs_small(jobs, n_jobs);

    int active[16], next_job = 0, n_active = 0;
    alignas(64) uint32_t s0[16]={0}, s1[16]={0}, s2[16]={0}, lc[16]={0}, ep[16]={0}, st[16]={0};
    alignas(64) uint32_t nw[8][16] = {{0}};
    uint32_t rem[16] = {0};

    auto load_lane = [&](int lane, int job_idx) {
        active[lane] = job_idx;
        const ChainJob &jb = jobs[job_idx];
        s0[lane] = jb.seed_w[0]; s1[lane] = jb.seed_w[1]; s2[lane] = jb.seed_w[2];
        lc[lane] = jb.lane_chain; ep[lane] = jb.epoch_hi; st[lane] = jb.cur_step; rem[lane] = jb.rem_steps;
        for (int k = 0; k < node_words; k++) nw[k][lane] = jb.node_w[k];
    };

    for (int lane = 0; lane < 16; lane++) {
        active[lane] = -1;
        while (next_job < n_jobs && jobs[next_job].rem_steps == 0) next_job++;
        if (next_job < n_jobs) { load_lane(lane, next_job++); n_active++; }
    }

    __m512i v_pad = _mm512_set1_epi32((int)0x80000000u), v_zero = _mm512_setzero_si512(), v_len = _mm512_set1_epi32(416);
    __m512i v_one = _mm512_set1_epi32(1), v_mask = _mm512_set1_epi32(0xFFFF);

    while (n_active > 0) {
        uint32_t burst = 0xFFFFFFFFu;
        for (int lane = 0; lane < 16; lane++) if (active[lane] >= 0 && rem[lane] < burst) burst = rem[lane];

        __m512i w[16];
        w[0] = _mm512_load_si512((const __m512i *)s0);
        w[1] = _mm512_load_si512((const __m512i *)s1);
        w[2] = _mm512_load_si512((const __m512i *)s2);
        w[3] = _mm512_load_si512((const __m512i *)lc);
        __m512i v_ep = _mm512_load_si512((const __m512i *)ep);
        __m512i v_st = _mm512_load_si512((const __m512i *)st);
        for (int k = 0; k < node_words; k++) w[5 + k] = _mm512_load_si512((const __m512i *)nw[k]);
        for (int k = node_words; k < 8; k++) w[5 + k] = v_zero;
        w[13] = v_pad; w[14] = v_zero; w[15] = v_len;

        for (uint32_t b = 0; b < burst; b++) {
            w[4] = _mm512_or_si512(v_ep, _mm512_and_si512(v_st, v_mask));
            __m512i out[8];
            compress_1block_x16_avx512(w, out);
            for (int k = 0; k < node_words; k++) w[5 + k] = out[k];
            v_st = _mm512_add_epi32(v_st, v_one);
        }
        _mm512_store_si512((__m512i *)st, v_st);
        for (int k = 0; k < node_words; k++) _mm512_store_si512((__m512i *)nw[k], w[5 + k]);

        for (int lane = 0; lane < 16; lane++) {
            if (active[lane] >= 0) {
                rem[lane] -= burst;
                if (rem[lane] == 0) {
                    ChainJob &jb = jobs[active[lane]];
                    for (int k = 0; k < node_words; k++) jb.node_w[k] = nw[k][lane];
                    jb.cur_step = st[lane]; jb.rem_steps = 0;
                    active[lane] = -1; n_active--;
                    while (next_job < n_jobs && jobs[next_job].rem_steps == 0) next_job++;
                    if (next_job < n_jobs) { load_lane(lane, next_job++); n_active++; }
                }
            }
        }
    }
}
#endif

#if defined(__SHA__) && defined(__SSE4_1__)
static inline void eval_chains_shani_longest_first(ChainJob *jobs, int n_jobs, int node_words) {
    if (n_jobs <= 0) return;
    sort_jobs_small(jobs, n_jobs);

    int act[2] = {-1, -1}, next_job = 0, n_active = 0;
    alignas(16) uint32_t w[2][16] = {{0}};
    uint32_t ep[2] = {0}, st[2] = {0}, rem[2] = {0};

    auto load_lane = [&](int l, int idx) {
        act[l] = idx;
        const ChainJob &jb = jobs[idx];
        w[l][0] = jb.seed_w[0]; w[l][1] = jb.seed_w[1]; w[l][2] = jb.seed_w[2]; w[l][3] = jb.lane_chain;
        for (int k = 0; k < node_words; k++) w[l][5 + k] = jb.node_w[k];
        for (int k = node_words; k < 8; k++) w[l][5 + k] = 0u;
        w[l][13] = 0x80000000u; w[l][14] = 0u; w[l][15] = 416u;
        ep[l] = jb.epoch_hi; st[l] = jb.cur_step; rem[l] = jb.rem_steps;
    };

    for (int l = 0; l < 2; l++) {
        while (next_job < n_jobs && jobs[next_job].rem_steps == 0) next_job++;
        if (next_job < n_jobs) { load_lane(l, next_job++); n_active++; }
    }

    while (n_active > 0) {
        uint32_t burst = 0xFFFFFFFFu;
        for (int l = 0; l < 2; l++) if (act[l] >= 0 && rem[l] < burst) burst = rem[l];
        for (uint32_t b = 0; b < burst; b++) {
            w[0][4] = ep[0] | (st[0] & 0xFFFFu);
            w[1][4] = ep[1] | (st[1] & 0xFFFFu);
            uint32_t o0[8], o1[8];
            compress_1block_x2_shani(w[0], o0, w[1], o1);
            for (int k = 0; k < node_words; k++) { w[0][5 + k] = o0[k]; w[1][5 + k] = o1[k]; }
            st[0]++; st[1]++;
        }
        for (int l = 0; l < 2; l++) {
            if (act[l] >= 0) {
                rem[l] -= burst;
                if (rem[l] == 0) {
                    ChainJob &jb = jobs[act[l]];
                    for (int k = 0; k < node_words; k++) jb.node_w[k] = w[l][5 + k];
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
        case SimdBackend::SHANI:  return "SHA-NI (2-way interleaved)";
        case SimdBackend::AVX512: return "AVX-512 (16-way vpternlogd)";
        case SimdBackend::AVX2:   return "AVX2 (8-way)";
        default:                  return "Scalar (1-way)";
    }
}

static inline void eval_chains_dispatch(ChainJob *jobs, int n_jobs, int node_words) {
#if defined(__SHA__) && defined(__SSE4_1__)
    if (g_active_backend == SimdBackend::SHANI) { eval_chains_shani_longest_first(jobs, n_jobs, node_words); return; }
#endif
#ifdef __AVX512F__
    if (g_active_backend == SimdBackend::AVX512) { eval_chains_avx512_longest_first(jobs, n_jobs, node_words); return; }
#endif
#ifdef __AVX2__
    if (g_active_backend == SimdBackend::AVX2) { eval_chains_avx2_longest_first(jobs, n_jobs, node_words); return; }
#endif
    for (int i = 0; i < n_jobs; i++) {
        step_chain_scalar(jobs[i].seed_w, jobs[i].lane_chain, jobs[i].epoch_hi,
                          jobs[i].cur_step, jobs[i].rem_steps, jobs[i].node_w, node_words);
        jobs[i].cur_step += jobs[i].rem_steps;
        jobs[i].rem_steps = 0;
    }
}

} // namespace mithril_sha256
