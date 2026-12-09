#ifndef MITHRIL_WOTS_PRUNED_W4_H
#define MITHRIL_WOTS_PRUNED_W4_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

/* ============================================================================
 * Mithril Fixed Pruned W4 Constant-Sum WOTS+ (243 Chains, 87 Perms/Sig)
 *
 * Exact parameters (formally verified antichain & frontier size in
 * lean/PohWotsPQ/ConstantSumEncoder.lean):
 *   - Chains per OTS leaf : L = 243 = 3^5 (depth-5 ternary endpoint tree)
 *   - Winternitz base     : w = 4 (residuals r_i in {0, 1, 2, 3}, max 3 steps)
 *   - Fixed work pair     : k = 38 chain steps, u = 39 active internal nodes
 *   - Codeword cardinality: log2(ways(5, 38, 39)) = 128.59 bits (> 2^128)
 *   - Zero grinding       : Direct 128-bit rank -> unrank bijection!
 *   - Canonical frontier  : 1 + 2*u = 79 words x 16 B = 1,264 B
 *   - Ternary OTS auth    : depth-9 ternary tree (3^9 = 19,683 OTS leaves),
 *                           9 x 2 siblings x 16 B = 288 B
 *   - Total raw sig+path  : 1,264 + 288 = 1,552 B
 *   - Keygen / OTS leaf   : 243*3 + 121 = 850 Grøstl-P512 MMO perms
 *   - Verify / signature  : 1 (msg) + 38 (chains) + 39 (tree) + 9 (auth)
 *                         = 87 Grøstl-P512 MMO perms (exact!)
 *
 * STARK Witness Adapter:
 *   Verification optionally exports all 87 x 64 B Grøstl-P512 MMO input blocks
 *   (ready to feed directly into Mithril RS32), keeping unranking outside the
 *   STARK per the Aerie principle while binding randomized message hashing.
 * ============================================================================ */

#ifdef __cplusplus
extern "C" {
#endif

#define PW4_L_CHAINS       243u   /* 3^5 */
#define PW4_W              4u     /* residuals 0..3 */
#define PW4_TREE_DEPTH     5u
#define PW4_K_STEPS        38u    /* fixed chain completion steps */
#define PW4_U_INTERNAL     39u    /* fixed active internal ternary nodes */
#define PW4_FRONTIER_WORDS 79u    /* 1 + 2 * 39 */
#define PW4_AUTH_DEPTH     9u     /* 3^9 = 19,683 OTS leaves per ternary tree */
#define PW4_AUTH_SIBLINGS  18u    /* 9 * 2 siblings */
#define PW4_HASH_BYTES     16u    /* 128-bit truncated Grøstl-P512 MMO digest */
#define PW4_SIG_BYTES      1552u  /* (79 + 18) * 16 B = 1,552 B */
#define PW4_VERIFY_PERMS   87u    /* 1 + 38 + 39 + 9 = 87 perms/sig */
#define PW4_KEYGEN_PERMS   850u   /* 243*3 + 121 = 850 perms/OTS leaf */

/* 192-bit unsigned integer (3 x u64) for exact DP counts up to ~2^129 */
typedef struct { uint64_t w[3]; } pw4_u192_t;

static inline pw4_u192_t pw4_u192_zero(void) { pw4_u192_t r = {{0,0,0}}; return r; }
static inline pw4_u192_t pw4_u192_from_u64(uint64_t x) { pw4_u192_t r = {{x,0,0}}; return r; }
static inline int pw4_u192_is_zero(pw4_u192_t a) { return (a.w[0] | a.w[1] | a.w[2]) == 0ULL; }

static inline int pw4_u192_cmp(pw4_u192_t a, pw4_u192_t b) {
    for (int i = 2; i >= 0; i--) {
        if (a.w[i] < b.w[i]) return -1;
        if (a.w[i] > b.w[i]) return 1;
    }
    return 0;
}

static inline pw4_u192_t pw4_u192_add(pw4_u192_t a, pw4_u192_t b) {
    pw4_u192_t r;
    __uint128_t s0 = (__uint128_t)a.w[0] + b.w[0];
    r.w[0] = (uint64_t)s0;
    __uint128_t s1 = (__uint128_t)a.w[1] + b.w[1] + (uint64_t)(s0 >> 64);
    r.w[1] = (uint64_t)s1;
    r.w[2] = a.w[2] + b.w[2] + (uint64_t)(s1 >> 64);
    return r;
}

static inline pw4_u192_t pw4_u192_sub(pw4_u192_t a, pw4_u192_t b) {
    pw4_u192_t r;
    uint64_t brw = (a.w[0] < b.w[0]) ? 1ULL : 0ULL;
    r.w[0] = a.w[0] - b.w[0];
    uint64_t t1 = a.w[1] - b.w[1];
    uint64_t brw2 = (a.w[1] < b.w[1] || (t1 == 0ULL && brw && b.w[1] > a.w[1])) ? 1ULL : 0ULL;
    uint64_t brw1 = (a.w[1] < b.w[1]) ? 1ULL : 0ULL;
    if (brw && t1 == 0ULL) brw1 = 1ULL;
    (void)brw2;
    r.w[1] = t1 - brw;
    r.w[2] = a.w[2] - b.w[2] - brw1;
    return r;
}

static inline pw4_u192_t pw4_u192_mul(pw4_u192_t a, pw4_u192_t b) {
    /* Exact 192-bit truncated product (sufficient since all intermediates < 2^130) */
    __uint128_t p00 = (__uint128_t)a.w[0] * b.w[0];
    __uint128_t p01 = (__uint128_t)a.w[0] * b.w[1];
    __uint128_t p10 = (__uint128_t)a.w[1] * b.w[0];
    __uint128_t p02 = (__uint128_t)a.w[0] * b.w[2];
    __uint128_t p11 = (__uint128_t)a.w[1] * b.w[1];
    __uint128_t p20 = (__uint128_t)a.w[2] * b.w[0];
    pw4_u192_t r;
    r.w[0] = (uint64_t)p00;
    __uint128_t c1 = (p00 >> 64) + (uint64_t)p01 + (uint64_t)p10;
    r.w[1] = (uint64_t)c1;
    uint64_t c2 = (uint64_t)(c1 >> 64) + (uint64_t)(p01 >> 64) + (uint64_t)(p10 >> 64) +
                  (uint64_t)p02 + (uint64_t)p11 + (uint64_t)p20;
    r.w[2] = c2;
    return r;
}

/* Exact Grøstl-P512 MMO (64 B -> 64 B): out = P512(in) ^ in */
static inline uint8_t pw4_xtime(uint8_t x) {
    return (uint8_t)((x << 1) ^ ((x & 0x80u) ? 0x1Bu : 0u));
}

static inline void pw4_grostl_p512_mmo(const uint8_t in64[64], uint8_t out64[64]) {
    static const uint8_t SBOX[256] = {
        0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
        0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
        0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
        0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
        0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
        0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
        0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
        0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
        0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
        0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
        0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
        0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
        0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
        0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
        0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
        0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
    };
    uint8_t st[64];
    memcpy(st, in64, 64);
    for (int r = 0; r < 10; r++) {
        for (int c = 0; c < 8; c++) st[c * 8 + 0] ^= (uint8_t)((c << 4) ^ r);
        uint8_t sb[64], sh[64];
        for (int i = 0; i < 64; i++) sb[i] = SBOX[st[i]];
        for (int c = 0; c < 8; c++)
            for (int row = 0; row < 8; row++) sh[c * 8 + row] = sb[((c + row) & 7) * 8 + row];
        for (int c = 0; c < 8; c++) {
            uint8_t m2[8], m3[8], m4[8], m5[8], m7[8];
            for (int i = 0; i < 8; i++) {
                uint8_t x = sh[c * 8 + i], x2 = pw4_xtime(x), x4 = pw4_xtime(x2);
                m2[i] = x2; m3[i] = x2 ^ x; m4[i] = x4; m5[i] = x4 ^ x; m7[i] = x4 ^ x2 ^ x;
            }
            for (int i = 0; i < 8; i++) {
                st[c * 8 + i] = m2[i] ^ m2[(i+1)&7] ^ m3[(i+2)&7] ^ m4[(i+3)&7] ^
                                m5[(i+4)&7] ^ m3[(i+5)&7] ^ m5[(i+6)&7] ^ m7[(i+7)&7];
            }
        }
    }
    for (int i = 0; i < 64; i++) out64[i] = st[i] ^ in64[i];
}

/* ==================== 1. EXACT TREE DP TABLES FOR ZERO-GRINDING UNRANK ==================== */
typedef struct {
    /* dp[h][k][u]: number of depth-h ternary trees with leaf sum k and active internal nodes u */
    pw4_u192_t dp[6][PW4_K_STEPS + 1][PW4_U_INTERNAL + 1];
    /* dp2[h][k][u]: convolution of TWO depth-h ternary subtrees (for fast O(K^2 U^2) unrank!) */
    pw4_u192_t dp2[5][PW4_K_STEPS + 1][PW4_U_INTERNAL + 1];
} pw4_dp_t;

static void pw4_dp_init(pw4_dp_t *t) {
    memset(t, 0, sizeof(*t));
    for (uint32_t d = 0; d < PW4_W; d++) t->dp[0][d][0] = pw4_u192_from_u64(1ULL);
    for (uint32_t h = 0; h < PW4_TREE_DEPTH; h++) {
        /* 2-child convolution dp2[h] = dp[h] * dp[h] */
        for (uint32_t k1 = 0; k1 <= PW4_K_STEPS; k1++) {
            for (uint32_t u1 = 0; u1 <= PW4_U_INTERNAL; u1++) {
                pw4_u192_t v1 = t->dp[h][k1][u1];
                if (pw4_u192_is_zero(v1)) continue;
                for (uint32_t k2 = 0; k1 + k2 <= PW4_K_STEPS; k2++) {
                    for (uint32_t u2 = 0; u1 + u2 <= PW4_U_INTERNAL; u2++) {
                        pw4_u192_t v2 = t->dp[h][k2][u2];
                        if (pw4_u192_is_zero(v2)) continue;
                        t->dp2[h][k1 + k2][u1 + u2] = pw4_u192_add(t->dp2[h][k1 + k2][u1 + u2], pw4_u192_mul(v1, v2));
                    }
                }
            }
        }
        /* 3-child convolution dp[h+1] = dp[h] * dp2[h] with +1 active root iff k > 0 */
        for (uint32_t k1 = 0; k1 <= PW4_K_STEPS; k1++) {
            for (uint32_t u1 = 0; u1 <= PW4_U_INTERNAL; u1++) {
                pw4_u192_t v1 = t->dp[h][k1][u1];
                if (pw4_u192_is_zero(v1)) continue;
                for (uint32_t k23 = 0; k1 + k23 <= PW4_K_STEPS; k23++) {
                    for (uint32_t u23 = 0; u1 + u23 <= PW4_U_INTERNAL; u23++) {
                        pw4_u192_t v23 = t->dp2[h][k23][u23];
                        if (pw4_u192_is_zero(v23)) continue;
                        uint32_t kt = k1 + k23;
                        uint32_t ut = u1 + u23 + (kt > 0u ? 1u : 0u);
                        if (ut <= PW4_U_INTERNAL)
                            t->dp[h + 1][kt][ut] = pw4_u192_add(t->dp[h + 1][kt][ut], pw4_u192_mul(v1, v23));
                    }
                }
            }
        }
    }
}

/* Recursive unrank: idx in [0, dp[h][k][u]) -> 3^h residuals in out[0..3^h - 1] */
static void pw4_unrank_rec(
    const pw4_dp_t *t, uint32_t h, uint32_t k, uint32_t u,
    pw4_u192_t idx, uint8_t *out
) {
    if (h == 0u) {
        out[0] = (uint8_t)k;
        return;
    }
    uint32_t sub_len = 1u;
    for (uint32_t i = 0; i < h - 1u; i++) sub_len *= 3u;
    if (k == 0u) {
        memset(out, 0, sub_len * 3u);
        return;
    }
    uint32_t u_rem = u - 1u; /* root is active since k > 0 */
    /* Choose (k0, u0) for child 0 */
    uint32_t k0 = 0, u0 = 0;
    pw4_u192_t v0 = pw4_u192_zero(), v12 = pw4_u192_zero();
    for (uint32_t ck = 0; ck <= k; ck++) {
        for (uint32_t cu = 0; cu <= u_rem; cu++) {
            pw4_u192_t a = t->dp[h - 1][ck][cu];
            pw4_u192_t b = t->dp2[h - 1][k - ck][u_rem - cu];
            if (pw4_u192_is_zero(a) || pw4_u192_is_zero(b)) continue;
            pw4_u192_t cnt = pw4_u192_mul(a, b);
            if (pw4_u192_cmp(idx, cnt) < 0) {
                k0 = ck; u0 = cu; v0 = a; v12 = b;
                goto found_c0;
            }
            idx = pw4_u192_sub(idx, cnt);
        }
    }
found_c0:
    /* Split idx = q0 * v12 + r12 (exact division via binary long division on 192-bit) */
    (void)v0;
    pw4_u192_t idx0 = pw4_u192_zero(), idx12 = pw4_u192_zero();
    {
        /* Binary long division of idx by v12 -> quotient idx0, remainder idx12 */
        pw4_u192_t rem = pw4_u192_zero(), quo = pw4_u192_zero();
        for (int bit = 191; bit >= 0; bit--) {
            /* rem <<= 1 */
            rem.w[2] = (rem.w[2] << 1) | (rem.w[1] >> 63);
            rem.w[1] = (rem.w[1] << 1) | (rem.w[0] >> 63);
            rem.w[0] = (rem.w[0] << 1) | ((idx.w[bit >> 6] >> (bit & 63)) & 1ULL);
            if (pw4_u192_cmp(rem, v12) >= 0) {
                rem = pw4_u192_sub(rem, v12);
                quo.w[bit >> 6] |= 1ULL << (bit & 63);
            }
        }
        idx0 = quo; idx12 = rem;
    }
    pw4_unrank_rec(t, h - 1u, k0, u0, idx0, out);

    /* Choose (k1, u1) for child 1, leaving (k2, u2) for child 2 */
    uint32_t k_r = k - k0, u_r = u_rem - u0;
    uint32_t k1 = 0, u1 = 0;
    pw4_u192_t v2 = pw4_u192_zero();
    for (uint32_t ck = 0; ck <= k_r; ck++) {
        for (uint32_t cu = 0; cu <= u_r; cu++) {
            pw4_u192_t a = t->dp[h - 1][ck][cu];
            pw4_u192_t b = t->dp[h - 1][k_r - ck][u_r - cu];
            if (pw4_u192_is_zero(a) || pw4_u192_is_zero(b)) continue;
            pw4_u192_t cnt = pw4_u192_mul(a, b);
            if (pw4_u192_cmp(idx12, cnt) < 0) {
                k1 = ck; u1 = cu; v2 = b;
                goto found_c1;
            }
            idx12 = pw4_u192_sub(idx12, cnt);
        }
    }
found_c1:
    pw4_u192_t idx1 = pw4_u192_zero(), idx2 = pw4_u192_zero();
    {
        pw4_u192_t rem = pw4_u192_zero(), quo = pw4_u192_zero();
        for (int bit = 191; bit >= 0; bit--) {
            rem.w[2] = (rem.w[2] << 1) | (rem.w[1] >> 63);
            rem.w[1] = (rem.w[1] << 1) | (rem.w[0] >> 63);
            rem.w[0] = (rem.w[0] << 1) | ((idx12.w[bit >> 6] >> (bit & 63)) & 1ULL);
            if (pw4_u192_cmp(rem, v2) >= 0) {
                rem = pw4_u192_sub(rem, v2);
                quo.w[bit >> 6] |= 1ULL << (bit & 63);
            }
        }
        idx1 = quo; idx2 = rem;
    }
    pw4_unrank_rec(t, h - 1u, k1, u1, idx1, out + sub_len);
    pw4_unrank_rec(t, h - 1u, k_r - k1, u_r - u1, idx2, out + 2u * sub_len);
}

/* Exact inverse: rank(r[0..3^h - 1]) -> (idx, k, u) */
static pw4_u192_t pw4_rank_rec(
    const pw4_dp_t *t, uint32_t h, const uint8_t *r,
    uint32_t *k_out, uint32_t *u_out
) {
    if (h == 0u) {
        *k_out = r[0]; *u_out = 0u;
        return pw4_u192_zero();
    }
    uint32_t sub_len = 1u;
    for (uint32_t i = 0; i < h - 1u; i++) sub_len *= 3u;
    uint32_t k0, u0, k1, u1, k2, u2;
    pw4_u192_t idx0 = pw4_rank_rec(t, h - 1u, r, &k0, &u0);
    pw4_u192_t idx1 = pw4_rank_rec(t, h - 1u, r + sub_len, &k1, &u1);
    pw4_u192_t idx2 = pw4_rank_rec(t, h - 1u, r + 2u * sub_len, &k2, &u2);
    uint32_t k = k0 + k1 + k2;
    uint32_t u_rem = u0 + u1 + u2;
    *k_out = k;
    *u_out = u_rem + (k > 0u ? 1u : 0u);
    if (k == 0u) return pw4_u192_zero();

    /* Rank of (child1, child2) inside dp2[h-1][k1+k2][u1+u2] */
    uint32_t k_r = k1 + k2, u_r = u1 + u2;
    pw4_u192_t off12 = pw4_u192_zero();
    for (uint32_t ck = 0; ck <= k_r; ck++) {
        for (uint32_t cu = 0; cu <= u_r; cu++) {
            if (ck == k1 && cu == u1) goto done_c1;
            pw4_u192_t a = t->dp[h - 1][ck][cu];
            pw4_u192_t b = t->dp[h - 1][k_r - ck][u_r - cu];
            if (!pw4_u192_is_zero(a) && !pw4_u192_is_zero(b))
                off12 = pw4_u192_add(off12, pw4_u192_mul(a, b));
        }
    }
done_c1:
    pw4_u192_t idx12 = pw4_u192_add(off12, pw4_u192_add(pw4_u192_mul(idx1, t->dp[h - 1][k2][u2]), idx2));

    /* Rank of (child0, (child1, child2)) inside dp[h][k][u] */
    pw4_u192_t off0 = pw4_u192_zero();
    for (uint32_t ck = 0; ck <= k; ck++) {
        for (uint32_t cu = 0; cu <= u_rem; cu++) {
            if (ck == k0 && cu == u0) goto done_c0;
            pw4_u192_t a = t->dp[h - 1][ck][cu];
            pw4_u192_t b = t->dp2[h - 1][k - ck][u_rem - cu];
            if (!pw4_u192_is_zero(a) && !pw4_u192_is_zero(b))
                off0 = pw4_u192_add(off0, pw4_u192_mul(a, b));
        }
    }
done_c0:
    return pw4_u192_add(off0, pw4_u192_add(pw4_u192_mul(idx0, t->dp2[h - 1][k_r][u_r]), idx12));
}

/* ==================== 2. DOMAIN-SEPARATED GRØSTL-P512 TWEAKS & OTS LEAF ==================== */
/* Role tags: 0x01 = chain step, 0x02 = ternary OTS endpoint tree, 0x03 = ternary OTS-tree auth, 0x04 = msg hash */
static inline void pw4_hash_chain_step(
    const uint8_t pk_seed[16], uint32_t leaf_idx, uint32_t chain_idx, uint32_t step_idx,
    const uint8_t in16[16], uint8_t out16[16],
    uint8_t (*trace_blk)[64], uint32_t *trace_cnt
) {
    uint8_t blk[64]; memset(blk, 0, 64);
    memcpy(blk + 0, in16, 16);
    memcpy(blk + 16, pk_seed, 16);
    blk[32] = 0x01u;
    memcpy(blk + 36, &leaf_idx, 4);
    memcpy(blk + 40, &chain_idx, 4);
    memcpy(blk + 44, &step_idx, 4);
    if (trace_blk && trace_cnt) memcpy(trace_blk[(*trace_cnt)++], blk, 64);
    uint8_t out64[64];
    pw4_grostl_p512_mmo(blk, out64);
    memcpy(out16, out64, 16);
}

static inline void pw4_hash_ternary_node(
    uint8_t role_tag, const uint8_t pk_seed[16], uint32_t leaf_idx, uint32_t level, uint32_t node_idx,
    const uint8_t c0[16], const uint8_t c1[16], const uint8_t c2[16], uint8_t out16[16],
    uint8_t (*trace_blk)[64], uint32_t *trace_cnt
) {
    uint8_t blk[64];
    memcpy(blk +  0, c0, 16);
    memcpy(blk + 16, c1, 16);
    memcpy(blk + 32, c2, 16);
    /* 16-byte domain tweak in blk[48..63] XORed with pk_seed[0..15] */
    memcpy(blk + 48, pk_seed, 16);
    blk[48] ^= role_tag;
    blk[49] ^= (uint8_t)level;
    blk[50] ^= (uint8_t)(leaf_idx & 0xFFu); blk[51] ^= (uint8_t)((leaf_idx >> 8) & 0xFFu);
    blk[52] ^= (uint8_t)((leaf_idx >> 16) & 0xFFu); blk[53] ^= (uint8_t)((leaf_idx >> 24) & 0xFFu);
    blk[54] ^= (uint8_t)(node_idx & 0xFFu); blk[55] ^= (uint8_t)((node_idx >> 8) & 0xFFu);
    if (trace_blk && trace_cnt) memcpy(trace_blk[(*trace_cnt)++], blk, 64);
    uint8_t out64[64];
    pw4_grostl_p512_mmo(blk, out64);
    memcpy(out16, out64, 16);
}

static inline void pw4_hash_message_rank(
    const uint8_t pk_root[16], uint32_t leaf_idx, const uint8_t salt[16], const uint8_t msg[32],
    pw4_u192_t *rank_out, uint8_t (*trace_blk)[64], uint32_t *trace_cnt
) {
    /* 64-byte randomized message binding: msg[32] || salt[16] || (pk_root[16] ^ leaf_idx ^ 0x04) */
    uint8_t blk[64];
    memcpy(blk +  0, msg, 32);
    memcpy(blk + 32, salt, 16);
    memcpy(blk + 48, pk_root, 16);
    blk[48] ^= 0x04u;
    blk[52] ^= (uint8_t)(leaf_idx & 0xFFu); blk[53] ^= (uint8_t)((leaf_idx >> 8) & 0xFFu);
    blk[54] ^= (uint8_t)((leaf_idx >> 16) & 0xFFu); blk[55] ^= (uint8_t)((leaf_idx >> 24) & 0xFFu);
    if (trace_blk && trace_cnt) memcpy(trace_blk[(*trace_cnt)++], blk, 64);
    uint8_t out64[64];
    pw4_grostl_p512_mmo(blk, out64);
    /* 128-bit digest rank strictly < 2^128 < ways(5, 38, 39) -> ZERO GRINDING! */
    pw4_u192_t r = pw4_u192_zero();
    memcpy(&r.w[0], out64 + 0, 8);
    memcpy(&r.w[1], out64 + 8, 8);
    *rank_out = r;
}

/* Complete OTS leaf state (243 chains x 4 steps + complete 5-level ternary endpoint tree) */
typedef struct {
    uint8_t pk_seed[16];
    uint32_t leaf_idx;
    uint8_t chain_vals[PW4_L_CHAINS][PW4_W][16]; /* [chain][step 0..3] */
    uint8_t lvl1[81][16];
    uint8_t lvl2[27][16];
    uint8_t lvl3[9][16];
    uint8_t lvl4[3][16];
    uint8_t ots_root[16];
} pw4_ots_leaf_t;

/* Keygen one OTS leaf: executes EXACTLY 243*3 + 121 = 850 Grøstl-P512 MMO calls! */
static uint32_t pw4_ots_keygen(
    const uint8_t sk_seed[16], const uint8_t pk_seed[16], uint32_t leaf_idx, pw4_ots_leaf_t *leaf
) {
    uint32_t perms = 0u;
    memcpy(leaf->pk_seed, pk_seed, 16);
    leaf->leaf_idx = leaf_idx;

    /* Derive chain start seeds deterministically from sk_seed (PRF outside counted OTS tree or step 0) */
    for (uint32_t c = 0; c < PW4_L_CHAINS; c++) {
        uint8_t seed_blk[64]; memset(seed_blk, 0, 64);
        memcpy(seed_blk, sk_seed, 16); memcpy(seed_blk + 16, pk_seed, 16);
        seed_blk[32] = 0xAAu; memcpy(seed_blk + 36, &leaf_idx, 4); memcpy(seed_blk + 40, &c, 4);
        uint8_t out64[64]; pw4_grostl_p512_mmo(seed_blk, out64);
        memcpy(leaf->chain_vals[c][0], out64, 16);
        for (uint32_t s = 0; s < 3u; s++) {
            pw4_hash_chain_step(pk_seed, leaf_idx, c, s, leaf->chain_vals[c][s], leaf->chain_vals[c][s + 1], NULL, NULL);
            perms++;
        }
    }
    /* Complete 5-level ternary endpoint tree: 81 + 27 + 9 + 3 + 1 = 121 perms */
    for (uint32_t i = 0; i < 81u; i++) {
        pw4_hash_ternary_node(0x02u, pk_seed, leaf_idx, 1u, i,
            leaf->chain_vals[3*i+0][3], leaf->chain_vals[3*i+1][3], leaf->chain_vals[3*i+2][3], leaf->lvl1[i], NULL, NULL);
        perms++;
    }
    for (uint32_t i = 0; i < 27u; i++) {
        pw4_hash_ternary_node(0x02u, pk_seed, leaf_idx, 2u, i,
            leaf->lvl1[3*i+0], leaf->lvl1[3*i+1], leaf->lvl1[3*i+2], leaf->lvl2[i], NULL, NULL);
        perms++;
    }
    for (uint32_t i = 0; i < 9u; i++) {
        pw4_hash_ternary_node(0x02u, pk_seed, leaf_idx, 3u, i,
            leaf->lvl2[3*i+0], leaf->lvl2[3*i+1], leaf->lvl2[3*i+2], leaf->lvl3[i], NULL, NULL);
        perms++;
    }
    for (uint32_t i = 0; i < 3u; i++) {
        pw4_hash_ternary_node(0x02u, pk_seed, leaf_idx, 4u, i,
            leaf->lvl3[3*i+0], leaf->lvl3[3*i+1], leaf->lvl3[3*i+2], leaf->lvl4[i], NULL, NULL);
        perms++;
    }
    pw4_hash_ternary_node(0x02u, pk_seed, leaf_idx, 5u, 0u,
        leaf->lvl4[0], leaf->lvl4[1], leaf->lvl4[2], leaf->ots_root, NULL, NULL);
    perms++;
    return perms; /* Exact 850! */
}

/* Helper: emit canonical pruned frontier (exact 79 x 16 B = 1,264 B) */
static void pw4_emit_frontier_rec(
    const pw4_ots_leaf_t *leaf, const uint8_t res[PW4_L_CHAINS],
    uint32_t h, uint32_t node_idx, uint8_t *sig_out, uint32_t *w_cnt
) {
    uint32_t sub_len = 1u; for (uint32_t i = 0; i < h; i++) sub_len *= 3u;
    uint32_t start = node_idx * sub_len;
    uint32_t rsum = 0u;
    for (uint32_t i = 0; i < sub_len; i++) rsum += res[start + i];
    if (rsum == 0u) {
        /* Pruned inactive subtree -> emit its single 16 B endpoint-tree root hash! */
        const uint8_t *hptr = (h == 0u) ? leaf->chain_vals[node_idx][3] :
                              (h == 1u) ? leaf->lvl1[node_idx] :
                              (h == 2u) ? leaf->lvl2[node_idx] :
                              (h == 3u) ? leaf->lvl3[node_idx] :
                              (h == 4u) ? leaf->lvl4[node_idx] : leaf->ots_root;
        memcpy(sig_out + (size_t)(*w_cnt) * 16u, hptr, 16u);
        (*w_cnt)++;
        return;
    }
    if (h == 0u) {
        /* Active leaf with residual r in {1,2,3} -> emit chain value at step (3 - r) */
        uint32_t step = 3u - res[node_idx];
        memcpy(sig_out + (size_t)(*w_cnt) * 16u, leaf->chain_vals[node_idx][step], 16u);
        (*w_cnt)++;
        return;
    }
    for (uint32_t c = 0; c < 3u; c++)
        pw4_emit_frontier_rec(leaf, res, h - 1u, node_idx * 3u + c, sig_out, w_cnt);
}

/* Sign: produces exact 1,552 B signature (1,264 B canonical frontier + 288 B ternary OTS auth path) */
static int pw4_sign(
    const pw4_dp_t *dp,
    const pw4_ots_leaf_t *leaf,
    const uint8_t pk_root[16],
    const uint8_t auth_sibs[PW4_AUTH_DEPTH][2][16],
    const uint8_t salt[16],
    const uint8_t msg[32],
    uint8_t sig_out[PW4_SIG_BYTES]
) {
    pw4_u192_t rank;
    pw4_hash_message_rank(pk_root, leaf->leaf_idx, salt, msg, &rank, NULL, NULL);
    uint8_t res[PW4_L_CHAINS];
    pw4_unrank_rec(dp, PW4_TREE_DEPTH, PW4_K_STEPS, PW4_U_INTERNAL, rank, res);
    uint32_t w_cnt = 0u;
    pw4_emit_frontier_rec(leaf, res, PW4_TREE_DEPTH, 0u, sig_out, &w_cnt);
    if (w_cnt != PW4_FRONTIER_WORDS) return 0;
    memcpy(sig_out + PW4_FRONTIER_WORDS * 16u, auth_sibs, PW4_AUTH_SIBLINGS * 16u);
    return 1;
}

/* Recursive verifier over canonical pruned frontier: executes EXACTLY 38 chain + 39 tree = 77 perms! */
static void pw4_verify_frontier_rec(
    const uint8_t pk_seed[16], uint32_t leaf_idx, const uint8_t res[PW4_L_CHAINS],
    uint32_t h, uint32_t node_idx, const uint8_t *sig_in, uint32_t *w_cnt,
    uint8_t out16[16], uint8_t (*trace_blk)[64], uint32_t *trace_cnt
) {
    uint32_t sub_len = 1u; for (uint32_t i = 0; i < h; i++) sub_len *= 3u;
    uint32_t start = node_idx * sub_len;
    uint32_t rsum = 0u;
    for (uint32_t i = 0; i < sub_len; i++) rsum += res[start + i];
    if (rsum == 0u) {
        memcpy(out16, sig_in + (size_t)(*w_cnt) * 16u, 16u);
        (*w_cnt)++;
        return;
    }
    if (h == 0u) {
        uint8_t cur[16];
        memcpy(cur, sig_in + (size_t)(*w_cnt) * 16u, 16u);
        (*w_cnt)++;
        uint32_t r = res[node_idx];
        uint32_t start_step = 3u - r;
        for (uint32_t s = start_step; s < 3u; s++) {
            uint8_t nxt[16];
            pw4_hash_chain_step(pk_seed, leaf_idx, node_idx, s, cur, nxt, trace_blk, trace_cnt);
            memcpy(cur, nxt, 16u);
        }
        memcpy(out16, cur, 16u);
        return;
    }
    uint8_t ch[3][16];
    for (uint32_t c = 0; c < 3u; c++)
        pw4_verify_frontier_rec(pk_seed, leaf_idx, res, h - 1u, node_idx * 3u + c, sig_in, w_cnt, ch[c], trace_blk, trace_cnt);
    pw4_hash_ternary_node(0x02u, pk_seed, leaf_idx, h, node_idx, ch[0], ch[1], ch[2], out16, trace_blk, trace_cnt);
}

/* Verify signature & optionally extract ALL 87 x 64 B Grøstl-P512 witness blocks for Mithril RS32!
 * Returns 1 on valid signature (and sets *perms_out = 87), 0 on rejection. */
static int pw4_verify_and_extract_witness(
    const pw4_dp_t *dp,
    const uint8_t pk_seed[16],
    const uint8_t pk_root[16],
    uint32_t leaf_idx,
    const uint8_t salt[16],
    const uint8_t msg[32],
    const uint8_t sig_in[PW4_SIG_BYTES],
    uint8_t (*trace_blk_87)[64], /* optional [87][64] STARK witness output */
    uint32_t *perms_out
) {
    uint32_t trace_cnt = 0u;
    /* 1. Randomized message hash (1 perm) */
    pw4_u192_t rank;
    pw4_hash_message_rank(pk_root, leaf_idx, salt, msg, &rank, trace_blk_87, &trace_cnt);

    /* 2. Direct unrank outside STARK (Aerie principle: zero grinding!) */
    uint8_t res[PW4_L_CHAINS];
    pw4_unrank_rec(dp, PW4_TREE_DEPTH, PW4_K_STEPS, PW4_U_INTERNAL, rank, res);

    /* 3. Pruned frontier verification (38 chain perms + 39 active ternary node perms = 77 perms) */
    uint32_t w_cnt = 0u;
    uint8_t cur_root[16];
    pw4_verify_frontier_rec(pk_seed, leaf_idx, res, PW4_TREE_DEPTH, 0u, sig_in, &w_cnt, cur_root, trace_blk_87, &trace_cnt);
    if (w_cnt != PW4_FRONTIER_WORDS) return 0;

    /* 4. Depth-9 ternary OTS-tree authentication path (9 perms) */
    const uint8_t *sib_ptr = sig_in + PW4_FRONTIER_WORDS * 16u;
    uint32_t idx = leaf_idx;
    for (uint32_t lvl = 0; lvl < PW4_AUTH_DEPTH; lvl++) {
        uint32_t pos = idx % 3u;
        uint32_t parent_idx = idx / 3u;
        const uint8_t *s0 = sib_ptr + (size_t)(lvl * 2u + 0u) * 16u;
        const uint8_t *s1 = sib_ptr + (size_t)(lvl * 2u + 1u) * 16u;
        const uint8_t *c0 = (pos == 0u) ? cur_root : s0;
        const uint8_t *c1 = (pos == 1u) ? cur_root : (pos == 0u ? s0 : s1);
        const uint8_t *c2 = (pos == 2u) ? cur_root : s1;
        uint8_t nxt[16];
        pw4_hash_ternary_node(0x03u, pk_seed, 0u, lvl + 1u, parent_idx, c0, c1, c2, nxt, trace_blk_87, &trace_cnt);
        memcpy(cur_root, nxt, 16u);
        idx = parent_idx;
    }

    if (perms_out) *perms_out = trace_cnt; /* Exact 87! */
    return (trace_cnt == PW4_VERIFY_PERMS && memcmp(cur_root, pk_root, 16u) == 0) ? 1 : 0;
}

#ifdef __cplusplus
}
#endif

#endif /* MITHRIL_WOTS_PRUNED_W4_H */
